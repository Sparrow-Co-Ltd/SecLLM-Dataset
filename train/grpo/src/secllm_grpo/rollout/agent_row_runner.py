"""Run one real security-fix agent trajectory per GRPO completion row."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, NoReturn, final, override

from pydantic import ValidationError
from secllm_judge.schemas import CodeModification, ModificationType

from secllm_grpo.chat.chat_model import SamplingVllmChatModel
from secllm_grpo.harness.contracts import AgentModuleErrorResponse, AgentModuleRequest
from secllm_grpo.harness.port import load_harness
from secllm_grpo.harness.trace import AssistantGenerationEvent
from secllm_grpo.masking.env_mask_schema import EnvMaskRequest, ProvenanceIdentity
from secllm_grpo.rewards.reward_inputs import RewardEvidence, derive_reward_input
from secllm_grpo.rewards.rewards import TerminalCause
from secllm_grpo.rollout.agent_row_spans import (
    SpanBuildError,
    SpanBuildRequest,
    build_mask_request,
    served_prompt_ids,
)
from secllm_grpo.rollout.rollout import PreparedPrompt
from secllm_grpo.rollout.rollout_execution import ExecutionReceipt, RowExecution
from secllm_grpo.rollout.rollout_schema import (
    CallTokens,
    RawRolloutResult,
    RolloutPromptRow,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from secllm_grpo.chat.chat_protocol import RolloutIdentity
    from secllm_grpo.harness.port import FixOutcome
    from secllm_grpo.harness.trace import TrajectoryTrace
    from secllm_grpo.rollout.rollout_execution import RowRuntime
    from secllm_grpo.rollout.rollout_grouping import PromptGroup
    from secllm_grpo.trajectory.trajectory import ExactTrajectoryRecorder

_SEED_LIMIT: Final = 2**31 - 1


@final
class AgentRowError(RuntimeError):
    """One completion row could not produce an exact trajectory."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"agent row rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise AgentRowError(code)


@dataclass(frozen=True, slots=True)
class AgentRunnerConfig:
    """Immutable wiring shared by every row of one rollout batch."""

    endpoint: str
    identity: RolloutIdentity
    wall_clock_seconds: float
    requests: Mapping[str, str]
    capture_judge_patch: bool = False
    # Transport attempts per model call (1 = no retry).
    rollout_max_attempts: int = 1
    # Per-call generation limit below the sampling profile's; None keeps the profile.
    max_tokens: int | None = None


@final
class AgentRowRunner:
    """Execute the real agent harness loop once per completion row."""

    __slots__ = ("_config",)

    def __init__(self, config: AgentRunnerConfig) -> None:
        """Bind one rollout server and request table to this batch."""
        self._config = config

    def rebind(self, identity: RolloutIdentity) -> None:
        """Point every subsequent row at a newly synchronised policy."""
        self._config = AgentRunnerConfig(
            endpoint=self._config.endpoint,
            identity=identity,
            wall_clock_seconds=self._config.wall_clock_seconds,
            requests=self._config.requests,
            capture_judge_patch=self._config.capture_judge_patch,
            rollout_max_attempts=self._config.rollout_max_attempts,
            max_tokens=self._config.max_tokens,
        )

    @property
    def identity(self) -> RolloutIdentity:
        return self._config.identity

    def prepare(self, group: PromptGroup) -> PreparedPrompt:
        row = group.rows[0][1]
        _ = self._request(row)
        return PreparedPrompt(prompt_id=row.prompt_id, payload_key=row.payload_key)

    def run(
        self,
        prepared: PreparedPrompt,
        row: RolloutPromptRow,
        runtime: RowRuntime,
    ) -> RowExecution:
        del prepared
        request = self._request(row)
        started = time.monotonic()
        outcome = self._invoke(request, row, runtime)
        recorder = runtime.recorder
        recorder.complete(outcome.terminal_cause)
        result = self._result(row, runtime, outcome, recorder, started)
        return RowExecution(
            result=result,
            receipt=ExecutionReceipt(
                registered_environments=1,
                registered_runtimes=1,
                registered_results=1,
            ),
        )

    def _request(self, row: RolloutPromptRow) -> AgentModuleRequest:
        line = self._config.requests.get(row.example_id)
        if line is None:
            _reject("example_request_missing")
        try:
            return AgentModuleRequest.model_validate_json(line)
        except ValidationError as error:
            code = "example_request_invalid"
            raise AgentRowError(code) from error

    def _invoke(
        self,
        request: AgentModuleRequest,
        row: RolloutPromptRow,
        runtime: RowRuntime,
    ) -> FixOutcome:
        model = SamplingVllmChatModel(
            endpoint=self._config.endpoint,
            identity=self._config.identity,
            seed=runtime.rng.randrange(_SEED_LIMIT),
            read_timeout_seconds=self._config.wall_clock_seconds,
            max_attempts=self._config.rollout_max_attempts,
            max_tokens_override=self._config.max_tokens,
        )
        del row
        return load_harness().run_fix_with_trace(
            request,
            model,
            wall_clock_seconds=self._config.wall_clock_seconds,
            invoke_config={"callbacks": [runtime.recorder.callback()]},
        )

    def _result(
        self,
        row: RolloutPromptRow,
        runtime: RowRuntime,
        outcome: FixOutcome,
        recorder: ExactTrajectoryRecorder,
        started: float,
    ) -> RawRolloutResult:
        trace = recorder.trace()
        checksum = _trajectory_checksum(row, trace)
        mask_request = self._mask_request(row, trace, recorder, checksum)
        error_type = (
            outcome.response.error_type
            if isinstance(outcome.response, AgentModuleErrorResponse)
            else None
        )
        evidence = derive_reward_input(
            RewardEvidence(
                terminal_cause=TerminalCause(outcome.terminal_cause),
                passed=outcome.response.is_success,
                attempt_passed=tuple(attempt["passed"] for attempt in outcome.attempts),
                tool_names=tuple(
                    name
                    for event in trace.events
                    if isinstance(event, AssistantGenerationEvent)
                    for name in event.tool_names
                ),
                edit_errors=outcome.edit_errors,
                nudges=outcome.nudges,
                turns=outcome.model_turns,
                error_type=error_type,
            )
        )
        runtime.counters.edits = outcome.edit_calls
        runtime.counters.nudges = outcome.nudges
        runtime.counters.verifier_attempts = len(outcome.attempts)
        return RawRolloutResult(
            judge_modifications=(
                tuple(
                    CodeModification(
                        type=ModificationType(mod.type),
                        start_line=mod.start_line,
                        end_line=mod.end_line,
                        content=mod.content,
                    )
                    for mod in outcome.response.code_modifications
                )
                if self._config.capture_judge_patch
                and evidence.passed
                and outcome.terminal_cause == "pass"
                else None
            ),
            prompt_ids=served_prompt_ids(
                recorder.exchanges,
                fallback=(self._config.identity.eos_token_ids[0],),
            ),
            completion_ids=mask_request.completion_ids,
            sampling_per_token_logps=mask_request.logprobs,
            env_mask=tuple(mask_request.declared_env_mask),
            emitted_eos_token_id=mask_request.spans[-1].eos_token_id,
            terminal_cause=TerminalCause(outcome.terminal_cause),
            passed=evidence.passed,
            verifier_rejects=evidence.verifier_rejects,
            edit_errors=outcome.edit_errors,
            protocol_error=evidence.protocol_error,
            nudged=outcome.nudges > 0,
            turns=outcome.model_turns,
            internal_error_kind=evidence.internal_error_kind,
            trajectory_checksum=checksum,
            runtime_fingerprint=row.runtime_fingerprint,
            sampling_fingerprint=row.sampling_fingerprint,
            weight_fingerprint=row.weight_fingerprint,
            policy_fingerprint=self._config.identity.weight_fingerprint,
            elapsed_seconds=time.monotonic() - started,
            env_mask_request=mask_request,
            calls=tuple(
                CallTokens(
                    input_token_ids=exchange.metadata.input_token_ids,
                    output_token_ids=exchange.metadata.output_token_ids,
                    output_logprobs=tuple(
                        float(value) for value in exchange.metadata.output_logprobs
                    ),
                    emitted_eos_token_id=exchange.metadata.emitted_eos_token_id,
                )
                for exchange in recorder.exchanges
            ),
        )

    def _mask_request(
        self,
        row: RolloutPromptRow,
        trace: TrajectoryTrace,
        recorder: ExactTrajectoryRecorder,
        checksum: str,
    ) -> EnvMaskRequest:
        provenance = ProvenanceIdentity(
            runtime_fingerprint=row.runtime_fingerprint,
            sampling_fingerprint=row.sampling_fingerprint,
            tokenizer_fingerprint=self._config.identity.tokenizer_fingerprint,
            trajectory_fingerprint=checksum,
        )
        try:
            return build_mask_request(
                SpanBuildRequest(
                    row_id=f"{row.group_id}:{row.completion_slot}",
                    trace=trace,
                    exchanges=recorder.exchanges,
                    provenance=provenance,
                    synthetic_eos_token_id=self._config.identity.eos_token_ids[0],
                )
            )
        except SpanBuildError as error:
            raise AgentRowError(error.code) from error


def _trajectory_checksum(row: RolloutPromptRow, trace: TrajectoryTrace) -> str:
    digest = hashlib.sha256()
    digest.update(f"{row.group_id}\x1f{row.completion_slot}\x1f".encode())
    digest.update(f"{row.example_id}\x1f{row.epoch}\x1f{row.window}\x1f".encode())
    for event in trace.events:
        digest.update(f"{event.event_id}:{event.kind}:{event.order};".encode())
    digest.update(trace.terminal_cause.encode())
    return digest.hexdigest()
