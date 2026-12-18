from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Literal, final, override

from secllm_grpo.rewards.rewards import TerminalCause
from secllm_grpo.rollout.rollout import (
    GroupedRollout,
    PreparedPrompt,
    RolloutBatchError,
    RowRunner,
)
from secllm_grpo.rollout.rollout_execution import (
    ExecutionReceipt,
    RowExecution,
    RowRuntime,
)
from secllm_grpo.rollout.rollout_schema import (
    RawRolloutResult,
    RolloutPromptRow,
    RolloutSmokeReport,
)
from secllm_grpo.weight_sync.weight_sync_schema import (
    RolloutWeightProvenance,
)
from tests.rollout_mask_provenance import (
    AssistantCompletionProvenance,
    assistant_completion_mask,
)
from tests.rollout_smoke_rows import (
    build_smoke_rows,
    smoke_labels,
)

__all__ = ["PreparedPrompt", "SmokeRunner", "SmokeTrainer", "build_smoke_rows"]

if TYPE_CHECKING:
    from pathlib import Path

    from secllm_grpo.rollout.rollout_grouping import PromptGroup

SmokeScenario = Literal[
    "b4-g2",
    "b16-g8",
    "malformed-noncontiguous",
    "malicious-g-squared",
    "malicious-shared-state",
]


@final
class SmokeRolloutAuthorization:
    def authorize(self) -> RolloutWeightProvenance:
        return RolloutWeightProvenance(
            policy_step=0,
            base_checkpoint_fingerprint="1" * 64,
            adapter_fingerprint="2" * 64,
            sync_generation=1,
            server_runtime="smoke-runtime",
            server_fingerprint="2" * 64,
        )


@final
class SmokeTrainer:
    def __init__(self, generations: int) -> None:
        """Expose only the TRL generation cardinality consumed by rollout."""
        self.num_generations = generations
        self.rollout_weight_authorization = SmokeRolloutAuthorization()


class SmokeRunner(RowRunner):
    def __init__(
        self,
        *,
        attempts_per_row: int = 1,
        aliases_state: bool = False,
    ) -> None:
        """Retain observable state identities for the terminal smoke surface."""
        self.attempts_per_row: int = attempts_per_row
        self.aliases_state: bool = aliases_state
        self.preparations: int = 0
        self.runs: int = 0
        self.state_identities: list[tuple[int, ...]] = []
        self.workspace_paths: list[Path] = []
        self._first_runtime: RowRuntime | None = None

    @override
    def prepare(self, group: PromptGroup) -> PreparedPrompt:
        self.preparations += 1
        row = group.rows[0][1]
        return PreparedPrompt(row.prompt_id, row.payload_key)

    @override
    def run(
        self,
        prepared: PreparedPrompt,
        row: RolloutPromptRow,
        runtime: RowRuntime,
    ) -> RowExecution:
        result = self._run_once(prepared, row, runtime)
        for _ in range(self.attempts_per_row - 1):
            result = self._run_once(prepared, row, runtime)
        self._alias_runtime(runtime)
        receipt = ExecutionReceipt(
            self.attempts_per_row,
            self.attempts_per_row,
            self.attempts_per_row,
        )
        return RowExecution(result, receipt)

    def _run_once(
        self,
        prepared: PreparedPrompt,
        row: RolloutPromptRow,
        runtime: RowRuntime,
    ) -> RawRolloutResult:
        del prepared
        self.runs += 1
        self.state_identities.append(runtime.identity_tuple())
        self.workspace_paths.append(runtime.workspace)
        runtime.environment["mutations"] = self.runs
        runtime.agent_state["slot"] = row.completion_slot
        runtime.counters.edits += row.completion_slot
        _ = runtime.rng.random()
        terminal = (
            TerminalCause.PASS
            if row.completion_slot % 2 == 0
            else TerminalCause.BUDGET_EXHAUSTED
        )
        token = 1000 + row.completion_slot
        completion_ids = (token, 2)
        logprobs = (-0.1 - row.completion_slot, -0.01)
        checksum = sha256(f"{row.group_id}:{row.completion_slot}".encode()).hexdigest()
        return RawRolloutResult(
            prompt_ids=row.prompt_ids,
            completion_ids=completion_ids,
            sampling_per_token_logps=logprobs,
            env_mask=(1, 1),
            emitted_eos_token_id=2,
            terminal_cause=terminal,
            passed=terminal is TerminalCause.PASS,
            verifier_rejects=row.completion_slot % 3,
            edit_errors=row.completion_slot % 2,
            protocol_error=False,
            nudged=row.completion_slot % 4 == 3,
            turns=1 + row.completion_slot,
            trajectory_checksum=checksum,
            runtime_fingerprint=row.runtime_fingerprint,
            sampling_fingerprint=row.sampling_fingerprint,
            weight_fingerprint=row.weight_fingerprint,
            policy_fingerprint=f"policy-{row.model_revision}",
            elapsed_seconds=0.001,
            env_mask_request=assistant_completion_mask(
                AssistantCompletionProvenance(
                    row_id=f"{row.group_id}:{row.completion_slot}",
                    completion_ids=completion_ids,
                    logprobs=logprobs,
                    runtime_fingerprint=row.runtime_fingerprint,
                    sampling_fingerprint=row.sampling_fingerprint,
                    trajectory_fingerprint=checksum,
                    terminal_cause=terminal.value,
                )
            ),
        )

    def _alias_runtime(self, runtime: RowRuntime) -> None:
        if not self.aliases_state:
            return
        if self._first_runtime is None:
            self._first_runtime = runtime
            return
        runtime.environment = self._first_runtime.environment
        runtime.agent_state = self._first_runtime.agent_state
        runtime.counters = self._first_runtime.counters
        runtime.recorder = self._first_runtime.recorder
        runtime.rng = self._first_runtime.rng
        runtime.timer = self._first_runtime.timer


def execute_smoke(
    scenario: SmokeScenario,
    *,
    prompt_labels: tuple[str, ...] | None = None,
) -> RolloutSmokeReport:
    generations = 2 if scenario in {"b4-g2", "malformed-noncontiguous"} else 8
    labels = prompt_labels or smoke_labels(scenario, generations)
    rows = build_smoke_rows(labels, generations)
    runner = SmokeRunner(
        attempts_per_row=generations if scenario == "malicious-g-squared" else 1,
        aliases_state=scenario == "malicious-shared-state",
    )
    rollout = GroupedRollout(runner, timeout_seconds=2.0)
    output = rollout(rows, SmokeTrainer(generations))
    state_ids = {identities[0] for identities in runner.state_identities}
    report = RolloutSmokeReport(
        scenario=scenario,
        input_rows=len(rows),
        prompt_groups=len(set(labels)),
        environments_created=runner.runs,
        unique_state_ids=len(state_ids),
        returned_rows=len(output["completion_ids"]),
        order=tuple(
            f"{group}:{slot}"
            for group, slot in zip(
                output["group_id"], output["completion_slot"], strict=True
            )
        ),
        seeds=tuple(output["rollout_seed"]),
        rewards=tuple(output["reward_v2"]),
        prompt_preparations=runner.preparations,
        g_squared=(
            runner.runs != len(rows) or len(output["completion_ids"]) != len(rows)
        ),
        env_mask_aligned=all(
            len(ids) == len(logprobs) == len(mask)
            for ids, logprobs, mask in zip(
                output["completion_ids"],
                output["logprobs"],
                output["env_mask"],
                strict=True,
            )
        ),
        policy_token_count=sum(sum(mask) for mask in output["env_mask"]),
    )
    if any(path.exists() for path in runner.workspace_paths):
        code = "workspace_cleanup_failed"
        raise RolloutBatchError(code)
    return report

