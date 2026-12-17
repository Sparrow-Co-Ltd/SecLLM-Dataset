"""Bridge TRL's per-generation prompt slice onto the grouped agent rollout."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
    NoReturn,
    Protocol,
    cast,
    final,
    override,
)

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from secllm_grpo.rollout.rollout_judge import (
    RolloutJudge,
    RolloutJudgeError,
    exclude_unscorable,
)
from secllm_grpo.rollout.rollout_schema import RolloutPromptRow
from secllm_grpo.training.kl_diagnostics import rollout_row_meta
from secllm_grpo.training.nudge_policy import NudgePolicy, floor_rows

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from secllm_grpo.chat.chat_protocol import RolloutIdentity
    from secllm_grpo.rollout.rollout import GroupedRollout
    from secllm_grpo.rollout.rollout_publish import RolloutOutput
    from secllm_grpo.rollout.rollout_schema import RawRolloutResult
    from secllm_grpo.rollout.rollout_weight_types import RolloutAuthorization
    from secllm_grpo.training.adapter_sync import SyncableTrainer, SyncedPolicy
    from secllm_grpo.weight_sync.weight_sync_schema import RolloutWeightProvenance


@final
class PromptExpansionError(ValueError):
    """One TRL generation slice does not describe whole prompt groups."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"prompt expansion rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise PromptExpansionError(code)


class PromptSpec(BaseModel):
    """One dataset row: the identity of a single training example."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    schema_version: Literal["secllm-prompt-spec.v1"] = "secllm-prompt-spec.v1"
    example_id: str = Field(min_length=1)
    prompt_id: str = Field(min_length=1)
    prompt_ids: tuple[int, ...] = Field(min_length=1)
    payload_key: str = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class RolloutBinding:
    """Per-window identity every expanded row must carry."""

    model_id: str
    model_revision: str
    sampling_profile: str
    sampling_fingerprint: str
    runtime_fingerprint: str
    weight_fingerprint: str
    base_seed: int
    epoch: int
    window: int


def expand_prompt_rows(
    prompts: list[str],
    *,
    generations: int,
    binding: RolloutBinding,
) -> list[str]:
    """Turn TRL's contiguous duplicate slice into slotted rollout rows."""
    if generations <= 0 or not prompts or len(prompts) % generations != 0:
        _reject("generation_slice_invalid")
    specs = _parse(prompts)
    rows: list[str] = []
    for start in range(0, len(specs), generations):
        window = specs[start : start + generations]
        if any(item != window[0] for item in window):
            _reject("prompt_group_not_duplicated")
        rows.extend(
            _row(window[0], slot, generations, binding).model_dump_json()
            for slot in range(generations)
        )
    return rows


def _parse(prompts: list[str]) -> tuple[PromptSpec, ...]:
    try:
        return tuple(PromptSpec.model_validate_json(item) for item in prompts)
    except ValidationError as error:
        code = "prompt_spec_invalid"
        raise PromptExpansionError(code) from error


def _row(
    spec: PromptSpec, slot: int, generations: int, binding: RolloutBinding
) -> RolloutPromptRow:
    return RolloutPromptRow(
        example_id=spec.example_id,
        prompt_id=spec.prompt_id,
        group_id=f"{binding.window}:{spec.prompt_id}",
        completion_slot=slot,
        expected_generations=generations,
        base_seed=binding.base_seed,
        epoch=binding.epoch,
        window=binding.window,
        model_id=binding.model_id,
        model_revision=binding.model_revision,
        sampling_profile=binding.sampling_profile,
        sampling_fingerprint=binding.sampling_fingerprint,
        runtime_fingerprint=binding.runtime_fingerprint,
        weight_fingerprint=binding.weight_fingerprint,
        prompt_ids=spec.prompt_ids,
        payload_key=spec.payload_key,
    )


@final
class RolloutTrainerView:
    """Present the rollout contract over any trainer that reports a group size.

    GRPOTrainer knows nothing about this package's weight authorization, so the
    bridge owns it instead of requiring the third-party trainer to implement it.
    """

    __slots__ = ("_authorization", "num_generations")

    def __init__(self, generations: int, authorization: RolloutAuthorization) -> None:
        """Bind one generation count to the authorization guarding this window."""
        self.num_generations: int = generations
        self._authorization = authorization

    @property
    def rollout_weight_authorization(self) -> RolloutAuthorization:
        return self._authorization


class PolicySync(Protocol):
    """Publish the trainer's current adapter to the rollout server, verifiably."""

    def sync(self, trainer: SyncableTrainer) -> SyncedPolicy: ...

    def authorize(self) -> RolloutWeightProvenance: ...


class RebindableRunner(Protocol):
    """A row runner whose rollout identity can follow the synchronised policy."""

    def rebind(self, identity: RolloutIdentity) -> None: ...

    @property
    def identity(self) -> RolloutIdentity: ...


@dataclass(frozen=True, slots=True)
class RolloutPhaseTiming:
    """Wall-clock split of one generation window, for step-time accounting.

    The optimizer update time is whatever remains of the trainer's step once
    these two phases are subtracted; the trainer callback owns that subtraction.
    """

    adapter_sync_seconds: float
    rollout_seconds: float
    rows: int
    judge_seconds: float = 0.0


@final
class TrlAgentRollout:
    """Callable passed to GRPOTrainer as its custom rollout function.

    Every call first publishes the trainer's current LoRA adapter to the rollout
    server and rebinds the runner to the served name and adapter fingerprint, so
    each generation batch is sampled from the policy that will be updated on it.
    """

    __slots__ = (
        "_binding",
        "_generations",
        "_judge",
        "_max_completion_length",
        "_nudge_policy",
        "_policy_sync",
        "_rollout",
        "_runner",
        "_terminal_token_id",
        "last_meta",
        "last_results",
        "last_timing",
    )

    def __init__(  # noqa: PLR0913 - one construction site binds the whole window
        self,
        rollout: GroupedRollout,
        *,
        runner: RebindableRunner,
        generations: int,
        binding: RolloutBinding,
        policy_sync: PolicySync,
        max_completion_length: int,
        judge: RolloutJudge | None = None,
        nudge_policy: NudgePolicy = "recovery_credit",
        terminal_token_id: int | None = None,
    ) -> None:
        """Bind one grouped rollout to a policy stream and a window identity."""
        if max_completion_length <= 0:
            _reject("max_completion_length_invalid")
        if nudge_policy != "recovery_credit" and (
            judge is None or terminal_token_id is None
        ):
            _reject("nudge_policy_requires_judge_and_terminal_token")
        self._rollout = rollout
        self._runner = runner
        self._generations = generations
        self._binding = binding
        self._policy_sync = policy_sync
        self._max_completion_length = max_completion_length
        self._judge = judge
        self._nudge_policy: NudgePolicy = nudge_policy
        self._terminal_token_id = terminal_token_id
        self.last_timing: RolloutPhaseTiming | None = None
        # Per-row identifiers and counts of the last window, for KL diagnostics.
        self.last_meta: list[dict[str, object]] = []
        # Raw per-row results (server calls, spans) of the last window, same order.
        self.last_results: tuple[RawRolloutResult, ...] = ()

    def __call__(self, prompts: list[str], trainer: object) -> RolloutOutput:
        """Sync the policy, expand TRL's prompt slice, and run it as one window."""
        declared = getattr(trainer, "num_generations", self._generations)
        if declared != self._generations:
            _reject("trainer_generation_count_mismatch")
        sync_started = time.perf_counter()
        synced = self._policy_sync.sync(cast("SyncableTrainer", trainer))
        sync_seconds = time.perf_counter() - sync_started
        identity = self._runner.identity.model_copy(
            update={
                "served_name": synced.adapter_name,
                "weight_fingerprint": synced.adapter_fingerprint,
            }
        )
        self._runner.rebind(identity)
        binding = replace(
            self._binding,
            weight_fingerprint=synced.adapter_fingerprint,
            window=synced.provenance.policy_step,
        )
        rows = expand_prompt_rows(
            prompts, generations=self._generations, binding=binding
        )
        rollout_started = time.perf_counter()
        output = self._rollout(
            rows, RolloutTrainerView(self._generations, self._policy_sync)
        )
        self.last_timing = RolloutPhaseTiming(
            adapter_sync_seconds=sync_seconds,
            rollout_seconds=time.perf_counter() - rollout_started,
            rows=len(prompts),
        )
        if len(output["completion_ids"]) != len(prompts):
            _reject("rollout_cardinality_mismatch")
        results: tuple[RawRolloutResult, ...] = getattr(
            self._rollout, "last_results", ()
        )
        record_call_statistics(output, results)
        floor = floor_rows(output["nudged"], output["reward_v2"], self._nudge_policy)
        if self._judge is not None:
            judge_started = time.perf_counter()
            self._judge.score(output, self._rollout.last_results, floor=floor)
            self.last_timing = replace(
                self.last_timing,
                judge_seconds=time.perf_counter() - judge_started,
            )
            if all(score is None for score in output["reward_hybrid"]):
                code = "hybrid_batch_unscorable"
                raise RolloutJudgeError(code)
            exclude_unscorable(output, output["reward_hybrid"])
        else:
            exclude_unscorable(output, output["reward_v2"])
        # A floored row's advantage cannot be positive, so its prefix is safe to learn
        # from even when the whole row is longer than the trajectory cap.
        capped = cap_completions(
            output,
            self._max_completion_length,
            keep_prefix=floor,
            terminal_token_id=self._terminal_token_id,
        )
        self.last_meta = rollout_row_meta(
            cast("Mapping[str, Sequence[object]]", capped)
        )
        self.last_results = results
        return capped


def record_call_statistics(
    output: RolloutOutput, results: tuple[RawRolloutResult, ...]
) -> None:
    """Publish per-row server generation counts, dropped calls included.

    The training sequence omits calls dropped after a history re-render, so its
    assistant token count understates what the server generated and cannot show
    the longest single call. Rows without captured calls report zero.
    """
    if len(results) != len(output["completion_ids"]):
        return
    lengths = [
        [len(call.output_token_ids) for call in result.calls] for result in results
    ]
    output["max_call_tokens"] = [max(values, default=0) for values in lengths]
    output["server_generated_tokens"] = [sum(values) for values in lengths]
    output["dropped_calls"] = [
        result.env_mask_request.dropped_calls for result in results
    ]


def cap_completions(
    output: RolloutOutput,
    max_completion_length: int,
    *,
    keep_prefix: Collection[int] = (),
    terminal_token_id: int | None = None,
) -> RolloutOutput:
    """Truncate over-long trajectories so the loss pass has a bounded memory footprint.

    GRPOTrainer applies `max_completion_length` only to completions it generates
    itself; rows returned by a custom rollout function arrive at whatever length the
    agent produced, and the logprob pass materialises a vocabulary-wide logits tensor
    per token. A truncated row is excluded from the loss: its mask is zeroed here,
    because the trainer's own truncation test (`mask_truncated_completions`) only
    looks at the last token, and a cut that lands on an end token would pass it.

    A truncated row listed in ``keep_prefix`` instead ends on ``terminal_token_id``
    with mask 0 and logprob 0: the trainer then scores its prefix, and the closing
    token itself is never learned. The cut length is unchanged.
    """
    if keep_prefix and terminal_token_id is None:
        _reject("keep_prefix_requires_terminal_token")
    truncated: list[bool] = []
    prefix_trained: list[bool] = []
    completion_tokens: list[int] = []
    assistant_tokens: list[int] = []
    for index, ids in enumerate(output["completion_ids"]):
        over = len(ids) > max_completion_length
        kept = over and index in keep_prefix
        truncated.append(over)
        prefix_trained.append(kept)
        completion_tokens.append(len(ids))
        assistant_tokens.append(int(sum(output["env_mask"][index])))
        if kept and terminal_token_id is not None:
            cut = max_completion_length - 1
            output["completion_ids"][index] = [*ids[:cut], terminal_token_id]
            output["logprobs"][index] = [*output["logprobs"][index][:cut], 0.0]
            output["env_mask"][index] = [*output["env_mask"][index][:cut], 0]
        elif over:
            output["completion_ids"][index] = ids[:max_completion_length]
            output["logprobs"][index] = output["logprobs"][index][
                :max_completion_length
            ]
            output["env_mask"][index] = [0] * max_completion_length
    output["truncated"] = truncated
    output["prefix_trained"] = prefix_trained
    output["completion_tokens"] = completion_tokens
    output["assistant_tokens"] = assistant_tokens
    return output
