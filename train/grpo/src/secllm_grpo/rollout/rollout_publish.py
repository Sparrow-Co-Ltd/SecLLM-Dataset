from __future__ import annotations

from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from secllm_grpo.masking.env_mask import MaskedCompletion
    from secllm_grpo.rewards.rewards import InternalErrorKind
    from secllm_grpo.rollout.rollout_grouping import RowIndex
    from secllm_grpo.rollout.rollout_schema import (
        RawRolloutResult,
        RolloutPromptRow,
    )
    from secllm_grpo.training.reward_publication import JudgeStatus
    from secllm_grpo.weight_sync.weight_sync_schema import (
        RolloutWeightProvenance,
    )


class RolloutOutput(TypedDict):
    prompt_ids: list[list[int]]
    completion_ids: list[list[int]]
    logprobs: list[list[float]]
    env_mask: list[list[int]]
    terminal_cause: list[str]
    reward_v2: list[float | None]
    reward_hybrid: list[float | None]
    judge_verdict: list[str | None]
    judge_status: list[JudgeStatus]
    internal_error_kind: list[InternalErrorKind | None]
    passed: list[bool]
    verifier_rejects: list[int]
    edit_errors: list[int]
    protocol_error: list[bool]
    nudged: list[bool]
    turns: list[int]
    example_id: list[str]
    group_id: list[str]
    completion_slot: list[int]
    rollout_seed: list[int]
    trajectory_checksum: list[str]
    runtime_fingerprint: list[str]
    sampling_fingerprint: list[str]
    weight_fingerprint: list[str]
    policy_fingerprint: list[str]
    policy_step: list[int]
    base_checkpoint_fingerprint: list[str]
    adapter_fingerprint: list[str]
    sync_generation: list[int]
    server_runtime: list[str]
    server_fingerprint: list[str]
    truncated: NotRequired[list[bool]]
    # Truncated rows kept for the loss on their prefix (closed with a masked end token).
    prefix_trained: NotRequired[list[bool]]
    # Per-row lengths before any cap: the whole completion and its assistant tokens.
    completion_tokens: NotRequired[list[int]]
    assistant_tokens: NotRequired[list[int]]
    judge_retries: NotRequired[list[int]]
    # What the server generated across every call, including calls the training
    # sequence dropped: the longest single call, the total, and the dropped count.
    max_call_tokens: NotRequired[list[int]]
    server_generated_tokens: NotRequired[list[int]]
    dropped_calls: NotRequired[list[int]]


def publish(
    indexed_rows: tuple[tuple[RowIndex, RolloutPromptRow], ...],
    results: tuple[RawRolloutResult, ...],
    masks: tuple[MaskedCompletion, ...],
    seeds: list[int],
    weight_provenance: RolloutWeightProvenance,
) -> RolloutOutput:
    rows = tuple(row for _, row in indexed_rows)
    return {
        "prompt_ids": [list(item.prompt_ids) for item in results],
        "completion_ids": [list(item.completion_ids) for item in results],
        "logprobs": [list(item.sampling_per_token_logps) for item in results],
        "env_mask": [list(item.env_mask) for item in masks],
        "terminal_cause": [item.terminal_cause.value for item in results],
        "reward_v2": [item.reward() for item in results],
        "reward_hybrid": [None for _ in results],
        "judge_verdict": [None for _ in results],
        "judge_status": ["disabled" for _ in results],
        "internal_error_kind": [item.internal_error_kind for item in results],
        "passed": [item.passed for item in results],
        "verifier_rejects": [item.verifier_rejects for item in results],
        "edit_errors": [item.edit_errors for item in results],
        "protocol_error": [item.protocol_error for item in results],
        "nudged": [item.nudged for item in results],
        "turns": [item.turns for item in results],
        "example_id": [row.example_id for row in rows],
        "group_id": [row.group_id for row in rows],
        "completion_slot": [row.completion_slot for row in rows],
        "rollout_seed": seeds,
        "trajectory_checksum": [item.trajectory_checksum for item in results],
        "runtime_fingerprint": [item.runtime_fingerprint for item in results],
        "sampling_fingerprint": [item.sampling_fingerprint for item in results],
        "weight_fingerprint": [item.weight_fingerprint for item in results],
        "policy_fingerprint": [item.policy_fingerprint for item in results],
        "policy_step": [weight_provenance.policy_step for _ in rows],
        "base_checkpoint_fingerprint": [
            weight_provenance.base_checkpoint_fingerprint for _ in rows
        ],
        "adapter_fingerprint": [weight_provenance.adapter_fingerprint for _ in rows],
        "sync_generation": [weight_provenance.sync_generation for _ in rows],
        "server_runtime": [weight_provenance.server_runtime for _ in rows],
        "server_fingerprint": [weight_provenance.server_fingerprint for _ in rows],
    }
