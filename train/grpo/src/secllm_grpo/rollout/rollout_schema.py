from __future__ import annotations

import math
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError
from secllm_judge.schemas import CodeModification  # noqa: TC002

from secllm_grpo.masking.env_mask_schema import (
    EnvMaskRequest,  # noqa: TC001 - Pydantic resolves it at runtime.
)
from secllm_grpo.rewards.rewards import (
    InternalErrorKind,
    RewardInput,
    TerminalCause,
    reward_v2,
)


class RolloutBoundaryModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class CallTokens(RolloutBoundaryModel):
    """One model call exactly as the server saw and answered it (token ids only).

    Kept so an outlier row can be reproduced without re-tokenising any text.
    """

    input_token_ids: tuple[int, ...] = Field(min_length=1)
    output_token_ids: tuple[int, ...]
    output_logprobs: tuple[float, ...]
    emitted_eos_token_id: int | None = None


class RolloutPromptRow(RolloutBoundaryModel):
    schema_version: Literal["secllm-rollout-row.v1"] = "secllm-rollout-row.v1"
    example_id: str = Field(min_length=1)
    prompt_id: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    completion_slot: int = Field(ge=0)
    expected_generations: int = Field(gt=0)
    base_seed: int = Field(ge=0)
    epoch: int = Field(ge=0)
    window: int = Field(ge=0)
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=7)
    sampling_profile: str = Field(min_length=1)
    sampling_fingerprint: str = Field(min_length=7)
    runtime_fingerprint: str = Field(min_length=7)
    weight_fingerprint: str = Field(min_length=7)
    prompt_ids: tuple[int, ...] = Field(min_length=1)
    payload_key: str = Field(min_length=1)


class RawRolloutResult(RolloutBoundaryModel):
    judge_modifications: tuple[CodeModification, ...] | None = Field(
        default=None, repr=False
    )
    prompt_ids: tuple[int, ...] = Field(min_length=1)
    completion_ids: tuple[int, ...] = Field(min_length=1)
    sampling_per_token_logps: tuple[float, ...] = Field(min_length=1)
    env_mask: tuple[Literal[0, 1], ...] = Field(min_length=1)
    emitted_eos_token_id: int | None
    terminal_cause: TerminalCause
    passed: bool
    verifier_rejects: int = Field(ge=0)
    edit_errors: int = Field(ge=0)
    protocol_error: bool
    nudged: bool
    turns: int = Field(ge=0)
    internal_error_kind: InternalErrorKind | None = None
    trajectory_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_fingerprint: str = Field(min_length=7)
    sampling_fingerprint: str = Field(min_length=7)
    weight_fingerprint: str = Field(min_length=7)
    policy_fingerprint: str = Field(min_length=7)
    elapsed_seconds: float = Field(ge=0)
    env_mask_request: EnvMaskRequest
    # Per-call server exchanges, in call order; empty when capture is off.
    calls: tuple[CallTokens, ...] = ()

    @model_validator(mode="after")
    def validate_token_alignment(self) -> Self:
        error_type = "rollout_output_invalid"
        if len(self.completion_ids) != len(self.sampling_per_token_logps) or len(
            self.completion_ids
        ) != len(self.env_mask):
            raise PydanticCustomError(error_type, "token_length")
        if any(not math.isfinite(value) for value in self.sampling_per_token_logps):
            raise PydanticCustomError(error_type, "nonfinite_logprob")
        if (
            self.emitted_eos_token_id is not None
            and self.completion_ids[-1] != self.emitted_eos_token_id
        ):
            raise PydanticCustomError(error_type, "eos_position")
        if (
            not any(self.env_mask)
            and self.internal_error_kind is None
            and not self.env_mask_request.excluded
        ):
            raise PydanticCustomError(error_type, "learnable_token_missing")
        if (
            self.completion_ids != self.env_mask_request.completion_ids
            or self.sampling_per_token_logps != self.env_mask_request.logprobs
        ):
            raise PydanticCustomError(error_type, "mask_provenance_alignment")
        _ = self.reward_input()
        return self

    def reward_input(self) -> RewardInput:
        return RewardInput(
            terminal_cause=self.terminal_cause,
            passed=self.passed,
            verifier_rejects=self.verifier_rejects,
            edit_errors=self.edit_errors,
            protocol_error=self.protocol_error,
            nudged=self.nudged,
            turns=self.turns,
            internal_error_kind=self.internal_error_kind,
        )

    def reward(self) -> float | None:
        return reward_v2(self.reward_input())


class RolloutSmokeReport(RolloutBoundaryModel):
    scenario: str
    input_rows: int
    prompt_groups: int
    environments_created: int
    unique_state_ids: int
    returned_rows: int
    order: tuple[str, ...]
    seeds: tuple[int, ...]
    rewards: tuple[float | None, ...]
    prompt_preparations: int
    g_squared: bool
    env_mask_aligned: bool
    policy_token_count: int = Field(ge=0)


class RolloutSmokeFailure(RolloutBoundaryModel):
    scenario: str
    status: Literal["failed"] = "failed"
    error_code: str
    environments_created: int = Field(ge=0)
    attempted: int | None = Field(default=None, ge=0)
    expected: int | None = Field(default=None, ge=0)
    detection_source: str | None = None
    published_rows: int = Field(default=0, ge=0)
