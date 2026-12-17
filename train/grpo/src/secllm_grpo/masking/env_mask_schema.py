"""Strict local-only provenance models for GRPO environment masks."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

type TokenSource = Literal[
    "system",
    "user",
    "system_user_prompt",
    "assistant",
    "assistant_rerendered",
    "tool",
    "verifier",
    "synthetic_nudge",
    "synthetic_termination",
    "terminal",
    "environment_error",
]
type EosProvenance = Literal["none", "model", "synthetic"]
type LogprobSource = Literal["sampling", "none", "old"]
type MaskTerminalCause = Literal[
    "pass",
    "budget_exhausted",
    "edit_exhausted",
    "wall_clock",
    "recursion_limit",
    "agent_stop",
    "connection_error",
    "internal_error",
    "unsupported_input",
    "protocol_error",
    "protocol_broken",
]
type ExclusionReason = Literal[
    "connection_error",
    "internal_error",
    "unsupported_input",
    "protocol_error",
]


class MaskBoundaryModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        revalidate_instances="always",
    )


class ProvenanceIdentity(MaskBoundaryModel):
    runtime_fingerprint: str = Field(min_length=7)
    sampling_fingerprint: str = Field(min_length=7)
    tokenizer_fingerprint: str = Field(min_length=7)
    trajectory_fingerprint: str = Field(min_length=7)


class TokenSpan(MaskBoundaryModel):
    event_id: str = Field(pattern=r"^event-[0-9]{6}$")
    event_order: int = Field(gt=0)
    call_index: int | None = Field(default=None, ge=0)
    tool_call_id: str | None = None
    source: TokenSource
    token_start: int = Field(ge=0)
    token_end: int = Field(gt=0)
    token_ids: tuple[int, ...] = Field(min_length=1)
    logprobs: tuple[float, ...] = Field(min_length=1)
    logprob_source: LogprobSource
    eos_provenance: EosProvenance = "none"
    eos_token_id: int | None = Field(default=None, ge=0)


class EnvMaskRequest(MaskBoundaryModel):
    row_id: str = Field(min_length=1)
    completion_ids: tuple[int, ...] = Field(min_length=1)
    logprobs: tuple[float, ...] = Field(min_length=1)
    declared_env_mask: tuple[Literal[0, 1], ...] = Field(min_length=1)
    spans: tuple[TokenSpan, ...] = Field(min_length=1)
    terminal_cause: MaskTerminalCause
    excluded: bool = False
    exclusion_reason: ExclusionReason | None = None
    # Calls dropped because the server re-rendered the history before them (the
    # chat template strips the empty think block from assistant turns that precede
    # a later user message, e.g. a harness nudge); only the exact prefix is kept.
    dropped_calls: int = Field(default=0, ge=0)
    provenance: ProvenanceIdentity
    expected_provenance: ProvenanceIdentity


class MaskSmokeReport(MaskBoundaryModel):
    status: Literal["pass"] = "pass"
    scenario: str
    completion_length: int = Field(gt=0)
    logprob_length: int = Field(gt=0)
    mask_length: int = Field(gt=0)
    policy_token_count: int = Field(ge=0)
    environment_token_count: int = Field(ge=0)
    model_eos_token_count: int = Field(ge=0)
    synthetic_eos_token_count: int = Field(ge=0)
    learnable: bool
    fingerprint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class MaskSmokeFailure(MaskBoundaryModel):
    status: Literal["failed"] = "failed"
    scenario: str
    error_code: str


class GradientSmokeReport(MaskBoundaryModel):
    status: Literal["pass"] = "pass"
    token_count: int = Field(gt=0)
    policy_token_count: int = Field(gt=0)
    nonpolicy_token_count: int = Field(gt=0)
    masked_loss_delta: float = Field(ge=0)
    nonpolicy_gradient_delta: float = Field(ge=0)
    policy_gradient_norm: float = Field(gt=0)
    policy_gradient_delta: float = Field(gt=0)
    nonmask_contribution_sum: float = Field(ge=0)
    frozen_base_gradient: bool
    mask_fingerprint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
