"""Typed deterministic reward_v2 calculation."""

from __future__ import annotations

from enum import StrEnum
from typing import ClassVar, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError


class TerminalCause(StrEnum):
    """Exhaustive terminal categories accepted by reward_v2."""

    PASS = "pass"  # noqa: S105 - Terminal status, not a credential.
    CONNECTION_ERROR = "connection_error"
    UNSUPPORTED_INPUT = "unsupported_input"
    INTERNAL_ERROR = "internal_error"
    RECURSION_LIMIT = "recursion_limit"
    BUDGET_EXHAUSTED = "budget_exhausted"
    WALL_CLOCK = "wall_clock"
    EDIT_EXHAUSTED = "edit_exhausted"
    AGENT_STOP = "agent_stop"
    PROTOCOL_ERROR = "protocol_error"
    PROTOCOL_BROKEN = "protocol_broken"


class GroupVariance(StrEnum):
    """None-aware reward variance categories."""

    ALL_NONE = "all_none"
    ZERO = "zero"
    POSITIVE = "positive"


InternalErrorKind = Literal["model_protocol_error"]


class RewardInput(BaseModel):
    """Validated reward inputs crossing the rollout or replay boundary."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    terminal_cause: TerminalCause
    passed: bool
    verifier_rejects: int = Field(ge=0)
    edit_errors: int = Field(ge=0)
    protocol_error: bool
    nudged: bool
    turns: int = Field(ge=0)
    internal_error_kind: InternalErrorKind | None = None

    @model_validator(mode="after")
    def require_stable_pass(self) -> RewardInput:
        """Reject a PASS terminal without an independent passed result."""
        if self.terminal_cause is TerminalCause.PASS and not self.passed:
            error_type = "reward_contract_invalid"
            message = "pass_without_passed"
            raise PydanticCustomError(
                error_type,
                message,
            )
        return self


def reward_v2(value: RewardInput) -> float | None:
    """Calculate reward_v2 with terminal cause taking absolute precedence."""
    match value.terminal_cause:  # noqa: MATCH_OK - assert_never follows.
        case TerminalCause.CONNECTION_ERROR | TerminalCause.UNSUPPORTED_INPUT:
            return None
        case TerminalCause.INTERNAL_ERROR:
            return (
                -0.05 if value.internal_error_kind == "model_protocol_error" else None
            )
        case (
            TerminalCause.RECURSION_LIMIT
            | TerminalCause.BUDGET_EXHAUSTED
            | TerminalCause.WALL_CLOCK
        ):
            return -0.30
        case TerminalCause.EDIT_EXHAUSTED | TerminalCause.AGENT_STOP:
            return -0.20
        case TerminalCause.PROTOCOL_ERROR | TerminalCause.PROTOCOL_BROKEN:
            return -0.05
        case TerminalCause.PASS:
            turn_penalty = min(max((value.turns - 4) / 8, 0), 1)
            reward = (
                1.0
                - 0.10 * min(value.verifier_rejects, 2)
                - 0.08 * min(value.edit_errors, 3)
                - 0.15 * value.protocol_error
                - 0.10 * value.nudged
                - 0.10 * turn_penalty
            )
            return round(max(reward, 0.51), 10)
    assert_never(value.terminal_cause)


def classify_group_variance(rewards: tuple[float | None, ...]) -> GroupVariance:
    """Classify None-excluded group variance without inventing reward values."""
    scored = tuple(reward for reward in rewards if reward is not None)
    if not scored:
        return GroupVariance.ALL_NONE
    if len(set(scored)) == 1:
        return GroupVariance.ZERO
    return GroupVariance.POSITIVE
