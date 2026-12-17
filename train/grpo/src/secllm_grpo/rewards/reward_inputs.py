"""Shared evidence derivation for online rollouts and offline judge replay."""

from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field

from secllm_grpo.rewards.rewards import RewardInput, TerminalCause

CANONICAL_TOOLS: Final = frozenset({"read_code", "edit_code", "submit_fix"})


class RewardEvidence(BaseModel):
    """Minimal normalized trajectory evidence required for reward calculation."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        strict=True,
        extra="forbid",
    )
    terminal_cause: TerminalCause
    passed: bool
    attempt_passed: tuple[bool, ...]
    tool_names: tuple[str, ...]
    edit_errors: int = Field(ge=0)
    nudges: int = Field(ge=0)
    turns: int = Field(ge=0)
    error_type: str | None = None


def derive_reward_input(evidence: RewardEvidence) -> RewardInput:
    """Keep recovery-time protocol errors and model-origin internal failures."""
    return RewardInput(
        terminal_cause=evidence.terminal_cause,
        passed=evidence.passed and evidence.terminal_cause is TerminalCause.PASS,
        verifier_rejects=sum(not passed for passed in evidence.attempt_passed),
        edit_errors=evidence.edit_errors,
        protocol_error=(
            evidence.terminal_cause
            in {
                TerminalCause.PROTOCOL_ERROR,
                TerminalCause.PROTOCOL_BROKEN,
            }
            or any(name not in CANONICAL_TOOLS for name in evidence.tool_names)
        ),
        nudged=evidence.nudges > 0,
        turns=evidence.turns,
        internal_error_kind=(
            "model_protocol_error"
            if evidence.error_type == "model_protocol_error"
            else None
        ),
    )


class _RecordFields(BaseModel):
    """Parse only reward-bearing fields of the larger serialized trace."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")


class _Attempt(_RecordFields):
    passed: bool


class _ToolCall(_RecordFields):
    tool: str


class _Event(_RecordFields):
    ev: str
    tool_calls: tuple[_ToolCall, ...] | None = None


class _Trace(_RecordFields):
    attempts: tuple[_Attempt, ...] = ()
    edit_errors: int = Field(default=0, ge=0)
    nudges: int = Field(default=0, ge=0)
    error_type: str | None = None


class _Response(_RecordFields):
    error_type: str | None = None


class RewardRecord(_RecordFields):
    """Offline JSON boundary; unrelated code and checker fields are discarded."""

    terminal_cause: TerminalCause
    passed: bool
    model_turns: int = Field(ge=0)
    trace: _Trace | None = None
    response: _Response | None = None
    timeline: tuple[_Event, ...] | None = None


def reward_input_from_record(record: RewardRecord) -> RewardInput:
    """Adapt serialized trajectories to the same evidence used by the runner."""
    trace = record.trace or _Trace()
    response = record.response or _Response()
    return derive_reward_input(
        RewardEvidence(
            terminal_cause=record.terminal_cause,
            passed=record.passed,
            attempt_passed=tuple(attempt.passed for attempt in trace.attempts),
            tool_names=tuple(
                call.tool
                for event in record.timeline or ()
                if event.ev == "model_turn"
                for call in event.tool_calls or ()
            ),
            edit_errors=trace.edit_errors,
            nudges=trace.nudges,
            turns=record.model_turns,
            error_type=response.error_type or trace.error_type,
        )
    )
