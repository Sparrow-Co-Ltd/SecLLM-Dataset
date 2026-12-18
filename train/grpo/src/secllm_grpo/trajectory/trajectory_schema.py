"""Strict versioned models for serialized agent trajectories."""

from __future__ import annotations

from typing import ClassVar, Literal, NoReturn, final, override

from pydantic import BaseModel, ConfigDict, Field

from secllm_grpo.chat import chat_protocol  # noqa: TC001 - Pydantic runtime schema


@final
class TrajectoryContractError(ValueError):
    """A redacted trajectory cannot be associated exactly."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)
    code: str

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"trajectory rejected ({self.code})"


def reject_trajectory(code: str) -> NoReturn:
    raise TrajectoryContractError(code)


class TrajectoryModel(BaseModel):
    """Immutable non-coercing trajectory boundary."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class TrajectoryContext(TrajectoryModel):
    """Stable group/example identity and terminal counters."""

    group_index: int = Field(ge=0)
    example_index: int = Field(ge=0)
    terminal_cause: Literal[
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
    ]
    model_turns: int = Field(ge=0)
    edit_calls: int = Field(ge=0)
    nudges: int = Field(ge=0)
    verifier_attempts: int = Field(ge=0)
    identity: chat_protocol.RolloutIdentity


class MessageRecord(TrajectoryModel):
    """Content-safe prompt or environment message projection."""

    role: Literal["system", "user", "assistant", "tool"]
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    content_chars: int = Field(ge=0)
    content: str | None = None
    tool_call_ids: tuple[str, ...] = ()
    tool_names: tuple[str, ...] = ()


class CompletionRecord(TrajectoryModel):
    """One exact policy completion with provider-native scoring."""

    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    content_chars: int = Field(ge=0)
    content: str | None = None
    token_ids: tuple[int, ...] = Field(min_length=1)
    sampling_logprobs: tuple[float, ...] = Field(min_length=1)
    emitted_eos_token_id: int | None
    finish_reason: Literal["stop", "length", "tool_calls"]
    tool_call_ids: tuple[str, ...]
    tool_names: tuple[str, ...]
    policy_mask: tuple[Literal[1], ...] = Field(min_length=1)


class CallRecord(TrajectoryModel):
    """One prompt-to-policy-completion association."""

    call_index: int = Field(ge=0)
    prompt: tuple[MessageRecord, ...] = Field(min_length=1)
    prompt_token_ids: tuple[int, ...] = Field(min_length=1)
    completion: CompletionRecord


class EventRecord(TrajectoryModel):
    """Ordered trace event projection with content reduced by mode."""

    event_id: str = Field(pattern=r"^event-[0-9]{6}$")
    order: int = Field(gt=0)
    kind: Literal[
        "assistant_generation",
        "tool_result",
        "environment_error",
        "synthetic_nudge",
        "synthetic_termination",
        "terminal",
    ]
    producer: Literal["model", "tool", "environment", "harness"]
    content_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    content_chars: int | None = Field(default=None, ge=0)
    content: str | None = None
    tool_call_id: str | None = None


class SerializedTrajectory(TrajectoryModel):
    """Versioned multi-turn training trajectory contract."""

    schema_version: Literal["secllm-agent-trajectory.v1"] = "secllm-agent-trajectory.v1"
    content_mode: Literal["aggregate", "local"]
    context: TrajectoryContext
    calls: tuple[CallRecord, ...]
    events: tuple[EventRecord, ...]
