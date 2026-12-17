"""Trajectory events the agent harness reports to the trainer.

The harness drives a LangChain chat model; the trainer passes
``TrajectoryRecorder.callback()`` in ``invoke_config["callbacks"]``. As long as
the harness hands that config to every model call and every tool run, the
recorder sees each model call, tool result and tool or model error. A message
the harness adds to steer the model is recorded as a nudge when it carries
``additional_kwargs["harness_nudge"] = <int>``. ``trace()`` then yields an
immutable, validated ``TrajectoryTrace``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NewType, assert_never, override

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

if TYPE_CHECKING:
    from uuid import UUID

EventId = NewType("EventId", str)
TerminalCause = Literal[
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
Clock = Callable[[], float]
MetadataValue = str | int | float | bool | None
Metadata = Mapping[str, MetadataValue]


@dataclass(frozen=True, slots=True)
class TokenProvenance:
    source: Literal["unavailable", "provider_exact"]
    input_token_ids: tuple[int, ...] | None
    output_token_ids: tuple[int, ...] | None
    output_logprobs: tuple[float, ...] | None
    learnable_mask: tuple[bool, ...] | None

    @classmethod
    def unavailable(cls) -> TokenProvenance:
        return cls("unavailable", None, None, None, None)


@dataclass(frozen=True, slots=True)
class ModelCallMetadata:
    provider: str | None
    model: str | None
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None

    @classmethod
    def unknown(cls) -> ModelCallMetadata:
        return cls(None, None, None, None, None)


@dataclass(frozen=True, slots=True)
class AssistantGenerationEvent:
    event_id: EventId
    order: int
    monotonic_time: float
    producer: Literal["model"]
    content: str
    tool_names: tuple[str, ...]
    model_call: ModelCallMetadata
    token_provenance: TokenProvenance
    kind: Literal["assistant_generation"] = "assistant_generation"


@dataclass(frozen=True, slots=True)
class ToolResultEvent:
    event_id: EventId
    order: int
    monotonic_time: float
    producer: Literal["tool"]
    tool_name: str
    tool_call_id: str | None
    output: str
    kind: Literal["tool_result"] = "tool_result"


@dataclass(frozen=True, slots=True)
class EnvironmentErrorEvent:
    event_id: EventId
    order: int
    monotonic_time: float
    producer: Literal["environment"]
    source: Literal["tool", "model"]
    name: str
    error_type: str
    message: str
    kind: Literal["environment_error"] = "environment_error"


@dataclass(frozen=True, slots=True)
class SyntheticNudgeEvent:
    event_id: EventId
    order: int
    monotonic_time: float
    producer: Literal["harness"]
    nudge_number: int
    kind: Literal["synthetic_nudge"] = "synthetic_nudge"


@dataclass(frozen=True, slots=True)
class SyntheticTerminationEvent:
    event_id: EventId
    order: int
    monotonic_time: float
    producer: Literal["harness"]
    cause: TerminalCause
    kind: Literal["synthetic_termination"] = "synthetic_termination"


@dataclass(frozen=True, slots=True)
class TerminalEvent:
    event_id: EventId
    order: int
    monotonic_time: float
    producer: Literal["harness"]
    cause: TerminalCause
    kind: Literal["terminal"] = "terminal"


type TrainingEvent = (
    AssistantGenerationEvent
    | ToolResultEvent
    | EnvironmentErrorEvent
    | SyntheticNudgeEvent
    | SyntheticTerminationEvent
    | TerminalEvent
)


@dataclass(frozen=True, slots=True)
class TrajectoryTrace:
    events: tuple[TrainingEvent, ...]
    terminal_cause: TerminalCause


@dataclass(frozen=True, slots=True)
class TraceValidationError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


def validate_trace(trace: TrajectoryTrace) -> None:
    if not trace.events:
        reason = "trace has no events"
        raise TraceValidationError(reason)
    for expected_order, event in enumerate(trace.events, start=1):
        if event.order != expected_order:
            reason = "event order is not contiguous"
            raise TraceValidationError(reason)
        if event.event_id != EventId(f"event-{expected_order:06d}"):
            reason = "event IDs are missing, duplicate, or unstable"
            raise TraceValidationError(reason)
        _validate_producer(trace, expected_order, event)
    if not isinstance(trace.events[-1], TerminalEvent):
        reason = "trace does not end with a terminal event"
        raise TraceValidationError(reason)


def _validate_producer(
    trace: TrajectoryTrace, expected_order: int, event: TrainingEvent
) -> None:
    match event:
        case AssistantGenerationEvent(producer="model"):
            return
        case ToolResultEvent(producer="tool"):
            return
        case EnvironmentErrorEvent(producer="environment"):
            return
        case SyntheticNudgeEvent(producer="harness"):
            return
        case SyntheticTerminationEvent(producer="harness"):
            return
        case TerminalEvent(producer="harness", cause=cause):
            if expected_order != len(trace.events) or cause != trace.terminal_cause:
                reason = "terminal event is not final or disagrees with trace"
                raise TraceValidationError(reason)
        # Runtime guards: the types rule these out, data built elsewhere may not.
        case (  # pyright: ignore[reportUnnecessaryComparison]
            AssistantGenerationEvent()
            | ToolResultEvent()
            | EnvironmentErrorEvent()
            | SyntheticNudgeEvent()
            | SyntheticTerminationEvent()
            | TerminalEvent()
        ):
            reason = "event producer is ambiguous for its event type"  # pyright: ignore[reportUnreachable]
            raise TraceValidationError(reason)
        case _ as unreachable:  # pyright: ignore[reportUnnecessaryComparison]
            assert_never(unreachable)


class TrajectoryRecorder:
    """Mutable only while accumulating one run before yielding an immutable trace."""

    def __init__(self, *, clock: Clock = time.monotonic) -> None:
        """Start an empty run that stamps events with ``clock``."""
        self._clock: Clock = clock
        self._events: list[TrainingEvent] = []
        self._terminal_cause: TerminalCause | None = None

    def callback(self) -> TrajectoryTraceCallback:
        return TrajectoryTraceCallback(self)

    def trace(self) -> TrajectoryTrace:
        if self._terminal_cause is None:
            reason = "trace has not reached a terminal boundary"
            raise TraceValidationError(reason)
        trace = TrajectoryTrace(tuple(self._events), self._terminal_cause)
        validate_trace(trace)
        return trace

    def record_assistant(
        self, message: AIMessage, response_metadata: Metadata | None = None
    ) -> None:
        usage = message.usage_metadata or {}
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        finish_reason = message.response_metadata.get("finish_reason")
        self._events.append(
            AssistantGenerationEvent(
                self._event_id(),
                self._order(),
                self._clock(),
                "model",
                message.text,
                tuple(str(call.get("name", "")) for call in message.tool_calls),
                ModelCallMetadata(
                    _metadata_text(response_metadata, "provider")
                    or _metadata_text(message.response_metadata, "provider"),
                    _metadata_text(response_metadata, "model_name")
                    or _metadata_text(response_metadata, "model")
                    or _metadata_text(message.response_metadata, "model_name")
                    or _metadata_text(message.response_metadata, "model"),
                    finish_reason if isinstance(finish_reason, str) else None,
                    input_tokens if isinstance(input_tokens, int) else None,
                    output_tokens if isinstance(output_tokens, int) else None,
                ),
                TokenProvenance.unavailable(),
            )
        )

    def record_tool_result(
        self, tool_name: str, output: str, tool_call_id: str | None
    ) -> None:
        self._events.append(
            ToolResultEvent(
                self._event_id(),
                self._order(),
                self._clock(),
                "tool",
                tool_name,
                tool_call_id,
                output,
            )
        )

    def record_error(
        self, source: Literal["tool", "model"], name: str, error: BaseException
    ) -> None:
        self._events.append(
            EnvironmentErrorEvent(
                self._event_id(),
                self._order(),
                self._clock(),
                "environment",
                source,
                name,
                type(error).__name__,
                str(error),
            )
        )

    def record_nudge(self, nudge_number: int) -> None:
        self._events.append(
            SyntheticNudgeEvent(
                self._event_id(), self._order(), self._clock(), "harness", nudge_number
            )
        )

    def complete(self, cause: TerminalCause) -> None:
        if self._terminal_cause is not None:
            reason = "terminal boundary recorded more than once"
            raise TraceValidationError(reason)
        self._events.append(
            SyntheticTerminationEvent(
                self._event_id(), self._order(), self._clock(), "harness", cause
            )
        )
        self._events.append(
            TerminalEvent(
                self._event_id(), self._order(), self._clock(), "harness", cause
            )
        )
        self._terminal_cause = cause

    def _order(self) -> int:
        return len(self._events) + 1

    def _event_id(self) -> EventId:
        return EventId(f"event-{self._order():06d}")


class TrajectoryTraceCallback(BaseCallbackHandler):
    def __init__(self, recorder: TrajectoryRecorder) -> None:
        """Forward LangChain callback events to ``recorder``."""
        self._recorder: TrajectoryRecorder = recorder
        self._tool_names: dict[str, str] = {}

    @override
    def on_chat_model_start(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        serialized: dict[str, str],
        messages: list[list[BaseMessage]],
        **kwargs: None,
    ) -> None:
        del serialized, kwargs
        for message in messages[-1] if messages else []:
            marker = message.additional_kwargs.get("harness_nudge")
            if isinstance(marker, int):
                self._recorder.record_nudge(marker)

    @override
    def on_llm_end(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, response: LLMResult, **kwargs: None
    ) -> None:
        del kwargs
        for group in response.generations:
            for generation in group:
                if isinstance(generation, ChatGeneration) and isinstance(
                    generation.message, AIMessage
                ):
                    self._recorder.record_assistant(
                        generation.message, response.llm_output
                    )

    @override
    def on_llm_error(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, error: BaseException, **kwargs: None
    ) -> None:
        del kwargs
        self._recorder.record_error("model", "model", error)

    @override
    def on_tool_start(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        serialized: dict[str, str],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: None,
    ) -> None:
        del input_str, kwargs
        self._tool_names[str(run_id)] = serialized.get("name", "")

    @override
    def on_tool_end(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, output: ToolMessage | str, *, run_id: UUID, **kwargs: None
    ) -> None:
        del kwargs
        match output:
            case ToolMessage(content=content, tool_call_id=tool_call_id):
                self._recorder.record_tool_result(
                    self._tool_names.pop(str(run_id), ""), str(content), tool_call_id
                )
            case str() as text:
                self._recorder.record_tool_result(
                    self._tool_names.pop(str(run_id), ""), text, None
                )
            case _ as unreachable:  # pyright: ignore[reportUnnecessaryComparison]
                assert_never(unreachable)

    @override
    def on_tool_error(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, error: BaseException, *, run_id: UUID, **kwargs: None
    ) -> None:
        del kwargs
        self._recorder.record_error(
            "tool", self._tool_names.pop(str(run_id), ""), error
        )


def _metadata_text(metadata: Metadata | None, key: str) -> str | None:
    value = metadata.get(key) if metadata is not None else None
    return value if isinstance(value, str) else None
