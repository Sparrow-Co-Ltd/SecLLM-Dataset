"""Trace recorder integration and exact privacy-safe trajectory serialization."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, override

from pydantic import ValidationError

from secllm_grpo.chat.chat_protocol import ExactTokenMetadata
from secllm_grpo.harness.trace import (
    AssistantGenerationEvent,
    Clock,
    TokenProvenance,
    ToolResultEvent,
    TrainingEvent,
    TrajectoryRecorder,
    TrajectoryTrace,
    TrajectoryTraceCallback,
    validate_trace,
)
from secllm_grpo.trajectory.trajectory_projection import (
    ModelExchange,
    digest,
    event_record,
    message_record,
)
from secllm_grpo.trajectory.trajectory_schema import (
    CallRecord,
    CompletionRecord,
    SerializedTrajectory,
    TrajectoryContext,
    TrajectoryContractError,
    reject_trajectory,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_core.messages import AIMessage, BaseMessage

__all__ = [
    "ExactTrajectoryRecorder",
    "SerializedTrajectory",
    "TrajectoryContext",
    "TrajectoryContractError",
    "serialize_trajectory",
]


class ExactTrajectoryRecorder(TrajectoryRecorder):
    """Trace recorder that consumes the adapter's exact metadata channel."""

    def __init__(self, *, clock: Clock = time.monotonic) -> None:
        """Create one empty, mutable per-run recorder."""
        super().__init__(clock=clock)
        self._pending_prompts: list[tuple[BaseMessage, ...]] = []
        self._exchanges: list[ModelExchange] = []
        self._exact_metadata: list[ExactTokenMetadata] = []

    @property
    def exchanges(self) -> tuple[ModelExchange, ...]:
        return tuple(self._exchanges)

    @override
    def callback(self) -> ExactTrajectoryTraceCallback:
        return ExactTrajectoryTraceCallback(self)

    def record_prompt(self, prompt: tuple[BaseMessage, ...]) -> None:
        self._pending_prompts.append(prompt)

    @override
    def record_assistant(
        self,
        message: AIMessage,
        response_metadata: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> None:
        raw = message.response_metadata.get("secllm_token_provenance")
        try:
            metadata = ExactTokenMetadata.model_validate(raw)
        except ValidationError as error:
            code = "exact_metadata_missing"
            raise TrajectoryContractError(code) from error
        if not self._pending_prompts:
            reject_trajectory("prompt_association_missing")
        prompt = self._pending_prompts.pop(0)
        self._exchanges.append(ModelExchange(prompt, message, metadata))
        self._exact_metadata.append(metadata)
        super().record_assistant(message, response_metadata)

    @override
    def trace(self) -> TrajectoryTrace:
        original = super().trace()
        metadata = iter(self._exact_metadata)
        events: list[TrainingEvent] = []
        for event in original.events:
            if isinstance(event, AssistantGenerationEvent):
                exact = next(metadata)
                events.append(
                    replace(
                        event,
                        token_provenance=TokenProvenance(
                            "provider_exact",
                            exact.input_token_ids,
                            exact.output_token_ids,
                            exact.output_logprobs,
                            tuple(True for _ in exact.output_token_ids),
                        ),
                    )
                )
            else:
                events.append(event)
        trace = TrajectoryTrace(tuple(events), original.terminal_cause)
        validate_trace(trace)
        return trace


class ExactTrajectoryTraceCallback(TrajectoryTraceCallback):
    """Capture prompt messages before delegating trace callback behavior."""

    def __init__(self, recorder: ExactTrajectoryRecorder) -> None:
        super().__init__(recorder)
        self._exact_recorder: ExactTrajectoryRecorder = recorder

    @override
    def on_chat_model_start(
        self,
        serialized: dict[str, str],
        messages: list[list[BaseMessage]],
        **kwargs: None,
    ) -> None:
        if not messages:
            reject_trajectory("prompt_group_missing")
        self._exact_recorder.record_prompt(tuple(messages[-1]))
        super().on_chat_model_start(serialized, messages, **kwargs)


def serialize_trajectory(
    trace: TrajectoryTrace,
    exchanges: tuple[ModelExchange, ...],
    context: TrajectoryContext,
    *,
    aggregate: bool,
) -> SerializedTrajectory:
    """Associate trace events with exact calls and project content by privacy mode."""
    validate_trace(trace)
    assistant_events = tuple(
        event for event in trace.events if isinstance(event, AssistantGenerationEvent)
    )
    if len(assistant_events) != len(exchanges) or len(exchanges) != context.model_turns:
        reject_trajectory("assistant_call_association_ambiguous")
    known_call_ids = {
        str(call.get("id", ""))
        for exchange in exchanges
        for call in exchange.completion.tool_calls
    }
    result_ids = tuple(
        event.tool_call_id
        for event in trace.events
        if isinstance(event, ToolResultEvent)
    )
    if any(
        identifier is None or identifier not in known_call_ids
        for identifier in result_ids
    ):
        reject_trajectory("tool_call_association_unknown")
    calls = tuple(
        _call_record(index, exchange, context, aggregate)
        for index, exchange in enumerate(exchanges)
    )
    events = tuple(event_record(event, aggregate) for event in trace.events)
    return SerializedTrajectory(
        content_mode="aggregate" if aggregate else "local",
        context=context,
        calls=calls,
        events=events,
    )


def _call_record(
    index: int,
    exchange: ModelExchange,
    context: TrajectoryContext,
    aggregate: bool,
) -> CallRecord:
    if exchange.metadata.identity != context.identity:
        reject_trajectory("rollout_identity_stale")
    output_ids = exchange.metadata.output_token_ids
    output_logprobs = exchange.metadata.output_logprobs
    if len(output_ids) != len(output_logprobs):
        reject_trajectory("token_metadata_shifted")
    eos = exchange.metadata.emitted_eos_token_id
    if eos is not None and output_ids[-1] != eos:
        reject_trajectory("eos_association_invalid")
    completion = exchange.completion
    match completion.response_metadata.get("finish_reason"):  # noqa: MATCH_OK
        case "stop" | "length" | "tool_calls" as finish:
            pass
        case _:
            reject_trajectory("finish_reason_missing")
    return CallRecord(
        call_index=index,
        prompt=tuple(message_record(item, aggregate) for item in exchange.prompt),
        prompt_token_ids=exchange.metadata.input_token_ids,
        completion=CompletionRecord(
            content_sha256=digest(completion.text),
            content_chars=len(completion.text),
            content=None if aggregate else completion.text,
            token_ids=output_ids,
            sampling_logprobs=output_logprobs,
            emitted_eos_token_id=eos,
            finish_reason=finish,
            tool_call_ids=tuple(
                str(call.get("id", "")) for call in completion.tool_calls
            ),
            tool_names=tuple(
                str(call.get("name", "")) for call in completion.tool_calls
            ),
            policy_mask=tuple(1 for _ in output_ids),
        ),
    )
