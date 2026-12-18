"""Privacy-mode projections for typed prompts, completions, and trace events."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from secllm_grpo.chat import chat_protocol  # noqa: TC001 - dataclass runtime annotation
from secllm_grpo.harness.trace import (
    AssistantGenerationEvent,
    EnvironmentErrorEvent,
    SyntheticNudgeEvent,
    SyntheticTerminationEvent,
    TerminalEvent,
    ToolResultEvent,
    TrainingEvent,
)
from secllm_grpo.trajectory.trajectory_schema import (
    EventRecord,
    MessageRecord,
    reject_trajectory,
)


@dataclass(frozen=True, slots=True)
class ModelExchange:
    """Local typed association between one prompt and provider completion."""

    prompt: tuple[BaseMessage, ...]
    completion: AIMessage
    metadata: chat_protocol.ExactTokenMetadata


def message_record(message: BaseMessage, aggregate: bool) -> MessageRecord:
    match message:  # noqa: MATCH_OK - BaseMessage permits external subclasses
        case SystemMessage():
            role: Literal["system", "user", "assistant", "tool"] = "system"
        case HumanMessage():
            role = "user"
        case AIMessage():
            role = "assistant"
        case ToolMessage():
            role = "tool"
        case _:
            reject_trajectory("message_role_unsupported")
    if not isinstance(message.content, str):
        reject_trajectory("message_content_unsupported")
    calls = message.tool_calls if isinstance(message, AIMessage) else []
    return MessageRecord(
        role=role,
        content_sha256=digest(message.content),
        content_chars=len(message.content),
        content=None if aggregate else message.content,
        tool_call_ids=tuple(str(call.get("id", "")) for call in calls),
        tool_names=tuple(str(call.get("name", "")) for call in calls),
    )


def event_record(event: TrainingEvent, aggregate: bool) -> EventRecord:
    match event:  # noqa: MATCH_OK - imported trace union is independently versioned
        case AssistantGenerationEvent(content=content):
            return _content_event(event, content, aggregate)
        case ToolResultEvent(output=output, tool_call_id=tool_call_id):
            return _content_event(event, output, aggregate, tool_call_id)
        case EnvironmentErrorEvent(message=message):
            return _content_event(event, message, aggregate)
        case SyntheticNudgeEvent() | SyntheticTerminationEvent() | TerminalEvent():
            return EventRecord(
                event_id=str(event.event_id),
                order=event.order,
                kind=event.kind,
                producer=event.producer,
            )


def _content_event(
    event: AssistantGenerationEvent | ToolResultEvent | EnvironmentErrorEvent,
    content: str,
    aggregate: bool,
    tool_call_id: str | None = None,
) -> EventRecord:
    return EventRecord(
        event_id=str(event.event_id),
        order=event.order,
        kind=event.kind,
        producer=event.producer,
        content_sha256=digest(content),
        content_chars=len(content),
        content=None if aggregate else content,
        tool_call_id=tool_call_id,
    )


def digest(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()
