"""LangChain message and tool conversion for the rollout adapter."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from secllm_grpo.chat.chat_protocol import OpenAITool, reject_adapter

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage
    from langchain_core.tools import BaseTool
    from pydantic import JsonValue


def tool_definition(tool: BaseTool) -> OpenAITool:
    schema_json = json.dumps(convert_to_openai_tool(tool))
    return OpenAITool.model_validate_json(schema_json)


def validate_message_associations(messages: tuple[BaseMessage, ...]) -> None:
    known: set[str] = set()
    consumed: set[str] = set()
    for message in messages:
        match message:  # noqa: MATCH_OK - BaseMessage permits external subclasses
            case AIMessage():
                for call in message.tool_calls:
                    identifier = call.get("id")
                    if not isinstance(identifier, str) or not identifier:
                        reject_adapter("prior_tool_call_id_missing")
                    if identifier in known:
                        reject_adapter("prior_tool_call_id_duplicate")
                    known.add(identifier)
            case ToolMessage(tool_call_id=identifier):
                if identifier not in known or identifier in consumed:
                    reject_adapter("tool_message_association_unknown")
                consumed.add(identifier)
            case _:
                continue


def message_payload(message: BaseMessage) -> dict[str, JsonValue]:
    if not isinstance(message.content, str):
        reject_adapter("message_content_unsupported")
    match message:  # noqa: MATCH_OK - BaseMessage permits external subclasses
        case SystemMessage():
            return {"role": "system", "content": message.content}
        case HumanMessage():
            return {"role": "user", "content": message.content}
        case ToolMessage():
            return {
                "role": "tool",
                "content": message.content,
                "tool_call_id": message.tool_call_id,
            }
        case AIMessage():
            calls: list[JsonValue] = []
            for call in message.tool_calls:
                identifier = call.get("id")
                if not isinstance(identifier, str) or not identifier:
                    reject_adapter("prior_tool_call_id_missing")
                calls.append(
                    {
                        "id": identifier,
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(
                                call["args"], separators=(",", ":")
                            ),
                        },
                    }
                )
            result: dict[str, JsonValue] = {
                "role": "assistant",
                "content": message.content,
            }
            if calls:
                result["tool_calls"] = calls
            return result
        case _:
            return reject_adapter("message_role_unsupported")
