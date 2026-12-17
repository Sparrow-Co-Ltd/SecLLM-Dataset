"""Sampling-aware LangChain adapter for a dedicated local vLLM rollout server."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Self, override
from urllib.parse import urlsplit

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolCall
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import (
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    field_validator,
    model_validator,
)

from secllm_grpo.chat.chat_http import RolloutHttpRequest, post_rollout
from secllm_grpo.chat.chat_payload import (
    message_payload,
    tool_definition,
    validate_message_associations,
)
from secllm_grpo.chat.chat_protocol import (
    AdapterProtocolError,
    ExactTokenMetadata,
    OpenAITool,
    RolloutIdentity,
    WireResponse,
    reject_adapter,
)
from secllm_grpo.sampling.sampling import SAMPLING_PROFILES, SamplingProfile

__all__ = ["AdapterProtocolError", "RolloutIdentity", "SamplingVllmChatModel"]

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable
    from pydantic import BaseModel


class SamplingVllmChatModel(BaseChatModel):
    """Exact-token model mutable only for LangChain's inherited runtime fields."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=False,
        extra="forbid",
        strict=True,
        arbitrary_types_allowed=True,
    )
    endpoint: str = Field(repr=False, exclude=True)
    identity: RolloutIdentity
    seed: int = Field(ge=0)
    connect_timeout_seconds: float = Field(default=5.0, gt=0, repr=False)
    read_timeout_seconds: float = Field(default=90.0, gt=0, repr=False)
    # Transport retries per call; 1 keeps the exact one-request behaviour.
    max_attempts: int = Field(default=1, ge=1, le=5, repr=False)
    # Lower per-call generation limit than the profile's (training rollouts only).
    max_tokens_override: int | None = Field(default=None, gt=0)
    bound_tools: tuple[OpenAITool, ...] = ()
    tool_choice: str | None = None
    parallel_tool_calls: bool = False
    _profile: SamplingProfile = PrivateAttr()

    @model_validator(mode="after")
    def resolve_profile(self) -> Self:
        matches = tuple(
            profile
            for profile in SAMPLING_PROFILES
            if profile.name == self.identity.sampling_profile
        )
        if len(matches) != 1:
            reject_adapter("sampling_profile_unknown")
        profile = matches[0]
        if self.identity.model_id.endswith("3.5-9B"):
            expected_family = "qwen35"
        else:
            expected_family = "qwen38"
        supported = {family.value for family in profile.supported_model_families}
        if expected_family not in supported:
            reject_adapter("sampling_profile_model_mismatch")
        if (
            self.max_tokens_override is not None
            and self.max_tokens_override > profile.max_completion_tokens
        ):
            reject_adapter("max_tokens_override_above_profile")
        self._profile = profile
        return self

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.port is None
            or parsed.path != "/v1/chat/completions"
            or parsed.query
            or parsed.fragment
        ):
            reject_adapter("endpoint_not_dedicated_local")
        return value

    @property
    @override
    def _llm_type(self) -> str:
        return "secllm-vllm-rollout"

    @property
    @override
    def _identifying_params(self) -> Mapping[str, str | int]:
        return {
            "model": self.identity.model_id,
            "sampling_profile": self.identity.sampling_profile,
            "seed": self.seed,
        }

    @override
    def bind_tools(
        self,
        tools: Sequence[
            dict[str, JsonValue] | type[BaseModel] | Callable[..., JsonValue] | BaseTool
        ],
        *,
        tool_choice: str | None = None,
        **kwargs: JsonValue,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        if set(kwargs) - {"parallel_tool_calls"}:
            reject_adapter("bind_tools_options_unsupported")
        parallel = kwargs.get("parallel_tool_calls", False)
        if not isinstance(parallel, bool):
            reject_adapter("parallel_tool_calls_invalid")
        definitions: list[OpenAITool] = []
        for item in tools:
            match item:  # noqa: MATCH_OK - LangChain tool union is intentionally open
                case BaseTool():
                    definitions.append(tool_definition(item))
                case dict():
                    definitions.append(OpenAITool.model_validate(item))
                case _:
                    reject_adapter("tool_schema_type_unsupported")
        bound_definitions = tuple(definitions)
        names = tuple(item.function.name for item in bound_definitions)
        if len(set(names)) != len(names):
            reject_adapter("tool_name_duplicate")
        return self.model_copy(
            update={
                "bound_tools": bound_definitions,
                "tool_choice": tool_choice,
                "parallel_tool_calls": parallel,
            }
        )

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: bool,
    ) -> ChatResult:
        del run_manager
        if stop is not None or kwargs:
            reject_adapter("generation_options_unsupported")
        payload = self._payload(tuple(messages))
        response = post_rollout(
            RolloutHttpRequest(
                self.endpoint,
                self.identity,
                self.connect_timeout_seconds,
                self.read_timeout_seconds,
                self.max_attempts,
            ),
            payload,
        )
        message = self._message(response)
        generation = ChatGeneration(
            message=message,
            generation_info={
                "finish_reason": message.response_metadata["finish_reason"]
            },
        )
        return ChatResult(
            generations=[generation],
            llm_output={
                "provider": "vllm",
                "model_name": self.identity.model_id,
            },
        )

    def _payload(self, messages: tuple[BaseMessage, ...]) -> dict[str, JsonValue]:
        validate_message_associations(messages)
        knobs = self._profile.knobs
        payload: dict[str, JsonValue] = {
            "model": self.identity.requested_model,
            "messages": [message_payload(item) for item in messages],
            "temperature": knobs.temperature,
            "top_p": knobs.top_p,
            "top_k": knobs.top_k,
            "min_p": knobs.min_p,
            "presence_penalty": knobs.presence_penalty,
            "repetition_penalty": knobs.repetition_penalty,
            "max_tokens": self.max_tokens_override
            or self._profile.max_completion_tokens,
            "seed": self.seed,
            "logprobs": True,
            "top_logprobs": 0,
            "return_tokens_as_token_ids": True,
            "return_token_ids": True,
        }
        if self.bound_tools:
            payload["tools"] = [
                item.model_dump(mode="json") for item in self.bound_tools
            ]
            payload["tool_choice"] = self.tool_choice or "auto"
            payload["parallel_tool_calls"] = self.parallel_tool_calls
        return payload

    def _emitted_eos(
        self, native_ids: tuple[int, ...], finish_reason: str
    ) -> int | None:
        """Derive the emitted EOS from the tokens the server actually returned.

        The server does not label EOS, so a trailing configured end token counts as
        a real model EOS and anything else, including a length cut, counts as none.
        """
        last = native_ids[-1]
        if last in self.identity.eos_token_ids:
            if finish_reason == "length":
                reject_adapter("eos_association_invalid")
            return last
        return None

    def _message(self, response: WireResponse) -> AIMessage:
        choice = response.choices[0]
        native_ids = tuple(token.native_id() for token in choice.logprobs.content)
        logprobs = tuple(token.logprob for token in choice.logprobs.content)
        if len(native_ids) != response.usage.completion_tokens:
            reject_adapter("token_count_shifted")
        eos = self._emitted_eos(native_ids, choice.finish_reason)
        calls = tuple(choice.message.tool_calls or ())
        identifiers = tuple(call.id for call in calls)
        if len(set(identifiers)) != len(identifiers):
            reject_adapter("tool_call_id_duplicate")
        allowed_names = {item.function.name for item in self.bound_tools}
        if any(call.function.name not in allowed_names for call in calls):
            reject_adapter("tool_name_unknown")
        tool_calls: list[ToolCall] = []
        for call in calls:
            try:
                arguments = call.function.arguments_json()
            except ValueError as error:
                code = "tool_arguments_invalid"
                raise AdapterProtocolError(code) from error
            tool_calls.append(
                {
                    "name": call.function.name,
                    "args": arguments,
                    "id": call.id,
                    "type": "tool_call",
                }
            )
        metadata = ExactTokenMetadata(
            input_token_ids=response.prompt_token_ids,
            output_token_ids=native_ids,
            output_logprobs=logprobs,
            emitted_eos_token_id=eos,
            identity=self.identity,
        )
        return AIMessage(
            choice.message.content or "",
            tool_calls=tool_calls,
            response_metadata={
                "finish_reason": choice.finish_reason,
                "provider": "vllm",
                "model": response.model,
                "secllm_token_provenance": metadata.model_dump(mode="python"),
            },
            usage_metadata={
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        )
