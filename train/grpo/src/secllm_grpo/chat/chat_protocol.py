"""Strict wire contracts for the dedicated vLLM rollout endpoint."""

from __future__ import annotations

import math
import re
from typing import Annotated, ClassVar, Literal, NoReturn, Self, final, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    RootModel,
    model_validator,
)

Fingerprint = Annotated[str, Field(min_length=7)]
_TOKEN_ID = re.compile(r"^token_id:(?P<identifier>[0-9]+)$")


@final
class AdapterProtocolError(RuntimeError):
    """A redacted rollout transport or response contract failure."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)
    code: str

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"rollout adapter rejected response ({self.code})"


def reject_adapter(code: str) -> NoReturn:
    raise AdapterProtocolError(code)


class VendorModel(BaseModel):
    """Third-party response object: unknown vendor fields are ignored.

    The server owns this shape, so new vendor keys must not break a rollout. Every
    field this adapter consumes stays strict and non-coercing.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="ignore",
        strict=True,
    )


class WireModel(BaseModel):
    """Immutable non-coercing HTTP boundary."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class RolloutIdentity(WireModel):
    """Expected identity of one policy rollout server."""

    model_id: Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"]
    model_revision: Fingerprint
    runtime_fingerprint: Fingerprint
    runtime_digest: Fingerprint
    sampling_profile: Literal[
        "train_explore_qwen35",
        "train_explore_qwen38",
        "production_sampling",
        "production_shadow",
    ]
    sampling_fingerprint: Fingerprint
    sampling_revision: Fingerprint
    weight_fingerprint: Fingerprint
    tokenizer_fingerprint: Fingerprint
    eos_token_ids: tuple[int, ...] = Field(min_length=1)
    # Name the server serves the current policy under (a hot-loaded LoRA adapter).
    # None means the base model itself is the policy.
    served_name: str | None = Field(default=None, min_length=1)

    @property
    def requested_model(self) -> str:
        """The model name every rollout request must carry."""
        return self.served_name or self.model_id

    @model_validator(mode="after")
    def validate_eos_ids(self) -> Self:
        """Require unique nonnegative server-authoritative EOS IDs."""
        if len(set(self.eos_token_ids)) != len(self.eos_token_ids):
            detail = "eos IDs must be unique"
            raise ValueError(detail)
        if any(identifier < 0 for identifier in self.eos_token_ids):
            detail = "eos IDs must be nonnegative"
            raise ValueError(detail)
        return self


class WireFunction(WireModel):
    name: str = Field(min_length=1)
    arguments: str

    def arguments_json(self) -> dict[str, JsonValue]:
        return ToolArguments.model_validate_json(self.arguments).root


class ToolArguments(RootModel[dict[str, JsonValue]]):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, strict=True)


class WireToolCall(WireModel):
    id: str = Field(min_length=1)
    type: Literal["function"]
    function: WireFunction


class WireAssistant(VendorModel):
    role: Literal["assistant"]
    content: str | None
    tool_calls: tuple[WireToolCall, ...] | None = None


class WireToken(VendorModel):
    token: str
    logprob: float
    bytes: tuple[int, ...]

    @model_validator(mode="after")
    def validate_logprob(self) -> Self:
        if not math.isfinite(self.logprob):
            detail = "token logprob must be finite"
            raise ValueError(detail)
        return self

    def native_id(self) -> int:
        matched = _TOKEN_ID.fullmatch(self.token)
        if matched is None:
            detail = "token is not a provider-native token ID"
            raise ValueError(detail)
        return int(matched.group("identifier"))


class WireLogprobs(VendorModel):
    content: tuple[WireToken, ...] = Field(min_length=1)


class WireChoice(VendorModel):
    """One server choice; vendor-only fields are ignored, consumed fields are strict."""

    index: Literal[0]
    message: WireAssistant
    finish_reason: Literal["stop", "length", "tool_calls"]
    token_ids: tuple[int, ...] = Field(min_length=1)
    logprobs: WireLogprobs


class WireUsage(VendorModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(gt=0)
    total_tokens: int = Field(gt=0)


class WireResponse(VendorModel):
    """One server response; provenance is attached locally, never echoed back."""

    id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_token_ids: tuple[int, ...] = Field(min_length=1)
    choices: tuple[WireChoice, ...] = Field(min_length=1, max_length=1)
    usage: WireUsage


class ExactTokenMetadata(WireModel):
    """Typed LangChain metadata consumed by the exact trajectory recorder."""

    source: Literal["provider_exact"] = "provider_exact"
    input_token_ids: tuple[int, ...]
    output_token_ids: tuple[int, ...]
    output_logprobs: tuple[float, ...]
    emitted_eos_token_id: int | None
    identity: RolloutIdentity


class OpenAIFunction(WireModel):
    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, JsonValue]


class OpenAITool(WireModel):
    type: Literal["function"] = "function"
    function: OpenAIFunction
