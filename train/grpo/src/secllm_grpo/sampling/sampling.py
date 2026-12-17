"""Typed, allowlisted sampling profiles and canonical OpenAI/vLLM payloads."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Literal, override

from secllm_grpo.sampling.sampling_parity import (
    SamplingParityManifest,
    SourceParityError,
)
from secllm_grpo.sampling.sampling_parity import (
    check_source_parity as inspect_source_parity,
)

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["SourceParityError"]

PRIMARY_EVALUATION_LABEL: Final = "production-sampling parity"
_MODEL_PATTERN: Final = re.compile(
    r"^Qwen/Qwen3\.(?P<family>[58])-[1-9][0-9]*B(?:-[A-Za-z0-9][A-Za-z0-9._-]*)?$",
)


class ModelFamily(StrEnum):
    """Supported Qwen model families."""

    QWEN35 = "qwen35"
    QWEN38 = "qwen38"


class SamplingPurpose(StrEnum):
    """Allowed sampling intentions."""

    TRAIN = "train"
    PRODUCTION_SAMPLING = "production_sampling"
    PRODUCTION_SHADOW = "production_shadow"


@dataclass(frozen=True, slots=True)
class SamplingInputError(ValueError):
    """An untrusted model or purpose failed parsing at the request boundary."""

    field: str
    value: str

    @override
    def __str__(self) -> str:
        """Describe the rejected request field."""
        return f"unsupported sampling {self.field}: {self.value!r}"


@dataclass(frozen=True, slots=True)
class SamplingKnobs:
    """Every numeric knob sent on each OpenAI/vLLM request."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float


@dataclass(frozen=True, slots=True)
class SamplingProfile:
    """One immutable named sampling profile and token budget."""

    name: str
    purpose: SamplingPurpose
    supported_model_families: tuple[ModelFamily, ...]
    knobs: SamplingKnobs
    max_completion_tokens: int
    evaluation_label: Literal["production-sampling parity"] | None = None


QWEN35_KNOBS: Final = SamplingKnobs(1.0, 0.95, 20, 0.0, 1.5, 1.0)
QWEN38_KNOBS: Final = SamplingKnobs(1.0, 0.95, 20, 0.0, 0.0, 1.0)
PRODUCTION_KNOBS: Final = SamplingKnobs(0.7, 0.8, 20, 0.0, 1.5, 1.0)
TRAIN_EXPLORE_QWEN35: Final = SamplingProfile(
    "train_explore_qwen35",
    SamplingPurpose.TRAIN,
    (ModelFamily.QWEN35,),
    QWEN35_KNOBS,
    16384,
)
TRAIN_EXPLORE_QWEN38: Final = SamplingProfile(
    "train_explore_qwen38",
    SamplingPurpose.TRAIN,
    (ModelFamily.QWEN38,),
    QWEN38_KNOBS,
    16384,
)
PRODUCTION_SAMPLING: Final = SamplingProfile(
    "production_sampling",
    SamplingPurpose.PRODUCTION_SAMPLING,
    (ModelFamily.QWEN35, ModelFamily.QWEN38),
    PRODUCTION_KNOBS,
    16384,
    PRIMARY_EVALUATION_LABEL,
)
PRODUCTION_SHADOW: Final = SamplingProfile(
    "production_shadow",
    SamplingPurpose.PRODUCTION_SHADOW,
    (ModelFamily.QWEN35, ModelFamily.QWEN38),
    PRODUCTION_KNOBS,
    8192,
)
SAMPLING_PROFILES: Final = (
    TRAIN_EXPLORE_QWEN35,
    TRAIN_EXPLORE_QWEN38,
    PRODUCTION_SAMPLING,
    PRODUCTION_SHADOW,
)


@dataclass(frozen=True, slots=True)
class ParsedModel:
    """An allowlisted model name paired with its proven family."""

    identifier: str
    family: ModelFamily


@dataclass(frozen=True, slots=True)
class RequestProvenance:
    """Local identity retained beside the outbound wire payload."""

    profile_name: str
    purpose: SamplingPurpose
    model_family: ModelFamily
    evaluation_label: Literal["production-sampling parity"] | None


@dataclass(frozen=True, slots=True)
class CanonicalOutboundRequest:
    """Immutable request input rendered to the exact OpenAI/vLLM JSON body."""

    profile: SamplingProfile
    provenance: RequestProvenance
    model: ParsedModel
    messages: tuple[tuple[Literal["system", "user", "assistant", "tool"], str], ...]
    tool_names: tuple[str, ...]


def parse_model(model: str) -> ParsedModel:
    """Parse only supported base or safe LoRA-derived Qwen identifiers."""
    matched = _MODEL_PATTERN.fullmatch(model)
    if matched is None:
        field = "model"
        raise SamplingInputError(field, model)
    return ParsedModel(model, _family_from_marker(matched.group("family")))


def get_sampling_profile(model: str, purpose: SamplingPurpose | str) -> SamplingProfile:
    """Resolve a fully parsed model and parsed purpose to one profile."""
    return _profile_for(parse_model(model).family, _parse_purpose(purpose))


def build_openai_payload(
    *,
    model: str,
    purpose: SamplingPurpose | str,
    messages: tuple[tuple[Literal["system", "user", "assistant", "tool"], str], ...],
    tool_names: tuple[str, ...],
) -> CanonicalOutboundRequest:
    """Build a pure payload boundary and never forward an unparsed model string."""
    parsed_model = parse_model(model)
    profile = _profile_for(parsed_model.family, _parse_purpose(purpose))
    return CanonicalOutboundRequest(
        profile,
        RequestProvenance(
            profile.name,
            profile.purpose,
            parsed_model.family,
            profile.evaluation_label,
        ),
        parsed_model,
        messages,
        tool_names,
    )


def canonical_json(request: CanonicalOutboundRequest) -> str:
    """Serialize all mandatory sampling knobs for the outbound OpenAI/vLLM body."""
    knobs = request.profile.knobs
    payload: dict[
        str,
        float
        | int
        | str
        | list[dict[str, str]]
        | list[dict[str, str | dict[str, str]]],
    ] = {
        "model": request.model.identifier,
        "messages": [
            {"role": role, "content": content} for role, content in request.messages
        ],
        "max_completion_tokens": request.profile.max_completion_tokens,
        "temperature": knobs.temperature,
        "top_p": knobs.top_p,
        "top_k": knobs.top_k,
        "min_p": knobs.min_p,
        "presence_penalty": knobs.presence_penalty,
        "repetition_penalty": knobs.repetition_penalty,
    }
    if request.tool_names:
        payload["tools"] = [
            {"type": "function", "function": {"name": name}}
            for name in request.tool_names
        ]
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _family_from_marker(marker: str | None) -> ModelFamily:
    if marker == "5":
        return ModelFamily.QWEN35
    if marker == "8":
        return ModelFamily.QWEN38
    field = "model"
    raise SamplingInputError(field, marker or "")


def _parse_purpose(purpose: SamplingPurpose | str) -> SamplingPurpose:
    try:
        return SamplingPurpose(purpose)
    except ValueError as error:
        field = "purpose"
        raise SamplingInputError(field, str(purpose)) from error


def _profile_for(family: ModelFamily, purpose: SamplingPurpose) -> SamplingProfile:
    match purpose:
        case SamplingPurpose.TRAIN:
            return _train_profile(family)
        case SamplingPurpose.PRODUCTION_SAMPLING:
            return PRODUCTION_SAMPLING
        case SamplingPurpose.PRODUCTION_SHADOW:
            return PRODUCTION_SHADOW


def _train_profile(family: ModelFamily) -> SamplingProfile:
    match family:
        case ModelFamily.QWEN35:
            return TRAIN_EXPLORE_QWEN35
        case ModelFamily.QWEN38:
            return TRAIN_EXPLORE_QWEN38


def check_source_parity(
    models_source: Path | None = None,
    config_source: Path | None = None,
) -> SamplingParityManifest:
    """Delegate static source inspection without coupling payload imports to it."""
    if models_source is None and config_source is None:
        return inspect_source_parity(SAMPLING_PROFILES, PRIMARY_EVALUATION_LABEL)
    if models_source is not None and config_source is not None:
        return inspect_source_parity(
            SAMPLING_PROFILES,
            PRIMARY_EVALUATION_LABEL,
            models_source,
            config_source,
        )
    field = "source paths"
    raise SamplingInputError(field, "both models and config paths are required")
