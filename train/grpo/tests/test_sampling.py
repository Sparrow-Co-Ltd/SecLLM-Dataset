from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import JsonValue, TypeAdapter

from secllm_grpo.sampling.sampling import (
    PRIMARY_EVALUATION_LABEL,
    ModelFamily,
    SamplingInputError,
    SamplingPurpose,
    build_openai_payload,
    canonical_json,
    get_sampling_profile,
)

if TYPE_CHECKING:
    from pathlib import Path

type ProfileCase = tuple[str, SamplingPurpose, str, float, float, float, int]
PAYLOAD_ADAPTER = TypeAdapter(dict[str, JsonValue])


@pytest.mark.parametrize(
    "case",
    [
        (
            "Qwen/Qwen3.5-9B",
            SamplingPurpose.TRAIN,
            "train_explore_qwen35",
            1.0,
            0.95,
            1.5,
            16384,
        ),
        (
            "Qwen/Qwen3.8-27B",
            SamplingPurpose.TRAIN,
            "train_explore_qwen38",
            1.0,
            0.95,
            0.0,
            16384,
        ),
        (
            "Qwen/Qwen3.5-9B",
            SamplingPurpose.PRODUCTION_SAMPLING,
            "production_sampling",
            0.7,
            0.8,
            1.5,
            16384,
        ),
        (
            "Qwen/Qwen3.8-27B",
            SamplingPurpose.PRODUCTION_SAMPLING,
            "production_sampling",
            0.7,
            0.8,
            1.5,
            16384,
        ),
        (
            "Qwen/Qwen3.5-9B",
            SamplingPurpose.PRODUCTION_SHADOW,
            "production_shadow",
            0.7,
            0.8,
            1.5,
            8192,
        ),
        (
            "Qwen/Qwen3.8-27B",
            SamplingPurpose.PRODUCTION_SHADOW,
            "production_shadow",
            0.7,
            0.8,
            1.5,
            8192,
        ),
    ],
)
def test_profile_has_current_source_preset_values(
    case: ProfileCase,
) -> None:
    # Given: one supported model and its named request purpose.
    # When: the immutable profile is resolved.
    model, purpose, expected_name, temperature, top_p, presence, budget = case
    profile = get_sampling_profile(model, purpose)

    # Then: source-derived numeric values and the per-call budget are exact.
    assert profile.name == expected_name
    assert profile.knobs.temperature == temperature
    assert profile.knobs.top_p == top_p
    assert profile.knobs.top_k == 20
    assert profile.knobs.min_p == 0.0
    assert profile.knobs.presence_penalty == presence
    assert profile.knobs.repetition_penalty == 1.0
    assert profile.max_completion_tokens == budget


@pytest.mark.parametrize(
    ("model", "purpose", "tools"),
    [
        ("Qwen/Qwen3.5-9B", SamplingPurpose.TRAIN, ()),
        ("Qwen/Qwen3.5-9B", SamplingPurpose.TRAIN, ("read_code",)),
        ("Qwen/Qwen3.8-27B", SamplingPurpose.TRAIN, ()),
        ("Qwen/Qwen3.8-27B", SamplingPurpose.TRAIN, ("read_code",)),
        ("Qwen/Qwen3.5-9B", SamplingPurpose.PRODUCTION_SAMPLING, ()),
        (
            "Qwen/Qwen3.5-9B",
            SamplingPurpose.PRODUCTION_SAMPLING,
            ("read_code",),
        ),
        ("Qwen/Qwen3.8-27B", SamplingPurpose.PRODUCTION_SAMPLING, ()),
        (
            "Qwen/Qwen3.8-27B",
            SamplingPurpose.PRODUCTION_SAMPLING,
            ("read_code",),
        ),
        ("Qwen/Qwen3.5-9B", SamplingPurpose.PRODUCTION_SHADOW, ()),
        (
            "Qwen/Qwen3.5-9B",
            SamplingPurpose.PRODUCTION_SHADOW,
            ("read_code",),
        ),
        ("Qwen/Qwen3.8-27B", SamplingPurpose.PRODUCTION_SHADOW, ()),
        (
            "Qwen/Qwen3.8-27B",
            SamplingPurpose.PRODUCTION_SHADOW,
            ("read_code",),
        ),
    ],
)
def test_openai_payload_carries_every_sampling_knob_for_plain_and_tool_calls(
    model: str,
    purpose: SamplingPurpose,
    tools: tuple[str, ...],
) -> None:
    # Given: an OpenAI-compatible request with or without an enabled tool.
    # When: its canonical outbound payload is built.
    request = build_openai_payload(
        model=model,
        purpose=purpose,
        messages=(("user", "fix the vulnerable method"),),
        tool_names=tools,
    )

    # Then: every per-request vLLM knob is present in the JSON body.
    payload = PAYLOAD_ADAPTER.validate_json(canonical_json(request))
    assert payload["temperature"] == request.profile.knobs.temperature
    assert payload["top_p"] == request.profile.knobs.top_p
    assert payload["top_k"] == 20
    assert payload["min_p"] == 0.0
    assert payload["presence_penalty"] == request.profile.knobs.presence_penalty
    assert payload["repetition_penalty"] == 1.0
    assert payload["max_completion_tokens"] == request.profile.max_completion_tokens
    assert ("tools" in payload) is bool(tools)
    assert request.provenance.model_family in {ModelFamily.QWEN35, ModelFamily.QWEN38}


def test_primary_evaluation_uses_the_non_deployment_label() -> None:
    # Given: the primary production sampling evaluation profile.
    # When: a request is constructed.
    request = build_openai_payload(
        model="Qwen/Qwen3.5-9B",
        purpose=SamplingPurpose.PRODUCTION_SAMPLING,
        messages=(("user", "fix it"),),
        tool_names=(),
    )

    # Then: 16K is explicitly production-sampling parity, never deployment parity.
    assert PRIMARY_EVALUATION_LABEL == "production-sampling parity"
    assert request.provenance.evaluation_label == PRIMARY_EVALUATION_LABEL
    assert "deployment" not in request.provenance.evaluation_label


def test_profile_resolution_rejects_malformed_model_and_purpose() -> None:
    # Given: untrusted strings that do not name a supported model or purpose.
    # When: the typed selection boundary parses them.
    # Then: neither string can become executable or implicit configuration.
    with pytest.raises(SamplingInputError, match="model"):
        _ = get_sampling_profile("Qwen/Qwen3.9-99B", SamplingPurpose.TRAIN)
    with pytest.raises(SamplingInputError, match="purpose"):
        _ = get_sampling_profile("Qwen/Qwen3.5-9B", "unexpected")


def test_profile_resolution_rejects_embedded_family_in_untrusted_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a shell-like model string with an embedded otherwise valid family marker.
    monkeypatch.chdir(tmp_path)
    malicious_model = "attacker://Qwen3.5/$(touch NEVER)"

    # When: profile resolution parses the untrusted string at its boundary.
    # Then: it rejects the entire identifier and cannot execute its content.
    with pytest.raises(SamplingInputError, match="model"):
        _ = build_openai_payload(
            model=malicious_model,
            purpose=SamplingPurpose.TRAIN,
            messages=(("user", "fix"),),
            tool_names=(),
        )
    assert not (tmp_path / "NEVER").exists()


def test_train_profile_is_defined_for_every_supported_model_family() -> None:
    # Given: every member of the closed model-family enum and its allowlisted ID.
    models = {
        ModelFamily.QWEN35: "Qwen/Qwen3.5-9B-Lora",
        ModelFamily.QWEN38: "Qwen/Qwen3.8-27B-Lora",
    }

    # When: each family requests the train purpose.
    profiles = {
        family: get_sampling_profile(model, SamplingPurpose.TRAIN)
        for family, model in models.items()
    }

    # Then: no enum variant falls through to another family's profile.
    assert profiles[ModelFamily.QWEN35].name == "train_explore_qwen35"
    assert profiles[ModelFamily.QWEN38].name == "train_explore_qwen38"
