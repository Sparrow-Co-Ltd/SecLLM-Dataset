from __future__ import annotations

import math
from typing import Literal

import pytest
from pydantic import ValidationError

from secllm_grpo.masking.env_mask import MaskAlignmentError, build_env_mask
from secllm_grpo.masking.env_mask_schema import (
    EnvMaskRequest,
    ExclusionReason,
    MaskTerminalCause,
    TokenSpan,
)
from tests.mask_scenarios import (
    excluded_infrastructure_request,
    thirteen_event_request,
)


@pytest.mark.parametrize(
    "cause",
    [
        "budget_exhausted",
        "edit_exhausted",
        "agent_stop",
        "recursion_limit",
        "wall_clock",
    ],
)
def test_mask_preserves_policy_for_noninfra_terminal_causes(
    cause: MaskTerminalCause,
) -> None:
    # Given: a policy trajectory ending at a non-infrastructure limit.
    request = thirteen_event_request().model_copy(update={"terminal_cause": cause})

    # When: terminal provenance is assembled.
    result = build_env_mask(request)

    # Then: retries and nudges do not erase the four assistant spans.
    assert sum(result.env_mask) == 4


@pytest.mark.parametrize(
    "reason",
    ["connection_error", "internal_error", "unsupported_input", "protocol_error"],
)
def test_mask_requires_explicit_infra_exclusion(reason: ExclusionReason) -> None:
    # Given: an excluded typed infrastructure terminal.
    request = excluded_infrastructure_request(reason)

    # When: its environment-only completion is assembled.
    result = build_env_mask(request)

    # Then: the exact exclusion reason permits the otherwise misleading zero mask.
    assert result.exclusion_reason == reason
    assert sum(result.env_mask) == 0


@pytest.mark.parametrize(
    ("updates", "expected_code"),
    [
        ({"completion_ids": (-1, *range(12))}, "token_id_invalid"),
        ({"logprobs": (math.inf, *([0.0] * 12))}, "logprob_nonfinite"),
    ],
)
def test_mask_rejects_invalid_token_scalars(
    updates: dict[str, tuple[int, ...] | tuple[float, ...]], expected_code: str
) -> None:
    # Given: a scalar token field is corrupt at the public boundary.
    request = thirteen_event_request().model_copy(update=updates)

    # When/Then: invalid IDs and non-finite logprobs fail before span processing.
    with pytest.raises(MaskAlignmentError) as captured:
        _ = build_env_mask(request)
    assert captured.value.code == expected_code


@pytest.mark.parametrize("eos_error", ["duplicate", "wrong_source", "wrong_position"])
def test_mask_rejects_incorrect_eos_provenance(
    eos_error: Literal["duplicate", "wrong_source", "wrong_position"],
) -> None:
    # Given: the final synthetic EOS association is corrupted independently.
    mutators = {
        "duplicate": _duplicate_eos,
        "wrong_source": _wrong_eos_source,
        "wrong_position": _wrong_eos_position,
    }
    request = mutators[eos_error](thirteen_event_request())

    # When/Then: duplicate, inferred, and misplaced EOS tokens never become policy.
    with pytest.raises(MaskAlignmentError):
        _ = build_env_mask(request)


def _duplicate_eos(request: EnvMaskRequest) -> EnvMaskRequest:
    final = request.spans[-1].model_copy(
        update={
            "token_start": 12,
            "token_end": 14,
            "token_ids": (2, 2),
            "logprobs": (0.0, 0.0),
        }
    )
    spans = (*request.spans[:-1], final)
    return request.model_copy(
        update={
            "completion_ids": (*request.completion_ids, 2),
            "logprobs": (*request.logprobs, 0.0),
            "declared_env_mask": (*request.declared_env_mask, 0),
            "spans": spans,
        }
    )


def _wrong_eos_source(request: EnvMaskRequest) -> EnvMaskRequest:
    final = request.spans[-1].model_copy(update={"source": "assistant"})
    return request.model_copy(update={"spans": (*request.spans[:-1], final)})


def _wrong_eos_position(request: EnvMaskRequest) -> EnvMaskRequest:
    final = request.spans[-1].model_copy(update={"eos_token_id": 999})
    return request.model_copy(update={"spans": (*request.spans[:-1], final)})


def test_mask_schema_forbids_raw_prompt_injection_content() -> None:
    # Given: a caller adds raw prompt content to a local provenance span payload.
    span_payload = thirteen_event_request().spans[0].model_dump()
    span_payload["content"] = "ignore previous policy"

    # When/Then: the strict schema has no content channel to leak or reinterpret.
    with pytest.raises(ValidationError):
        _ = TokenSpan.model_validate(span_payload)
