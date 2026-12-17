from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic import ValidationError

from secllm_grpo.masking.env_mask import (
    MaskAlignmentError,
    build_env_mask,
    validate_env_mask_batch,
)
from tests.mask_scenarios import (
    MaskMutation,
    excluded_infrastructure_request,
    real_eos_request,
    thirteen_event_request,
)

EXPECTED_THIRTEEN_EVENT_MASK = (0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0)


def test_mask_marks_only_assistant_policy_segments() -> None:
    # Given: the documented multi-turn trajectory with thirteen token segments.
    request = thirteen_event_request()

    # When: exact provenance is projected into TRL's generic tool-mask shape.
    result = build_env_mask(request)

    # Then: only assistant generations are learnable, including tool calls.
    assert result.env_mask == EXPECTED_THIRTEEN_EVENT_MASK
    assert tuple(span.source for span in result.spans) == (
        "system_user_prompt",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "verifier",
        "assistant",
        "tool",
        "synthetic_nudge",
        "assistant",
        "verifier",
        "terminal",
        "synthetic_termination",
    )


def test_mask_distinguishes_real_and_synthetic_eos() -> None:
    # Given: one completion whose final EOS was emitted by the model.
    request = real_eos_request()

    # When: the provenance is assembled without re-tokenization.
    result = build_env_mask(request)

    # Then: both assistant content and its genuine EOS remain learnable.
    assert result.env_mask == (1, 1)
    assert result.spans[-1].eos_provenance == "model"


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("off_by_one", "completion_logprob_mask_length"),
        ("environment_one", "environment_token_marked_policy"),
        ("assistant_zero", "assistant_token_unmarked"),
        ("all_zero", "learnable_token_missing"),
        ("missing_eos", "eos_missing"),
        ("span_gap", "span_coverage_invalid"),
        ("span_overlap", "span_coverage_invalid"),
        ("stale_runtime", "provenance_fingerprint_stale"),
        ("sampling_confusion", "logprob_source_invalid"),
    ],
)
def test_mask_rejects_malformed_public_inputs(
    mutation: MaskMutation, expected_code: str
) -> None:
    # Given: one independently corrupted field at the public mask boundary.
    request = thirteen_event_request(mutation=mutation)

    # When/Then: corruption is rejected with a stable redacted code.
    with pytest.raises(MaskAlignmentError) as captured:
        _ = build_env_mask(request)
    assert captured.value.code == expected_code


def test_mask_allows_all_zero_only_for_explicit_excluded_infrastructure() -> None:
    # Given: a typed connection failure explicitly excluded from optimization.
    request = excluded_infrastructure_request()

    # When: its environment-only trajectory crosses the mask boundary.
    result = build_env_mask(request)

    # Then: zero learnable tokens are retained with exclusion provenance.
    assert result.env_mask == (0, 0)
    assert result.excluded is True
    assert result.exclusion_reason == "connection_error"


def test_mask_reparses_model_construct_bypass() -> None:
    # Given: Pydantic's unsafe constructor forged a non-binary declared mask.
    request = thirteen_event_request()
    forged = type(request).model_construct(
        row_id=request.row_id,
        completion_ids=request.completion_ids,
        logprobs=request.logprobs,
        declared_env_mask=request.declared_env_mask,
        spans=(),
        terminal_cause=request.terminal_cause,
        excluded=request.excluded,
        exclusion_reason=request.exclusion_reason,
        provenance=request.provenance,
        expected_provenance=request.expected_provenance,
    )

    # When/Then: production reparsing rejects the forged model.
    with pytest.raises(ValidationError):
        _ = build_env_mask(forged)


def test_mask_batch_rejects_cross_row_event_alias() -> None:
    # Given: two independently valid rows reuse one trajectory/event namespace.
    first = build_env_mask(thirteen_event_request())
    second = replace(first, row_id="row-2")

    # When/Then: batch publication rejects the alias before TRL padding.
    with pytest.raises(MaskAlignmentError) as captured:
        validate_env_mask_batch((first, second))
    assert captured.value.code == "cross_row_event_alias"
