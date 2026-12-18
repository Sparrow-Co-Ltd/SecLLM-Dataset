"""Exact provenance-to-token masking before TRL sequence padding."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import ClassVar, final, override

from secllm_grpo.masking.env_mask_schema import (
    EnvMaskRequest,
    ExclusionReason,
    TokenSpan,
)

_INFRA_EXCLUSIONS: frozenset[ExclusionReason] = frozenset(
    {"connection_error", "internal_error", "unsupported_input", "protocol_error"}
)


@final
class MaskAlignmentError(ValueError):
    __slots__: ClassVar[tuple[str, ...]] = ("code",)
    code: str

    def __init__(self, code: str) -> None:
        """Retain only a stable redacted failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"environment mask rejected ({self.code})"


@dataclass(frozen=True, slots=True)
class MaskedCompletion:
    row_id: str
    completion_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    env_mask: tuple[int, ...]
    spans: tuple[TokenSpan, ...]
    terminal_cause: str
    excluded: bool
    exclusion_reason: ExclusionReason | None
    trajectory_fingerprint: str
    mask_fingerprint: str


def build_env_mask(request: EnvMaskRequest) -> MaskedCompletion:
    """Reparse and align already-tokenized local provenance without inference."""
    parsed = EnvMaskRequest.model_validate(request)
    size = len(parsed.completion_ids)
    if size != len(parsed.logprobs) or size != len(parsed.declared_env_mask):
        _reject("completion_logprob_mask_length")
    if any(token_id < 0 for token_id in parsed.completion_ids):
        _reject("token_id_invalid")
    if any(not math.isfinite(logprob) for logprob in parsed.logprobs):
        _reject("logprob_nonfinite")
    if parsed.provenance != parsed.expected_provenance:
        _reject("provenance_fingerprint_stale")
    if not any(parsed.declared_env_mask) and not parsed.excluded:
        _reject("learnable_token_missing")
    _validate_exclusion(parsed)
    _validate_spans(parsed)
    env_mask = _derived_env_mask(parsed.spans)
    digest = hashlib.sha256()
    digest.update(bytes(env_mask))
    for token_id, logprob in zip(parsed.completion_ids, parsed.logprobs, strict=True):
        digest.update(f"{token_id}:{logprob.hex()};".encode())
    digest.update(parsed.provenance.trajectory_fingerprint.encode())
    return MaskedCompletion(
        row_id=parsed.row_id,
        completion_ids=parsed.completion_ids,
        logprobs=parsed.logprobs,
        env_mask=env_mask,
        spans=parsed.spans,
        terminal_cause=parsed.terminal_cause,
        excluded=parsed.excluded,
        exclusion_reason=parsed.exclusion_reason,
        trajectory_fingerprint=parsed.provenance.trajectory_fingerprint,
        mask_fingerprint=digest.hexdigest(),
    )


def validate_env_mask_batch(rows: tuple[MaskedCompletion, ...]) -> None:
    """Reject row/event aliasing and shifted arrays before batch publication."""
    namespaces = tuple(row.trajectory_fingerprint for row in rows)
    if len(namespaces) != len(set(namespaces)):
        _reject("cross_row_event_alias")
    for row in rows:
        if len(row.completion_ids) != len(row.logprobs) or len(
            row.completion_ids
        ) != len(row.env_mask):
            _reject("completion_logprob_mask_length")


def _validate_exclusion(request: EnvMaskRequest) -> None:
    if request.excluded:
        if (
            request.exclusion_reason not in _INFRA_EXCLUSIONS
            or request.terminal_cause != request.exclusion_reason
        ):
            _reject("exclusion_provenance_invalid")
    elif request.exclusion_reason is not None:
        _reject("exclusion_provenance_invalid")


def _validate_spans(request: EnvMaskRequest) -> None:
    cursor = 0
    eos_count = 0
    event_ids: set[str] = set()
    for order, span in enumerate(request.spans, start=1):
        if (
            span.event_order != order
            or span.event_id in event_ids
            or span.token_start != cursor
            or span.token_end - span.token_start != len(span.token_ids)
            or len(span.token_ids) != len(span.logprobs)
        ):
            _reject("span_coverage_invalid")
        event_ids.add(span.event_id)
        end = span.token_end
        if (
            request.completion_ids[cursor:end] != span.token_ids
            or request.logprobs[cursor:end] != span.logprobs
        ):
            _reject("span_token_alignment_invalid")
        mask_slice = request.declared_env_mask[cursor:end]
        _validate_span_source(span, mask_slice)
        eos_count += _validate_eos(span)
        cursor = end
    if cursor != len(request.completion_ids):
        _reject("span_coverage_invalid")
    if eos_count == 0:
        _reject("eos_missing")
    if request.spans[-1].eos_provenance == "none":
        _reject("eos_position_invalid")


def _validate_span_source(span: TokenSpan, mask_slice: tuple[int, ...]) -> None:
    if span.source == "assistant":
        if span.logprob_source != "sampling":
            _reject("logprob_source_invalid")
        if any(value != 1 for value in mask_slice):
            _reject("assistant_token_unmarked")
        if span.call_index is None:
            _reject("assistant_call_association_missing")
    else:
        if span.logprob_source != "none":
            _reject("logprob_source_invalid")
        if any(value != 0 for value in mask_slice):
            _reject("environment_token_marked_policy")
        if any(value != 0.0 for value in span.logprobs):
            _reject("environment_logprob_nonzero")


def _derived_env_mask(spans: tuple[TokenSpan, ...]) -> tuple[int, ...]:
    return tuple(
        policy
        for span in spans
        for policy in (1 if span.source == "assistant" else 0,) * len(span.token_ids)
    )


def _validate_eos(span: TokenSpan) -> int:
    if span.eos_provenance == "none":
        if span.eos_token_id is not None:
            _reject("eos_provenance_invalid")
        return 0
    if span.eos_token_id is None or span.token_ids[-1] != span.eos_token_id:
        _reject("eos_position_invalid")
    if span.token_ids.count(span.eos_token_id) != 1:
        _reject("eos_duplicate")
    if span.eos_provenance == "model" and span.source != "assistant":
        _reject("eos_provenance_invalid")
    if span.eos_provenance == "synthetic" and span.source == "assistant":
        _reject("eos_provenance_invalid")
    return 1


def _reject(code: str) -> None:
    raise MaskAlignmentError(code)
