from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

from secllm_grpo.masking.env_mask_schema import (
    EnvMaskRequest,
    ExclusionReason,
    ProvenanceIdentity,
    TokenSource,
    TokenSpan,
)

type MaskMutation = Literal[
    "off_by_one",
    "environment_one",
    "assistant_zero",
    "all_zero",
    "missing_eos",
    "span_gap",
    "span_overlap",
    "stale_runtime",
    "sampling_confusion",
]

_SOURCES: tuple[TokenSource, ...] = (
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
_MASK: tuple[Literal[0, 1], ...] = (
    0,
    1,
    0,
    1,
    0,
    0,
    1,
    0,
    0,
    1,
    0,
    0,
    0,
)


def thirteen_event_request(mutation: MaskMutation | None = None) -> EnvMaskRequest:
    tokens = (*range(101, 113), 2)
    logprobs = tuple(-0.1 if value else 0.0 for value in _MASK)
    spans = tuple(
        _span(index, source, token, logprob, index == len(_SOURCES))
        for index, (source, token, logprob) in enumerate(
            zip(_SOURCES, tokens, logprobs, strict=True), start=1
        )
    )
    expected = _identity("trajectory-thirteen")
    request = EnvMaskRequest(
        row_id="row-thirteen",
        completion_ids=tokens,
        logprobs=logprobs,
        declared_env_mask=_MASK,
        spans=spans,
        terminal_cause="pass",
        provenance=expected,
        expected_provenance=expected,
    )
    return _mutate(request, mutation)


def real_eos_request() -> EnvMaskRequest:
    identity = _identity("trajectory-real-eos")
    span = TokenSpan(
        event_id="event-000001",
        event_order=1,
        call_index=0,
        source="assistant",
        token_start=0,
        token_end=2,
        token_ids=(101, 2),
        logprobs=(-0.2, -0.05),
        logprob_source="sampling",
        eos_provenance="model",
        eos_token_id=2,
    )
    return EnvMaskRequest(
        row_id="row-real-eos",
        completion_ids=span.token_ids,
        logprobs=span.logprobs,
        declared_env_mask=(1, 1),
        spans=(span,),
        terminal_cause="pass",
        provenance=identity,
        expected_provenance=identity,
    )


def excluded_infrastructure_request(
    reason: ExclusionReason = "connection_error",
) -> EnvMaskRequest:
    identity = _identity(f"trajectory-{reason}")
    spans = (
        _span(1, "environment_error", 201, 0.0, synthetic_eos=False),
        _span(2, "terminal", 2, 0.0, synthetic_eos=True),
    )
    return EnvMaskRequest(
        row_id="row-infra",
        completion_ids=(201, 2),
        logprobs=(0.0, 0.0),
        declared_env_mask=(0, 0),
        spans=spans,
        terminal_cause=reason,
        excluded=True,
        exclusion_reason=reason,
        provenance=identity,
        expected_provenance=identity,
    )


def _span(
    order: int,
    source: TokenSource,
    token: int,
    logprob: float,
    synthetic_eos: bool,
) -> TokenSpan:
    return TokenSpan(
        event_id=f"event-{order:06d}",
        event_order=order,
        call_index=order if source == "assistant" else None,
        tool_call_id=f"call-{order}" if source in {"assistant", "tool"} else None,
        source=source,
        token_start=order - 1,
        token_end=order,
        token_ids=(token,),
        logprobs=(logprob,),
        logprob_source="sampling" if source == "assistant" else "none",
        eos_provenance="synthetic" if synthetic_eos else "none",
        eos_token_id=token if synthetic_eos else None,
    )


def _identity(trajectory: str) -> ProvenanceIdentity:
    return ProvenanceIdentity(
        runtime_fingerprint="runtime-mask-v1",
        sampling_fingerprint="sampling-mask-v1",
        tokenizer_fingerprint="tokenizer-mask-v1",
        trajectory_fingerprint=trajectory,
    )


def _mutate(request: EnvMaskRequest, mutation: MaskMutation | None) -> EnvMaskRequest:
    if mutation is None:
        return request
    mutators: dict[MaskMutation, Callable[[EnvMaskRequest], EnvMaskRequest]] = {
        "off_by_one": _off_by_one,
        "environment_one": _environment_one,
        "assistant_zero": _assistant_zero,
        "all_zero": _all_zero,
        "missing_eos": _missing_eos,
        "span_gap": _span_gap,
        "span_overlap": _span_overlap,
        "stale_runtime": _stale_runtime,
        "sampling_confusion": _sampling_confusion,
    }
    return mutators[mutation](request)


def _mask_value(
    request: EnvMaskRequest, index: int, value: Literal[0, 1]
) -> EnvMaskRequest:
    values = list(request.declared_env_mask)
    values[index] = value
    return request.model_copy(update={"declared_env_mask": tuple(values)})


def _span_value(request: EnvMaskRequest, index: int, span: TokenSpan) -> EnvMaskRequest:
    spans = list(request.spans)
    spans[index] = span
    return request.model_copy(update={"spans": tuple(spans)})


def _off_by_one(request: EnvMaskRequest) -> EnvMaskRequest:
    return request.model_copy(update={"logprobs": request.logprobs[:-1]})


def _environment_one(request: EnvMaskRequest) -> EnvMaskRequest:
    return _mask_value(request, 2, 1)


def _assistant_zero(request: EnvMaskRequest) -> EnvMaskRequest:
    return _mask_value(request, 1, 0)


def _all_zero(request: EnvMaskRequest) -> EnvMaskRequest:
    return request.model_copy(
        update={"declared_env_mask": (0,) * len(request.declared_env_mask)}
    )


def _missing_eos(request: EnvMaskRequest) -> EnvMaskRequest:
    span = request.spans[-1].model_copy(
        update={"eos_provenance": "none", "eos_token_id": None}
    )
    return _span_value(request, -1, span)


def _span_gap(request: EnvMaskRequest) -> EnvMaskRequest:
    span = request.spans[3].model_copy(update={"token_start": 4})
    return _span_value(request, 3, span)


def _span_overlap(request: EnvMaskRequest) -> EnvMaskRequest:
    span = request.spans[3].model_copy(update={"token_start": 2})
    return _span_value(request, 3, span)


def _sampling_confusion(request: EnvMaskRequest) -> EnvMaskRequest:
    span = request.spans[1].model_copy(update={"logprob_source": "old"})
    return _span_value(request, 1, span)


def _stale_runtime(request: EnvMaskRequest) -> EnvMaskRequest:
    provenance = request.provenance.model_copy(
        update={"runtime_fingerprint": "runtime-stale-v1"}
    )
    return request.model_copy(update={"provenance": provenance})
