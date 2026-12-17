"""Project one recorded agent trajectory into contiguous mask token spans.

The projection reproduces, token for token, the sequence the rollout server
scored. Every model call returns the exact prompt it was given
(``input_token_ids``) and the exact tokens it sampled (``output_token_ids``).
Call ``k + 1`` must therefore start with call ``k``'s prompt followed by call
``k``'s output; whatever the server appended after that (chat-template role
markers, the rendered tool results, the next generation prompt) is the
environment span between the two assistant spans. Environment text is never
re-tokenised locally, because a locally rendered span would differ from what
the policy actually conditioned on and the trainer would then score the
sampled tokens in a context the policy never saw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Final,
    Literal,
    NoReturn,
    final,
    override,
)

from secllm_grpo.harness.trace import (
    AssistantGenerationEvent,
    EnvironmentErrorEvent,
    SyntheticNudgeEvent,
    ToolResultEvent,
)
from secllm_grpo.masking.env_mask_schema import (
    EnvMaskRequest,
    ExclusionReason,
    MaskTerminalCause,
    ProvenanceIdentity,
    TokenSource,
    TokenSpan,
)

if TYPE_CHECKING:
    from secllm_grpo.harness.trace import TrainingEvent, TrajectoryTrace
    from secllm_grpo.trajectory.trajectory_projection import ModelExchange

_VERIFIER_TOOLS = frozenset({"submit_fix"})
_EXCLUSION_VALUES: Final[tuple[ExclusionReason, ...]] = (
    "connection_error",
    "internal_error",
    "unsupported_input",
    "protocol_error",
)
_MASK_CAUSE_VALUES: Final[tuple[MaskTerminalCause, ...]] = (
    "pass",
    "budget_exhausted",
    "edit_exhausted",
    "wall_clock",
    "recursion_limit",
    "agent_stop",
    "protocol_broken",
    *_EXCLUSION_VALUES,
)


@dataclass(frozen=True, slots=True)
class SpanBuildRequest:
    """Everything needed to project one trajectory into a mask request."""

    row_id: str
    trace: TrajectoryTrace
    exchanges: tuple[ModelExchange, ...]
    provenance: ProvenanceIdentity
    synthetic_eos_token_id: int


@final
class SpanBuildError(ValueError):
    """A trajectory cannot be projected onto exact token spans."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"span projection rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise SpanBuildError(code)


def served_prompt_ids(
    exchanges: tuple[ModelExchange, ...], *, fallback: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the exact prompt the server scored on the first call.

    A trajectory that never reached the server has no served prompt; it is
    excluded from learning and carries ``fallback`` so the row keeps its shape.
    """
    if not exchanges:
        return fallback
    prompt = exchanges[0].metadata.input_token_ids
    if not prompt:
        _reject("served_prompt_empty")
    return prompt


def build_mask_request(request: SpanBuildRequest) -> EnvMaskRequest:
    """Concatenate assistant and environment spans over the exact served prefix."""
    followers = _events_after_each_call(request)
    if len(followers) != len(request.exchanges):
        _reject("assistant_call_association_ambiguous")
    kept = _consistent_calls(request)
    spans: list[TokenSpan] = []
    cursor = 0
    for call_index, pending in enumerate(followers[:kept]):
        for span in _call_spans(request, call_index, pending, cursor, len(spans), kept):
            spans.append(span)
            cursor = span.token_end
    if not spans or spans[-1].eos_provenance == "none":
        # The policy never emitted its end token (an infra failure before any
        # call, or a call cut at max tokens): close the row synthetically so the
        # trainer sees a terminated completion.
        spans.append(_terminal_span(request, cursor, len(spans) + 1))
    return _assemble(request, tuple(spans), dropped_calls=len(followers) - kept)


def _consistent_calls(request: SpanBuildRequest) -> int:
    """Number of leading calls whose prompts extend one another.

    Call ``k + 1`` must start with call ``k``'s full prompt. When the server
    re-renders earlier history (the chat template drops the empty think block
    from assistant turns that precede a later user message, which is what a
    harness nudge inserts), every later call was sampled in a context that no
    longer contains the tokens the trainer holds, so those calls are dropped.
    """
    exchanges = request.exchanges
    for index in range(1, len(exchanges)):
        prompt = exchanges[index - 1].metadata.input_token_ids
        if exchanges[index].metadata.input_token_ids[: len(prompt)] != prompt:
            return index
    return len(exchanges)


def _events_after_each_call(
    request: SpanBuildRequest,
) -> tuple[tuple[TrainingEvent, ...], ...]:
    """Group the environment events that followed each assistant call."""
    groups: list[list[TrainingEvent]] = []
    for event in request.trace.events:
        if isinstance(event, AssistantGenerationEvent):
            groups.append([])
        elif groups:
            groups[-1].append(event)
    return tuple(tuple(group) for group in groups)


def _call_spans(  # noqa: PLR0913 - one call, its followers, and the cursor state
    request: SpanBuildRequest,
    call_index: int,
    pending: tuple[TrainingEvent, ...],
    cursor: int,
    emitted: int,
    kept: int,
) -> tuple[TokenSpan, ...]:
    """Spans for call ``k``: its output, then what the server appended before ``k + 1``.

    The next call's prompt is the only evidence of the context the policy was
    later scored in. When it extends this call's prompt and sampled output, the
    sampled tokens are learnable and the remainder is environment glue. When the
    server re-rendered the sampled text onto different tokens, the whole
    re-rendered turn is environment: the trainer must condition later turns on
    what the server scored, and the sampled tokens are no longer in that sequence.
    """
    metadata = request.exchanges[call_index].metadata
    if call_index + 1 == kept:
        return (_assistant_span(request, call_index, cursor, emitted + 1),)
    served_next = request.exchanges[call_index + 1].metadata.input_token_ids
    prompt = metadata.input_token_ids
    seen = prompt + metadata.output_token_ids
    source, tool_call_id = _environment_source(pending)
    if served_next[: len(seen)] != seen:
        drift = served_next[len(prompt) :]
        return (
            _environment_span(drift, "assistant_rerendered", None, cursor, emitted + 1),
        )
    glue = served_next[len(seen) :]
    if not glue:
        _reject("exchange_glue_empty")
    assistant = _assistant_span(request, call_index, cursor, emitted + 1)
    return (
        assistant,
        _environment_span(glue, source, tool_call_id, assistant.token_end, emitted + 2),
    )


def _assistant_span(
    request: SpanBuildRequest,
    call_index: int,
    cursor: int,
    order: int,
) -> TokenSpan:
    if call_index >= len(request.exchanges):
        _reject("assistant_call_association_ambiguous")
    metadata = request.exchanges[call_index].metadata
    token_ids = metadata.output_token_ids
    logprobs = metadata.output_logprobs
    if not token_ids or len(token_ids) != len(logprobs):
        _reject("token_metadata_shifted")
    eos = metadata.emitted_eos_token_id
    model_eos = eos is not None and token_ids[-1] == eos and token_ids.count(eos) == 1
    return TokenSpan(
        event_id=f"event-{order:06d}",
        event_order=order,
        call_index=call_index,
        source="assistant",
        token_start=cursor,
        token_end=cursor + len(token_ids),
        token_ids=token_ids,
        logprobs=logprobs,
        logprob_source="sampling",
        eos_provenance="model" if model_eos else "none",
        eos_token_id=eos if model_eos else None,
    )


def _environment_span(
    token_ids: tuple[int, ...],
    source: TokenSource,
    tool_call_id: str | None,
    cursor: int,
    order: int,
) -> TokenSpan:
    """Tokens the server inserted; never learnable, never given a logprob."""
    if not token_ids:
        _reject("exchange_glue_empty")
    return TokenSpan(
        event_id=f"event-{order:06d}",
        event_order=order,
        call_index=None,
        tool_call_id=tool_call_id,
        source=source,
        token_start=cursor,
        token_end=cursor + len(token_ids),
        token_ids=token_ids,
        logprobs=(0.0,) * len(token_ids),
        logprob_source="none",
        eos_provenance="none",
        eos_token_id=None,
    )


def _environment_source(
    pending: tuple[TrainingEvent, ...],
) -> tuple[TokenSource, str | None]:
    """Label the glue by the first environment event the harness recorded."""
    for event in pending:
        if isinstance(event, ToolResultEvent):
            source: TokenSource = (
                "verifier" if event.tool_name in _VERIFIER_TOOLS else "tool"
            )
            return source, event.tool_call_id
        if isinstance(event, EnvironmentErrorEvent):
            return "environment_error", None
        if isinstance(event, SyntheticNudgeEvent):
            return "synthetic_nudge", None
    _reject("environment_events_missing")


def _terminal_span(request: SpanBuildRequest, cursor: int, order: int) -> TokenSpan:
    token = request.synthetic_eos_token_id
    return TokenSpan(
        event_id=f"event-{order:06d}",
        event_order=order,
        call_index=None,
        tool_call_id=None,
        source="terminal",
        token_start=cursor,
        token_end=cursor + 1,
        token_ids=(token,),
        logprobs=(0.0,),
        logprob_source="none",
        eos_provenance="synthetic",
        eos_token_id=token,
    )


def _assemble(
    request: SpanBuildRequest, spans: tuple[TokenSpan, ...], *, dropped_calls: int
) -> EnvMaskRequest:
    completion_ids = tuple(token for span in spans for token in span.token_ids)
    logprobs = tuple(value for span in spans for value in span.logprobs)
    declared: tuple[Literal[0, 1], ...] = tuple(
        _policy_flag(span.source) for span in spans for _ in span.token_ids
    )
    cause = request.trace.terminal_cause
    excluded = cause in _EXCLUSION_VALUES and not any(declared)
    reason: ExclusionReason | None = None
    if excluded:
        reason = _exclusion_reason(cause)
    return EnvMaskRequest(
        row_id=request.row_id,
        completion_ids=completion_ids,
        logprobs=logprobs,
        declared_env_mask=declared,
        spans=spans,
        terminal_cause=_mask_cause(cause),
        excluded=excluded,
        exclusion_reason=reason,
        dropped_calls=dropped_calls,
        provenance=request.provenance,
        expected_provenance=request.provenance,
    )


def _policy_flag(source: TokenSource) -> Literal[0, 1]:
    return 1 if source == "assistant" else 0


def _mask_cause(cause: str) -> MaskTerminalCause:
    for candidate in _MASK_CAUSE_VALUES:
        if candidate == cause:
            return candidate
    _reject("terminal_cause_unknown")


def _exclusion_reason(cause: str) -> ExclusionReason:
    for candidate in _EXCLUSION_VALUES:
        if candidate == cause:
            return candidate
    _reject("exclusion_reason_unknown")
