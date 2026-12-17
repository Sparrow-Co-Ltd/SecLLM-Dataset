from __future__ import annotations

from dataclasses import dataclass

from secllm_grpo.masking.env_mask_schema import (
    EnvMaskRequest,
    MaskTerminalCause,
    ProvenanceIdentity,
    TokenSpan,
)


@dataclass(frozen=True, slots=True)
class AssistantCompletionProvenance:
    row_id: str
    completion_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    runtime_fingerprint: str
    sampling_fingerprint: str
    trajectory_fingerprint: str
    terminal_cause: MaskTerminalCause


def assistant_completion_mask(
    value: AssistantCompletionProvenance,
) -> EnvMaskRequest:
    identity = ProvenanceIdentity(
        runtime_fingerprint=value.runtime_fingerprint,
        sampling_fingerprint=value.sampling_fingerprint,
        tokenizer_fingerprint="tokenizer-smoke-v1",
        trajectory_fingerprint=value.trajectory_fingerprint,
    )
    span = TokenSpan(
        event_id="event-000001",
        event_order=1,
        call_index=0,
        source="assistant",
        token_start=0,
        token_end=len(value.completion_ids),
        token_ids=value.completion_ids,
        logprobs=value.logprobs,
        logprob_source="sampling",
        eos_provenance="model",
        eos_token_id=value.completion_ids[-1],
    )
    return EnvMaskRequest(
        row_id=value.row_id,
        completion_ids=value.completion_ids,
        logprobs=value.logprobs,
        declared_env_mask=(1,) * len(value.completion_ids),
        spans=(span,),
        terminal_cause=value.terminal_cause,
        provenance=identity,
        expected_provenance=identity,
    )
