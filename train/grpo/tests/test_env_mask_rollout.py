from __future__ import annotations

from typing import TYPE_CHECKING, override

import pytest

from secllm_grpo.masking.env_mask_schema import (
    EnvMaskRequest,
    ProvenanceIdentity,
    TokenSpan,
)
from secllm_grpo.rollout.rollout import (
    GroupedRollout,
    PreparedPrompt,
    RolloutBatchError,
)
from secllm_grpo.rollout.rollout_execution import RowExecution, RowRuntime
from tests.rollout_smoke import SmokeRunner, SmokeTrainer
from tests.rollout_smoke_rows import build_smoke_rows

if TYPE_CHECKING:
    from secllm_grpo.rollout.rollout_schema import RawRolloutResult, RolloutPromptRow


@pytest.mark.parametrize(("row_count", "generations"), [(4, 2), (16, 8)])
def test_rollout_publishes_strictly_aligned_env_masks(
    row_count: int, generations: int
) -> None:
    # Given: retained B4/G2 and B16/G8 rollout rows.
    labels = tuple(label for label in ("P2", "P3") for _ in range(generations))
    rows = build_smoke_rows(labels, generations)

    # When: every result crosses the publication boundary.
    output = GroupedRollout(SmokeRunner(), timeout_seconds=2.0)(
        rows, SmokeTrainer(generations)
    )

    # Then: every mask is binary and exactly aligned before TRL padding.
    assert output["env_mask"] == [[1, 1]] * row_count
    assert all(
        len(ids) == len(logprobs) == len(mask)
        for ids, logprobs, mask in zip(
            output["completion_ids"],
            output["logprobs"],
            output["env_mask"],
            strict=True,
        )
    )


def test_rollout_rejects_inverted_caller_mask_using_token_provenance() -> None:
    class InvertedMaskRunner(SmokeRunner):
        @override
        def run(
            self,
            prepared: PreparedPrompt,
            row: RolloutPromptRow,
            runtime: RowRuntime,
        ) -> RowExecution:
            execution = super().run(prepared, row, runtime)
            valid = execution.result
            provenance = _inverse_mask_provenance(valid, row)
            result = valid.model_copy(
                update={
                    "sampling_per_token_logps": (0.0, -0.01),
                    "env_mask": (1, 0),
                    "env_mask_request": provenance,
                }
            )
            return RowExecution(result, execution.receipt)

    # Given: every runner result claims the inverse of its immutable event provenance.
    runner = InvertedMaskRunner()

    # When: the four-row batch reaches GroupedRollout's real publication boundary.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=2.0)(
            build_smoke_rows(("P2", "P2", "P3", "P3"), 2), SmokeTrainer(2)
        )

    # Then: publication is atomically rejected rather than forwarding inverted masks.
    assert captured.value.code == "row_mask_invalid"
    assert runner.runs == 4


def _inverse_mask_provenance(
    result: RawRolloutResult, row: RolloutPromptRow
) -> EnvMaskRequest:
    identity = ProvenanceIdentity(
        runtime_fingerprint=row.runtime_fingerprint,
        sampling_fingerprint=row.sampling_fingerprint,
        tokenizer_fingerprint="tokenizer-1",
        trajectory_fingerprint=result.trajectory_checksum,
    )
    spans = (
        TokenSpan(
            event_id="event-000001",
            event_order=1,
            source="tool",
            token_start=0,
            token_end=1,
            token_ids=(result.completion_ids[0],),
            logprobs=(0.0,),
            logprob_source="none",
        ),
        TokenSpan(
            event_id="event-000002",
            event_order=2,
            call_index=0,
            source="assistant",
            token_start=1,
            token_end=2,
            token_ids=(result.completion_ids[1],),
            logprobs=(-0.01,),
            logprob_source="sampling",
            eos_provenance="model",
            eos_token_id=result.completion_ids[1],
        ),
    )
    return EnvMaskRequest(
        row_id=f"{row.group_id}:{row.completion_slot}",
        completion_ids=result.completion_ids,
        logprobs=(0.0, -0.01),
        declared_env_mask=(0, 1),
        spans=spans,
        terminal_cause=result.terminal_cause.value,
        provenance=identity,
        expected_provenance=identity,
    )
