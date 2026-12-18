from __future__ import annotations

from typing import override

import pytest

from secllm_grpo.rollout.rollout import (
    GroupedRollout,
    PreparedPrompt,
    RolloutBatchError,
)
from secllm_grpo.rollout.rollout_execution import (
    ExecutionReceipt,
    RowExecution,
    RowRuntime,
)
from secllm_grpo.rollout.rollout_schema import RawRolloutResult, RolloutPromptRow
from tests.rollout_smoke import (
    SmokeRunner,
    SmokeTrainer,
    build_smoke_rows,
)


def test_rollout_revalidates_model_construct_output() -> None:
    class InvalidRunner(SmokeRunner):
        @override
        def run(
            self,
            prepared: PreparedPrompt,
            row: RolloutPromptRow,
            runtime: RowRuntime,
        ) -> RowExecution:
            execution = super().run(prepared, row, runtime)
            valid = execution.result
            result = RawRolloutResult.model_construct(
                prompt_ids=valid.prompt_ids,
                completion_ids=valid.completion_ids,
                sampling_per_token_logps=(0.1,),
                emitted_eos_token_id=valid.emitted_eos_token_id,
                terminal_cause=valid.terminal_cause,
                passed=valid.passed,
                verifier_rejects=valid.verifier_rejects,
                edit_errors=valid.edit_errors,
                protocol_error=valid.protocol_error,
                nudged=valid.nudged,
                turns=valid.turns,
                internal_error_kind=valid.internal_error_kind,
                trajectory_checksum=valid.trajectory_checksum,
                runtime_fingerprint=valid.runtime_fingerprint,
                sampling_fingerprint=valid.sampling_fingerprint,
                weight_fingerprint=valid.weight_fingerprint,
                policy_fingerprint=valid.policy_fingerprint,
                elapsed_seconds=valid.elapsed_seconds,
            )
            return RowExecution(result, ExecutionReceipt(1, 1, 1))

    # Given: an implementation bypasses Pydantic using model_construct.
    runner = InvalidRunner()

    # When: output crosses the publication boundary.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=2.0)(
            build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
        )

    # Then: the bypassed malformed output is rejected atomically.
    assert captured.value.code == "row_output_invalid"
