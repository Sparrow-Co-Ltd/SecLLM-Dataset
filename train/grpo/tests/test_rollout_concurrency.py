from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, final, override

import pytest

from secllm_grpo.rollout.rollout import GroupedRollout, RolloutBatchError
from secllm_grpo.rollout.rollout_execution import ExecutionReceipt, RowExecution
from secllm_grpo.weight_sync.weight_sync_schema import RolloutWeightProvenance
from tests.rollout_smoke import SmokeRunner, build_smoke_rows
from tests.rollout_smoke_rows import smoke_labels

if TYPE_CHECKING:
    from secllm_grpo.rollout.rollout import PreparedPrompt
    from secllm_grpo.rollout.rollout_execution import RowRuntime
    from secllm_grpo.rollout.rollout_schema import RolloutPromptRow


@final
class SmokeTrainer:
    def __init__(self, generations: int) -> None:
        """Bind the generation count the rollout boundary must match."""
        self.num_generations = generations

    @property
    def rollout_weight_authorization(self) -> _Auth:
        return _Auth()


@final
class _Auth:
    def authorize(self) -> RolloutWeightProvenance:
        return RolloutWeightProvenance(
            policy_step=0,
            base_checkpoint_fingerprint="a" * 64,
            adapter_fingerprint="b" * 64,
            sync_generation=1,
            server_runtime="vllm==0.27.1;trl==1.12.0;mode=server",
            server_fingerprint="c" * 64,
        )


class ObservingRunner(SmokeRunner):
    """Record how many rows are in flight at once and how long each waits."""

    def __init__(self, delay: float) -> None:
        """Hold one shared in-flight counter guarded by a lock."""
        super().__init__()
        self._delay: float = delay
        self._lock: threading.Lock = threading.Lock()
        self.in_flight: int = 0
        self.peak_in_flight: int = 0

    @override
    def run(
        self,
        prepared: PreparedPrompt,
        row: RolloutPromptRow,
        runtime: RowRuntime,
    ) -> RowExecution:
        with self._lock:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            time.sleep(self._delay)
            return super().run(prepared, row, runtime)
        finally:
            with self._lock:
                self.in_flight -= 1


def _rows(generations: int) -> list[str]:
    return build_smoke_rows(smoke_labels("b16-g8", generations), generations)


def test_rows_run_concurrently_up_to_the_configured_limit() -> None:
    # Given: sixteen rows whose runner sleeps, and a concurrency limit of four.
    runner = ObservingRunner(0.20)
    rollout = GroupedRollout(runner, timeout_seconds=30.0, max_concurrency=4)
    rows = _rows(8)

    # When: the batch executes.
    started = time.monotonic()
    output = rollout(rows, SmokeTrainer(8))
    elapsed = time.monotonic() - started

    # Then: four rows overlap and the batch beats sequential execution.
    assert runner.peak_in_flight == 4
    assert elapsed < len(rows) * 0.20
    assert len(output["completion_ids"]) == len(rows)


def test_group_major_order_survives_out_of_order_completion() -> None:
    # Given: a runner whose later rows finish first.
    class ReversedDelay(ObservingRunner):
        @override
        def run(
            self,
            prepared: PreparedPrompt,
            row: RolloutPromptRow,
            runtime: RowRuntime,
        ) -> RowExecution:
            time.sleep(0.05 * (8 - row.completion_slot))
            return SmokeRunner.run(self, prepared, row, runtime)

    rollout = GroupedRollout(
        ReversedDelay(0.0), timeout_seconds=30.0, max_concurrency=4
    )
    rows = _rows(8)

    # When: rows complete in a different order than they were submitted.
    output = rollout(rows, SmokeTrainer(8))

    # Then: publication is still group-major by completion slot.
    assert output["completion_slot"] == [
        slot for _ in range(len(rows) // 8) for slot in range(8)
    ]


def test_a_single_hung_row_fails_the_batch_typed() -> None:
    # Given: a runner that never returns within the row deadline.
    runner = ObservingRunner(5.0)
    rollout = GroupedRollout(runner, timeout_seconds=0.30, max_concurrency=4)

    # When/Then: the batch is rejected without publishing partial rows.
    with pytest.raises(RolloutBatchError) as captured:
        _ = rollout(_rows(8), SmokeTrainer(8))
    assert captured.value.code in {"row_cancelled_or_timeout", "row_timeout"}


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_concurrency_is_rejected(limit: int) -> None:
    # Given/When/Then: a non-positive limit fails before any row runs.
    with pytest.raises(RolloutBatchError):
        _ = GroupedRollout(SmokeRunner(), timeout_seconds=2.0, max_concurrency=limit)


def test_per_row_isolation_holds_under_concurrency() -> None:
    # Given: a concurrent batch of sixteen rows.
    rollout = GroupedRollout(SmokeRunner(), timeout_seconds=30.0, max_concurrency=4)

    # When: it executes.
    output = rollout(_rows(8), SmokeTrainer(8))

    # Then: every row still carries its own trajectory identity.
    assert len(set(output["trajectory_checksum"])) == len(output["completion_ids"])
    assert ExecutionReceipt(1, 1, 1).registered_results == 1
