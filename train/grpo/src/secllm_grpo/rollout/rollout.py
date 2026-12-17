from __future__ import annotations

import math
import tempfile
import time
from concurrent.futures import (
    CancelledError,
    Future,
    ThreadPoolExecutor,
    as_completed,
)
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol, final, override

from pydantic import ValidationError

from secllm_grpo.masking.env_mask import (
    MaskAlignmentError,
    MaskedCompletion,
    build_env_mask,
    validate_env_mask_batch,
)
from secllm_grpo.rollout.rollout_execution import (
    RowExecution,
    RowRuntime,
)
from secllm_grpo.rollout.rollout_grouping import (
    PromptGroup,
    RolloutInputError,
    RowIndex,
    parse_prompt_groups,
)
from secllm_grpo.rollout.rollout_publish import RolloutOutput
from secllm_grpo.rollout.rollout_publish import publish as _publish
from secllm_grpo.rollout.rollout_schema import (
    RawRolloutResult,
    RolloutPromptRow,
)
from secllm_grpo.rollout.rollout_seed import derive_rollout_seed

if TYPE_CHECKING:
    from secllm_grpo.rollout.rollout_weight_types import TrainerView


@dataclass(frozen=True, slots=True)
class PreparedPrompt:
    prompt_id: str
    payload_key: str


class RowRunner(Protocol):
    def prepare(self, group: PromptGroup) -> PreparedPrompt: ...

    def run(
        self,
        prepared: PreparedPrompt,
        row: RolloutPromptRow,
        runtime: RowRuntime,
    ) -> RowExecution: ...


@final
class RolloutBatchError(RuntimeError):
    __slots__: ClassVar[tuple[str, ...]] = (
        "attempted",
        "code",
        "detection_source",
        "expected",
        "row_index",
    )

    def __init__(
        self,
        code: str,
        row_index: int | None = None,
        *,
        attempted: int | None = None,
        expected: int | None = None,
        detection_source: str | None = None,
    ) -> None:
        """Store only a redacted stable code and optional row position."""
        self.code = code
        self.row_index = row_index
        self.attempted = attempted
        self.expected = expected
        self.detection_source = detection_source
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"rollout batch failed ({self.code})"


def verify_group_prompts(
    indexed_rows: tuple[tuple[RowIndex, RolloutPromptRow], ...],
    results: tuple[RawRolloutResult, ...],
) -> None:
    """Every learnable row of one prompt group must have been served one prompt.

    The served prompt is whatever the rollout server scored on the first call;
    the trainer conditions on exactly those tokens. Rows that never reached the
    server are excluded from learning and carry a placeholder, so they are skipped.
    """
    served: dict[str, tuple[int, ...]] = {}
    for (index, row), result in zip(indexed_rows, results, strict=True):
        if result.env_mask_request.excluded:
            continue
        expected = served.setdefault(row.group_id, result.prompt_ids)
        if result.prompt_ids != expected:
            code = "prompt_ids_group_mismatch"
            raise RolloutBatchError(code, int(index))


@final
class GroupedRollout:
    def __init__(
        self,
        runner: RowRunner,
        *,
        timeout_seconds: float,
        execution_order: tuple[int, ...] | None = None,
        max_concurrency: int = 1,
    ) -> None:
        """Bind one row runner to deterministic group-major publication."""
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            code = "timeout_invalid"
            raise RolloutBatchError(code)
        if type(max_concurrency) is not int or max_concurrency < 1:
            code = "concurrency_invalid"
            raise RolloutBatchError(code)
        self._runner = runner
        self._timeout_seconds = timeout_seconds
        self._execution_order = execution_order
        self._max_concurrency = max_concurrency
        # Raw per-row results of the last window, in published row order.
        self.last_results: tuple[RawRolloutResult, ...] = ()

    def __call__(self, prompts: list[str], trainer: TrainerView) -> RolloutOutput:
        weight_provenance = trainer.rollout_weight_authorization.authorize()
        try:
            groups = parse_prompt_groups(prompts)
        except RolloutInputError as error:
            raise RolloutBatchError(error.code) from error
        expected = groups[0].rows[0][1].expected_generations
        if trainer.num_generations != expected:
            code = "trainer_generation_count_mismatch"
            raise RolloutBatchError(code)
        prepared = {group.key: self._runner.prepare(group) for group in groups}
        indexed_rows = tuple(item for group in groups for item in group.rows)
        order = self._validated_order(len(indexed_rows))
        results, seeds = self._execute(indexed_rows, prepared, order)
        masks = self._canonical_masks(results)
        self.last_results = results
        return _publish(indexed_rows, results, masks, seeds, weight_provenance)

    @staticmethod
    def _canonical_masks(
        results: tuple[RawRolloutResult, ...],
    ) -> tuple[MaskedCompletion, ...]:
        try:
            masks = tuple(build_env_mask(result.env_mask_request) for result in results)
            validate_env_mask_batch(masks)
        except (MaskAlignmentError, ValidationError) as error:
            code = "row_mask_invalid"
            raise RolloutBatchError(code) from error
        if any(
            result.env_mask != mask.env_mask
            for result, mask in zip(results, masks, strict=True)
        ):
            code = "row_mask_invalid"
            raise RolloutBatchError(code)
        return masks

    def _execute(
        self,
        indexed_rows: tuple[tuple[RowIndex, RolloutPromptRow], ...],
        prepared: dict[str, PreparedPrompt],
        order: tuple[int, ...],
    ) -> tuple[tuple[RawRolloutResult, ...], list[int]]:
        results: list[RawRolloutResult | None] = [None] * len(indexed_rows)
        seeds: list[int] = [0] * len(indexed_rows)
        with tempfile.TemporaryDirectory(prefix="secllm-rollout-") as root:
            root_path = Path(root)
            runtimes: list[RowRuntime] = []
            state_identities: list[tuple[int, ...]] = []
            executions: list[RowExecution | None] = [None] * len(indexed_rows)
            for index, row in indexed_rows:
                seed = derive_rollout_seed(row)
                runtime = RowRuntime(
                    root_path / f"row-{int(index):06d}",
                    seed,
                    self._timeout_seconds,
                )
                runtime.workspace.mkdir()
                runtimes.append(runtime)
                state_identities.append(runtime.identity_tuple())
                seeds[int(index)] = seed
            self._run_rows(indexed_rows, prepared, order, runtimes, results, executions)
            self._validate_executions(
                executions,
                runtimes,
                state_identities,
                len(indexed_rows),
            )
        complete = tuple(result for result in results if result is not None)
        if len(complete) != len(indexed_rows):
            code = "row_count_invalid"
            raise RolloutBatchError(code)
        verify_group_prompts(indexed_rows, complete)
        checksums = tuple(result.trajectory_checksum for result in complete)
        if len(checksums) != len(set(checksums)):
            code = "cross_row_event_alias"
            raise RolloutBatchError(code)
        return complete, seeds

    def _run_rows(  # noqa: PLR0913 - one bounded pool over five parallel row arrays
        self,
        indexed_rows: tuple[tuple[RowIndex, RolloutPromptRow], ...],
        prepared: dict[str, PreparedPrompt],
        order: tuple[int, ...],
        runtimes: list[RowRuntime],
        results: list[RawRolloutResult | None],
        executions: list[RowExecution | None],
    ) -> None:
        """Run rows over a bounded pool, publishing each back at its own index."""
        workers = min(self._max_concurrency, len(order))
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="secllm-row")
        submitted = {
            pool.submit(
                self._runner.run,
                prepared[indexed_rows[position][1].group_id],
                indexed_rows[position][1],
                runtimes[position],
            ): position
            for position in order
        }
        try:
            for future in as_completed(submitted, timeout=self._timeout_seconds):
                position = submitted[future]
                index, row = indexed_rows[position]
                execution = self._row_result(future, int(index))
                self._verify_row(execution.result, row, runtimes[position], int(index))
                results[int(index)] = execution.result
                executions[position] = execution
        except FuturesTimeoutError as error:
            code = "row_timeout"
            raise RolloutBatchError(code) from error
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _row_result(future: Future[RowExecution], index: int) -> RowExecution:
        try:
            execution = future.result(timeout=0)
            return RowExecution(
                result=RawRolloutResult.model_validate(execution.result.model_dump()),
                receipt=execution.receipt,
            )
        except (CancelledError, TimeoutError, FuturesTimeoutError) as error:
            code = "row_cancelled_or_timeout"
            raise RolloutBatchError(code, index) from error
        except (ValidationError, RolloutBatchError) as error:
            code = "row_output_invalid"
            raise RolloutBatchError(code, index) from error
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            code = "row_execution_failed"
            raise RolloutBatchError(code, index) from error

    @staticmethod
    def _verify_row(
        result: RawRolloutResult,
        row: RolloutPromptRow,
        runtime: RowRuntime,
        index: int,
    ) -> None:
        if time.monotonic() > runtime.timer.deadline:
            code = "row_timeout"
            raise RolloutBatchError(code, index)
        if (
            result.runtime_fingerprint != row.runtime_fingerprint
            or result.sampling_fingerprint != row.sampling_fingerprint
            or result.weight_fingerprint != row.weight_fingerprint
        ):
            code = "row_fingerprint_stale"
            raise RolloutBatchError(code, index)

    @staticmethod
    def _validate_executions(
        executions: list[RowExecution | None],
        runtimes: list[RowRuntime],
        state_identities: list[tuple[int, ...]],
        expected: int,
    ) -> None:
        complete = tuple(execution for execution in executions if execution is not None)
        if len(complete) != expected or any(
            type(count) is not int or count < 1
            for execution in complete
            for count in (
                execution.receipt.registered_environments,
                execution.receipt.registered_runtimes,
                execution.receipt.registered_results,
            )
        ):
            code = "row_execution_invalid"
            raise RolloutBatchError(code)
        environment_total = sum(
            execution.receipt.registered_environments for execution in complete
        )
        runtime_total = sum(
            execution.receipt.registered_runtimes for execution in complete
        )
        result_total = sum(
            execution.receipt.registered_results for execution in complete
        )
        if (
            environment_total != expected
            or runtime_total != expected
            or result_total != expected
        ):
            code = "g_squared_expansion"
            raise RolloutBatchError(
                code,
                attempted=environment_total,
                expected=expected,
                detection_source="execution_registry",
            )
        if any(
            runtime.identity_tuple() != identity
            for runtime, identity in zip(runtimes, state_identities, strict=True)
        ):
            code = "row_state_aliased"
            raise RolloutBatchError(code, detection_source="runtime_identity")

    def _validated_order(self, row_count: int) -> tuple[int, ...]:
        order = self._execution_order or tuple(range(row_count))
        if len(order) != row_count or set(order) != set(range(row_count)):
            code = "execution_order_invalid"
            raise RolloutBatchError(code)
        return order
