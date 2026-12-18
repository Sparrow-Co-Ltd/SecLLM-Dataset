from __future__ import annotations

import json
import signal
import threading
import time
from concurrent.futures import CancelledError
from typing import TYPE_CHECKING, override

import pytest

if TYPE_CHECKING:
    from types import FrameType

from secllm_grpo.rewards.rewards import TerminalCause
from secllm_grpo.rollout.rollout import (
    GroupedRollout,
    PreparedPrompt,
    RolloutBatchError,
)
from secllm_grpo.rollout.rollout_execution import RowExecution, RowRuntime
from secllm_grpo.rollout.rollout_grouping import RolloutInputError, parse_prompt_groups
from secllm_grpo.rollout.rollout_schema import RolloutPromptRow
from secllm_grpo.rollout.rollout_seed import derive_rollout_seed
from tests.rollout_smoke import (
    SmokeRunner,
    SmokeTrainer,
    build_smoke_rows,
    execute_smoke,
)


def test_rollout_preserves_b4_g2_cardinality_and_isolation() -> None:
    # Given: TRL has already repeated two prompt rows twice.
    prompts = ("P2", "P2", "P3", "P3")

    # When: the retained fake adapter executes the real rollout orchestrator.
    report = execute_smoke("b4-g2", prompt_labels=prompts)

    # Then: only prompt preparation is deduplicated; row state is not.
    assert report.input_rows == 4
    assert report.prompt_groups == 2
    assert report.environments_created == 4
    assert report.unique_state_ids == 4
    assert report.returned_rows == 4
    assert report.order == ("P2:0", "P2:1", "P3:0", "P3:1")
    assert report.g_squared is False


def test_rollout_preserves_b16_g8_cardinality_and_isolation() -> None:
    # Given: TRL has already expanded two unique prompts to sixteen rows.
    labels = tuple(label for label in ("P2", "P3") for _ in range(8))

    # When: every incoming row executes once.
    report = execute_smoke("b16-g8", prompt_labels=labels)

    # Then: sixteen distinct runtime graphs produce sixteen ordered rows.
    assert report.input_rows == 16
    assert report.prompt_groups == 2
    assert report.environments_created == 16
    assert report.unique_state_ids == 16
    assert report.returned_rows == 16
    assert report.prompt_preparations == 2
    assert report.order == tuple(
        f"{label}:{slot}" for label in ("P2", "P3") for slot in range(8)
    )
    assert report.g_squared is False


def test_rollout_restores_order_after_reverse_execution() -> None:
    # Given: two runners execute identical rows in forward and reverse order.
    rows = build_smoke_rows(tuple(label for label in ("P2", "P3") for _ in range(8)), 8)
    forward_runner = SmokeRunner()
    reverse_runner = SmokeRunner()

    # When: scheduling order differs while row seeds stay identity-derived.
    forward = GroupedRollout(forward_runner, timeout_seconds=2.0)(rows, SmokeTrainer(8))
    reverse = GroupedRollout(
        reverse_runner,
        timeout_seconds=2.0,
        execution_order=tuple(reversed(range(16))),
    )(rows, SmokeTrainer(8))

    # Then: publication and all deterministic values are identical.
    assert reverse == forward


@pytest.mark.parametrize(
    ("labels", "expected_code"),
    [
        (("P2", "P3", "P2", "P3"), "group_size_invalid"),
        (("P2", "P2", "P2", "P3"), "group_size_invalid"),
    ],
)
def test_rollout_rejects_malformed_grouping_before_state_creation(
    labels: tuple[str, ...], expected_code: str
) -> None:
    # Given: the incoming repeated rows do not form exact G-sized groups.
    runner = SmokeRunner()
    rollout = GroupedRollout(runner, timeout_seconds=2.0)

    # When: the strict grouping boundary parses the rows.
    with pytest.raises(RolloutBatchError) as captured:
        _ = rollout(build_smoke_rows(labels, 2), SmokeTrainer(2))

    # Then: validation is atomic and no row runtime reaches the runner.
    assert captured.value.code == expected_code
    assert runner.runs == 0


def test_rollout_rejects_mixed_fingerprint_and_duplicate_slot() -> None:
    # Given: a valid group is modified after strict construction.
    parsed = [
        RolloutPromptRow.model_validate_json(item)
        for item in build_smoke_rows(("P2", "P2"), 2)
    ]
    mixed = parsed[1].model_copy(update={"weight_fingerprint": "weights-2"})
    duplicate = parsed[1].model_copy(update={"completion_slot": 0})

    # When/Then: fingerprint and row identity corruption fail independently.
    with pytest.raises(RolloutInputError, match="group_fingerprint_mixed"):
        _ = parse_prompt_groups([parsed[0].model_dump_json(), mixed.model_dump_json()])
    with pytest.raises(RolloutInputError, match="row_identity_duplicate"):
        _ = parse_prompt_groups(
            [parsed[0].model_dump_json(), duplicate.model_dump_json()]
        )


def test_rollout_seed_is_stable_and_identity_sensitive() -> None:
    # Given: one fully parsed row identity.
    row = RolloutPromptRow.model_validate_json(build_smoke_rows(("P2", "P2"), 2)[0])

    # When: slot, window, epoch, and model identity change independently.
    baseline = derive_rollout_seed(row)
    variants = (
        row.model_copy(update={"completion_slot": 1}),
        row.model_copy(update={"window": row.window + 1}),
        row.model_copy(update={"epoch": row.epoch + 1}),
        row.model_copy(update={"model_id": "Qwen/Qwen3.8-27B"}),
    )

    # Then: repeats are stable and every scheduling identity changes the seed.
    assert derive_rollout_seed(row) == baseline
    assert len({baseline, *(derive_rollout_seed(item) for item in variants)}) == 5


def test_custom_rollout_logprobs_are_processed_sampling_values() -> None:
    # Given: the fake adapter returns values distinct from any trainer old logprob.
    rows = build_smoke_rows(("P2", "P2"), 2)

    # When: the source-faithful TRL seam consumes the custom rollout dictionary.
    output = GroupedRollout(SmokeRunner(), timeout_seconds=2.0)(rows, SmokeTrainer(2))
    required = {"prompt_ids", "completion_ids", "logprobs"}

    # Then: exact processed sampling values occupy TRL's logprobs field once.
    assert required <= output.keys()
    assert output["logprobs"] == [[-0.1, -0.01], [-1.1, -0.01]]
    assert "old_per_token_logps" not in output
    assert len(output["completion_ids"]) == len(rows)


def test_reward_boundary_preserves_none_and_terminal_precedence() -> None:
    # Given: one pass and one terminal exhaustion completion.
    rows = build_smoke_rows(("P2", "P2"), 2)
    runner = SmokeRunner()

    # When: reward_v2 is projected into aligned extra fields.
    output = GroupedRollout(runner, timeout_seconds=2.0)(rows, SmokeTrainer(2))

    # Then: terminal cause, reward, counters, and slots remain row-aligned.
    assert output["terminal_cause"] == ["pass", "budget_exhausted"]
    assert output["reward_v2"] == [1.0, -0.3]
    assert output["completion_slot"] == [0, 1]
    assert output["verifier_rejects"] == [0, 1]


def test_every_mutable_state_component_is_unique_per_row() -> None:
    # Given: sixteen incoming completion rows coexist in one batch.
    rows = build_smoke_rows(tuple(label for label in ("P2", "P3") for _ in range(8)), 8)
    runner = SmokeRunner()

    # When: the rollout creates and executes all row runtimes.
    _ = GroupedRollout(runner, timeout_seconds=2.0)(rows, SmokeTrainer(8))

    # Then: runtime, environment, agent, counters, recorder, and RNG never alias.
    for component in range(7):
        assert (
            len({identities[component] for identities in runner.state_identities}) == 16
        )


def test_strict_input_rejects_coercion_before_preparation() -> None:
    # Given: a completion slot is encoded as a string instead of an integer.
    row = RolloutPromptRow.model_validate_json(build_smoke_rows(("P2", "P2"), 2)[0])
    malformed = row.model_dump(mode="json")
    malformed["completion_slot"] = "0"
    runner = SmokeRunner()

    # When: the JSON row crosses the strict boundary.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=2.0)(
            [
                json.dumps(malformed),
                build_smoke_rows(("P2", "P2"), 2)[1],
            ],
            SmokeTrainer(2),
        )

    # Then: coercion is rejected before prompt preparation or row creation.
    assert captured.value.code == "row_schema_invalid"
    assert runner.preparations == 0
    assert runner.runs == 0


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (CancelledError(), "row_cancelled_or_timeout"),
        (TimeoutError(), "row_cancelled_or_timeout"),
        (RuntimeError(), "row_execution_failed"),
    ],
)
def test_row_failure_is_atomic(failure: BaseException, expected_code: str) -> None:
    class FailingRunner(SmokeRunner):
        @override
        def run(
            self,
            prepared: PreparedPrompt,
            row: RolloutPromptRow,
            runtime: RowRuntime,
        ) -> RowExecution:
            if row.completion_slot == 1:
                raise failure
            return super().run(prepared, row, runtime)

    # Given: the second completion fails after one valid result was computed.
    runner = FailingRunner()

    # When: the batch crosses the atomic publication boundary.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=2.0)(
            build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
        )

    # Then: no partial output is published and the failure is typed.
    assert captured.value.code == expected_code
    assert runner.runs == 1


def test_rollout_interrupts_sleeping_runner_and_cleans_workspace() -> None:
    class SleepingRunner(SmokeRunner):
        @override
        def run(
            self,
            prepared: PreparedPrompt,
            row: RolloutPromptRow,
            runtime: RowRuntime,
        ) -> RowExecution:
            self.workspace_paths.append(runtime.workspace)
            time.sleep(1.0)
            return super().run(prepared, row, runtime)

    # Given: a synchronous row runner blocks beyond its configured deadline.
    runner = SleepingRunner()
    initial_threads = {thread.ident for thread in threading.enumerate()}
    started = time.monotonic()

    # When: the batch executes the non-returning row through the public boundary.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=0.05)(
            build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
        )
    elapsed = time.monotonic() - started

    # Then: timeout is typed and atomic, and all resources unwind promptly.
    assert captured.value.code in {"row_cancelled_or_timeout", "row_timeout"}
    assert elapsed < 0.5
    assert runner.workspace_paths
    assert all(not path.exists() for path in runner.workspace_paths)
    # A blocked worker cannot be interrupted once concurrency replaced SIGALRM, so the
    # guarantee is bounded: the pool is abandoned without waiting, at most one worker
    # per configured slot survives, and each ends on its own bounded work.
    leaked = {thread.ident for thread in threading.enumerate()} - initial_threads
    assert len(leaked) <= 1
    for thread in tuple(threading.enumerate()):
        if thread.ident in leaked:
            thread.join(timeout=5.0)
    assert {thread.ident for thread in threading.enumerate()} == initial_threads


@pytest.mark.parametrize("timeout_seconds", [0.0, -1.0, float("inf"), float("nan")])
def test_rollout_rejects_nonfinite_or_nonpositive_timeout(
    timeout_seconds: float,
) -> None:
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(SmokeRunner(), timeout_seconds=timeout_seconds)

    assert captured.value.code == "timeout_invalid"


def test_rollout_restores_preexisting_alarm_handler_and_timer() -> None:
    def original_handler(_signum: int, _frame: FrameType | None) -> None:
        return None

    prior_handler = signal.getsignal(signal.SIGALRM)
    prior_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)
    try:
        _ = signal.signal(signal.SIGALRM, original_handler)
        _ = signal.setitimer(signal.ITIMER_REAL, 5.0)

        # Given: an application-owned SIGALRM handler and timer are active.
        _ = GroupedRollout(SmokeRunner(), timeout_seconds=0.5)(
            build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
        )

        # Then: the scoped row deadline restores both application-owned values.
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert signal.getsignal(signal.SIGALRM) is original_handler
        assert 0.0 < remaining <= 5.0
        assert interval == 0.0
    finally:
        _ = signal.setitimer(signal.ITIMER_REAL, 0.0)
        _ = signal.signal(signal.SIGALRM, prior_handler)
        _ = signal.setitimer(signal.ITIMER_REAL, *prior_timer)


def test_rollout_runs_from_a_non_main_thread() -> None:
    # Given: the trainer may call the rollout from a worker thread.
    errors: list[RolloutBatchError] = []
    published: list[int] = []

    def execute() -> None:
        try:
            output = GroupedRollout(SmokeRunner(), timeout_seconds=5.0)(
                build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
            )
            published.append(len(output["completion_ids"]))
        except RolloutBatchError as error:
            errors.append(error)

    worker = threading.Thread(target=execute)
    worker.start()
    worker.join(timeout=10.0)

    # Then: it publishes normally, because the deadline no longer needs SIGALRM.
    assert not worker.is_alive()
    assert errors == []
    assert published == [2]


@pytest.mark.parametrize(
    ("labels", "generations", "expected_attempted"),
    [
        (("P2", "P2", "P3", "P3"), 2, 8),
        (tuple(label for label in ("P2", "P3") for _ in range(8)), 8, 128),
    ],
)
def test_rollout_rejects_g_squared_execution_receipt_atomically(
    labels: tuple[str, ...],
    generations: int,
    expected_attempted: int,
) -> None:
    # Given: every already-expanded completion row performs G additional runs.
    runner = SmokeRunner(attempts_per_row=generations)

    # When: the batch receives B x G real runner executions for B input rows.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=2.0)(
            build_smoke_rows(labels, generations), SmokeTrainer(generations)
        )

    # Then: the execution receipt rejects the expansion before publication.
    assert captured.value.code == "g_squared_expansion"
    assert captured.value.attempted == expected_attempted
    assert captured.value.expected == len(labels)
    assert captured.value.detection_source == "execution_registry"
    assert runner.runs == expected_attempted


def test_rollout_rejects_runner_that_aliases_row_mutable_state() -> None:
    # Given: a runner aliases mutable state after receiving a row runtime.
    runner = SmokeRunner(aliases_state=True)

    # When: the public batch boundary receives the aliased row runtimes.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=2.0)(
            build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
        )

    # Then: cross-row state aliasing is rejected before any batch output is published.
    assert captured.value.code == "row_state_aliased"


def test_stale_runtime_fingerprint_fails_closed() -> None:
    class StaleRunner(SmokeRunner):
        @override
        def run(
            self,
            prepared: PreparedPrompt,
            row: RolloutPromptRow,
            runtime: RowRuntime,
        ) -> RowExecution:
            execution = super().run(prepared, row, runtime)
            result = execution.result.model_copy(
                update={"runtime_fingerprint": "runtime-stale"}
            )
            return RowExecution(result, execution.receipt)

    # Given: the runner reports provenance from a different runtime.
    runner = StaleRunner()

    # When: the result is associated with its input row.
    with pytest.raises(RolloutBatchError) as captured:
        _ = GroupedRollout(runner, timeout_seconds=2.0)(
            build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
        )

    # Then: stale output cannot reach TRL.
    assert captured.value.code == "row_fingerprint_stale"


@pytest.mark.parametrize(
    "field",
    ["prompt_id", "sampling_profile", "weight_fingerprint"],
)
def test_group_rejects_mixed_identity_fingerprint(field: str) -> None:
    # Given: one repeated row differs from its group identity.
    parsed = [
        RolloutPromptRow.model_validate_json(item)
        for item in build_smoke_rows(("P2", "P2"), 2)
    ]
    changed = parsed[1].model_copy(update={field: f"different-{field}"})

    # When: grouping compares the immutable row fingerprints.
    with pytest.raises(RolloutInputError) as captured:
        _ = parse_prompt_groups(
            [parsed[0].model_dump_json(), changed.model_dump_json()]
        )

    # Then: no mixed group reaches preparation.
    assert captured.value.code == "group_fingerprint_mixed"


def test_group_rejects_noncontiguous_reappearance_and_slot_order() -> None:
    # Given: one batch reopens a closed group and another reverses slots.
    reopened = build_smoke_rows(("P2", "P2", "P3", "P3", "P2", "P2"), 2)
    parsed = [
        RolloutPromptRow.model_validate_json(item)
        for item in build_smoke_rows(("P2", "P2"), 2)
    ]
    reversed_slots = [parsed[1].model_dump_json(), parsed[0].model_dump_json()]

    # When/Then: contiguity and slot ordering are independently enforced.
    with pytest.raises(RolloutInputError) as noncontiguous:
        _ = parse_prompt_groups(reopened)
    with pytest.raises(RolloutInputError) as slot_order:
        _ = parse_prompt_groups(reversed_slots)
    assert noncontiguous.value.code == "group_noncontiguous"
    assert slot_order.value.code == "completion_slots_invalid"


@pytest.mark.parametrize(
    ("terminal", "passed", "expected"),
    [
        (TerminalCause.CONNECTION_ERROR, False, (None, None)),
        (TerminalCause.BUDGET_EXHAUSTED, True, (-0.3, -0.3)),
    ],
)
def test_reward_boundary_accepts_none_and_conflicting_pass_flag(
    terminal: TerminalCause, passed: bool, expected: tuple[float | None, ...]
) -> None:
    class TerminalRunner(SmokeRunner):
        @override
        def run(
            self,
            prepared: PreparedPrompt,
            row: RolloutPromptRow,
            runtime: RowRuntime,
        ) -> RowExecution:
            execution = super().run(prepared, row, runtime)
            result = execution.result.model_copy(
                update={"terminal_cause": terminal, "passed": passed}
            )
            return RowExecution(result, execution.receipt)

    # Given: both rows share an infrastructure or precedence terminal outcome.
    runner = TerminalRunner()

    # When: the strict result is revalidated and reward_v2 is published.
    output = GroupedRollout(runner, timeout_seconds=2.0)(
        build_smoke_rows(("P2", "P2"), 2), SmokeTrainer(2)
    )

    # Then: None stays excluded and terminal cause overrides a stale passed flag.
    assert tuple(output["reward_v2"]) == expected
