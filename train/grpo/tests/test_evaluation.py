from __future__ import annotations

import pytest
from pydantic import ValidationError

from secllm_grpo.evaluation.evaluation import (
    EvaluationError,
    derive_monitoring_baseline,
    early_stop_decision,
    evaluate_cohort,
    paired_bootstrap,
    rank_checkpoints,
)
from secllm_grpo.evaluation.evaluation_schema import (
    EvaluationRequest,
    EvaluationTrajectory,
    RewardComponent,
)

_HASH = "a" * 64


def _row(
    prompt: int, slot: int, *, passed: bool, turns: int = 5
) -> EvaluationTrajectory:
    return EvaluationTrajectory(
        prompt_id=f"prompt-{prompt:03d}",
        seed_slot=slot,
        missing_tool_calls=slot % 2,
        malformed_tool_calls=0,
        unknown_tool_calls=0,
        denied_tool_calls=0,
        tool_argument_parse_errors=0,
        tool_call_opportunities=2,
        edit_calls=1,
        edit_errors=0,
        edit_failure_kinds=(),
        submit_calls=1,
        verifier_rejections=0,
        nudges=0,
        model_turns=turns,
        completion_tokens=100 + slot,
        elapsed_seconds=1.0 + slot,
        terminal_cause="pass" if passed else "budget_exhausted",
        passed=passed,
        timed_out=False,
        reward_v2=0.9 if passed else -0.3,
        reward_components=(
            RewardComponent(name="terminal", value=1.0 if passed else -0.3),
        ),
    )


def _base() -> tuple[EvaluationTrajectory, ...]:
    return tuple(
        _row(prompt, slot, passed=slot % 2 == 0)
        for prompt in range(3)
        for slot in range(8)
    )


def _request(
    checkpoint_id: str,
    trajectories: tuple[EvaluationTrajectory, ...],
    baseline: tuple[EvaluationTrajectory, ...],
) -> EvaluationRequest:
    return EvaluationRequest(
        model_id="Qwen/Qwen3.5-9B",
        baseline_model_id="Qwen/Qwen3.5-9B",
        checkpoint_id=checkpoint_id,
        source_base_run_id="qwen35-base-g8",
        trajectories=trajectories,
        baseline=baseline,
        selection_label="selection-set performance",
        sampling_label="production-sampling parity",
        max_completion_tokens=16384,
        model_sha256=_HASH,
        checkpoint_sha256=_HASH,
        data_sha256=_HASH,
        runtime_sha256=_HASH,
        sampling_sha256=_HASH,
    )


def test_monitoring_baseline_uses_same_g8_slots_without_generation() -> None:
    # Given: one complete base G8 result.
    base = _base()

    # When: its monitoring cohort is derived.
    monitoring = derive_monitoring_baseline(base)

    # Then: only exact prompt slots zero through three are retained.
    assert tuple((row.prompt_id, row.seed_slot) for row in monitoring) == tuple(
        (f"prompt-{prompt:03d}", slot) for prompt in range(3) for slot in range(4)
    )


@pytest.mark.parametrize("mutation", ["drop", "rekey"])
def test_checkpoint_rejects_changed_prompt_seed_pairing(mutation: str) -> None:
    # Given: a derived base cohort and a checkpoint with a corrupt key set.
    baseline = derive_monitoring_baseline(_base())
    checkpoint = list(baseline)
    if mutation == "drop":
        _ = checkpoint.pop()
    else:
        checkpoint[-1] = checkpoint[-1].model_copy(update={"seed_slot": 7})

    # When/Then: strict paired evaluation rejects it.
    with pytest.raises(EvaluationError, match="paired_keys"):
        _ = evaluate_cohort(_request("checkpoint-000020", tuple(checkpoint), baseline))


def test_metrics_include_valid_denominators_quantiles_and_variance() -> None:
    # Given: a deterministic G4 cohort.
    baseline = derive_monitoring_baseline(_base())

    # When: it is aggregated.
    report = evaluate_cohort(_request("base-g4-derived", baseline, baseline))

    # Then: rates have explicit denominators and distributions are exact.
    missing = next(
        metric for metric in report.rates if metric.name == "missing_tool_calls"
    )
    assert (missing.count, missing.valid_denominator, missing.rate) == (6, 24, 0.25)
    assert report.completion_length.p50 == 101.5
    assert report.completion_length.p95 == 103.0
    assert report.wall_clock.p99 == 4.0
    assert report.reward.scored == 12
    assert report.reward.none_exclusions == 0
    assert report.reward.positive_variance_groups == 3


def test_bootstrap_is_prompt_paired_and_deterministic() -> None:
    # Given: three prompt-level paired values with many rollout observations hidden.
    baseline = (0.0, 1.0, 2.0)
    candidate = (1.0, 1.0, 3.0)

    # When: the required seeded prompt bootstrap is run twice.
    first = paired_bootstrap(baseline, candidate)
    second = paired_bootstrap(baseline, candidate)

    # Then: the fixed fixture interval and metadata repeat exactly.
    assert first == second
    assert first.seed == 42
    assert first.resamples == 1000
    assert first.unit == "prompt"
    assert first.delta == 2 / 3
    assert (first.lower, first.upper) == (0.0, 1.0)


def test_model_mixing_wrong_g_and_missing_label_are_rejected() -> None:
    # Given: a valid qwen35 monitoring cohort.
    baseline = derive_monitoring_baseline(_base())

    # When/Then: model-specific inputs cannot cross the 9B/27B boundary.
    with pytest.raises(EvaluationError, match="model_mismatch"):
        _ = evaluate_cohort(
            _request("checkpoint-000020", baseline, baseline).model_copy(
                update={"model_id": "Qwen/Qwen3.8-27B"}
            )
        )
    with pytest.raises(EvaluationError, match="group_size"):
        _ = evaluate_cohort(
            _request(
                "checkpoint-000020",
                tuple(row for row in baseline if row.seed_slot < 3),
                tuple(row for row in baseline if row.seed_slot < 3),
            )
        )
    payload = _request("checkpoint-000020", baseline, baseline).model_dump()
    payload.pop("selection_label")
    with pytest.raises(ValidationError, match="selection_label"):
        _ = EvaluationRequest.model_validate(payload)


def test_rank_uses_fixed_aggregate_order_not_rare_errors() -> None:
    # Given: two reports where the stronger aggregate candidate has one rare error.
    baseline = derive_monitoring_baseline(_base())
    weaker_rows = tuple(row.model_copy(update={"model_turns": 7}) for row in baseline)
    stronger_rows = list(baseline)
    stronger_rows[0] = stronger_rows[0].model_copy(
        update={"edit_failure_kinds": ("rare_provider_detail",)}
    )
    weaker = evaluate_cohort(_request("checkpoint-000020", weaker_rows, baseline))
    stronger = evaluate_cohort(
        _request("checkpoint-000040", tuple(stronger_rows), baseline)
    )

    # When: checkpoints are ranked.
    ranked = rank_checkpoints((weaker, stronger))

    # Then: aggregate stable/exhaustion/protocol-nudge/efficiency order wins.
    assert tuple(item.checkpoint_id for item in ranked) == (
        "checkpoint-000040",
        "checkpoint-000020",
    )


def test_model_tolerances_and_consecutive_stop_counts_are_independent() -> None:
    # Given: a 9B baseline and a 27B baseline with distinct exhaustion rates.
    baseline_9b = derive_monitoring_baseline(_base())
    baseline_27b = tuple(
        row.model_copy(
            update={
                "terminal_cause": "pass",
                "passed": True,
                "reward_v2": 0.9,
            }
        )
        for row in baseline_9b
    )
    report_9b = evaluate_cohort(_request("checkpoint-000020", baseline_9b, baseline_9b))
    report_27b = evaluate_cohort(
        _request("checkpoint-000020", baseline_27b, baseline_27b).model_copy(
            update={
                "model_id": "Qwen/Qwen3.8-27B",
                "baseline_model_id": "Qwen/Qwen3.8-27B",
            }
        )
    )
    regressed_rows = tuple(
        row.model_copy(
            update={
                "terminal_cause": "budget_exhausted",
                "passed": False,
                "reward_v2": -0.3,
            }
        )
        for row in baseline_9b
    )
    regressed = evaluate_cohort(
        _request("checkpoint-000040", regressed_rows, baseline_9b)
    )

    # When: two consecutive aggregate regressions are evaluated.
    decision = early_stop_decision((regressed, regressed))

    # Then: tolerances differ by model and the two-evaluation gates stop.
    assert report_9b.tolerances.exhaustion_max == 0.75
    assert report_27b.tolerances.exhaustion_max == 0.005
    assert decision.should_stop is True
    assert "stable_regression" in decision.reasons
    assert "rate_regression" in decision.reasons


def test_terminal_step_is_the_only_off_cadence_checkpoint_accepted() -> None:
    # Given: a valid qwen35 monitoring cohort.
    baseline = derive_monitoring_baseline(_base())

    # When/Then: an off-cadence step is rejected unless it is the named final step.
    with pytest.raises(ValidationError, match="checkpoint_cadence"):
        _ = _request("checkpoint-000162", baseline, baseline)
    payload = _request("checkpoint-000020", baseline, baseline).model_dump()
    payload.update({"checkpoint_id": "checkpoint-000162", "final_step": 162})
    report = evaluate_cohort(EvaluationRequest.model_validate(payload))
    assert report.checkpoint_id == "checkpoint-000162"
    payload["checkpoint_id"] = "checkpoint-000161"
    with pytest.raises(ValidationError, match="checkpoint_cadence"):
        _ = EvaluationRequest.model_validate(payload)


def test_repeated_checkpoint_identity_is_rejected() -> None:
    # Given: the same valid checkpoint report repeated twice.
    baseline = derive_monitoring_baseline(_base())
    report = evaluate_cohort(_request("checkpoint-000020", baseline, baseline))

    # When/Then: selection refuses ambiguous repeated identity.
    with pytest.raises(EvaluationError, match="duplicate_checkpoint"):
        _ = rank_checkpoints((report, report))


def test_stable_pass_requires_pass_terminal_and_verifier_success() -> None:
    # Given: a verifier-positive rollout that ultimately exhausted its budget.
    baseline = derive_monitoring_baseline(_base())
    contradictory = tuple(
        row.model_copy(update={"terminal_cause": "budget_exhausted", "passed": True})
        for row in baseline
    )

    # When: stable-at-one is aggregated through the public evaluator.
    report = evaluate_cohort(
        _request("checkpoint-000020", contradictory, contradictory)
    )

    # Then: no unstable terminal is counted as a stable pass.
    stable = next(metric for metric in report.rates if metric.name == "stable_at_1")
    assert (stable.count, stable.valid_denominator, stable.rate) == (0, 12, 0.0)
