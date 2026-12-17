from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from secllm_grpo.evaluation.evaluation import (
    derive_monitoring_baseline,
    evaluate_cohort,
)
from secllm_grpo.evaluation.evaluation_schema import (
    EvaluationReport,
    EvaluationRequest,
    EvaluationTrajectory,
    RewardComponent,
)
from secllm_grpo.training.artifacts import (
    ArtifactDescriptor,
    ArtifactSafetyError,
    RunManifest,
    WandbSafeLogger,
)
from secllm_grpo.training.costing import CostInputs, build_cost_report

if TYPE_CHECKING:
    from collections.abc import Mapping

_HASH = "a" * 64


class RecordingRun:
    def __init__(self) -> None:
        self.events: list[tuple[dict[str, float], int]] = []

    def log(self, data: Mapping[str, float], *, step: int) -> None:
        self.events.append((dict(data), step))


def _cost_inputs() -> CostInputs:
    return CostInputs(
        model_id="Qwen/Qwen3.5-9B",
        pilot_steps=20,
        baseline_elapsed_seconds=100.0,
        pilot_elapsed_seconds=200.0,
        warmup_elapsed_seconds=10.0,
        measured_step_seconds=(1.0,) * 10,
        checkpoint_evaluation_seconds=5.0,
        final_evaluation_seconds=20.0,
        production_shadow_seconds=30.0,
        model_load_switch_seconds=40.0,
        successful_calibration_trajectories=2500,
        calibration_timeouts=10,
        generated_calibration_tokens=100_000,
        gpu_count=2,
    )


def evaluation_report_fixture() -> EvaluationReport:
    rows = tuple(
        EvaluationTrajectory(
            prompt_id=f"prompt-{prompt}",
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
            model_turns=4,
            completion_tokens=100,
            elapsed_seconds=1.0,
            terminal_cause="pass",
            passed=True,
            timed_out=False,
            reward_v2=1.0,
            reward_components=(RewardComponent(name="terminal", value=1.0),),
        )
        for prompt in range(2)
        for slot in range(8)
    )
    baseline = derive_monitoring_baseline(rows)
    return evaluate_cohort(
        EvaluationRequest(
            model_id="Qwen/Qwen3.5-9B",
            baseline_model_id="Qwen/Qwen3.5-9B",
            checkpoint_id="base-g4-derived",
            source_base_run_id="base-run",
            trajectories=baseline,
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
    )


def test_manifest_is_immutable_and_contains_checksums_only() -> None:
    # Given: a content-free artifact descriptor.
    descriptor = ArtifactDescriptor(name="cost-report", sha256=_HASH, byte_count=42)

    # When: a training-ready manifest is constructed.
    manifest = RunManifest(
        run_id="qwen35-calibration-001",
        model_id="Qwen/Qwen3.5-9B",
        status="training_ready",
        created_at=datetime(2026, 9, 3, tzinfo=UTC),
        artifacts=(descriptor,),
    )

    # Then: only immutable provenance is serializable.
    assert manifest.artifacts == (descriptor,)
    with pytest.raises(ValidationError, match="frozen"):
        manifest.__setattr__("status", "implementation_complete")
    assert "path" not in manifest.model_dump_json()


@pytest.mark.parametrize(
    "unsafe",
    [
        {"source": "print('raw source')"},
        {"tool_output": "private result"},
        {"reasoning": "chain of thought"},
        {"api_key": "sk-secret-value"},
    ],
)
def test_manifest_rejects_raw_or_secret_fields(unsafe: dict[str, str]) -> None:
    # Given: a manifest-shaped value containing one forbidden raw field.
    payload: dict[str, str | datetime | tuple[ArtifactDescriptor, ...]] = {
        "run_id": "qwen35-calibration-001",
        "model_id": "Qwen/Qwen3.5-9B",
        "status": "implementation_complete",
        "created_at": datetime(2026, 9, 3, tzinfo=UTC),
        "artifacts": (),
    }
    payload.update(unsafe)

    # When/Then: the strict redacted boundary rejects it.
    with pytest.raises(ValidationError):
        _ = RunManifest.model_validate(payload)


def test_cost_report_exactly_sums_every_phase_for_both_budgets() -> None:
    # Given: ten exact one-second measured steps and fixed phase durations.
    inputs = _cost_inputs()

    # When: both approved projections are produced.
    report = build_cost_report(inputs)

    # Then: rollouts, checkpoint evaluations, elapsed time, and two-GPU hours sum.
    by_steps = {projection.max_steps: projection for projection in report.projections}
    assert by_steps[218].checkpoint_evaluations == 10
    assert by_steps[300].checkpoint_evaluations == 15
    assert by_steps[218].total_rollouts == 80_064
    assert by_steps[300].total_rollouts == 107_356
    assert by_steps[218].p50_elapsed_seconds == 678.0
    assert by_steps[300].p50_elapsed_seconds == 785.0
    assert by_steps[218].upper_elapsed_seconds == 678.0
    assert by_steps[218].p50_gpu_hours == 678.0 * 2 / 3600
    assert report.step_time_p50_seconds == 1.0
    assert report.timeout_rate == 10 / 2560
    assert report.successful_trajectories_per_second == 250.0
    assert report.generated_tokens_per_second == 10_000.0
    assert {phase.name for phase in by_steps[218].phases} == {
        "baseline_g8",
        "pilot_g8",
        "calibration_warmup_g32",
        "calibration_measured_g32",
        "training_g32",
        "checkpoint_evaluation_g4",
        "final_evaluation_g8",
        "production_shadow_g8",
        "model_load_switch",
    }


def test_cost_inputs_reject_omitted_checkpoint_evaluation() -> None:
    # Given: an otherwise complete cost payload missing checkpoint evaluation cost.
    payload = _cost_inputs().model_dump()
    payload.pop("checkpoint_evaluation_seconds")

    # When/Then: no incomplete cost projection can be parsed.
    with pytest.raises(ValidationError, match="checkpoint_evaluation_seconds"):
        _ = CostInputs.model_validate(payload)


def test_wandb_logger_emits_only_finite_aggregate_numeric_namespaces() -> None:
    # Given: an evaluation report and a recording W&B-compatible sink.
    report = evaluation_report_fixture()
    run = RecordingRun()

    # When: the safe adapter logs one evaluation step.
    payload = WandbSafeLogger(run).log_evaluation(report, step=20)

    # Then: every published field is aggregate numeric telemetry in an allowlist.
    assert run.events == [(payload, 20)]
    assert payload
    assert all(
        key.startswith(
            (
                "eval/tool_call/",
                "eval/agent_loop/",
                "eval/terminal/",
                "eval/reward/",
            )
        )
        for key in payload
    )
    assert all(
        type(value) in {int, float} and math.isfinite(value)
        for value in payload.values()
    )
    assert "eval/tool_call/missing_tool_calls/count" in payload
    assert "eval/tool_call/missing_tool_calls/valid_denominator" in payload
    assert "eval/tool_call/missing_tool_calls/rate" in payload
    assert "eval/reward/stable_at_1/ci_lower" in payload
    assert not any(
        token in key for key in payload for token in ("prompt", "source", "reasoning")
    )


@pytest.mark.parametrize(
    ("metric_name", "diagnostic_only"),
    [
        ("../../raw/source", False),
        ("api_key", False),
        ("totally_unapproved", False),
        ("terminal/injected_status", False),
        ("api_key", True),
    ],
)
def test_wandb_payload_rejects_every_unlisted_metric(
    metric_name: str, *, diagnostic_only: bool
) -> None:
    # Given: a valid report whose metric identity is outside the allowlist.
    report = evaluation_report_fixture()
    unsafe_rate = report.rates[0].model_copy(
        update={"name": metric_name, "diagnostic_only": diagnostic_only}
    )
    run = RecordingRun()

    # When/Then: telemetry generation fails closed before calling W&B.
    with pytest.raises(ArtifactSafetyError, match="metric_name_invalid"):
        _ = WandbSafeLogger(run).log_evaluation(
            report.model_copy(update={"rates": (unsafe_rate,)}), step=20
        )
    assert run.events == []
