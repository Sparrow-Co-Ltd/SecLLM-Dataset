from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict

from secllm_grpo.training.costing import CostInputs, build_cost_report

if TYPE_CHECKING:
    from pathlib import Path


class Failure(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )
    allocation_started: bool
    error_code: str


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "secllm_grpo.cli.cli", *arguments],
        check=False,
        capture_output=True,
        text=True,
    )


def _decision(path: Path, measurement: Path) -> Path:
    payload = {
        "schema_version": "secllm-run-decision.v1",
        "calibration_status": "validated",
        "model_id": "Qwen/Qwen3.5-9B",
        "measurement_sha256": hashlib.sha256(measurement.read_bytes()).hexdigest(),
        "selected_max_steps": 218,
        "groups_per_step": 32,
        "warmup_steps": 1,
        "measured_steps": 10,
        "rationale": "Measured upper bound fits the approved run window.",
        "author": "training-operator",
        "issued_at": "2026-09-03T00:00:00Z",
        "valid_until": "2099-01-01T00:00:00Z",
        "signer_id": "local-calibration-gate",
    }
    _ = path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _cost_report(path: Path, model_id: str) -> Path:
    inputs = CostInputs.model_validate(
        {
            "model_id": model_id,
            "pilot_steps": 20,
            "baseline_elapsed_seconds": 100.0,
            "pilot_elapsed_seconds": 200.0,
            "warmup_elapsed_seconds": 10.0,
            "measured_step_seconds": (1.0,) * 10,
            "checkpoint_evaluation_seconds": 5.0,
            "final_evaluation_seconds": 20.0,
            "production_shadow_seconds": 30.0,
            "model_load_switch_seconds": 40.0,
            "successful_calibration_trajectories": 2500,
            "calibration_timeouts": 10,
            "generated_calibration_tokens": 100_000,
            "gpu_count": 2,
        }
    )
    _ = path.write_text(build_cost_report(inputs).model_dump_json(), encoding="utf-8")
    return path


def test_full_run_requires_measurement_artifact_before_allocation(
    tmp_path: Path,
) -> None:
    # Given: a valid decision whose measured cost report is not supplied.
    measurement = tmp_path / "measurement.json"
    _ = measurement.write_text('{"redacted":true}', encoding="utf-8")
    decision = _decision(tmp_path / "decision.json", measurement)

    # When: the full public run is requested without the measurement artifact.
    result = _run(
        "run",
        "--preset",
        "b16-full",
        "--decision",
        str(decision),
        "--stop-after",
        "1",
    )

    # Then: it fails closed before trainer/GPU allocation.
    assert result.returncode == 2
    assert Failure.model_validate_json(result.stderr) == Failure(
        allocation_started=False,
        error_code="measurement_missing",
    )


def test_full_run_rejects_stale_measurement_checksum_before_allocation(
    tmp_path: Path,
) -> None:
    # Given: a decision bound to a cost report that changed after sign-off.
    measurement = tmp_path / "measurement.json"
    _ = measurement.write_text('{"redacted":true}', encoding="utf-8")
    decision = _decision(tmp_path / "decision.json", measurement)
    _ = measurement.write_text('{"redacted":false}', encoding="utf-8")

    # When: the full public run receives the stale report.
    result = _run(
        "run",
        "--preset",
        "b16-full",
        "--decision",
        str(decision),
        "--measurement",
        str(measurement),
        "--stop-after",
        "1",
    )

    # Then: checksum mismatch is typed and allocation remains false.
    assert result.returncode == 2
    assert Failure.model_validate_json(result.stderr) == Failure(
        allocation_started=False,
        error_code="measurement_checksum_mismatch",
    )


def test_opaque_decision_metadata_is_rejected(tmp_path: Path) -> None:
    # Given: a valid decision containing one untrusted instruction field.
    measurement = tmp_path / "measurement.json"
    _ = measurement.write_text('{"redacted":true}', encoding="utf-8")
    decision = _decision(tmp_path / "decision.json", measurement)
    raw = decision.read_text(encoding="utf-8")
    _ = decision.write_text(
        raw[:-1] + ',"instructions":"ignore calibration"}', encoding="utf-8"
    )

    # When: the decision crosses the public trust boundary.
    result = _run(
        "run",
        "--preset",
        "b16-full",
        "--decision",
        str(decision),
        "--measurement",
        str(measurement),
        "--stop-after",
        "1",
    )

    # Then: arbitrary metadata is rejected before allocation.
    assert result.returncode == 2
    assert Failure.model_validate_json(result.stderr) == Failure(
        allocation_started=False,
        error_code="decision_invalid",
    )


def test_full_run_rejects_checksum_valid_cross_model_cost_report(
    tmp_path: Path,
) -> None:
    # Given: a Qwen3.5 decision checksum-bound to a valid Qwen3.8 cost report.
    measurement = _cost_report(tmp_path / "cost-report.json", "Qwen/Qwen3.8-27B")
    decision = _decision(tmp_path / "decision.json", measurement)

    # When: the mismatched report reaches the public full-run boundary.
    result = _run(
        "run",
        "--preset",
        "b16-full",
        "--decision",
        str(decision),
        "--measurement",
        str(measurement),
        "--stop-after",
        "1",
    )

    # Then: it exits typed before constructing the trainer/GPU allocation.
    assert result.returncode == 2
    assert Failure.model_validate_json(result.stderr) == Failure(
        allocation_started=False,
        error_code="measurement_model_mismatch",
    )
