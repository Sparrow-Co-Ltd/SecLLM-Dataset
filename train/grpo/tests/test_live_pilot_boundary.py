from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest
from pydantic import JsonValue, TypeAdapter

from secllm_grpo.live.pilot_gate import GatePaths, PilotGateError, validate_gate
from secllm_grpo.training.costing import CostInputs, build_cost_report

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


_JSON_OBJECT = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue])
_JSON_ARRAY = TypeAdapter[list[JsonValue]](list[JsonValue])


def _invalid_budget(value: dict[str, JsonValue]) -> None:
    value["selected_max_steps"] = 219


def _unselected(value: dict[str, JsonValue]) -> None:
    value["calibration_status"] = "pending"


def _short_measurement(value: dict[str, JsonValue]) -> None:
    durations: list[JsonValue] = [10.0] * 9
    value["measured_step_seconds"] = durations


def _timeout_spike(value: dict[str, JsonValue]) -> None:
    value["timeouts"] = 100


def _group_drift(value: dict[str, JsonValue]) -> None:
    value["groups_per_step"] = 31


def _stale_readiness(value: dict[str, JsonValue]) -> None:
    value["readiness_sha256"] = "a" * 64


def _stale_baseline(value: dict[str, JsonValue]) -> None:
    value["baseline_sha256"] = "b" * 64


def _stale_measurement(value: dict[str, JsonValue]) -> None:
    value["measurement_sha256"] = "c" * 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, JsonValue]) -> Path:
    _ = path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _artifacts(tmp_path: Path) -> dict[str, Path]:
    readiness = _write(
        tmp_path / "readiness.json",
        {
            "schema_version": "secllm-readiness-manifest.v1",
            "status": "training_ready",
            "model_id": "Qwen/Qwen3.5-9B",
        },
    )
    baseline = _write(tmp_path / "baseline.json", {"aggregate": True})
    pilot = _write(
        tmp_path / "pilot.json",
        {
            "schema_version": "secllm-live-pilot.v1",
            "model_id": "Qwen/Qwen3.5-9B",
            "readiness_sha256": _sha(readiness),
            "baseline_sha256": _sha(baseline),
            "optimizer_steps": 20,
            "groups_per_step": 8,
            "trajectories_per_step": 64,
            "finite_metrics": True,
            "policy_sync_current": True,
            "reward_variance": True,
            "elapsed_seconds": 200.0,
        },
    )
    duration_values = tuple(10.0 + index / 10 for index in range(10))
    durations = _JSON_ARRAY.validate_python(duration_values)
    calibration = _write(
        tmp_path / "calibration.json",
        {
            "schema_version": "secllm-live-calibration.v1",
            "model_id": "Qwen/Qwen3.5-9B",
            "readiness_sha256": _sha(readiness),
            "baseline_sha256": _sha(baseline),
            "pilot_sha256": _sha(pilot),
            "groups_per_step": 32,
            "trajectories_per_step": 256,
            "warmup_steps": 1,
            "warmup_excluded": True,
            "warmup_elapsed_seconds": 9.0,
            "measured_step_seconds": durations,
            "successful_trajectories": 2540,
            "timeouts": 20,
            "generated_tokens": 100_000,
            "finite_metrics": True,
            "policy_sync_current": True,
            "reward_variance": True,
        },
    )
    inputs = CostInputs(
        model_id="Qwen/Qwen3.5-9B",
        pilot_steps=20,
        baseline_elapsed_seconds=100.0,
        pilot_elapsed_seconds=200.0,
        warmup_elapsed_seconds=9.0,
        measured_step_seconds=duration_values,
        checkpoint_evaluation_seconds=30.0,
        final_evaluation_seconds=100.0,
        production_shadow_seconds=100.0,
        model_load_switch_seconds=20.0,
        successful_calibration_trajectories=2540,
        calibration_timeouts=20,
        generated_calibration_tokens=100_000,
        gpu_count=2,
    )
    measurement = tmp_path / "cost-report.json"
    _ = measurement.write_text(build_cost_report(inputs).model_dump_json())
    decision = _write(
        tmp_path / "decision.json",
        {
            "schema_version": "secllm-run-decision.v1",
            "calibration_status": "validated",
            "model_id": "Qwen/Qwen3.5-9B",
            "measurement_sha256": _sha(measurement),
            "selected_max_steps": 218,
            "groups_per_step": 32,
            "warmup_steps": 1,
            "measured_steps": 10,
            "rationale": "Measured upper bound selects the conservative run budget.",
            "author": "training-operator",
            "issued_at": "2026-09-04T00:00:00Z",
            "valid_until": "2099-01-01T00:00:00Z",
            "signer_id": "local-calibration-gate",
        },
    )
    return {
        "readiness": readiness,
        "baseline": baseline,
        "pilot": pilot,
        "calibration": calibration,
        "measurement": measurement,
        "decision": decision,
    }


def _gate_error(paths: dict[str, Path]) -> str:
    with pytest.raises(PilotGateError) as caught:
        _ = validate_gate(GatePaths(**paths, cost_input=None, cost_source=None))
    return caught.value.code


@pytest.mark.parametrize(
    ("artifact", "mutation", "error_code"),
    [
        ("decision", _invalid_budget, "decision_invalid"),
        ("decision", _unselected, "decision_invalid"),
        ("calibration", _short_measurement, "calibration_invalid"),
        ("calibration", _timeout_spike, "calibration_timeout_spike"),
        ("calibration", _group_drift, "calibration_invalid"),
        ("calibration", _stale_readiness, "readiness_checksum_mismatch"),
        ("calibration", _stale_baseline, "baseline_checksum_mismatch"),
        ("decision", _stale_measurement, "measurement_checksum_mismatch"),
    ],
)
def test_gate_rejects_untrusted_artifact_before_allocation(
    tmp_path: Path,
    artifact: str,
    mutation: Callable[[dict[str, JsonValue]], None],
    error_code: str,
) -> None:
    # Given: a complete chain with one malformed or stale boundary field.
    paths = _artifacts(tmp_path)
    target = paths[artifact]
    value = _JSON_OBJECT.validate_json(target.read_bytes())
    mutation(value)
    _ = target.write_text(json.dumps(value), encoding="utf-8")

    # When: the run gate validates the chain.
    code = _gate_error(paths)

    # Then: it fails typed before allocation or trainer construction.
    assert code == error_code


def test_gate_requires_an_explicit_decision_before_allocation(tmp_path: Path) -> None:
    # Given: a complete measured chain without an operator selection.
    paths = _artifacts(tmp_path)
    paths["decision"] = tmp_path / "missing-decision.json"

    # When: the run gate validates the chain.
    code = _gate_error(paths)

    # Then: absence is distinguished from malformed content before allocation.
    assert code == "decision_missing"
