from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
from typing import TYPE_CHECKING, ClassVar

import pytest
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from pathlib import Path

_MODEL_ID = "Qwen/Qwen3.5-9B"


class ErrorResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    allocation_started: bool
    error_code: str


def _decision(path: Path, *, steps: int = 218, stale: bool = False) -> Path:
    measurement = path.with_name("measurement.json")
    fixture = pathlib.Path(__file__).parent / "fixtures/cost_measurement.json"
    _ = measurement.write_bytes(fixture.read_bytes())
    payload = {
        "schema_version": "secllm-run-decision.v1",
        "calibration_status": "validated",
        "model_id": _MODEL_ID,
        "measurement_sha256": hashlib.sha256(measurement.read_bytes()).hexdigest(),
        "selected_max_steps": steps,
        "groups_per_step": 32,
        "warmup_steps": 1,
        "measured_steps": 10,
        "rationale": "Measured cost fits the approved training window.",
        "author": "training-operator",
        "issued_at": "2026-09-03T00:00:00Z",
        "valid_until": "2026-09-03T00:00:01Z" if stale else "2099-01-01T00:00:00Z",
        "signer_id": "local-calibration-gate",
    }
    _ = path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    """Drive the public ``run`` command; these checks fail before the gate chain."""
    decision = pathlib.Path(args[args.index("--decision") + 1])
    arguments = (
        "run",
        *args,
        "--measurement",
        str(decision.with_name("measurement.json")),
        "--stop-after",
        "1",
    )
    return subprocess.run(
        [sys.executable, "-m", "secllm_grpo.cli.cli", *arguments],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ({"per_device_batch_size": 2}, "batch_too_small"),
        ({"gradient_accumulation_steps": 15}, "preset_matrix_invalid"),
        ({"steps_per_generation": 2}, "preset_matrix_invalid"),
        ({"groups_per_step": 31}, "window_invalid"),
        ({"model_id": "unlisted/model"}, "model_invalid"),
        ({"reference_mode": "second_checkpoint"}, "reference_invalid"),
    ],
)
def test_config_override_fails_typed_before_allocation(
    tmp_path: Path, mutation: dict[str, str | int], code: str
) -> None:
    # Given: an otherwise valid decision plus one forbidden config mutation.
    decision = _decision(tmp_path / "decision.json")
    override = tmp_path / "override.json"
    _ = override.write_text(json.dumps(mutation), encoding="utf-8")

    # When: the public boundary parses the override.
    result = _run(
        "--preset",
        "b16-full",
        "--decision",
        str(decision),
        "--override",
        str(override),
    )

    # Then: it exits typed and proves allocation never started.
    assert result.returncode == 2
    error = ErrorResponse.model_validate_json(result.stderr)
    assert error == ErrorResponse(allocation_started=False, error_code=code)


@pytest.mark.parametrize(
    ("kind", "code"),
    [("missing", "decision_missing"), ("stale", "decision_stale")],
)
def test_decision_failure_precedes_allocation(
    tmp_path: Path, kind: str, code: str
) -> None:
    # Given: either no artifact or an expired calibration artifact.
    path = tmp_path / "decision.json"
    if kind == "stale":
        _ = _decision(path, stale=True)

    # When: the public gate is invoked.
    result = _run("--preset", "b16-full", "--decision", str(path))

    # Then: it fails before model/GPU allocation.
    assert result.returncode == 2
    error = ErrorResponse.model_validate_json(result.stderr)
    assert error == ErrorResponse(allocation_started=False, error_code=code)


@pytest.mark.parametrize("steps", [219, 301])
def test_unlisted_decision_step_is_rejected(tmp_path: Path, steps: int) -> None:
    # Given: a calibration artifact selecting a forbidden budget.
    decision = _decision(tmp_path / "decision.json", steps=steps)

    # When: the gate parses it.
    result = _run("--preset", "b16-full", "--decision", str(decision))

    # Then: the decision is rejected without allocation.
    assert result.returncode == 2
    assert (
        ErrorResponse.model_validate_json(result.stderr).error_code
        == "decision_invalid"
    )


