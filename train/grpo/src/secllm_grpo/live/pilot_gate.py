from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, final, override

from pydantic import BaseModel, ValidationError

from secllm_grpo.live.pilot_schema import CalibrationReceipt, PilotReceipt
from secllm_grpo.training.artifacts import RunDecision
from secllm_grpo.training.cost_sources import (
    FixedTimingReceipt,
    validate_fixed_timing_inputs,
)
from secllm_grpo.training.costing import CostInputs, CostReport

if TYPE_CHECKING:
    from pathlib import Path

_MAX_TIMEOUT_RATE = 0.01


@final
class PilotGateError(ValueError):
    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain one stable redacted gate rejection code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"pilot gate rejected ({self.code})"


@dataclass(frozen=True, slots=True)
class GatePaths:
    readiness: Path
    baseline: Path
    pilot: Path
    calibration: Path
    measurement: Path
    decision: Path
    cost_input: Path | None = None
    cost_source: Path | None = None


@dataclass(frozen=True, slots=True)
class GateResult:
    selected_max_steps: int
    decision_sha256: str
    measurement_sha256: str


def sha256_path(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        msg = "artifact_missing"
        raise PilotGateError(msg) from error


def _parse[T: BaseModel](path: Path, model: type[T], code: str) -> T:
    try:
        return model.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise PilotGateError(code) from error


def validate_gate(paths: GatePaths) -> GateResult:  # noqa: C901, PLR0912, PLR0915
    pilot = _parse(paths.pilot, PilotReceipt, "pilot_invalid")
    calibration = _parse(
        paths.calibration,
        CalibrationReceipt,
        "calibration_invalid",
    )
    measurement = _parse(paths.measurement, CostReport, "measurement_invalid")
    if not paths.decision.is_file():
        msg = "decision_missing"
        raise PilotGateError(msg)
    decision = _parse(paths.decision, RunDecision, "decision_invalid")
    readiness_sha256 = sha256_path(paths.readiness)
    baseline_sha256 = sha256_path(paths.baseline)
    if (
        pilot.readiness_sha256 != readiness_sha256
        or calibration.readiness_sha256 != readiness_sha256
    ):
        msg = "readiness_checksum_mismatch"
        raise PilotGateError(msg)
    if (
        pilot.baseline_sha256 != baseline_sha256
        or calibration.baseline_sha256 != baseline_sha256
    ):
        msg = "baseline_checksum_mismatch"
        raise PilotGateError(msg)
    if calibration.pilot_sha256 != sha256_path(paths.pilot):
        msg = "pilot_checksum_mismatch"
        raise PilotGateError(msg)
    if calibration.timeout_rate > _MAX_TIMEOUT_RATE:
        msg = "calibration_timeout_spike"
        raise PilotGateError(msg)
    measurement_sha256 = sha256_path(paths.measurement)
    if decision.measurement_sha256 != measurement_sha256:
        msg = "measurement_checksum_mismatch"
        raise PilotGateError(msg)
    if (
        decision.model_id != calibration.model_id
        or measurement.model_id != calibration.model_id
    ):
        msg = "model_mismatch"
        raise PilotGateError(msg)
    expected_p50 = sorted(calibration.measured_step_seconds)[4:6]
    if not math.isclose(measurement.step_time_p50_seconds, sum(expected_p50) / 2):
        msg = "measurement_duration_mismatch"
        raise PilotGateError(msg)
    if not math.isclose(measurement.timeout_rate, calibration.timeout_rate):
        msg = "measurement_timeout_mismatch"
        raise PilotGateError(msg)
    if paths.cost_input is not None or paths.cost_source is not None:
        if paths.cost_input is None or paths.cost_source is None:
            msg = "cost_provenance_missing"
            raise PilotGateError(msg)
        inputs = _parse(paths.cost_input, CostInputs, "cost_input_invalid")
        fixed = _parse(paths.cost_source, FixedTimingReceipt, "cost_source_invalid")
        if measurement.cost_input_sha256 != sha256_path(paths.cost_input):
            msg = "cost_input_checksum_mismatch"
            raise PilotGateError(msg)
        if measurement.fixed_timing_receipt_sha256 != sha256_path(paths.cost_source):
            msg = "cost_source_checksum_mismatch"
            raise PilotGateError(msg)
        try:
            validate_fixed_timing_inputs(inputs, fixed, paths.baseline)
        except ValueError as error:
            raise PilotGateError(str(error)) from error
        if (
            inputs.model_id != pilot.model_id
            or inputs.pilot_steps != pilot.optimizer_steps
            or not math.isclose(inputs.pilot_elapsed_seconds, pilot.elapsed_seconds)
            or not math.isclose(
                inputs.warmup_elapsed_seconds, calibration.warmup_elapsed_seconds
            )
            or inputs.measured_step_seconds != calibration.measured_step_seconds
            or inputs.successful_calibration_trajectories
            != calibration.successful_trajectories
            or inputs.calibration_timeouts != calibration.timeouts
            or inputs.generated_calibration_tokens != calibration.generated_tokens
        ):
            msg = "cost_live_input_mismatch"
            raise PilotGateError(msg)
    return GateResult(
        selected_max_steps=decision.selected_max_steps,
        decision_sha256=sha256_path(paths.decision),
        measurement_sha256=measurement_sha256,
    )
