from __future__ import annotations

import random
from statistics import fmean, median
from typing import ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

_ROLLOUTS_PER_FULL_STEP: Final = 256
_ROLLOUTS_PER_PILOT_STEP: Final = 64
_G4_EVALUATION_ROLLOUTS: Final = 1260
_G8_EVALUATION_ROLLOUTS: Final = 2520
_CHECKPOINT_CADENCE: Final = 20

type PhaseName = Literal[
    "baseline_g8",
    "pilot_g8",
    "calibration_warmup_g32",
    "calibration_measured_g32",
    "training_g32",
    "checkpoint_evaluation_g4",
    "final_evaluation_g8",
    "production_shadow_g8",
    "model_load_switch",
]


class CostModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class CostInputs(CostModel):
    schema_version: Literal["secllm-cost-input.v1"] = "secllm-cost-input.v1"
    model_id: Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"]
    pilot_steps: int = Field(ge=20, le=40)
    baseline_elapsed_seconds: float = Field(ge=0)
    pilot_elapsed_seconds: float = Field(ge=0)
    warmup_elapsed_seconds: float = Field(ge=0)
    measured_step_seconds: tuple[float, ...] = Field(min_length=10, max_length=10)
    checkpoint_evaluation_seconds: float = Field(gt=0)
    final_evaluation_seconds: float = Field(gt=0)
    production_shadow_seconds: float = Field(gt=0)
    model_load_switch_seconds: float = Field(ge=0)
    successful_calibration_trajectories: int = Field(ge=0, le=2560)
    calibration_timeouts: int = Field(ge=0, le=2560)
    generated_calibration_tokens: int = Field(ge=0)
    gpu_count: Literal[2]

    @model_validator(mode="after")
    def finite_positive_measurements(self) -> Self:
        if any(value <= 0 for value in self.measured_step_seconds):
            error_type = "cost_input_invalid"
            raise PydanticCustomError(error_type, "measured_step_time")
        return self


class CostPhase(CostModel):
    name: PhaseName
    occurrences: int = Field(ge=1)
    rollout_count: int = Field(ge=0)
    gpu_count: Literal[2]
    p50_elapsed_seconds: float = Field(ge=0)
    upper_elapsed_seconds: float = Field(ge=0)
    p50_gpu_hours: float = Field(ge=0)
    upper_gpu_hours: float = Field(ge=0)


class CostProjection(CostModel):
    max_steps: Literal[218, 300, 394]
    groups_per_step: Literal[32] = 32
    checkpoint_evaluations: int
    phases: tuple[CostPhase, ...]
    total_rollouts: int
    p50_elapsed_seconds: float
    upper_elapsed_seconds: float
    p50_gpu_hours: float
    upper_gpu_hours: float


class CostReport(CostModel):
    schema_version: Literal["secllm-cost-report.v1"] = "secllm-cost-report.v1"
    model_id: Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"]
    gpu_count: Literal[2]
    warmup_steps: Literal[1] = 1
    measured_steps: Literal[10] = 10
    step_time_p50_seconds: float
    bootstrap_upper_mean_step_seconds: float
    timeout_rate: float
    successful_trajectories_per_second: float
    generated_tokens_per_second: float
    cost_input_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    fixed_timing_receipt_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    projections: tuple[CostProjection, CostProjection]

    @model_validator(mode="after")
    def require_both_approved_projections(self) -> Self:
        budgets = tuple(projection.max_steps for projection in self.projections)
        if budgets != (218, 300):
            error_type = "cost_report_invalid"
            raise PydanticCustomError(error_type, "projection_budgets")
        return self


def build_cost_report(
    inputs: CostInputs,
    *,
    cost_input_sha256: str | None = None,
    fixed_timing_receipt_sha256: str | None = None,
) -> CostReport:
    measured_elapsed = sum(inputs.measured_step_seconds)
    step_p50 = median(inputs.measured_step_seconds)
    step_upper = _bootstrap_upper_mean(inputs.measured_step_seconds)
    projections = (
        _projection(inputs, 218, step_p50, step_upper),
        _projection(inputs, 300, step_p50, step_upper),
    )
    return CostReport(
        model_id=inputs.model_id,
        gpu_count=inputs.gpu_count,
        step_time_p50_seconds=step_p50,
        bootstrap_upper_mean_step_seconds=step_upper,
        timeout_rate=inputs.calibration_timeouts / (10 * _ROLLOUTS_PER_FULL_STEP),
        successful_trajectories_per_second=(
            inputs.successful_calibration_trajectories / measured_elapsed
        ),
        generated_tokens_per_second=(
            inputs.generated_calibration_tokens / measured_elapsed
        ),
        cost_input_sha256=cost_input_sha256,
        fixed_timing_receipt_sha256=fixed_timing_receipt_sha256,
        projections=projections,
    )


def _projection(
    inputs: CostInputs,
    max_steps: Literal[218, 300],
    step_p50: float,
    step_upper: float,
) -> CostProjection:
    checkpoint_count = max_steps // _CHECKPOINT_CADENCE
    phases = (
        _fixed_phase(
            "baseline_g8", _G8_EVALUATION_ROLLOUTS, inputs.baseline_elapsed_seconds
        ),
        _fixed_phase(
            "pilot_g8",
            inputs.pilot_steps * _ROLLOUTS_PER_PILOT_STEP,
            inputs.pilot_elapsed_seconds,
        ),
        _fixed_phase(
            "calibration_warmup_g32",
            _ROLLOUTS_PER_FULL_STEP,
            inputs.warmup_elapsed_seconds,
        ),
        _fixed_phase(
            "calibration_measured_g32",
            10 * _ROLLOUTS_PER_FULL_STEP,
            sum(inputs.measured_step_seconds),
        ),
        _variable_phase(
            "training_g32",
            max_steps * _ROLLOUTS_PER_FULL_STEP,
            1,
            max_steps * step_p50,
            max_steps * step_upper,
        ),
        _fixed_phase(
            "checkpoint_evaluation_g4",
            checkpoint_count * _G4_EVALUATION_ROLLOUTS,
            checkpoint_count * inputs.checkpoint_evaluation_seconds,
            checkpoint_count,
        ),
        _fixed_phase(
            "final_evaluation_g8",
            _G8_EVALUATION_ROLLOUTS,
            inputs.final_evaluation_seconds,
        ),
        _fixed_phase(
            "production_shadow_g8",
            _G8_EVALUATION_ROLLOUTS,
            inputs.production_shadow_seconds,
        ),
        _fixed_phase("model_load_switch", 0, inputs.model_load_switch_seconds),
    )
    p50_elapsed = sum(phase.p50_elapsed_seconds for phase in phases)
    upper_elapsed = sum(phase.upper_elapsed_seconds for phase in phases)
    return CostProjection(
        max_steps=max_steps,
        checkpoint_evaluations=checkpoint_count,
        phases=phases,
        total_rollouts=sum(phase.rollout_count for phase in phases),
        p50_elapsed_seconds=p50_elapsed,
        upper_elapsed_seconds=upper_elapsed,
        p50_gpu_hours=p50_elapsed * inputs.gpu_count / 3600,
        upper_gpu_hours=upper_elapsed * inputs.gpu_count / 3600,
    )


def _fixed_phase(
    name: PhaseName, rollouts: int, elapsed: float, occurrences: int = 1
) -> CostPhase:
    return _variable_phase(name, rollouts, occurrences, elapsed, elapsed)


def _variable_phase(
    name: PhaseName,
    rollouts: int,
    occurrences: int,
    p50_elapsed: float,
    upper_elapsed: float,
) -> CostPhase:
    return CostPhase(
        name=name,
        occurrences=occurrences,
        rollout_count=rollouts,
        gpu_count=2,
        p50_elapsed_seconds=p50_elapsed,
        upper_elapsed_seconds=upper_elapsed,
        p50_gpu_hours=p50_elapsed * 2 / 3600,
        upper_gpu_hours=upper_elapsed * 2 / 3600,
    )


def _bootstrap_upper_mean(values: tuple[float, ...]) -> float:
    generator = random.Random(42)
    estimates = sorted(
        fmean(values[generator.randrange(len(values))] for _ in values)
        for _ in range(1000)
    )
    return estimates[int(0.95 * (len(estimates) - 1))]
