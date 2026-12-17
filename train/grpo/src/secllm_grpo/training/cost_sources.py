from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from pathlib import Path

    from secllm_grpo.training.costing import CostInputs


class WallClock(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    mean: float = Field(gt=0)
    p99: float = Field(gt=0)


class GroupTiming(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    trajectory_count: int = Field(gt=0)
    wall_clock: WallClock


class BaselineTiming(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    g8: GroupTiming
    g4: GroupTiming


class MeasuredTiming(BaseModel):
    """What the operator actually observed while producing the base cohort."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )
    session_wall_clock_seconds: float = Field(gt=0)
    concurrency: int = Field(gt=0)
    model_load_seconds: float = Field(gt=0)


class FixedTimingReceipt(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )
    schema_version: Literal["secllm-fixed-cost-source.v1"] = (
        "secllm-fixed-cost-source.v1"
    )
    baseline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    derivation: Literal["measured_session_wall_clock_and_throughput"] = (
        "measured_session_wall_clock_and_throughput"
    )
    concurrency: int = Field(gt=0)
    baseline_elapsed_seconds: float = Field(gt=0)
    checkpoint_evaluation_seconds: float = Field(gt=0)
    final_evaluation_seconds: float = Field(gt=0)
    production_shadow_seconds: float = Field(gt=0)
    model_load_switch_seconds: float = Field(gt=0)


def build_fixed_timing_receipt(
    path: Path, *, timing: MeasuredTiming
) -> FixedTimingReceipt:
    """Project every evaluation phase from one measured concurrent session.

    Multiplying a per-trajectory mean by the cohort size assumes the rollouts run one
    after another. They do not: the cohort is generated at a fixed concurrency, so the
    serial product overstates the real cost by roughly that factor. Every phase here is
    scaled from the session that was actually observed, at the concurrency it used.
    """
    baseline = BaselineTiming.model_validate_json(path.read_bytes())
    per_trajectory = timing.session_wall_clock_seconds / baseline.g8.trajectory_count
    g4_seconds = per_trajectory * baseline.g4.trajectory_count
    return FixedTimingReceipt(
        baseline_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        concurrency=timing.concurrency,
        baseline_elapsed_seconds=timing.session_wall_clock_seconds,
        checkpoint_evaluation_seconds=g4_seconds,
        final_evaluation_seconds=timing.session_wall_clock_seconds,
        production_shadow_seconds=timing.session_wall_clock_seconds,
        model_load_switch_seconds=timing.model_load_seconds,
    )


def validate_fixed_timing_inputs(
    inputs: CostInputs, receipt: FixedTimingReceipt, baseline_path: Path
) -> None:
    actual_sha256 = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    if actual_sha256 != receipt.baseline_sha256:
        code = "fixed_source_baseline_mismatch"
        raise ValueError(code)
    reconstructed = build_fixed_timing_receipt(
        baseline_path,
        timing=MeasuredTiming(
            session_wall_clock_seconds=receipt.baseline_elapsed_seconds,
            concurrency=receipt.concurrency,
            model_load_seconds=receipt.model_load_switch_seconds,
        ),
    )
    if reconstructed != receipt:
        code = "fixed_source_derivation_mismatch"
        raise ValueError(code)
    values = (
        inputs.baseline_elapsed_seconds,
        inputs.checkpoint_evaluation_seconds,
        inputs.final_evaluation_seconds,
        inputs.production_shadow_seconds,
        inputs.model_load_switch_seconds,
    )
    expected = (
        receipt.baseline_elapsed_seconds,
        receipt.checkpoint_evaluation_seconds,
        receipt.final_evaluation_seconds,
        receipt.production_shadow_seconds,
        receipt.model_load_switch_seconds,
    )
    if values != expected:
        code = "fixed_source_value_mismatch"
        raise ValueError(code)
