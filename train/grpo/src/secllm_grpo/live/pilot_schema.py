from __future__ import annotations

import math
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError


class PilotBoundaryModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class PilotReceipt(PilotBoundaryModel):
    schema_version: Literal["secllm-live-pilot.v1"]
    model_id: Literal["Qwen/Qwen3.5-9B"]
    readiness_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    optimizer_steps: int = Field(ge=20, le=40)
    groups_per_step: Literal[8]
    trajectories_per_step: Literal[64]
    finite_metrics: Literal[True]
    policy_sync_current: Literal[True]
    reward_variance: Literal[True]
    elapsed_seconds: float = Field(gt=0)


class CalibrationReceipt(PilotBoundaryModel):
    schema_version: Literal["secllm-live-calibration.v1"]
    model_id: Literal["Qwen/Qwen3.5-9B"]
    readiness_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pilot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    groups_per_step: Literal[32]
    trajectories_per_step: Literal[256]
    warmup_steps: Literal[1]
    warmup_excluded: Literal[True]
    warmup_elapsed_seconds: float = Field(gt=0)
    measured_step_seconds: tuple[float, ...] = Field(min_length=10, max_length=10)
    successful_trajectories: int = Field(ge=0, le=2560)
    timeouts: int = Field(ge=0, le=2560)
    generated_tokens: int = Field(ge=0)
    finite_metrics: Literal[True]
    policy_sync_current: Literal[True]
    reward_variance: Literal[True]

    @model_validator(mode="after")
    def finite_durations(self) -> Self:
        if not all(
            math.isfinite(value) and value > 0 for value in self.measured_step_seconds
        ):
            error_type = "calibration_invalid"
            raise PydanticCustomError(error_type, "measured_step_seconds")
        return self

    @property
    def timeout_rate(self) -> float:
        return self.timeouts / (10 * self.trajectories_per_step)
