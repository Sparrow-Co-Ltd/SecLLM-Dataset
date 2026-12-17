from __future__ import annotations

import hashlib
from datetime import datetime  # noqa: TC003 - Pydantic resolves this runtime field.
from typing import (
    ClassVar,
    Literal,
    Self,
)

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from secllm_grpo.training.wandb_telemetry import (
    ArtifactSafetyError,
    WandbSafeLogger,
    wandb_payload,
)

__all__ = ("ArtifactSafetyError", "WandbSafeLogger", "wandb_payload")

type ArtifactStatus = Literal[
    "implementation_complete",
    "historical_compatibility_verified",
    "training_ready",
]


class ArtifactModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class ArtifactDescriptor(ArtifactModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_count: int = Field(ge=0)


class RunDecision(ArtifactModel):
    schema_version: Literal["secllm-run-decision.v1"]
    calibration_status: Literal["validated"]
    model_id: Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"]
    measurement_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_max_steps: Literal[218, 300, 394]
    groups_per_step: Literal[32]
    warmup_steps: Literal[1]
    measured_steps: Literal[10]
    rationale: str = Field(min_length=8, max_length=256)
    author: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    issued_at: datetime
    valid_until: datetime
    signer_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")

    @field_validator("rationale")
    @classmethod
    def reject_sensitive_rationale(cls, value: str) -> str:
        lowered = value.lower()
        if any(
            token in lowered
            for token in (
                "api_key",
                "api key",
                "sk-",
                "source code",
                "tool output",
                "reasoning trace",
            )
        ):
            error_type = "decision_rationale_invalid"
            raise PydanticCustomError(error_type, "sensitive_content")
        return value

    @model_validator(mode="after")
    def validate_time_window(self) -> Self:
        if self.issued_at.tzinfo is None or self.valid_until.tzinfo is None:
            error_type = "decision_time_invalid"
            raise PydanticCustomError(error_type, "timezone_required")
        if self.valid_until <= self.issued_at:
            error_type = "decision_time_invalid"
            raise PydanticCustomError(error_type, "window_inverted")
        return self


class RunManifest(ArtifactModel):
    schema_version: Literal["secllm-run-manifest.v1"] = "secllm-run-manifest.v1"
    immutable: Literal[True] = True
    run_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,95}$")
    model_id: Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"]
    status: ArtifactStatus
    created_at: datetime
    artifacts: tuple[ArtifactDescriptor, ...]

    @model_validator(mode="after")
    def unique_artifact_names(self) -> RunManifest:
        names = tuple(artifact.name for artifact in self.artifacts)
        if len(names) != len(set(names)):
            error_type = "manifest_invalid"
            raise PydanticCustomError(error_type, "duplicate_artifact")
        if self.created_at.tzinfo is None:
            error_type = "manifest_invalid"
            raise PydanticCustomError(error_type, "timezone_required")
        return self

    def checksum(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def checksum_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def descriptor(name: str, content: bytes) -> ArtifactDescriptor:
    return ArtifactDescriptor(
        name=name,
        sha256=checksum_bytes(content),
        byte_count=len(content),
    )
