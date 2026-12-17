from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import (
    ClassVar,
    Final,
    Literal,
    LiteralString,
    NoReturn,
    Self,
    final,
    override,
)

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from secllm_grpo.training.artifacts import RunDecision
from secllm_grpo.training.costing import CostReport

__all__ = ("RunDecision",)

type ModelId = Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"]
type PresetName = Literal[
    "b16-full",
    "b16-pilot",
    "b8-full",
    "b8-pilot",
    "b4-full",
    "b4-pilot",
]

_CONFIG_DIR = Path(__file__).parents[3] / "configs"
_MINIMUM_BATCH: Final = 4


@final
class TrainerConfigError(ValueError):
    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain a stable redacted configuration rejection code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"trainer configuration rejected ({self.code})"


class BoundaryModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class ModelPreset(BoundaryModel):
    schema_version: Literal["secllm-model-preset.v1"]
    model_id: ModelId
    model_revision: str = Field(min_length=7)
    sampling_profile: Literal["train_explore_qwen35", "train_explore_qwen38"]
    fresh_lora: Literal[True]
    lora_rank: Literal[32]
    lora_alpha: Literal[64]
    loss_type: Literal["dapo"]
    beta: float = Field(ge=0.005, le=0.005)
    scale_rewards: Literal["none"]
    reference_mode: Literal["adapter_disabled_base"]
    sync_ref_model: Literal[False]
    gradient_checkpointing: Literal[True]
    auto_find_batch_size: Literal[False]
    save_steps: Literal[20]
    maximum_step_cap: Literal[300, 394]


class ConfigOverride(BoundaryModel):
    per_device_batch_size: int | None = None
    gradient_accumulation_steps: int | None = None
    steps_per_generation: int | None = None
    groups_per_step: int | None = None
    model_id: str | None = None
    reference_mode: str | None = None
    # Contract amendments: only with a written rationale, only within the ranges
    # TrainerConfig accepts, and only on the operator's explicit instruction.
    beta: float | None = None
    learning_rate: float | None = None
    amendment: str | None = Field(default=None, min_length=8, max_length=256)


_DEFAULT_BETA: Final = 0.005
_DEFAULT_LR: Final = 1e-5


class TrainerConfig(BoundaryModel):
    schema_version: Literal["secllm-grpo-config.v1"] = "secllm-grpo-config.v1"
    preset: PresetName
    model_id: ModelId
    model_revision: str = Field(min_length=7)
    sampling_profile: Literal["train_explore_qwen35", "train_explore_qwen38"]
    per_device_batch_size: int
    gradient_accumulation_steps: int
    steps_per_generation: int
    groups_per_step: int
    rows_per_step: int
    num_generations: Literal[8] = 8
    fresh_lora: Literal[True] = True
    lora_rank: Literal[32] = 32
    lora_alpha: Literal[64] = 64
    loss_type: Literal["dapo"] = "dapo"
    beta: float = Field(default=0.005, ge=0.005, le=0.1)
    learning_rate: float = Field(default=1e-5, ge=1e-6, le=1e-5)
    amendment: str | None = None
    scale_rewards: Literal["none"] = "none"
    reference_mode: Literal["adapter_disabled_base"] = "adapter_disabled_base"
    sync_ref_model: Literal[False] = False
    full_reference_allocations: Literal[0] = 0
    gradient_checkpointing: Literal[True] = True
    auto_find_batch_size: Literal[False] = False
    save_steps: Literal[20] = 20
    max_steps: Literal[218, 300, 394]

    @model_validator(mode="after")
    def validate_matrix(self) -> Self:
        if self.per_device_batch_size < _MINIMUM_BATCH:
            _reject_schema("batch_too_small", "batch_below_four")
        amended = self.beta != _DEFAULT_BETA or self.learning_rate != _DEFAULT_LR
        if amended and not self.amendment:
            _reject_schema("amendment_required", "contract_change_without_rationale")
        full = self.preset.endswith("-full")
        expected_groups = 32 if full else 8
        expected_rows = 256 if full else 64
        # TRL 1.12.0 derives generation_batch_size as
        # per_device_train_batch_size * num_processes * steps_per_generation, and its
        # RepeatSampler emits contiguous num_generations duplicates. One optimizer step
        # therefore covers rows_per_step only when steps_per_generation equals
        # gradient_accumulation_steps.
        matrix = {
            (16, True): (16, 16),
            (16, False): (4, 4),
            (8, True): (32, 32),
            (8, False): (8, 8),
            (4, True): (64, 64),
            (4, False): (16, 16),
        }
        expected = matrix.get((self.per_device_batch_size, full))
        if expected is None or expected != (
            self.gradient_accumulation_steps,
            self.steps_per_generation,
        ):
            _reject_schema("preset_matrix_invalid", "batch_matrix")
        if (
            self.groups_per_step != expected_groups
            or self.rows_per_step != expected_rows
        ):
            _reject_schema("window_invalid", "window_cardinality")
        return self

    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ValidatedRun:
    config: TrainerConfig
    decision: RunDecision
    decision_sha256: str


def _reject_schema(code: LiteralString, detail: LiteralString) -> NoReturn:
    raise PydanticCustomError(code, detail)


def load_decision(path: Path, *, now: datetime | None = None) -> RunDecision:
    if not path.is_file():
        code = "decision_missing"
        raise TrainerConfigError(code)
    try:
        raw = path.read_bytes()
        decision = RunDecision.model_validate_json(raw)
    except (OSError, ValidationError) as error:
        code = "decision_invalid"
        raise TrainerConfigError(code) from error
    current = datetime.now(UTC) if now is None else now
    if decision.valid_until <= current:
        code = "decision_stale"
        raise TrainerConfigError(code)
    return decision


def load_model_preset(model_id: ModelId) -> ModelPreset:
    filename = "qwen35.yaml" if model_id == "Qwen/Qwen3.5-9B" else "qwen38.yaml"
    try:
        return ModelPreset.model_validate_json((_CONFIG_DIR / filename).read_bytes())
    except (OSError, ValidationError) as error:
        code = "model_preset_invalid"
        raise TrainerConfigError(code) from error


def build_config(
    preset: PresetName,
    decision: RunDecision,
    override: ConfigOverride | None = None,
) -> TrainerConfig:
    model = load_model_preset(decision.model_id)
    batch = int(preset.split("-", maxsplit=1)[0][1:])
    full = preset.endswith("-full")
    accumulation = {16: (16, 4), 8: (32, 8), 4: (64, 16)}[batch][0 if full else 1]
    values: dict[str, str | int | float | bool] = {
        "preset": preset,
        "model_id": model.model_id,
        "model_revision": model.model_revision,
        "sampling_profile": model.sampling_profile,
        "per_device_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "steps_per_generation": accumulation,
        "groups_per_step": 32 if full else 8,
        "rows_per_step": 256 if full else 64,
        "max_steps": decision.selected_max_steps,
        "fresh_lora": model.fresh_lora,
        "lora_rank": model.lora_rank,
        "lora_alpha": model.lora_alpha,
        "loss_type": model.loss_type,
        "beta": model.beta,
        "scale_rewards": model.scale_rewards,
        "reference_mode": model.reference_mode,
        "sync_ref_model": model.sync_ref_model,
        "gradient_checkpointing": model.gradient_checkpointing,
        "auto_find_batch_size": model.auto_find_batch_size,
        "save_steps": model.save_steps,
    }
    if override is not None:
        values.update(override.model_dump(exclude_none=True))
    try:
        config = TrainerConfig.model_validate(values)
    except ValidationError as error:
        detail = error.errors()[0]
        locations = detail.get("loc", ())
        field = locations[0] if locations else ""
        code = str(detail["type"])
        if field == "model_id":
            code = "model_invalid"
        elif field == "reference_mode":
            code = "reference_invalid"
        raise TrainerConfigError(code) from error
    if config.model_id != decision.model_id:
        code = "decision_model_mismatch"
        raise TrainerConfigError(code)
    return config


def validate_run(
    preset: PresetName,
    decision_path: Path,
    override: ConfigOverride | None = None,
    measurement_path: Path | None = None,
) -> ValidatedRun:
    raw = decision_path.read_bytes() if decision_path.is_file() else b""
    decision = load_decision(decision_path)
    if measurement_path is not None:
        if not measurement_path.is_file():
            code = "measurement_missing"
            raise TrainerConfigError(code)
        try:
            measurement_bytes = measurement_path.read_bytes()
            measurement_sha256 = hashlib.sha256(measurement_bytes).hexdigest()
        except OSError as error:
            code = "measurement_invalid"
            raise TrainerConfigError(code) from error
        if measurement_sha256 != decision.measurement_sha256:
            code = "measurement_checksum_mismatch"
            raise TrainerConfigError(code)
        try:
            measurement = CostReport.model_validate_json(measurement_bytes)
        except ValidationError as error:
            code = "measurement_invalid"
            raise TrainerConfigError(code) from error
        if measurement.model_id != decision.model_id:
            code = "measurement_model_mismatch"
            raise TrainerConfigError(code)
    return ValidatedRun(
        config=build_config(preset, decision, override),
        decision=decision,
        decision_sha256=hashlib.sha256(raw).hexdigest(),
    )
