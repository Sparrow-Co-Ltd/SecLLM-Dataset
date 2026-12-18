from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

import pytest

from secllm_grpo.training.config import (
    ModelId,
    PresetName,
    RunDecision,
    build_config,
    load_model_preset,
)


def _decision(model_id: ModelId, steps: Literal[218, 300, 394]) -> RunDecision:
    return RunDecision.model_validate(
        {
            "schema_version": "secllm-run-decision.v1",
            "calibration_status": "validated",
            "model_id": model_id,
            "measurement_sha256": "b" * 64,
            "selected_max_steps": steps,
            "groups_per_step": 32,
            "warmup_steps": 1,
            "measured_steps": 10,
            "rationale": "Measured cost fits the approved training window.",
            "author": "training-operator",
            "issued_at": datetime(2026, 9, 3, tzinfo=UTC),
            "valid_until": datetime(2099, 1, 1, tzinfo=UTC),
            "signer_id": "local-calibration-gate",
        }
    )


@pytest.mark.parametrize(
    "case",
    [
        ("b16-full", 16, 16, 16, 32, 256),
        ("b16-pilot", 16, 4, 4, 8, 64),
        ("b8-full", 8, 32, 32, 32, 256),
        ("b8-pilot", 8, 8, 8, 8, 64),
        ("b4-full", 4, 64, 64, 32, 256),
        ("b4-pilot", 4, 16, 16, 8, 64),
    ],
)
def test_approved_matrix_preserves_all_frozen_contracts(
    case: tuple[PresetName, int, int, int, int, int],
) -> None:
    # Given: the 218-step validated Qwen3.5 decision.
    preset, batch, accumulation, spg, groups, rows = case
    decision = _decision("Qwen/Qwen3.5-9B", 218)

    # When: the named preset is built from its model YAML.
    config = build_config(preset, decision)

    # Then: batch arithmetic and frozen training contracts are exact.
    assert (
        config.per_device_batch_size,
        config.gradient_accumulation_steps,
        config.steps_per_generation,
        config.groups_per_step,
        config.rows_per_step,
    ) == (batch, accumulation, spg, groups, rows)
    assert config.fresh_lora is True
    assert config.loss_type == "dapo"
    assert config.beta == 0.005
    assert config.sync_ref_model is False
    assert config.reference_mode == "adapter_disabled_base"
    assert config.gradient_checkpointing is True
    assert config.auto_find_batch_size is False
    assert config.save_steps == 20
    assert config.max_steps == 218


def test_qwen38_yaml_accepts_only_validated_300_step_decision() -> None:
    # Given: the independently named Qwen3.8 model preset and 300-step decision.
    model = load_model_preset("Qwen/Qwen3.8-27B")
    decision = _decision(model.model_id, 300)

    # When: its full B8 configuration is built.
    config = build_config("b8-full", decision)

    # Then: model provenance stays independent and the cap is exact.
    assert config.model_id == "Qwen/Qwen3.8-27B"
    assert config.sampling_profile == "train_explore_qwen38"
    assert config.max_steps == 300


def test_qwen35_yaml_accepts_the_one_epoch_394_step_decision() -> None:
    # Given: the 394-step decision (one epoch of the 12,614-row integrated corpus
    # at 32 examples per step) against the Qwen3.5 preset whose cap was raised.
    model = load_model_preset("Qwen/Qwen3.5-9B")
    assert model.maximum_step_cap == 394
    decision = _decision(model.model_id, 394)

    # When: the full B4 configuration is built.
    config = build_config("b4-full", decision)

    # Then: the budget is carried through unchanged.
    assert config.max_steps == 394


@pytest.mark.parametrize(
    ("preset", "rows"),
    [("b16-full", 256), ("b8-full", 256), ("b4-full", 256), ("b16-pilot", 64)],
)
def test_one_generation_batch_covers_exactly_one_optimizer_step(
    preset: PresetName, rows: int
) -> None:
    # Given: the TRL 1.12.0 rule generation_batch_size = batch * processes * spg.
    config = build_config(preset, _decision("Qwen/Qwen3.5-9B", 218))

    # When: the single-process generation batch is derived from the preset.
    generation_batch_size = config.per_device_batch_size * config.steps_per_generation

    # Then: it equals one optimizer step and splits into whole G=8 groups.
    assert generation_batch_size == rows
    assert (
        config.per_device_batch_size * config.gradient_accumulation_steps
        == config.rows_per_step
    )
    assert generation_batch_size % config.num_generations == 0
    assert generation_batch_size // config.num_generations == config.groups_per_step
