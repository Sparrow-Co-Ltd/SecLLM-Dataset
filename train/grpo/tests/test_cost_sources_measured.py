from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from secllm_grpo.training.cost_sources import (
    MeasuredTiming,
    build_fixed_timing_receipt,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

_G8_COUNT = 2520
_G4_COUNT = 1260
_TRAJECTORY_MEAN = 12.94
_BASELINE: dict[str, JsonValue] = {
    "g8": {
        "trajectory_count": _G8_COUNT,
        "wall_clock": {"mean": _TRAJECTORY_MEAN, "p99": 41.0},
    },
    "g4": {
        "trajectory_count": _G4_COUNT,
        "wall_clock": {"mean": _TRAJECTORY_MEAN, "p99": 41.0},
    },
}
_SESSION_SECONDS = 2400.0


def _baseline(tmp_path: Path) -> Path:
    path = tmp_path / "baseline.json"
    _ = path.write_text(json.dumps(_BASELINE), encoding="utf-8")
    return path


def _timing() -> MeasuredTiming:
    return MeasuredTiming(
        session_wall_clock_seconds=_SESSION_SECONDS,
        concurrency=4,
        model_load_seconds=130.0,
    )


def test_phase_seconds_come_from_the_measured_session_not_a_serial_sum(
    tmp_path: Path,
) -> None:
    # Given: a cohort whose per-trajectory mean would imply a far longer serial run.
    serial = _TRAJECTORY_MEAN * _G8_COUNT

    # When: the timing receipt is derived from the measured session.
    receipt = build_fixed_timing_receipt(_baseline(tmp_path), timing=_timing())

    # Then: the baseline phase equals what actually elapsed, not the serial product.
    assert receipt.baseline_elapsed_seconds == _SESSION_SECONDS
    assert serial > 10 * _SESSION_SECONDS
    assert receipt.derivation == "measured_session_wall_clock_and_throughput"


def test_smaller_cohorts_scale_by_trajectory_count_at_the_same_concurrency(
    tmp_path: Path,
) -> None:
    # Given: the G4 monitoring cohort is half the size of the G8 cohort.
    receipt = build_fixed_timing_receipt(_baseline(tmp_path), timing=_timing())

    # Then: its projected time is half, and the equal-sized cohorts match exactly.
    assert receipt.checkpoint_evaluation_seconds == _SESSION_SECONDS / 2
    assert receipt.final_evaluation_seconds == _SESSION_SECONDS
    assert receipt.production_shadow_seconds == _SESSION_SECONDS
    assert receipt.model_load_switch_seconds == 130.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("session_wall_clock_seconds", 0.0),
        ("concurrency", 0),
        ("model_load_seconds", -1.0),
    ],
)
def test_unmeasured_timing_is_rejected(field: str, value: float) -> None:
    # Given/When/Then: a non-positive measurement cannot seed a projection.
    values = {
        "session_wall_clock_seconds": _SESSION_SECONDS,
        "concurrency": 4,
        "model_load_seconds": 130.0,
    }
    values[field] = value
    with pytest.raises(ValueError, match="validation error"):
        _ = MeasuredTiming.model_validate(values)
