from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from secllm_grpo.cli.cli import main as trainer_main
from secllm_grpo.training.cost_sources import (
    MeasuredTiming,
    build_fixed_timing_receipt,
)
from tests.full_chain_fixture import run_with_chain

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_public_full_run_requires_entire_chain_before_trainer_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    constructed = False

    def forbidden(*_args: object, **_kwargs: object) -> None:
        nonlocal constructed
        constructed = True

    monkeypatch.setattr(
        "secllm_grpo.training.live_run.run_live_training", forbidden
    )
    decision = tmp_path / "decision.json"
    measurement = tmp_path / "measurement.json"
    _ = decision.write_text("{}", encoding="utf-8")
    _ = measurement.write_text("{}", encoding="utf-8")
    exit_code = trainer_main(
        (
            "run",
            "--preset",
            "b16-full",
            "--decision",
            str(decision),
            "--measurement",
            str(measurement),
            "--stop-after",
            "1",
        )
    )
    assert exit_code == 2
    assert constructed is False


def test_public_full_run_rejects_stale_readiness_before_allocation(
    tmp_path: Path,
) -> None:
    measurement = tmp_path / "measurement.json"
    _ = measurement.write_text("{}", encoding="utf-8")
    decision = tmp_path / "decision.json"
    _ = decision.write_text(
        json.dumps(
            {
                "schema_version": "secllm-run-decision.v1",
                "calibration_status": "validated",
                "model_id": "Qwen/Qwen3.5-9B",
                "measurement_sha256": _sha(measurement),
                "selected_max_steps": 218,
                "groups_per_step": 32,
                "warmup_steps": 1,
                "measured_steps": 10,
                "rationale": "Validated bounded test chain.",
                "author": "test-operator",
                "issued_at": "2026-09-04T00:00:00Z",
                "valid_until": "2099-01-01T00:00:00Z",
                "signer_id": "test-gate",
            }
        ),
        encoding="utf-8",
    )
    result = run_with_chain(
        (
            "run",
            "--preset",
            "b16-full",
            "--decision",
            str(decision),
            "--measurement",
            str(measurement),
            "--stop-after",
            "1",
        ),
        stale_readiness=True,
    )
    assert result.returncode == 2
    assert json.loads(result.stderr) == {
        "allocation_started": False,
        "error_code": "readiness_checksum_mismatch",
    }


def test_fixed_cost_source_reconstructs_all_non_live_timings(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    _ = baseline.write_text(
        json.dumps(
            {
                "g8": {
                    "trajectory_count": 2520,
                    "wall_clock": {"mean": 2.0, "p99": 7.0},
                },
                "g4": {
                    "trajectory_count": 1260,
                    "wall_clock": {"mean": 3.0, "p99": 8.0},
                },
            }
        ),
        encoding="utf-8",
    )
    receipt = build_fixed_timing_receipt(
        baseline,
        timing=MeasuredTiming(
            session_wall_clock_seconds=2400.0, concurrency=4, model_load_seconds=130.0
        ),
    )
    # Every phase scales from the one session that was actually observed; the old
    # per-trajectory-mean product assumed serial rollouts and overstated the cost.
    assert receipt.baseline_sha256 == _sha(baseline)
    assert receipt.baseline_elapsed_seconds == 2400.0
    assert receipt.checkpoint_evaluation_seconds == 1200.0
    assert receipt.final_evaluation_seconds == 2400.0
    assert receipt.production_shadow_seconds == 2400.0
    assert receipt.model_load_switch_seconds == 130.0
