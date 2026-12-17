from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import JsonValue, TypeAdapter

from secllm_grpo.training.cost_sources import (
    MeasuredTiming,
    build_fixed_timing_receipt,
)
from secllm_grpo.training.costing import CostInputs, build_cost_report

type JsonObject = dict[str, JsonValue]
_JSON_OBJECT = TypeAdapter[JsonObject](JsonObject)


def run_with_chain(
    arguments: tuple[str, ...], *, stale_readiness: bool = False
) -> subprocess.CompletedProcess[str]:
    decision_index = arguments.index("--decision") + 1
    source_decision = Path(arguments[decision_index])
    with tempfile.TemporaryDirectory(prefix="secllm-full-chain-") as directory:
        root = Path(directory)
        paths = _artifacts(root, source_decision)
        if stale_readiness:
            _ = paths["readiness"].write_text("stale", encoding="utf-8")
        rewritten = list(arguments)
        rewritten[decision_index] = str(paths["decision"])
        if "--measurement" in rewritten:
            measurement_index = rewritten.index("--measurement") + 1
            rewritten[measurement_index] = str(paths["measurement"])
        else:
            rewritten.extend(("--measurement", str(paths["measurement"])))
        for name in (
            "readiness",
            "baseline",
            "pilot",
            "calibration",
            "cost-input",
            "cost-source",
        ):
            rewritten.extend((f"--{name}", str(paths[name])))
        return subprocess.run(
            [sys.executable, "-m", "secllm_grpo.cli.cli", *rewritten],
            check=False,
            capture_output=True,
            text=True,
        )


def _write(path: Path, payload: object) -> Path:
    _ = path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifacts(root: Path, source_decision: Path) -> dict[str, Path]:
    baseline = _write(
        root / "baseline.json",
        {
            "g8": {"trajectory_count": 1, "wall_clock": {"mean": 20.0, "p99": 40.0}},
            "g4": {"trajectory_count": 1, "wall_clock": {"mean": 5.0, "p99": 8.0}},
        },
    )
    readiness = _write(root / "readiness.json", {"training_ready": True})
    pilot = _write(
        root / "pilot.json",
        {
            "schema_version": "secllm-live-pilot.v1",
            "model_id": "Qwen/Qwen3.5-9B",
            "readiness_sha256": _sha(readiness),
            "baseline_sha256": _sha(baseline),
            "optimizer_steps": 20,
            "groups_per_step": 8,
            "trajectories_per_step": 64,
            "finite_metrics": True,
            "policy_sync_current": True,
            "reward_variance": True,
            "elapsed_seconds": 200.0,
        },
    )
    calibration_payload = {
        "schema_version": "secllm-live-calibration.v1",
        "model_id": "Qwen/Qwen3.5-9B",
        "readiness_sha256": _sha(readiness),
        "baseline_sha256": _sha(baseline),
        "pilot_sha256": _sha(pilot),
        "groups_per_step": 32,
        "trajectories_per_step": 256,
        "warmup_steps": 1,
        "warmup_excluded": True,
        "warmup_elapsed_seconds": 10.0,
        "measured_step_seconds": [1.0] * 10,
        "successful_trajectories": 2500,
        "timeouts": 10,
        "generated_tokens": 100000,
        "finite_metrics": True,
        "policy_sync_current": True,
        "reward_variance": True,
    }
    calibration = _write(root / "calibration.json", calibration_payload)
    fixed = build_fixed_timing_receipt(
        baseline,
        timing=MeasuredTiming(
            session_wall_clock_seconds=20.0, concurrency=4, model_load_seconds=40.0
        ),
    )
    cost_source = root / "cost-source.json"
    _ = cost_source.write_text(fixed.model_dump_json(), encoding="utf-8")
    inputs = CostInputs(
        model_id="Qwen/Qwen3.5-9B",
        pilot_steps=20,
        baseline_elapsed_seconds=20.0,
        pilot_elapsed_seconds=200.0,
        warmup_elapsed_seconds=10.0,
        measured_step_seconds=(1.0,) * 10,
        checkpoint_evaluation_seconds=20.0,
        final_evaluation_seconds=20.0,
        production_shadow_seconds=20.0,
        model_load_switch_seconds=40.0,
        successful_calibration_trajectories=2500,
        calibration_timeouts=10,
        generated_calibration_tokens=100000,
        gpu_count=2,
    )
    cost_input = root / "cost-input.json"
    _ = cost_input.write_text(inputs.model_dump_json(), encoding="utf-8")
    report = build_cost_report(
        inputs,
        cost_input_sha256=_sha(cost_input),
        fixed_timing_receipt_sha256=_sha(cost_source),
    )
    measurement = root / "measurement.json"
    _ = measurement.write_text(report.model_dump_json(), encoding="utf-8")
    decision_payload = _JSON_OBJECT.validate_json(source_decision.read_bytes())
    decision_payload["measurement_sha256"] = _sha(measurement)
    decision = _write(root / "decision.json", decision_payload)
    return {
        "readiness": readiness,
        "baseline": baseline,
        "pilot": pilot,
        "calibration": calibration,
        "measurement": measurement,
        "decision": decision,
        "cost-input": cost_input,
        "cost-source": cost_source,
    }
