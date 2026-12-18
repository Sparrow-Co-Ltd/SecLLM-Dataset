"""Command line for the cadenced checkpoint evaluations.

baseline  generate and persist the base model's G=4 cohort once (full set)
watch     evaluate every new checkpoint of a run as it appears: the monitor set
          every 20 steps, the full set every 100 steps and at ``--final-step``

With ``--judge-revision`` the passed trajectories are scored by the online judge
and every row carries the hybrid reward; patches are then always captured.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from secllm_judge.online import OnlineJudge
from secllm_judge.online_config import OnlineJudgeConfig

from secllm_grpo.evaluation.checkpoint_eval import (
    BASELINE_COHORT_DIR,
    COHORT_FILE,
    PATCHES_FILE,
    STOP_FILE,
    CheckpointEvaluationError,
    CohortSpec,
    EvaluationHashes,
    JudgeSpec,
    evaluate_checkpoint,
    evaluation_history,
    generate_cohort,
    generate_cohort_with_patches,
    load_cohort,
    monitor_report_of,
    pending_checkpoints,
    requests_of,
    save_cohort,
    save_patches,
)
from secllm_grpo.evaluation.checkpoint_judge import score_with_judge
from secllm_grpo.training.adapter_sync import VllmLoraSync
from secllm_grpo.training.wandb_telemetry import curve_payload, wandb_payload

if TYPE_CHECKING:
    from collections.abc import Sequence

    from secllm_grpo.evaluation.checkpoint_eval import CheckpointEvaluation
    from secllm_grpo.evaluation.evaluation_schema import EvaluationReport

_BASE_MODEL: Final = "Qwen/Qwen3.5-9B"
_POLL_SECONDS: Final = 120
# The pinned base snapshot in the default Hugging Face cache.
_DEFAULT_MODEL_PATH: Final = str(
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots"
    / "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)


class EvalArguments(argparse.Namespace):
    """Typed view of the parsed command line."""

    command: str = "watch"
    input: Path = Path()
    eval_root: Path = Path()
    base_url: str = "http://127.0.0.1:18095/v1"
    concurrency: int = 8
    wall_clock_seconds: float = 90.0
    run_dir: Path | None = None
    readiness: Path | None = None
    source_base_run_id: str = "qwen35-base-g4-r9"
    wandb_project: str | None = None
    wandb_run: str = "qwen35-9b-grpo-r9-eval"
    once: bool = False
    save_patches: bool = False
    final_step: int | None = None
    model_path: Path = Path(_DEFAULT_MODEL_PATH)
    monitor_input: Path | None = None
    judge_revision: str | None = None
    judge_model: str = "qwen3.8-27b"
    judge_cache: Path | None = None
    judge_concurrency: int = 4
    judge_timeout_seconds: float = 120.0
    judge_max_attempts: int = 2


def _progress(done: int, total: int) -> None:
    _ = sys.stderr.write(json.dumps({"completed": done, "expected": total}) + "\n")
    _ = sys.stderr.flush()


def _spec(arguments: EvalArguments) -> CohortSpec:
    return CohortSpec(
        input_path=arguments.input,
        base_url=arguments.base_url,
        concurrency=arguments.concurrency,
        wall_clock_seconds=arguments.wall_clock_seconds,
        save_patches=arguments.save_patches or arguments.judge_revision is not None,
    )


def _monitor_spec(arguments: EvalArguments) -> CohortSpec | None:
    if arguments.monitor_input is None:
        return None
    return CohortSpec(
        input_path=arguments.monitor_input,
        base_url=arguments.base_url,
        concurrency=arguments.concurrency,
        wall_clock_seconds=arguments.wall_clock_seconds,
        save_patches=arguments.save_patches or arguments.judge_revision is not None,
    )


def _judge(arguments: EvalArguments) -> JudgeSpec | None:
    """The online judge named on the command line, credentials from the environment."""
    if arguments.judge_revision is None:
        return None
    cache = arguments.judge_cache or arguments.eval_root / "judge-cache"
    config = OnlineJudgeConfig(
        model=arguments.judge_model,
        model_revision=arguments.judge_revision,
        cache_path=cache,
        concurrency=arguments.judge_concurrency,
        timeout_seconds=arguments.judge_timeout_seconds,
        max_attempts=arguments.judge_max_attempts,
    )
    return JudgeSpec(OnlineJudge(config), concurrency=arguments.judge_concurrency)


def _hashes(readiness: Path) -> EvaluationHashes:
    manifest = cast(
        "dict[str, object]", json.loads(readiness.read_text(encoding="utf-8"))
    )
    return EvaluationHashes.model_validate(
        {
            key: manifest[key]
            for key in (
                "model_sha256",
                "data_sha256",
                "runtime_sha256",
                "sampling_sha256",
            )
        }
    )


def _baseline(arguments: EvalArguments) -> int:
    eval_root = arguments.eval_root
    target = eval_root / BASELINE_COHORT_DIR / COHORT_FILE
    if target.is_file():
        _ = sys.stderr.write('{"error_code":"baseline_exists"}\n')
        return 2
    started = time.monotonic()
    spec = _spec(arguments)
    judge = _judge(arguments)
    if spec.save_patches:
        rows, patches = generate_cohort_with_patches(
            spec, served_model=_BASE_MODEL, progress=_progress
        )
        if judge is not None:
            rows = score_with_judge(
                rows,
                patches,
                requests_of(spec),
                judge.judge,
                concurrency=judge.concurrency,
            )
        if arguments.save_patches:
            _ = save_patches(target.parent / PATCHES_FILE, patches)
    else:
        rows = generate_cohort(spec, served_model=_BASE_MODEL, progress=_progress)
    digest = save_cohort(target, rows)
    passed = sum(row.passed for row in rows)
    languages: dict[str, int] = {}
    for row in rows:
        if row.language is not None:
            languages[row.language] = languages.get(row.language, 0) + 1
    hybrid = [row.reward_hybrid for row in rows if row.reward_hybrid is not None]
    _ = sys.stdout.write(
        json.dumps(
            {
                "rows": len(rows),
                "passed": passed,
                "languages": dict(sorted(languages.items())),
                "reward_hybrid_mean": (sum(hybrid) / len(hybrid) if hybrid else None),
                "cohort_sha256": digest,
                "elapsed_seconds": round(time.monotonic() - started, 1),
            }
        )
        + "\n"
    )
    return 0


_LOGGED_MARKER: Final = "wandb.logged"


def _log_wandb(  # noqa: PLR0913 - one report, its derived monitor twin, its flags
    report: EvaluationReport,
    *,
    step: int,
    should_stop: bool,
    project: str,
    run_name: str,
    monitor_report: EvaluationReport | None = None,
) -> None:
    import wandb  # noqa: PLC0415

    payload = {**wandb_payload(report), **curve_payload(report)}
    if monitor_report is not None:
        payload.update(curve_payload(monitor_report))
    run = wandb.init(project=project, name=run_name, id=run_name, resume="allow")
    run.log({**payload, "eval/stop_requested": float(should_stop)}, step=step)
    _ = run.finish()


def _log_unlogged(eval_root: Path, project: str, run_name: str) -> int:
    """Send every evaluated checkpoint that has no W&B marker yet."""
    logged = 0
    for report in evaluation_history(eval_root):
        target = eval_root / report.checkpoint_id
        if (target / _LOGGED_MARKER).is_file():
            continue
        stop = cast(
            "dict[str, object]",
            json.loads((target / STOP_FILE).read_text(encoding="utf-8")),
        )
        step = int(report.checkpoint_id.removeprefix("checkpoint-"))
        _log_wandb(
            report,
            step=step,
            should_stop=bool(stop.get("should_stop")),
            project=project,
            run_name=run_name,
            monitor_report=monitor_report_of(eval_root, report.checkpoint_id),
        )
        _ = (target / _LOGGED_MARKER).write_text(f"{step}\n", encoding="utf-8")
        logged += 1
    return logged


def _summary(result: CheckpointEvaluation) -> dict[str, object]:
    stable = next(m for m in result.report.paired if m.name == "stable_at_1")
    turns = next(m for m in result.report.paired if m.name == "model_turns")
    rates = {m.name: m.rate for m in result.report.rates}
    hybrid = result.report.hybrid
    return {
        "checkpoint_id": result.identity.checkpoint_id,
        "evaluation_set": result.report.evaluation_set,
        "prompt_count": result.report.prompt_count,
        "stable_at_1": rates.get("stable_at_1"),
        "reward_hybrid_mean": None if hybrid is None else hybrid.mean,
        "judge_pass_rate": None if hybrid is None else hybrid.judge_pass_rate,
        "judge_errors": None if hybrid is None else hybrid.judge_errors,
        "languages": {
            item.language: {
                "prompts": item.prompt_count,
                "stable_at_1": item.stable_at_1,
                "stable_delta": item.stable_delta,
                "reward_hybrid_mean": item.reward_hybrid_mean,
                "judge_pass_rate": item.judge_pass_rate,
            }
            for item in result.report.languages
        },
        "aggregates": {
            item.unit: {
                "stable_at_1": item.stable_at_1,
                "stable_delta": item.stable_delta,
                "reward_hybrid_mean": item.reward_hybrid_mean,
                "judge_pass_rate": item.judge_pass_rate,
            }
            for item in result.report.language_aggregates
        },
        "baseline_stable_at_1": result.report.tolerances.baseline_stable_at_1,
        "stable_delta": stable.interval.delta,
        "stable_ci": [stable.interval.lower, stable.interval.upper],
        "turns_delta": turns.interval.delta,
        "turns_ci": [turns.interval.lower, turns.interval.upper],
        "reward_mean": result.report.reward.mean,
        "should_stop": result.stop.should_stop,
        "reasons": list(result.stop.reasons),
        "cohort_sha256": result.cohort_sha256,
    }


def _evaluate_all(  # noqa: PLR0913 - one watch pass over one run
    arguments: EvalArguments,
    *,
    spec: CohortSpec,
    baseline: Sequence[object],
    hashes: EvaluationHashes,
    sync: VllmLoraSync,
    eval_root: Path,
    monitor_spec: CohortSpec | None = None,
    judge: JudgeSpec | None = None,
) -> int:
    run_dir = arguments.run_dir
    if run_dir is None:
        return 0
    evaluated = 0
    for directory in pending_checkpoints(
        run_dir, eval_root, final_step=arguments.final_step
    ):
        history = evaluation_history(eval_root)
        result = evaluate_checkpoint(
            directory,
            spec=spec,
            baseline=baseline,  # pyright: ignore[reportArgumentType]
            hashes=hashes,
            sync=sync,
            eval_root=eval_root,
            history=history,
            source_base_run_id=arguments.source_base_run_id,
            progress=_progress,
            final_step=arguments.final_step,
            monitor_spec=monitor_spec,
            judge=judge,
        )
        _ = sys.stdout.write(json.dumps(_summary(result)) + "\n")
        _ = sys.stdout.flush()
        if arguments.wandb_project:
            _ = _log_unlogged(eval_root, arguments.wandb_project, arguments.wandb_run)
        if result.stop.should_stop:
            _ = (eval_root / "STOP_REQUESTED").write_text(
                json.dumps(_summary(result)) + "\n", encoding="utf-8"
            )
        evaluated += 1
    return evaluated


def _watch(arguments: EvalArguments) -> int:
    eval_root = arguments.eval_root
    baseline = load_cohort(eval_root / BASELINE_COHORT_DIR / COHORT_FILE)
    if arguments.readiness is None:
        return 2
    hashes = _hashes(arguments.readiness)
    spec = _spec(arguments)
    monitor_spec = _monitor_spec(arguments)
    judge = _judge(arguments)
    sync = VllmLoraSync(
        base_url=spec.base_url,
        adapter_root=eval_root / "served",
        base_checkpoint_fingerprint=hashes.model_sha256,
        server_runtime="vllm==0.27.1;mode=evaluation",
        model_index=arguments.model_path / "model.safetensors.index.json",
    )
    while True:
        try:
            if arguments.wandb_project:
                _ = _log_unlogged(
                    eval_root, arguments.wandb_project, arguments.wandb_run
                )
            _ = _evaluate_all(
                arguments,
                spec=spec,
                baseline=baseline,
                hashes=hashes,
                sync=sync,
                eval_root=eval_root,
                monitor_spec=monitor_spec,
                judge=judge,
            )
        except CheckpointEvaluationError as error:
            _ = sys.stderr.write(json.dumps({"error_code": error.code}) + "\n")
        if arguments.once:
            return 0
        time.sleep(_POLL_SECONDS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("command", choices=("baseline", "watch"))
    _ = parser.add_argument("--input", type=Path, required=True)
    _ = parser.add_argument("--eval-root", type=Path, required=True)
    _ = parser.add_argument("--base-url", default="http://127.0.0.1:18095/v1")
    _ = parser.add_argument("--concurrency", type=int, default=8)
    _ = parser.add_argument("--wall-clock-seconds", type=float, default=90.0)
    _ = parser.add_argument("--run-dir", type=Path)
    _ = parser.add_argument("--readiness", type=Path)
    _ = parser.add_argument("--source-base-run-id", default="qwen35-base-g4-r9")
    _ = parser.add_argument("--wandb-project")
    _ = parser.add_argument("--wandb-run", default="qwen35-9b-grpo-r9-eval")
    _ = parser.add_argument("--once", action="store_true")
    _ = parser.add_argument(
        "--final-step",
        type=int,
        default=None,
        help="also evaluate the run's terminal checkpoint when it is off cadence",
    )
    _ = parser.add_argument(
        "--save-patches",
        action="store_true",
        help="also write patches.jsonl (source + modifications) per checkpoint",
    )
    _ = parser.add_argument(
        "--model-path", type=Path, default=Path(_DEFAULT_MODEL_PATH)
    )
    _ = parser.add_argument(
        "--monitor-input",
        type=Path,
        default=None,
        help=(
            "monitor set (subset of --input) scored every 20 steps; --input is "
            "then the full set scored every 100 steps and at --final-step"
        ),
    )
    _ = parser.add_argument(
        "--judge-revision",
        default=None,
        help="deployment revision of the online judge; enables hybrid scoring",
    )
    _ = parser.add_argument("--judge-model", default="qwen3.8-27b")
    _ = parser.add_argument("--judge-cache", type=Path, default=None)
    _ = parser.add_argument("--judge-concurrency", type=int, default=4)
    _ = parser.add_argument("--judge-timeout-seconds", type=float, default=120.0)
    _ = parser.add_argument("--judge-max-attempts", type=int, default=2)
    arguments = parser.parse_args(argv, namespace=EvalArguments())
    if arguments.command == "baseline":
        return _baseline(arguments)
    if arguments.run_dir is None or arguments.readiness is None:
        _ = sys.stderr.write('{"error_code":"watch_arguments_missing"}\n')
        return 2
    return _watch(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
