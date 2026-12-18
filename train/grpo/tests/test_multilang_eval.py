"""Cadenced two-set evaluation, per-language metrics, and judge scoring."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from secllm_judge.online import OnlineJudgeResult
from secllm_judge.schemas import Verdict

from secllm_grpo.evaluation.checkpoint_eval import (
    MONITOR_REPORT_FILE,
    PATCHES_FILE,
    CohortSpec,
    EvaluationHashes,
    JudgeSpec,
    evaluate_checkpoint,
    evaluation_set_for,
    generate_cohort_with_patches,
    load_patches,
    monitor_report_of,
    prompt_ids_of,
    requests_of,
    row_language,
    save_patches,
    work_items,
)
from secllm_grpo.evaluation.checkpoint_judge import score_with_judge
from secllm_grpo.evaluation.evaluation import subset_by_prompts
from secllm_grpo.evaluation.evaluation_metrics import (
    hybrid_summary,
    language_aggregates,
    language_summaries,
)
from secllm_grpo.readiness.baseline_live import PatchRecord, RunConfig, WorkItem
from secllm_grpo.training.adapter_sync import VllmLoraSync
from secllm_grpo.training.wandb_telemetry import (
    curve_payload,
    validate_wandb_payload,
    wandb_payload,
)
from tests.test_adapter_names import fake_model_index
from tests.test_checkpoint_eval import (  # noqa: F401 - registers the fixtures
    _SHA,
    _checkpoint,
    _row,
    lora_server,  # pyright: ignore[reportUnusedImport]
    server,  # pyright: ignore[reportUnusedImport]
)

if TYPE_CHECKING:
    from pathlib import Path

    from secllm_judge.schemas import CodeModification, IssueInput

    from secllm_grpo.evaluation.evaluation_schema import EvaluationTrajectory

_FIXTURE = (
    '{"userId": 7, "moduleKind": "ActiveSuggestion", "requestIdx": %d, '
    '"serviceHost": "h", "servicePort": "1/v1", "model": "m", "provider": "p", '
    '"userRequest": {"APIKEY": "", "locale": "en", "fileExtension": "%s", '
    '"programmingLanguage": "%s", "checkerId": 101, "issueNameEn": "Finding %d", '
    '"issueDescriptionKo": "설명", "sourceCode": "1. x", "issueLineNumber": 1, '
    '"entireCode": "line one %d\\nline two", "contexts": []}}'
)
_LANGUAGES = (("Java", ".java"), ("C++", ".cpp"), ("Python", ".py"), ("Go", ".go"))


def _requests(path: Path, count: int) -> Path:
    lines = [
        _FIXTURE % (index, ext, name, index, index)
        for index, (name, ext) in zip(
            range(count), (_LANGUAGES * count)[:count], strict=True
        )
    ]
    _ = path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def _subset(full: Path, path: Path, count: int) -> Path:
    lines = full.read_text(encoding="utf-8").splitlines()[:count]
    _ = path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def _spec(path: Path, *, save_patches: bool = False) -> CohortSpec:
    return CohortSpec(path, "http://x/v1", 2, 30.0, (0, 1, 2, 3), None, save_patches)


def _patch(item: WorkItem, *, passed: bool) -> PatchRecord:
    return PatchRecord(
        prompt_id=item.prompt_id,
        seed_slot=item.seed_slot,
        passed=passed,
        terminal_cause="pass" if passed else "edit_exhausted",
        request_idx=0,
        checker_id=101,
        issue_line_number=1,
        programming_language="Java",
        entire_code="line one\nline two",
        code_modifications=(
            {"type": "delete", "startLine": 1, "endLine": 1, "content": None},
            {"type": "add", "startLine": 1, "endLine": None, "content": "safe"},
        ),
        desc="fix",
    )


def _run_full(passed_slots: set[int]):  # noqa: ANN202 - test double
    calls: list[str] = []

    def run(item: WorkItem, config: RunConfig):  # noqa: ANN202
        calls.append(config.served_model)
        passed = item.seed_slot in passed_slots
        return _row(item, passed=passed, turns=3), _patch(item, passed=passed)

    return run, calls


class _FakeJudge:
    def __init__(self, verdict_by_slot: dict[int, str]) -> None:
        self.verdict_by_slot = verdict_by_slot
        self.seen: list[tuple[int, str, int]] = []

    def evaluate(
        self, issue: IssueInput, modifications: tuple[CodeModification, ...]
    ) -> OnlineJudgeResult:
        self.seen.append((issue.idx, issue.language, len(modifications)))
        # The fake keys verdicts by request index parity to keep it deterministic.
        verdict = self.verdict_by_slot.get(issue.idx % 4)
        if verdict == "error":
            return OnlineJudgeResult(verdict=None, status="error", error_kind="X")
        return OnlineJudgeResult(verdict=Verdict(verdict or "pass"), status="scored")


def test_cadence_picks_full_every_100_and_at_final_else_monitor_every_20() -> None:
    assert evaluation_set_for(20, 394) == "monitor_20"
    assert evaluation_set_for(100, 394) == "full_100_final"
    assert evaluation_set_for(300, 394) == "full_100_final"
    assert evaluation_set_for(394, 394) == "full_100_final"
    assert evaluation_set_for(380, 394) == "monitor_20"
    assert evaluation_set_for(30, 394) is None
    assert evaluation_set_for(0, None) is None


def test_work_items_take_every_prompt_and_record_its_language(tmp_path: Path) -> None:
    full = _requests(tmp_path / "full.jsonl", 6)
    items = work_items(_spec(full))
    assert len(items) == 24
    assert [row_language(item.line) for item in items[::4]] == [
        "java",
        "cpp",
        "python",
        "go",
        "java",
        "cpp",
    ]
    assert row_language('{"row": 1}') is None
    assert len(prompt_ids_of(_spec(full))) == 6
    assert set(requests_of(_spec(full))) == prompt_ids_of(_spec(full))


def test_generation_stamps_the_language_and_patches_round_trip(tmp_path: Path) -> None:
    full = _requests(tmp_path / "full.jsonl", 4)
    run, _ = _run_full({0, 1})
    rows, patches = generate_cohort_with_patches(
        _spec(full, save_patches=True), served_model="m", run_full=run
    )
    assert sorted({row.language for row in rows}) == ["cpp", "go", "java", "python"]
    _ = save_patches(tmp_path / "e" / PATCHES_FILE, patches)
    assert load_patches(tmp_path / "e" / PATCHES_FILE) == patches


def test_judge_scores_passed_rows_only_and_errors_exclude_the_row(
    tmp_path: Path,
) -> None:
    full = _requests(tmp_path / "full.jsonl", 4)
    spec = _spec(full, save_patches=True)
    run, _ = _run_full({0, 1})
    rows, patches = generate_cohort_with_patches(spec, served_model="m", run_full=run)
    judge = _FakeJudge({0: "pass", 1: "fail", 2: "error", 3: "error"})
    scored = score_with_judge(rows, patches, requests_of(spec), judge, concurrency=2)
    by_key = {(row.prompt_id, row.seed_slot): row for row in scored}
    assert len(judge.seen) == 8  # 4 prompts x 2 passing slots
    assert {language for _, language, _ in judge.seen} == {
        "Java",
        "C++",
        "Python",
        "Go",
    }
    for row in scored:
        if not row.passed:
            assert row.judge_status == "skipped"
            assert row.reward_hybrid == row.reward_v2
            assert row.judge_verdict is None
    judged = [row for row in scored if row.passed]
    assert {row.judge_status for row in judged} <= {"scored", "error"}
    passes = [row for row in judged if row.judge_verdict == "pass"]
    fails = [row for row in judged if row.judge_verdict == "fail"]
    errors = [row for row in judged if row.judge_status == "error"]
    assert passes
    assert fails
    assert errors
    assert all(row.reward_hybrid == 1.0 for row in passes)
    assert all(row.reward_hybrid == 0.5 for row in fails)
    assert all(row.reward_hybrid is None for row in errors)
    summary = hybrid_summary(scored)
    assert summary is not None
    assert summary.judged == 8
    assert summary.judge_errors == len(errors)
    assert summary.scored == len(scored) - len(errors)
    assert by_key


def test_language_summaries_pair_each_slice_with_its_baseline() -> None:
    def rows(
        language: str, *, passed: bool, hybrid: float | None
    ) -> tuple[EvaluationTrajectory, ...]:
        return tuple(
            _row(
                WorkItem("x", f"{language}-{prompt}", slot), passed=passed, turns=2
            ).model_copy(
                update={
                    "language": language,
                    "reward_hybrid": hybrid,
                    "judge_status": "scored" if passed else "skipped",
                    "judge_verdict": ("pass" if hybrid == 1.0 else "fail")
                    if passed
                    else None,
                }
            )
            for prompt in range(2)
            for slot in range(4)
        )

    candidate = rows("java", passed=True, hybrid=1.0) + rows(
        "go", passed=False, hybrid=0.0
    )
    baseline = rows("java", passed=False, hybrid=None) + rows(
        "go", passed=False, hybrid=None
    )
    summaries = language_summaries(candidate, baseline)
    assert [item.language for item in summaries] == ["go", "java"]
    java = next(item for item in summaries if item.language == "java")
    assert (java.stable_at_1, java.baseline_stable_at_1, java.stable_delta) == (
        1.0,
        0.0,
        1.0,
    )
    assert java.reward_hybrid_mean == 1.0
    assert java.judge_pass_rate == 1.0
    go = next(item for item in summaries if item.language == "go")
    assert go.stable_at_1 == 0.0
    assert go.judge_pass_rate is None
    macro, micro = language_aggregates(summaries)
    assert (macro.unit, micro.unit) == ("macro_language", "micro_input")
    assert macro.stable_at_1 == 0.5
    assert micro.stable_at_1 == 0.5
    assert macro.judge_pass_rate == 1.0
    with pytest.raises(Exception, match="bootstrap_pairing"):
        _ = language_summaries(candidate, rows("java", passed=False, hybrid=None))


def test_full_step_uses_the_full_set_and_derives_the_monitor_report(
    tmp_path: Path,
    lora_server: str,  # noqa: F811 - the fixture imported above
) -> None:
    full = _requests(tmp_path / "full.jsonl", 8)
    monitor = _subset(full, tmp_path / "monitor.jsonl", 4)
    full_spec = _spec(full, save_patches=True)
    monitor_spec = _spec(monitor, save_patches=True)
    base_run, _ = _run_full({0})
    baseline, _ = generate_cohort_with_patches(
        full_spec, served_model="Qwen/Qwen3.5-9B", run_full=base_run
    )
    sync = VllmLoraSync(
        base_url=lora_server,
        adapter_root=tmp_path / "a",
        base_checkpoint_fingerprint=_SHA,
        server_runtime="r",
        model_index=fake_model_index(tmp_path / "model.safetensors.index.json"),
    )
    hashes = EvaluationHashes(
        model_sha256=_SHA, data_sha256=_SHA, runtime_sha256=_SHA, sampling_sha256=_SHA
    )
    ckpt_run, calls = _run_full({0, 1, 2})
    judge = _FakeJudge({0: "pass", 1: "pass", 2: "fail", 3: "pass"})
    common = {
        "spec": full_spec,
        "baseline": baseline,
        "hashes": hashes,
        "sync": sync,
        "eval_root": tmp_path / "eval",
        "source_base_run_id": "base-run",
        "run_full": ckpt_run,
        "final_step": 162,
        "monitor_spec": monitor_spec,
        "judge": JudgeSpec(judge, concurrency=2),
    }

    # Step 20: the monitor subset only, paired with the matching baseline slice.
    first = evaluate_checkpoint(_checkpoint(tmp_path / "run", 20), history=(), **common)
    assert first.report.evaluation_set == "monitor_20"
    assert first.report.prompt_count == 4
    assert first.monitor_report is None
    assert len(calls) == 16
    assert first.report.hybrid is not None
    assert {item.language for item in first.report.languages} == {
        "java",
        "cpp",
        "python",
        "go",
    }
    assert len(first.report.language_aggregates) == 2

    # Step 100: the full set, plus the monitor metrics derived from the same rows.
    calls.clear()
    second = evaluate_checkpoint(
        _checkpoint(tmp_path / "run", 100), history=(first.report,), **common
    )
    assert second.report.evaluation_set == "full_100_final"
    assert second.report.prompt_count == 8
    assert len(calls) == 32
    assert second.monitor_report is not None
    assert second.monitor_report.evaluation_set == "monitor_20"
    assert second.monitor_report.prompt_count == 4
    assert (tmp_path / "eval" / "checkpoint-000100" / MONITOR_REPORT_FILE).is_file()
    assert (
        monitor_report_of(tmp_path / "eval", "checkpoint-000100")
        == second.monitor_report
    )
    # And: the terminal step is a full evaluation too, even off the 100 cadence.
    calls.clear()
    third = evaluate_checkpoint(
        _checkpoint(tmp_path / "run", 162),
        history=(first.report, second.report),
        **common,
    )
    assert third.report.evaluation_set == "full_100_final"
    assert len(calls) == 32

    # And: both reports log on their own W&B series, monitor keys included at 100.
    curve = curve_payload(second.report)
    assert "eval/full_100_final/stable_at_1" in curve
    assert "eval/full_100_final/language/go/reward_hybrid_mean" in curve
    assert "eval/full_100_final/macro_language/judge_pass_rate" in curve
    monitor_curve = curve_payload(second.monitor_report)
    assert "eval/monitor_20/stable_at_1" in monitor_curve
    merged = {**wandb_payload(second.report), **curve, **monitor_curve}
    validate_wandb_payload(merged)
    cohort = (tmp_path / "eval" / "checkpoint-000100" / "cohort.jsonl").read_text()
    first_row = json.loads(cohort.splitlines()[0])
    assert first_row["language"] in {"java", "cpp", "python", "go"}
    assert "entireCode" not in cohort
    assert subset_by_prompts(baseline, prompt_ids_of(monitor_spec))
