"""Evaluate saved checkpoints against the base-model cohort on a fixed cadence.

A checkpoint's LoRA adapter is served under its own name on the rollout server,
the evaluation prompts are run at G=4 (seed slots 0-3) with production sampling,
and the resulting rows are paired prompt by prompt with the base model's G=4
cohort. Two prompt sets share one baseline: the ``monitor_20`` subset is scored
every 20 steps and the ``full_100_final`` set every 100 steps and at the run's
terminal step (a full evaluation supersedes the monitor one at the same step and
also yields the monitor metrics from its own rows). When a judge is supplied the
passed trajectories are judged and every row gets the hybrid reward the trainer
optimises. Rows never carry prompt, code, or completion text; only counts, flags,
timings, the language, and rewards are persisted, so the evaluation directory is
safe to keep and to summarise into W&B.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, NoReturn, final, override

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from secllm_grpo.evaluation.checkpoint_judge import PatchJudge, score_with_judge
from secllm_grpo.evaluation.evaluation import (
    early_stop_decision,
    evaluate_cohort,
    subset_by_prompts,
)
from secllm_grpo.evaluation.evaluation_schema import (
    EvaluationReport,
    EvaluationRequest,
    EvaluationSet,
    EvaluationTrajectory,
    StopDecision,
)
from secllm_grpo.harness.contracts import AgentModuleRequest
from secllm_grpo.harness.port import (
    CodeLanguageHint,
    UnsupportedLanguageError,
    load_harness,
)
from secllm_grpo.readiness.baseline_live import (
    PatchRecord,
    RunConfig,
    WorkItem,
    prompt_id,
    run_full,
    run_one,
)

if TYPE_CHECKING:
    from pathlib import Path

    from secllm_grpo.training.adapter_sync import VllmLoraSync

ADAPTER_FILE: Final = "adapter_model.safetensors"
BASELINE_COHORT_DIR: Final = "baseline-g4"
COHORT_FILE: Final = "cohort.jsonl"
REPORT_FILE: Final = "report.json"
# At a full evaluation, the monitor subset's metrics derived from the same rows.
MONITOR_REPORT_FILE: Final = "monitor_report.json"
STOP_FILE: Final = "stop_decision.json"
MONITORING_SLOTS: Final[tuple[int, ...]] = (0, 1, 2, 3)
SELECTION_PROMPTS: Final = 315
CHECKPOINT_CADENCE: Final = 20
FULL_CADENCE: Final = 100

RunOne = Callable[[WorkItem, RunConfig], EvaluationTrajectory]
RunFull = Callable[[WorkItem, RunConfig], tuple[EvaluationTrajectory, PatchRecord]]
PATCHES_FILE: Final = "patches.jsonl"


@final
class CheckpointEvaluationError(RuntimeError):
    """A checkpoint could not be evaluated as specified."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"checkpoint evaluation rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise CheckpointEvaluationError(code)


@dataclass(frozen=True, slots=True)
class CohortSpec:
    """How one G=4 cohort is generated against the rollout server."""

    input_path: Path
    base_url: str
    concurrency: int
    wall_clock_seconds: float
    seed_slots: tuple[int, ...] = MONITORING_SLOTS
    # None runs every prompt in the file; a count takes the first ``prompt_count``.
    prompt_count: int | None = None
    # Also keep every trajectory's source file and submitted modifications
    # (content; written 0600 into a 0700 directory) so a judge can score it later.
    save_patches: bool = False


class EvaluationHashes(BaseModel):
    """Provenance every report must carry, copied from the readiness manifest."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampling_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    """A saved checkpoint as the evaluation names it."""

    directory: Path
    step: int
    checkpoint_id: str
    adapter_sha256: str
    served_name: str


def _on_cadence(step: int, final_step: int | None) -> bool:
    """A positive multiple of the cadence, or the run's terminal step."""
    return step > 0 and (step % CHECKPOINT_CADENCE == 0 or step == final_step)


def evaluation_set_for(step: int, final_step: int | None) -> EvaluationSet | None:
    """Which fixed set a step is scored on; None when the step is off cadence.

    Multiples of 100 and the terminal step take the full set (which supersedes
    the monitor set at the same step); other multiples of 20 take the monitor set.
    """
    if step <= 0:
        return None
    if step % FULL_CADENCE == 0 or step == final_step:
        return "full_100_final"
    if step % CHECKPOINT_CADENCE == 0:
        return "monitor_20"
    return None


def row_language(line: str) -> str | None:
    """The normalized language of one request line; None when it has none."""
    try:
        finding = AgentModuleRequest.model_validate_json(line).user_request
        return load_harness().resolve_language(
            CodeLanguageHint(finding.programming_language, finding.file_extension)
        )
    except (ValidationError, UnsupportedLanguageError):
        return None


class _PatchWire(BaseModel):
    """One ``patches.jsonl`` line as :meth:`PatchRecord.to_json` writes it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    prompt_id: str = Field(alias="promptId")
    seed_slot: int = Field(alias="seedSlot")
    passed: bool
    terminal_cause: str = Field(alias="terminalCause")
    request_idx: int = Field(alias="requestIdx")
    checker_id: int | None = Field(alias="checkerId")
    issue_line_number: int = Field(alias="issueLineNumber")
    programming_language: str | None = Field(alias="programmingLanguage")
    entire_code: str = Field(alias="entireCode")
    code_modifications: tuple[dict[str, object], ...] = Field(alias="codeModifications")
    desc: str

    def record(self) -> PatchRecord:
        return PatchRecord(
            prompt_id=self.prompt_id,
            seed_slot=self.seed_slot,
            passed=self.passed,
            terminal_cause=self.terminal_cause,
            request_idx=self.request_idx,
            checker_id=self.checker_id,
            issue_line_number=self.issue_line_number,
            programming_language=self.programming_language,
            entire_code=self.entire_code,
            code_modifications=self.code_modifications,
            desc=self.desc,
        )


def checkpoint_identity(
    directory: Path, *, final_step: int | None = None
) -> CheckpointIdentity:
    """Derive the step, the evaluation id, and the adapter hash of a checkpoint.

    ``final_step`` admits the run's last checkpoint even when it is off cadence.
    """
    name = directory.name
    if not name.startswith("checkpoint-") or not name[len("checkpoint-") :].isdigit():
        _reject("checkpoint_dir_invalid")
    step = int(name[len("checkpoint-") :])
    if not _on_cadence(step, final_step):
        _reject("checkpoint_cadence")
    adapter = directory / ADAPTER_FILE
    if not adapter.is_file():
        _reject("checkpoint_adapter_missing")
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    return CheckpointIdentity(
        directory=directory,
        step=step,
        checkpoint_id=f"checkpoint-{step:06d}",
        adapter_sha256=digest,
        served_name=f"eval-checkpoint-{step:06d}-{digest[:12]}",
    )


def work_items(spec: CohortSpec) -> tuple[WorkItem, ...]:
    """The selection prompts crossed with the seed slots, in cohort order."""
    lines = tuple(
        line.strip()
        for line in spec.input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if spec.prompt_count is None:
        selected = lines
    elif len(lines) < spec.prompt_count:
        _reject("selection_prompts_missing")
    else:
        selected = lines[: spec.prompt_count]
    if not selected:
        _reject("selection_prompts_missing")
    return tuple(
        WorkItem(line, prompt_id(line), slot)
        for line in selected
        for slot in spec.seed_slots
    )


def prompt_ids_of(spec: CohortSpec) -> frozenset[str]:
    """The prompt ids one spec evaluates (seed slots collapsed)."""
    return frozenset(item.prompt_id for item in work_items(spec))


def requests_of(spec: CohortSpec) -> dict[str, str]:
    """Request line per prompt id, for the judge's issue metadata (memory only)."""
    return {item.prompt_id: item.line for item in work_items(spec)}


def generate_cohort(
    spec: CohortSpec,
    *,
    served_model: str,
    run_one: RunOne = run_one,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[EvaluationTrajectory, ...]:
    """Run every prompt/slot pair against ``served_model`` at the given concurrency."""
    rows, _ = generate_cohort_with_patches(
        spec,
        served_model=served_model,
        run_full=lambda item, config: (run_one(item, config), None),
        progress=progress,
    )
    return rows


def generate_cohort_with_patches(
    spec: CohortSpec,
    *,
    served_model: str,
    run_full: Callable[
        [WorkItem, RunConfig], tuple[EvaluationTrajectory, PatchRecord | None]
    ] = run_full,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[tuple[EvaluationTrajectory, ...], tuple[PatchRecord, ...]]:
    """Like :func:`generate_cohort`, also returning each row's patch record."""
    items = work_items(spec)
    config = RunConfig(spec.base_url, spec.wall_clock_seconds, served_model)
    rows: list[EvaluationTrajectory] = []
    patches: list[PatchRecord] = []

    def execute(item: WorkItem) -> tuple[EvaluationTrajectory, PatchRecord | None]:
        row, patch = run_full(item, config)
        language = row_language(item.line)
        if language is not None and row.language is None:
            row = row.model_copy(update={"language": language})
        return row, patch

    with ThreadPoolExecutor(max_workers=spec.concurrency) as executor:
        for index, (row, patch) in enumerate(executor.map(execute, items), start=1):
            rows.append(row)
            if patch is not None:
                patches.append(patch)
            if progress is not None and index % 64 == 0:
                progress(index, len(items))
    return tuple(rows), tuple(patches)


def save_patches(path: Path, patches: Sequence[PatchRecord]) -> int:
    """Write patch records as JSON lines, owner-only; return the count written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    _ = path.touch(mode=0o600)
    path.chmod(0o600)
    with path.open("w", encoding="utf-8") as sink:
        for patch in patches:
            _ = sink.write(json.dumps(patch.to_json(), ensure_ascii=False) + "\n")
    return len(patches)


def load_patches(path: Path) -> tuple[PatchRecord, ...]:
    """Read patch records written by :func:`save_patches`."""
    if not path.is_file():
        _reject("patches_missing")
    return tuple(
        _PatchWire.model_validate_json(line).record()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def save_cohort(path: Path, rows: Sequence[EvaluationTrajectory]) -> str:
    """Persist rows as JSON lines and return the cohort hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(
        "".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8"
    )
    return cohort_sha256(rows)


def load_cohort(path: Path) -> tuple[EvaluationTrajectory, ...]:
    """Read rows written by :func:`save_cohort`."""
    if not path.is_file():
        _reject("cohort_missing")
    return tuple(
        EvaluationTrajectory.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def cohort_sha256(rows: Sequence[EvaluationTrajectory]) -> str:
    """Order-sensitive hash of the persisted rows."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row.model_dump_json().encode())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CheckpointEvaluation:
    """One evaluated checkpoint and the stop decision after it."""

    identity: CheckpointIdentity
    report: EvaluationReport
    stop: StopDecision
    cohort_sha256: str
    # At a full evaluation with a monitor set configured: the monitor subset's
    # metrics derived from the same rows (no extra requests).
    monitor_report: EvaluationReport | None = None


def _generate(  # noqa: PLR0913 - serving handle plus the two generation hooks
    identity: CheckpointIdentity,
    spec: CohortSpec,
    sync: VllmLoraSync,
    target: Path,
    run_one: RunOne,
    run_full: RunFull,
    progress: Callable[[int, int], None] | None,
) -> tuple[tuple[EvaluationTrajectory, ...], tuple[PatchRecord, ...]]:
    """Serve the adapter, generate the cohort (and patches), always unload."""
    _ = sync.serve_once(identity.served_name, identity.directory)
    try:
        if spec.save_patches:
            rows, patches = generate_cohort_with_patches(
                spec,
                served_model=identity.served_name,
                run_full=run_full,
                progress=progress,
            )
            _ = save_patches(target / PATCHES_FILE, patches)
            return rows, patches
        return generate_cohort(
            spec,
            served_model=identity.served_name,
            run_one=run_one,
            progress=progress,
        ), ()
    finally:
        sync.unload(identity.served_name)


@dataclass(frozen=True, slots=True)
class JudgeSpec:
    """A judge bound to the evaluation; requires patches to be captured."""

    judge: PatchJudge
    concurrency: int = 4


def _judged(
    rows: tuple[EvaluationTrajectory, ...],
    patches: tuple[PatchRecord, ...],
    spec: CohortSpec,
    judge: JudgeSpec,
) -> tuple[EvaluationTrajectory, ...]:
    return score_with_judge(
        rows, patches, requests_of(spec), judge.judge, concurrency=judge.concurrency
    )


def _rows_for(  # noqa: PLR0913 - one checkpoint's rows, generated or reloaded
    identity: CheckpointIdentity,
    spec: CohortSpec,
    sync: VllmLoraSync,
    target: Path,
    run_one: RunOne,
    run_full: RunFull,
    progress: Callable[[int, int], None] | None,
    judge: JudgeSpec | None,
) -> tuple[tuple[EvaluationTrajectory, ...], str]:
    """Generate (and judge) the cohort, or rescore a saved one; persist it."""
    if (target / COHORT_FILE).is_file():
        # A cohort is written only once generation completed; if the report
        # step failed afterwards, score the saved rows instead of regenerating.
        rows = load_cohort(target / COHORT_FILE)
        if judge is not None and all(row.judge_status is None for row in rows):
            rows = _judged(rows, load_patches(target / PATCHES_FILE), spec, judge)
            return rows, save_cohort(target / COHORT_FILE, rows)
        return rows, cohort_sha256(rows)
    if judge is not None and not spec.save_patches:
        _reject("judge_requires_patches")
    rows, patches = _generate(identity, spec, sync, target, run_one, run_full, progress)
    if judge is not None:
        rows = _judged(rows, patches, spec, judge)
    return rows, save_cohort(target / COHORT_FILE, rows)


def _report(  # noqa: PLR0913 - one report, all its provenance
    identity: CheckpointIdentity,
    rows: tuple[EvaluationTrajectory, ...],
    baseline: tuple[EvaluationTrajectory, ...],
    hashes: EvaluationHashes,
    *,
    source_base_run_id: str,
    model_id: str,
    final_step: int | None,
    evaluation_set: EvaluationSet,
) -> EvaluationReport:
    request = EvaluationRequest(
        model_id=model_id,  # pyright: ignore[reportArgumentType]
        baseline_model_id=model_id,  # pyright: ignore[reportArgumentType]
        checkpoint_id=identity.checkpoint_id,
        source_base_run_id=source_base_run_id,
        trajectories=rows,
        baseline=baseline,
        selection_label="selection-set performance",
        sampling_label="production-sampling parity",
        max_completion_tokens=16384,
        model_sha256=hashes.model_sha256,
        checkpoint_sha256=identity.adapter_sha256,
        data_sha256=hashes.data_sha256,
        runtime_sha256=hashes.runtime_sha256,
        sampling_sha256=hashes.sampling_sha256,
        final_step=final_step,
        evaluation_set=evaluation_set,
    )
    return evaluate_cohort(request)


def evaluate_checkpoint(  # noqa: PLR0913 - one checkpoint, all its provenance
    directory: Path,
    *,
    spec: CohortSpec,
    baseline: Sequence[EvaluationTrajectory],
    hashes: EvaluationHashes,
    sync: VllmLoraSync,
    eval_root: Path,
    history: Sequence[EvaluationReport],
    source_base_run_id: str,
    model_id: str = "Qwen/Qwen3.5-9B",
    run_one: RunOne = run_one,
    run_full: RunFull = run_full,
    progress: Callable[[int, int], None] | None = None,
    final_step: int | None = None,
    monitor_spec: CohortSpec | None = None,
    judge: JudgeSpec | None = None,
) -> CheckpointEvaluation:
    """Serve the checkpoint adapter, generate its G=4 cohort, and score it.

    ``spec`` is the full set. With ``monitor_spec`` the step's cadence picks the
    set (see :func:`evaluation_set_for`), the baseline is the matching subset of
    the full baseline, and a full evaluation also derives the monitor subset's
    report from its own rows. Without it every step is scored on ``spec`` as the
    ``legacy`` single set.
    """
    identity = checkpoint_identity(directory, final_step=final_step)
    target = eval_root / identity.checkpoint_id
    if (target / REPORT_FILE).is_file():
        _reject("checkpoint_already_evaluated")
    evaluation_set: EvaluationSet = "legacy"
    chosen = spec
    paired_baseline = tuple(baseline)
    if monitor_spec is not None:
        evaluation_set = evaluation_set_for(identity.step, final_step) or "legacy"
        chosen = monitor_spec if evaluation_set == "monitor_20" else spec
        paired_baseline = subset_by_prompts(paired_baseline, prompt_ids_of(chosen))
    rows, digest = _rows_for(
        identity, chosen, sync, target, run_one, run_full, progress, judge
    )
    report = _report(
        identity,
        rows,
        paired_baseline,
        hashes,
        source_base_run_id=source_base_run_id,
        model_id=model_id,
        final_step=final_step,
        evaluation_set=evaluation_set,
    )
    monitor_report: EvaluationReport | None = None
    if monitor_spec is not None and evaluation_set == "full_100_final":
        monitor_ids = prompt_ids_of(monitor_spec)
        monitor_report = _report(
            identity,
            subset_by_prompts(rows, monitor_ids),
            subset_by_prompts(paired_baseline, monitor_ids),
            hashes,
            source_base_run_id=source_base_run_id,
            model_id=model_id,
            final_step=final_step,
            evaluation_set="monitor_20",
        )
        _ = (target / MONITOR_REPORT_FILE).write_text(
            monitor_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    same_set = tuple(
        item for item in history if item.evaluation_set == report.evaluation_set
    )
    stop = early_stop_decision((*same_set, report))
    _ = (target / REPORT_FILE).write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    _ = (target / STOP_FILE).write_text(
        json.dumps(
            {"checkpoint_id": identity.checkpoint_id, **stop.model_dump()}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    return CheckpointEvaluation(identity, report, stop, digest, monitor_report)


def pending_checkpoints(
    run_dir: Path, eval_root: Path, *, final_step: int | None = None
) -> tuple[Path, ...]:
    """Saved checkpoints that have no report yet, oldest first.

    Off-cadence checkpoints are skipped unless they are the ``final_step``.
    """
    found: list[tuple[int, Path]] = []
    for candidate in run_dir.glob("checkpoint-*"):
        if not candidate.is_dir() or not (candidate / ADAPTER_FILE).is_file():
            continue
        suffix = candidate.name[len("checkpoint-") :]
        if not suffix.isdigit():
            continue
        step = int(suffix)
        if not _on_cadence(step, final_step):
            continue
        if (eval_root / f"checkpoint-{step:06d}" / REPORT_FILE).is_file():
            continue
        found.append((step, candidate))
    return tuple(path for _, path in sorted(found))


def evaluation_history(eval_root: Path) -> tuple[EvaluationReport, ...]:
    """Reports already written under ``eval_root``, in checkpoint order."""
    reports: list[tuple[int, EvaluationReport]] = []
    for path in eval_root.glob("checkpoint-*/" + REPORT_FILE):
        report = EvaluationReport.model_validate_json(path.read_bytes())
        reports.append((int(report.checkpoint_id.removeprefix("checkpoint-")), report))
    return tuple(report for _, report in sorted(reports, key=lambda item: item[0]))


def monitor_report_of(eval_root: Path, checkpoint_id: str) -> EvaluationReport | None:
    """The derived monitor report a full evaluation wrote, if any."""
    path = eval_root / checkpoint_id / MONITOR_REPORT_FILE
    if not path.is_file():
        return None
    return EvaluationReport.model_validate_json(path.read_bytes())
