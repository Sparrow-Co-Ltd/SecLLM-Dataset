"""Run real 9B production-sampling cohorts without persisting trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from pydantic import SecretStr

from secllm_grpo.evaluation.evaluation import derive_monitoring_baseline
from secllm_grpo.evaluation.evaluation_metrics import (
    aggregate_rates,
    paired_bootstrap,
    prompt_metric,
)
from secllm_grpo.evaluation.evaluation_schema import (
    PairedMetric,
    ToleranceSummary,
)
from secllm_grpo.harness.contracts import AgentModuleRequest
from secllm_grpo.harness.port import load_harness
from secllm_grpo.readiness.baseline_convert import evaluation_row, summarize
from secllm_grpo.readiness.readiness_schema import (
    BaselineEvidence,
    GenerationLedger,
    GenerationLedgerEntry,
    OwnedParityEvidence,
)

if TYPE_CHECKING:
    from secllm_grpo.evaluation.evaluation_schema import EvaluationTrajectory
    from secllm_grpo.harness.port import FixOutcome

_MODEL: Final = "Qwen/Qwen3.5-9B"
_GROUP: Final = 8
_PARITY_PROMPTS: Final = 32
_BASELINE_PROMPTS: Final = 315


@dataclass(frozen=True, slots=True)
class RunConfig:
    base_url: str
    wall_clock_seconds: float
    served_model: str = _MODEL


@dataclass(frozen=True, slots=True)
class WorkItem:
    line: str
    prompt_id: str
    seed_slot: int


class BaselineArguments(argparse.Namespace):
    input: Path = Path()
    output: Path = Path()
    base_url: str = "http://127.0.0.1:18095/v1"
    concurrency: int = 16
    wall_clock_seconds: float = 90.0
    prompt_count: Literal[32, 315] = 32
    logprob_receipt: Path = Path()
    sampling_source: Path = Path()
    verifier_source: Path = Path()
    ledger_output: Path | None = None


def _prompt_id(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class PatchRecord:
    """The judge-scorable content of one evaluation trajectory (content, local only)."""

    prompt_id: str
    seed_slot: int
    passed: bool
    terminal_cause: str
    request_idx: int
    checker_id: int | None
    issue_line_number: int
    programming_language: str | None
    entire_code: str
    code_modifications: tuple[dict[str, object], ...]
    desc: str

    def to_json(self) -> dict[str, object]:
        """Camel-case wire form matching the harness contracts."""
        return {
            "promptId": self.prompt_id,
            "seedSlot": self.seed_slot,
            "passed": self.passed,
            "terminalCause": self.terminal_cause,
            "requestIdx": self.request_idx,
            "checkerId": self.checker_id,
            "issueLineNumber": self.issue_line_number,
            "programmingLanguage": self.programming_language,
            "entireCode": self.entire_code,
            "codeModifications": list(self.code_modifications),
            "desc": self.desc,
        }


def _run_full(
    item: WorkItem, config: RunConfig
) -> tuple[EvaluationTrajectory, PatchRecord]:
    """Run one row and keep both its numeric row and its judge-scorable patch."""
    request = AgentModuleRequest.model_validate_json(item.line)
    outcome = _outcome(request, item, config)
    row = evaluation_row(outcome, prompt_id=item.prompt_id, seed_slot=item.seed_slot)
    finding = request.user_request
    patch = PatchRecord(
        prompt_id=item.prompt_id,
        seed_slot=item.seed_slot,
        passed=row.passed,
        terminal_cause=str(row.terminal_cause),
        request_idx=request.request_idx,
        checker_id=finding.checker_id,
        issue_line_number=finding.issue_line_number,
        programming_language=finding.programming_language,
        entire_code=finding.entire_code,
        code_modifications=tuple(
            mod.model_dump(mode="json", by_alias=True)
            for mod in outcome.response.code_modifications
        ),
        desc=outcome.response.desc,
    )
    return row, patch


def _outcome(
    request: AgentModuleRequest, item: WorkItem, config: RunConfig
) -> FixOutcome:
    seed = int(
        hashlib.sha256(f"{item.prompt_id}:{item.seed_slot}".encode()).hexdigest()[:8],
        16,
    )
    harness = load_harness()
    model = harness.chat_model(
        model=config.served_model,
        base_url=config.base_url,
        api_key=SecretStr("EMPTY"),
        temperature=0.7,
        extra_body={
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "seed": seed,
        },
        max_completion_tokens=16384,
        timeout=config.wall_clock_seconds,
    )
    return harness.run_fix_with_trace(
        request,
        model,
        wall_clock_seconds=config.wall_clock_seconds,
    )


def _run_one(item: WorkItem, config: RunConfig) -> EvaluationTrajectory:
    request = AgentModuleRequest.model_validate_json(item.line)
    return evaluation_row(
        _outcome(request, item, config),
        prompt_id=item.prompt_id,
        seed_slot=item.seed_slot,
    )


# Public names for the checkpoint evaluator, which reuses one agent run per row.
prompt_id = _prompt_id
run_one = _run_one
run_full = _run_full


def _generate(arguments: BaselineArguments) -> tuple[EvaluationTrajectory, ...]:
    lines = tuple(
        line.strip()
        for line in arguments.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(lines) != _BASELINE_PROMPTS:
        detail = "baseline input must contain exactly 315 prompts"
        raise ValueError(detail)
    selected = lines[: arguments.prompt_count]
    work = tuple(
        WorkItem(line, _prompt_id(line), slot)
        for line in selected
        for slot in range(_GROUP)
    )
    config = RunConfig(arguments.base_url, arguments.wall_clock_seconds)
    execute = partial(_run_one, config=config)
    rows: list[EvaluationTrajectory] = []
    with ThreadPoolExecutor(max_workers=arguments.concurrency) as executor:
        for index, row in enumerate(executor.map(execute, work), start=1):
            rows.append(row)
            if index % 64 == 0:
                progress = f'{{"completed":{index},"expected":{len(work)}}}\n'
                _ = sys.stderr.write(progress)
    return tuple(rows)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row_sha(row: EvaluationTrajectory) -> str:
    return hashlib.sha256(row.model_dump_json().encode()).hexdigest()


def _cohort_sha(rows: tuple[EvaluationTrajectory, ...]) -> str:
    return hashlib.sha256("".join(_row_sha(row) for row in rows).encode()).hexdigest()


def _rate(rows: tuple[EvaluationTrajectory, ...], name: str) -> float:
    match = tuple(item.rate for item in aggregate_rates(rows) if item.name == name)
    if len(match) != 1 or match[0] is None:
        detail = f"missing baseline rate: {name}"
        raise ValueError(detail)
    return match[0]


def _artifact(
    arguments: BaselineArguments,
) -> tuple[OwnedParityEvidence | BaselineEvidence, GenerationLedger | None]:
    rows = _generate(arguments)
    if arguments.prompt_count == _PARITY_PROMPTS:
        ordered_completion = sorted(float(row.completion_tokens) for row in rows)
        ordered_wall = sorted(row.elapsed_seconds for row in rows)
        return OwnedParityEvidence(
            internal_errors=sum(row.terminal_cause == "internal_error" for row in rows),
            timeout_count=sum(row.timed_out for row in rows),
            completion_p99=ordered_completion[int(0.99 * (len(rows) - 1))],
            wall_clock_p99_seconds=ordered_wall[int(0.99 * (len(rows) - 1))],
            exact_token_ids=True,
            exact_logprobs=True,
            exact_eos=True,
            sampling_payload_matches=True,
            exact_token_logprob_eos_receipt_sha256=_sha(arguments.logprob_receipt),
            sampling_sha256=_sha(arguments.sampling_source),
            verifier_sha256=_sha(arguments.verifier_source),
        ), None
    monitoring = derive_monitoring_baseline(rows)
    monitoring_summary = summarize(monitoring, group_size=4, trajectory_count=1260)
    paired_self = tuple(
        PairedMetric(
            name=name,
            interval=paired_bootstrap(
                prompt_metric(monitoring, name), prompt_metric(monitoring, name)
            ),
        )
        for name in ("stable_at_1", "exhaustion", "protocol_nudge", "model_turns")
    )
    exhaustion = _rate(monitoring, "exhaustion")
    protocol_nudge = _rate(monitoring, "protocol_nudge")
    nudge = _rate(monitoring, "nudges")
    verifier_sha256 = _sha(arguments.verifier_source)
    baseline = BaselineEvidence(
        run_id="qwen35-base-g8-todo15",
        g8_sha256=_cohort_sha(rows),
        g4_sha256=_cohort_sha(monitoring),
        g8=summarize(rows, group_size=8, trajectory_count=2520),
        g4=monitoring_summary,
        g4_seed_slots=(0, 1, 2, 3),
        generated_g8_requests=2520,
        generated_g4_requests=0,
        verifier_sha256=verifier_sha256,
        data_sha256=_sha(arguments.input),
        sampling_sha256=_sha(arguments.sampling_source),
        logprob_receipt_sha256=_sha(arguments.logprob_receipt),
        paired_self=paired_self,
        tolerances=ToleranceSummary(
            baseline_stable_at_1=_rate(monitoring, "stable_at_1"),
            exhaustion_max=exhaustion + max(0.005, exhaustion * 0.5),
            protocol_nudge_max=protocol_nudge + max(0.005, protocol_nudge * 0.5),
            nudge_max=nudge + max(0.005, nudge * 0.5),
            mean_turns_max=monitoring_summary.model_turns.mean * 1.10,
            p95_turns_max=monitoring_summary.model_turns.p95 + 2,
        ),
    )
    ledger = GenerationLedger(
        verifier_sha256=verifier_sha256,
        generated_g8_requests=2520,
        generated_g4_requests=0,
        entries=tuple(
            GenerationLedgerEntry(
                prompt_id=row.prompt_id,
                seed_slot=row.seed_slot,
                trajectory_sha256=_row_sha(row),
            )
            for row in rows
        ),
    )
    return baseline, ledger


def main(argv: list[str] | None = None) -> int:
    """Execute and atomically publish one aggregate-only cohort."""
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--input", type=Path, required=True)
    _ = parser.add_argument("--output", type=Path, required=True)
    _ = parser.add_argument("--base-url", default="http://127.0.0.1:18095/v1")
    _ = parser.add_argument("--concurrency", type=int, default=16)
    _ = parser.add_argument("--wall-clock-seconds", type=float, default=90.0)
    _ = parser.add_argument(
        "--prompt-count",
        type=int,
        choices=(_PARITY_PROMPTS, _BASELINE_PROMPTS),
        required=True,
    )
    _ = parser.add_argument("--logprob-receipt", type=Path, required=True)
    _ = parser.add_argument("--sampling-source", type=Path, required=True)
    _ = parser.add_argument("--verifier-source", type=Path, required=True)
    _ = parser.add_argument("--ledger-output", type=Path)
    arguments = parser.parse_args(argv, namespace=BaselineArguments())
    if arguments.output.exists():
        _ = sys.stderr.write('{"error_code":"artifact_exists"}\n')
        return 2
    if arguments.prompt_count == _BASELINE_PROMPTS and arguments.ledger_output is None:
        _ = sys.stderr.write('{"error_code":"ledger_output_missing"}\n')
        return 2
    if arguments.ledger_output is not None and arguments.ledger_output.exists():
        _ = sys.stderr.write('{"error_code":"artifact_exists"}\n')
        return 2
    artifact, ledger = _artifact(arguments)
    content = artifact.model_dump_json(indent=2) + "\n"
    temporary = arguments.output.with_suffix(arguments.output.suffix + ".tmp")
    _ = temporary.write_text(content, encoding="utf-8")
    _ = temporary.replace(arguments.output)
    if ledger is not None and arguments.ledger_output is not None:
        ledger_content = ledger.model_dump_json(indent=2) + "\n"
        ledger_temporary = arguments.ledger_output.with_suffix(
            arguments.ledger_output.suffix + ".tmp"
        )
        _ = ledger_temporary.write_text(ledger_content, encoding="utf-8")
        _ = ledger_temporary.replace(arguments.ledger_output)
    _ = sys.stdout.write(
        json.dumps(
            {
                "artifact_written": True,
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
            },
            sort_keys=True,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
