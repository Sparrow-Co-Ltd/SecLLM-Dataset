"""Judge-aware (hybrid) scoring of one evaluation cohort.

Mirrors the trainer's ``rollout.rollout_judge``: only trajectories that passed
the verifier are shown to the judge; every other row keeps its v2 reward with
``judge_status = "skipped"``. A judge error leaves ``reward_hybrid`` at None so
the row is excluded from hybrid means exactly as the trainer excludes it from
the loss. Rows never carry prompt or patch text; the patch records and request
lines stay in memory for the duration of the call.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol

from secllm_judge.schemas import CodeModification, IssueInput, ModificationType

from secllm_grpo.harness.contracts import AgentModuleRequest
from secllm_grpo.rewards.hybrid import reward_hybrid
from secllm_grpo.rollout.rollout_judge import issue_from_request

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from secllm_judge.online import OnlineJudgeResult

    from secllm_grpo.evaluation.evaluation_schema import EvaluationTrajectory
    from secllm_grpo.readiness.baseline_live import PatchRecord


class PatchJudge(Protocol):
    def evaluate(
        self,
        issue: IssueInput,
        modifications: tuple[CodeModification, ...],
    ) -> OnlineJudgeResult: ...


def _modifications(patch: PatchRecord) -> tuple[CodeModification, ...]:
    return tuple(
        CodeModification(
            type=ModificationType(str(mod["type"])),
            start_line=int(str(mod["startLine"])),
            end_line=None if mod.get("endLine") is None else int(str(mod["endLine"])),
            content=None if mod.get("content") is None else str(mod["content"]),
        )
        for mod in patch.code_modifications
    )


def score_with_judge(
    rows: Sequence[EvaluationTrajectory],
    patches: Sequence[PatchRecord],
    requests: Mapping[str, str],
    judge: PatchJudge,
    *,
    concurrency: int,
) -> tuple[EvaluationTrajectory, ...]:
    """Return ``rows`` with hybrid rewards; passed rows are judged, others skipped."""
    by_key = {(patch.prompt_id, patch.seed_slot): patch for patch in patches}
    issues: dict[str, IssueInput] = {}
    tasks: list[tuple[int, IssueInput, tuple[CodeModification, ...]]] = []
    updated: list[EvaluationTrajectory] = []
    for index, row in enumerate(rows):
        updated.append(
            row.model_copy(
                update={"reward_hybrid": row.reward_v2, "judge_status": "skipped"}
            )
        )
        if not (row.passed and row.terminal_cause == "pass"):
            continue
        patch = by_key.get((row.prompt_id, row.seed_slot))
        if patch is None:
            msg = "judge_patch_missing"
            raise ValueError(msg)
        if row.prompt_id not in issues:
            issues[row.prompt_id] = issue_from_request(
                AgentModuleRequest.model_validate_json(requests[row.prompt_id])
            )
        tasks.append((index, issues[row.prompt_id], _modifications(patch)))

    def evaluate(
        task: tuple[int, IssueInput, tuple[CodeModification, ...]],
    ) -> tuple[int, OnlineJudgeResult]:
        index, issue, modifications = task
        return index, judge.evaluate(issue, modifications)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for index, score in pool.map(evaluate, tasks):
            verdict = None if score.verdict is None else score.verdict.value
            row = updated[index]
            updated[index] = row.model_copy(
                update={
                    "judge_status": score.status,
                    "judge_verdict": verdict,
                    "reward_hybrid": (
                        None
                        if score.status == "error"
                        else reward_hybrid(row.reward_v2, is_pass=True, verdict=verdict)
                    ),
                }
            )
    return tuple(updated)
