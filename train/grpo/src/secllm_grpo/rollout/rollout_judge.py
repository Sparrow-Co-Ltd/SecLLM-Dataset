from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Final, Protocol, final

from secllm_judge.schemas import (
    CodeModification,
    ContextEvent,
    ContextEventType,
    IssueInput,
)

from secllm_grpo.harness.contracts import AgentModuleRequest
from secllm_grpo.rewards.hybrid import reward_hybrid
from secllm_grpo.rewards.rewards import TerminalCause
from secllm_grpo.training.nudge_policy import NUDGE_FLOOR

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from secllm_judge.online import OnlineJudgeResult

    from secllm_grpo.rollout.rollout_publish import RolloutOutput
    from secllm_grpo.rollout.rollout_schema import RawRolloutResult


class PatchJudge(Protocol):
    def evaluate(
        self,
        issue: IssueInput,
        modifications: tuple[CodeModification, ...],
    ) -> OnlineJudgeResult: ...


class RolloutJudgeError(ValueError):
    pass


# httpx exception names the judge client reports for a failed transport; a
# verdict that could not be parsed is not among them and is not retried here.
TRANSPORT_ERROR_KINDS: Final[frozenset[str]] = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ReadError",
        "WriteError",
        "RemoteProtocolError",
        "ProtocolError",
        "NetworkError",
        "TimeoutException",
        "HTTPStatusError",
    }
)
_RETRY_BACKOFF_SECONDS: Final[tuple[float, ...]] = (3.0, 10.0, 30.0)


def issue_from_request(request: AgentModuleRequest) -> IssueInput:
    finding = request.user_request
    if finding.checker_id is None:
        msg = "judge_checker_missing"
        raise RolloutJudgeError(msg)
    return IssueInput(
        idx=request.request_idx,
        checker_id=finding.checker_id,
        language=finding.programming_language,
        issue_name_ko=finding.issue_name_ko or "",
        issue_name_en=finding.issue_name_en or "",
        issue_description_ko=finding.issue_description_ko or "",
        issue_line_number=finding.issue_line_number,
        contexts=tuple(
            ContextEvent(
                line_no=event.line_no,
                event_type=ContextEventType(event.event_type),
                message=event.message,
            )
            for event in finding.contexts
        ),
        dangerous_example_ko=finding.dangerous_example_ko or "",
        safe_example_ko=finding.safe_example_ko or "",
        entire_code=finding.entire_code,
    )


@final
class RolloutJudge:
    def __init__(
        self,
        judge: PatchJudge,
        requests: Mapping[str, str],
        *,
        concurrency: int,
        transport_retries: int = 0,
    ) -> None:
        """Bind one judge and its metadata to the current training requests."""
        self._judge = judge
        self._concurrency = concurrency
        self._transport_retries = transport_retries
        # Retries spent in the last ``score`` call (numbers only, for metrics).
        self.last_retries: int = 0
        self._issues = {
            key: issue_from_request(AgentModuleRequest.model_validate_json(line))
            for key, line in requests.items()
        }

    def score(
        self,
        output: RolloutOutput,
        results: tuple[RawRolloutResult, ...],
        floor: Collection[int] = (),
    ) -> None:
        """Publish hybrid rewards; rows in ``floor`` get the nudge floor unjudged."""
        if len(results) != len(output["reward_v2"]):
            msg = "judge_row_count_mismatch"
            raise RolloutJudgeError(msg)
        if any(output["reward_v2"][index] is None for index in floor):
            msg = "nudge_floor_unscorable_row"
            raise RolloutJudgeError(msg)
        output["judge_status"] = ["skipped"] * len(results)
        output["reward_hybrid"] = list(output["reward_v2"])
        output["judge_retries"] = [0] * len(results)
        self.last_retries = 0
        for index in floor:
            output["judge_status"][index] = "nudge_floor"
            output["reward_hybrid"][index] = NUDGE_FLOOR
        tasks: list[tuple[int, IssueInput, tuple[CodeModification, ...]]] = []
        for index, result in enumerate(results):
            if index in floor:
                continue
            if result.passed and result.terminal_cause is TerminalCause.PASS:
                if result.judge_modifications is None:
                    msg = "judge_current_patch_missing"
                    raise RolloutJudgeError(msg)
                tasks.append(
                    (
                        index,
                        self._issues[output["example_id"][index]],
                        result.judge_modifications,
                    )
                )
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            for index, score, retries in pool.map(self._evaluate, tasks):
                verdict = None if score.verdict is None else score.verdict.value
                output["judge_status"][index] = score.status
                output["judge_retries"][index] = retries
                self.last_retries += retries
                output["judge_verdict"][index] = verdict
                output["reward_hybrid"][index] = (
                    None
                    if score.status == "error"
                    else reward_hybrid(
                        output["reward_v2"][index],
                        is_pass=True,
                        verdict=verdict,
                    )
                )

    def _evaluate(
        self,
        task: tuple[int, IssueInput, tuple[CodeModification, ...]],
    ) -> tuple[int, OnlineJudgeResult, int]:
        """Score one patch; repeat only when the judge transport failed."""
        index, issue, modifications = task
        retries = 0
        while True:
            score = self._judge.evaluate(issue, modifications)
            transport_failed = (
                score.status == "error" and score.error_kind in TRANSPORT_ERROR_KINDS
            )
            if not transport_failed or retries >= self._transport_retries:
                return index, score, retries
            time.sleep(
                _RETRY_BACKOFF_SECONDS[min(retries, len(_RETRY_BACKOFF_SECONDS) - 1)]
            )
            retries += 1


def exclude_unscorable(output: RolloutOutput, rewards: list[float | None]) -> None:
    if len(rewards) != len(output["env_mask"]):
        msg = "reward_mask_count_mismatch"
        raise RolloutJudgeError(msg)
    for index, reward in enumerate(rewards):
        if reward is None:
            output["env_mask"][index] = [0] * len(output["env_mask"][index])
