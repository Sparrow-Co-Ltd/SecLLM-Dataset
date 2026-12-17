from __future__ import annotations

from typing import ClassVar, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field

from secllm_grpo.rewards.hybrid import reward_hybrid
from secllm_grpo.rewards.rewards import RewardInput, TerminalCause, reward_v2
from secllm_grpo.training.nudge_policy import NUDGE_FLOOR, NudgePolicy

type RewardMode = Literal["v2", "hybrid"]
type JudgeStatus = Literal[
    "disabled", "scored", "cached", "skipped", "error", "nudge_floor"
]


class HybridPublication(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    reward_v2: float | None = Field(allow_inf_nan=False)
    reward_hybrid: float | None = Field(allow_inf_nan=False)
    judge_verdict: Literal["pass", "fail"] | None
    judge_status: JudgeStatus

    def checked_reward(
        self, evidence: RewardInput, policy: NudgePolicy = "recovery_credit"
    ) -> float | None:
        base = reward_v2(evidence)
        if base != self.reward_v2:
            msg = "reward_v2_mismatch"
            raise PublicationError(msg)
        floored = policy == "autonomy_floor" and evidence.nudged and base is not None
        if floored and (
            self.judge_status != "nudge_floor" or self.judge_verdict is not None
        ):
            msg = "nudge_floor_missing"
            raise PublicationError(msg)
        expected = NUDGE_FLOOR if floored else self._expected(evidence, base)
        if self.reward_hybrid != expected:
            msg = "reward_hybrid_mismatch"
            raise PublicationError(msg)
        return self.reward_hybrid

    def _expected(self, evidence: RewardInput, base: float | None) -> float | None:
        """The hybrid reward the judge outcome implies for a row that is not floored."""
        is_pass = evidence.passed and evidence.terminal_cause is TerminalCause.PASS
        expected: float | None
        match self.judge_status:
            case "scored" | "cached":
                if not is_pass or self.judge_verdict is None:
                    msg = "judge_verdict_invalid"
                    raise PublicationError(msg)
                expected = reward_hybrid(base, is_pass=True, verdict=self.judge_verdict)
            case "skipped":
                if is_pass or self.judge_verdict is not None:
                    msg = "judge_skip_invalid"
                    raise PublicationError(msg)
                expected = base
            case "error":
                if not is_pass or self.judge_verdict is not None:
                    msg = "judge_error_invalid"
                    raise PublicationError(msg)
                expected = None
            case "disabled":
                msg = "judge_disabled_in_hybrid"
                raise PublicationError(msg)
            case "nudge_floor":
                msg = "nudge_floor_unexpected"
                raise PublicationError(msg)
            case _:
                assert_never(self.judge_status)
        return expected


class PublicationError(ValueError):
    pass
