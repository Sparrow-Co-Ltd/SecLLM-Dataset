"""Canonical judge-aware reward shared by training and offline evaluation."""

import math
from typing import Literal


def reward_hybrid(
    reward_v2_value: float | None,
    *,
    is_pass: bool,
    verdict: Literal["pass", "fail"] | None,
) -> float | None:
    """Preserve v2 failures and cap the successful-candidate penalty at 0.2."""
    if reward_v2_value is None:
        return None
    if not math.isfinite(reward_v2_value):
        message = "reward_v2 must be finite"
        raise ValueError(message)
    if not is_pass:
        return reward_v2_value
    if verdict not in ("pass", "fail"):
        message = "pass trajectory without a valid judge verdict"
        raise ValueError(message)
    penalty = min(max(1.0 - reward_v2_value, 0.0), 0.2)
    base = 1.0 if verdict == "pass" else 0.5
    return round(base - penalty, 10)


def judge_accepted(verdict: object, reward: object) -> bool:
    """Whether a row counts as solved: a judge ``pass`` on a scored row.

    Decide from the verdict, not from a reward threshold: training-only shaping can
    move an accepted row's reward below the 0.8 a hybrid judge pass starts at.
    Nudge-floored and judge-error rows carry no verdict and are never accepted.
    """
    return verdict == "pass" and reward is not None
