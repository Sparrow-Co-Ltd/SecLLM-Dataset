"""Training-only reward policy for trajectories the harness had to nudge.

The harness nudges a model turn that ends without a tool call: it appends a user
message telling the model to call a tool and samples again. That message re-renders
the earlier assistant turns, so the trainer keeps only the calls up to the turn that
stopped without a tool call. Under ``recovery_credit`` (the canonical reward) a nudged
trajectory that later passes still earns its pass reward, so that kept turn can carry
a positive advantage.

``autonomy_floor`` scores every scorable nudged trajectory at the reward floor instead
and skips its judge call. No scorable row can be below the floor, so a floored row's
advantage (reward minus its group mean) is never positive. Only the trainer's reward
changes: ``passed``, ``terminal_cause`` and ``reward_v2`` keep the observed outcome,
and evaluation keeps the canonical rewards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, final

if TYPE_CHECKING:
    from collections.abc import Sequence

type NudgePolicy = Literal["recovery_credit", "autonomy_floor"]

# The lowest reward reward_v2 assigns (recursion limit, budget, wall clock).
NUDGE_FLOOR: Final = -0.30


def floor_rows(
    nudged: Sequence[bool],
    rewards: Sequence[float | None],
    policy: NudgePolicy,
) -> frozenset[int]:
    """Rows whose training reward the policy replaces with the floor.

    Rows without a reward stay excluded: an infrastructure failure is not evidence
    about the policy, nudged or not.
    """
    if policy == "recovery_credit":
        return frozenset()
    return frozenset(
        index
        for index, (was_nudged, reward) in enumerate(zip(nudged, rewards, strict=True))
        if was_nudged and reward is not None
    )


@final
class NudgeStopRule:
    """Stop when too many rows of consecutive steps needed a nudge.

    In the run this policy was introduced for, no two consecutive steps before step
    177 had four or more nudged rows; from there the count grew to most of every
    batch within twenty steps.
    """

    __slots__ = ("_consecutive", "_rows", "_streak")

    def __init__(self, rows: int, consecutive: int) -> None:
        """Fire after ``consecutive`` steps with at least ``rows`` nudged rows."""
        if rows < 1 or consecutive < 1:
            detail = "nudge_stop_rule_invalid"
            raise ValueError(detail)
        self._rows = rows
        self._consecutive = consecutive
        self._streak = 0

    def observe(self, nudged_rows: float | None) -> bool:
        """Record one step's count; True when the rule fires."""
        if nudged_rows is None:
            return False
        self._streak = self._streak + 1 if nudged_rows >= self._rows else 0
        return self._streak >= self._consecutive
