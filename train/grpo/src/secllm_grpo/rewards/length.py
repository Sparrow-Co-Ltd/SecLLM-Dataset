"""Group-relative length shaping for judged successes (GRPO-LEAD, arXiv 2504.09696).

Within one prompt group, only the rows the judge accepted are compared, by how many
tokens the policy generated. A row's length is standardised against the other
accepted rows of its group and mapped to ``exp(-alpha * z) - 1``, which the trainer
adds to that row's hybrid reward: a shorter accepted row gains a little and a longer
one loses a little. Rejected, failed and excluded rows, and the only accepted row of
a group, get 0. Comparing accepted rows only matters here: on the train_v2 base
rollouts a judge pass was not shorter than a judge fail of the same prompt (shorter in
44.5% of mixed groups), so a length term across outcomes would blur the fix signal.

With eight rows and ``alpha`` 0.05, ``|z|`` is at most ``sqrt(7)`` and the bonus stays
within about -0.124 and +0.142, so every accepted row keeps a higher reward than any
judge fail (at most 0.5). That ordering holds while
``exp(-alpha * sqrt(7)) - 1 > 0.5 - 0.8``, i.e. ``alpha < 0.1348``, so the field is
capped at 0.13.

GRPO-LEAD standardises with the plain standard deviation. Here the deviation has a
floor proportional to the group's mean length, so near-identical lengths (551 against
560 tokens) are not stretched into a full unit of ``z``.
"""

from __future__ import annotations

import math
from statistics import fmean, pstdev
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Sequence


class LengthShaping(BaseModel):
    """Shaping strength; the defaults are GRPO-LEAD's alpha and a 10% floor."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    # Above ~0.1348 the longest accepted row of eight can fall below a judge fail.
    alpha: float = Field(default=0.05, gt=0.0, le=0.13)
    # Lower bound of the standardising deviation, as a fraction of the group mean.
    sigma_floor: float = Field(default=0.10, ge=0.0, le=1.0)


def length_bonus(
    group_ids: Sequence[str],
    accepted: Sequence[bool],
    lengths: Sequence[int],
    shaping: LengthShaping,
) -> list[float]:
    """Return the additive training-reward bonus of every row, in row order."""
    if not len(group_ids) == len(accepted) == len(lengths):
        message = "length_columns_mismatch"
        raise ValueError(message)
    if any(value < 0 for value in lengths):
        message = "length_negative"
        raise ValueError(message)
    members: dict[str, list[int]] = {}
    for index, (group, is_accepted) in enumerate(zip(group_ids, accepted, strict=True)):
        if is_accepted:
            members.setdefault(group, []).append(index)
    bonus = [0.0] * len(lengths)
    for indices in members.values():
        if len(indices) < 2:  # noqa: PLR2004 - a lone success has nothing to compare
            continue
        values = [lengths[index] for index in indices]
        mean = fmean(values)
        spread = max(pstdev(values), shaping.sigma_floor * mean)
        if spread <= 0.0:
            continue
        for index in indices:
            z = (lengths[index] - mean) / spread
            bonus[index] = round(math.exp(-shaping.alpha * z) - 1.0, 10)
    return bonus
