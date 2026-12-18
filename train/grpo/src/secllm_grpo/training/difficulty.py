"""Difficulty-aware advantage weighting (GRPO-LEAD, arXiv 2504.09696).

A prompt group's difficulty is its judge pass rate ``rho`` in the current rollout:
accepted rows over scored rows. An accepted row's advantage is multiplied by
``w(rho)`` and any other row's by ``w(1 - rho)``, with the logistic

    w(rho) = low + (high - low) / (1 + exp(steepness * (rho - pivot)))

so a success on a prompt the policy rarely solves, and a failure on one it usually
solves, move the policy most. The defaults are the paper's (0.4, 1.5, 0.75, 10).

Changes to the paper, each because this reward is graded rather than 0/1:

- The weight follows the row's outcome, not its advantage's sign. With 0/1 rewards the
  two coincide. Here hybrid penalties and length shaping give accepted rows negative
  advantages too: under the sign rule an all-pass group's longer rows took x1.5 and
  its shorter rows x0.48, a net push down on mastered prompts (-0.158 per group on the
  train_v2 base rollouts, 28,212 accepted rows weighted as failures).
- A group whose rows all share one outcome (rho 0 or 1) keeps weight 1 before the
  batch renormalisation, which then scales it like every other row (x0.845 on
  train_v2). The paper never sees a signal there; here it is length shaping or graded
  failure, which stays zero-sum within the group.
- ``renormalize`` rescales the weighted advantages so the total absolute advantage of
  the loss-bearing rows is unchanged. Unnormalised weights raise the effective
  learning rate (x1.24 on train_v2), which would invalidate the tuned learning rate
  and KL beta and confound the comparison with an unweighted run.
- An accepted nudged row's positive weight is capped (1.0 by default) relative to the
  other rows, before the batch renormalisation. Nudge-then-pass rows with a positive
  advantage are the path observed before the 2026-09 length collapse, and hard
  prompts would otherwise amplify them by up to 1.5.
- Advantages within ``ZERO_ADVANTAGE`` of zero (TRL's float32 group mean of equal
  rewards is not exact) are treated as exactly zero.

Only the trainer's advantages change. Rewards, the canonical hybrid reward and
evaluation are untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING, ClassVar, Protocol, Self, cast, final, override

from pydantic import BaseModel, ConfigDict, Field, model_validator

from secllm_grpo.rewards.hybrid import judge_accepted
from secllm_grpo.training.kl_diagnostics import publish_summary

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from secllm_grpo.training.kl_diagnostics import ScoringBase

METRIC_PREFIX = "adv/"
ZERO_ADVANTAGE = 1e-6


@final
class DifficultyWeightError(ValueError):
    """The rollout rows and the trainer's advantages cannot be paired."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"difficulty weighting rejected ({self.code})"


class DifficultyWeighting(BaseModel):
    """Logistic weight parameters; the defaults follow GRPO-LEAD."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    low: float = Field(default=0.4, gt=0.0)
    high: float = Field(default=1.5, gt=0.0)
    pivot: float = Field(default=0.75, ge=0.0, le=1.0)
    # Bounded so exp() cannot overflow: |rho - pivot| <= 1.
    steepness: float = Field(default=10.0, gt=0.0, le=100.0)
    renormalize: bool = True
    # Upper bound of an accepted nudged row's positive weight, applied before the
    # batch renormalisation; None leaves it unbounded.
    nudged_positive_cap: float | None = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def require_ordered_bounds(self) -> Self:
        """Keep harder prompts weighted at least as much as easier ones."""
        if self.low > self.high:
            message = "difficulty_bounds_invalid"
            raise ValueError(message)
        return self


def logistic_weight(rate: float, weighting: DifficultyWeighting) -> float:
    """``w(rate)``: near ``high`` for rarely solved prompts, near ``low`` otherwise."""
    span = weighting.high - weighting.low
    return weighting.low + span / (
        1.0 + math.exp(weighting.steepness * (rate - weighting.pivot))
    )


def group_pass_rates(
    group_ids: Sequence[str],
    accepted: Sequence[bool],
    scored: Sequence[bool],
) -> list[float | None]:
    """Each row's group pass rate over scored rows; None for an all-excluded group."""
    if not len(group_ids) == len(accepted) == len(scored):
        message = "pass_rate_columns_mismatch"
        raise ValueError(message)
    totals: dict[str, int] = {}
    passes: dict[str, int] = {}
    for group, is_accepted, is_scored in zip(group_ids, accepted, scored, strict=True):
        if is_scored:
            totals[group] = totals.get(group, 0) + 1
            passes[group] = passes.get(group, 0) + int(is_accepted)
    return [
        passes[group] / totals[group] if totals.get(group) else None
        for group in group_ids
    ]


@dataclass(frozen=True, slots=True)
class DifficultyRows:
    """Per-row weighting inputs, in the order TRL scored the rows."""

    rates: tuple[float | None, ...]
    accepted: tuple[bool, ...]
    nudged: tuple[bool, ...]
    # False for a row the loss never sees (truncated without prefix training).
    trained: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class WeightedAdvantages:
    """Weighted advantages plus the numbers the trainer logs about them."""

    values: tuple[float, ...]
    # Mean applied weight over loss-bearing rows with a nonzero advantage, before
    # renormalising.
    weight_mean: float | None
    # Factor that restored the loss-bearing rows' total |advantage| (1.0 when off).
    scale: float
    capped_rows: int


def _row_weight(
    rate: float | None, *, accepted: bool, weighting: DifficultyWeighting
) -> float:
    if rate is None or rate in {0.0, 1.0}:
        return 1.0
    return logistic_weight(rate if accepted else 1.0 - rate, weighting)


def weight_advantages(
    advantages: Sequence[float],
    rows: DifficultyRows,
    weighting: DifficultyWeighting,
) -> WeightedAdvantages:
    """Apply the outcome-based difficulty weight to one generation batch."""
    size = len(advantages)
    if not (
        len(rows.rates)
        == len(rows.accepted)
        == len(rows.nudged)
        == len(rows.trained)
        == size
    ):
        message = "difficulty_rows_mismatch"
        raise DifficultyWeightError(message)
    if not all(math.isfinite(value) for value in advantages):
        message = "advantage_not_finite"
        raise DifficultyWeightError(message)
    values = [0.0 if abs(value) <= ZERO_ADVANTAGE else value for value in advantages]
    cap = weighting.nudged_positive_cap
    weights: list[float] = []
    capped = 0
    for index, value in enumerate(values):
        accepted = rows.accepted[index]
        weight = _row_weight(rows.rates[index], accepted=accepted, weighting=weighting)
        if (
            cap is not None
            and weight > cap
            and accepted
            and rows.nudged[index]
            and value > 0.0
        ):
            weight = cap
            capped += 1
        weights.append(weight)
    weighted = [value * weight for value, weight in zip(values, weights, strict=True)]
    trained = rows.trained
    before = sum(
        abs(value) for value, kept in zip(values, trained, strict=True) if kept
    )
    after = sum(
        abs(value) for value, kept in zip(weighted, trained, strict=True) if kept
    )
    scale = before / after if weighting.renormalize and after > 0.0 else 1.0
    active = [
        weight
        for value, weight, kept in zip(values, weights, trained, strict=True)
        if kept and value != 0.0
    ]
    return WeightedAdvantages(
        values=tuple(value * scale for value in weighted),
        weight_mean=fmean(active) if active else None,
        scale=scale,
        capped_rows=capped,
    )


def difficulty_inputs(meta: Sequence[Mapping[str, object]]) -> DifficultyRows:
    """Per-row weighting inputs from the rollout's row metadata."""
    group_ids: list[str] = []
    accepted: list[bool] = []
    scored: list[bool] = []
    nudged: list[bool] = []
    trained: list[bool] = []
    for row in meta:
        group = row.get("group_id")
        was_nudged = row.get("nudged")
        if (
            not isinstance(group, str)
            or not isinstance(was_nudged, bool)
            or "reward_hybrid" not in row
            or "judge_verdict" not in row
        ):
            message = "difficulty_meta_invalid"
            raise DifficultyWeightError(message)
        reward = row["reward_hybrid"]
        group_ids.append(group)
        accepted.append(judge_accepted(row["judge_verdict"], reward))
        scored.append(reward is not None)
        nudged.append(was_nudged)
        # cap_completions zeroes the whole mask of a truncated row it does not keep.
        trained.append(
            row.get("truncated") is not True or row.get("prefix_trained") is True
        )
    return DifficultyRows(
        rates=tuple(group_pass_rates(group_ids, accepted, scored)),
        accepted=tuple(accepted),
        nudged=tuple(nudged),
        trained=tuple(trained),
    )


class _AdvantageTensor(Protocol):
    """The two torch.Tensor methods used here (torch is imported only by TRL)."""

    def tolist(self) -> list[float]: ...

    def new_tensor(self, data: list[float]) -> _AdvantageTensor: ...


def difficulty_trainer_class(
    base: type[ScoringBase],
    weighting: DifficultyWeighting,
    row_meta: Callable[[], Sequence[Mapping[str, object]]],
) -> type[ScoringBase]:
    """Subclass ``base`` (GRPOTrainer) to weight each scored batch's advantages.

    ``row_meta`` returns the last rollout's per-row metadata, in the order TRL scored
    the rows. The rollout function runs once per process on that process's prompts,
    so its rows pair one-to-one with the local advantages TRL returns.
    """

    class DifficultyWeightedTrainer(base):
        @override
        def _generate_and_score_completions(
            self, inputs: object
        ) -> Mapping[str, object]:
            output = super()._generate_and_score_completions(inputs)
            advantages = cast("_AdvantageTensor", output["advantages"])
            rows = difficulty_inputs(row_meta())
            weighted = weight_advantages(
                [float(value) for value in advantages.tolist()], rows, weighting
            )
            cast("dict[str, object]", output)["advantages"] = advantages.new_tensor(
                list(weighted.values)
            )
            observed = [rate for rate in rows.rates if rate is not None]
            summary = {
                "difficulty_scale": weighted.scale,
                "difficulty_capped_rows": float(weighted.capped_rows),
            }
            if weighted.weight_mean is not None:
                summary["difficulty_weight_mean"] = weighted.weight_mean
            if observed:
                summary["group_pass_rate_mean"] = fmean(observed)
            publish_summary(self, summary, prefix=METRIC_PREFIX)
            return output

    return DifficultyWeightedTrainer
