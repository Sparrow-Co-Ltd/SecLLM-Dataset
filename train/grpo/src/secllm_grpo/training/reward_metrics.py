"""Content-free reward and judge telemetry for the TRL scalar callback."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean, pvariance
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from secllm_grpo.training.reward_publication import HybridPublication


@dataclass(frozen=True, slots=True)
class RewardMetricRow:
    """Already validated scores; group identity is used only for aggregation."""

    base: float | None
    final: float | None
    publication: HybridPublication | None
    group_id: str | None
    nudged: bool = False


def log_reward_metrics(
    rows: Sequence[RewardMetricRow],
    log_metric: Callable[[str, float], None],
) -> None:
    """Emit fixed metric names with finite scalars and defined denominators."""
    bases = [row.base for row in rows if row.base is not None]
    hybrids = [
        row.publication.reward_hybrid
        for row in rows
        if row.publication is not None and row.publication.reward_hybrid is not None
    ]
    judged = [
        row.publication
        for row in rows
        if row.publication is not None
        and row.publication.judge_status in {"scored", "cached"}
    ]
    if bases:
        log_metric("reward/v2_mean", fmean(bases))
    if hybrids:
        log_metric("reward/hybrid_mean", fmean(hybrids))
    if judged:
        log_metric(
            "judge/pass_rate",
            sum(value.judge_verdict == "pass" for value in judged) / len(judged),
        )
    log_metric("rollout/nudged_rows", float(sum(row.nudged for row in rows)))
    for status, name in (
        ("error", "judge/error_count"),
        ("skipped", "judge/skipped_count"),
        ("cached", "judge/cache_hits"),
        ("nudge_floor", "reward/nudge_floor_count"),
    ):
        log_metric(
            name,
            float(
                sum(
                    row.publication is not None
                    and row.publication.judge_status == status
                    for row in rows
                )
            ),
        )
    log_metric("reward/excluded_count", float(sum(row.final is None for row in rows)))
    groups: dict[str, list[float]] = {}
    for row in rows:
        if row.group_id is not None:
            values = groups.setdefault(row.group_id, [])
            if row.final is not None:
                values.append(row.final)
    if groups:
        variances = [pvariance(values) for values in groups.values() if values]
        if variances:
            log_metric("reward/group_variance_mean", fmean(variances))
        log_metric("reward/group_zero_count", float(sum(v == 0 for v in variances)))
        log_metric("reward/group_positive_count", float(sum(v > 0 for v in variances)))
        log_metric("reward/group_all_none_count", float(len(groups) - len(variances)))
