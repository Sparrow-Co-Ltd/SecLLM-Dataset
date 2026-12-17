from __future__ import annotations

import random
from collections import defaultdict
from statistics import fmean
from typing import Final, Literal

from secllm_grpo.evaluation.evaluation_schema import (
    BootstrapInterval,
    ComponentMetric,
    EvaluationError,
    EvaluationTrajectory,
    HybridSummary,
    LanguageAggregate,
    LanguageSummary,
    Quantiles,
    RateMetric,
    RewardSummary,
)

_EXHAUSTION_CAUSES: Final = {
    "budget_exhausted",
    "edit_exhausted",
    "recursion_limit",
}
_TERMINAL_CAUSES: Final = (
    "pass",
    "budget_exhausted",
    "edit_exhausted",
    "wall_clock",
    "recursion_limit",
    "agent_stop",
    "connection_error",
    "internal_error",
    "unsupported_input",
    "protocol_error",
    "protocol_broken",
)
_TURN_CAP: Final = 25
_EMPTY_DISTRIBUTION: Final = "empty_distribution"
_BOOTSTRAP_PAIRING: Final = "bootstrap_pairing"
PairedName = Literal["stable_at_1", "exhaustion", "protocol_nudge", "model_turns"]


def quantiles(values: tuple[float, ...]) -> Quantiles:
    if not values:
        raise EvaluationError(_EMPTY_DISTRIBUTION)
    return Quantiles(
        mean=fmean(values),
        p50=_quantile(values, 0.50),
        p95=_quantile(values, 0.95),
        p99=_quantile(values, 0.99),
    )


def rate(
    name: str, count: int, denominator: int, *, diagnostic: bool = False
) -> RateMetric:
    return RateMetric(
        name=name,
        count=count,
        valid_denominator=denominator,
        rate=count / denominator if denominator else None,
        diagnostic_only=diagnostic,
    )


def aggregate_rates(rows: tuple[EvaluationTrajectory, ...]) -> tuple[RateMetric, ...]:
    total = len(rows)
    tool_denominator = sum(row.tool_call_opportunities for row in rows)
    edit_denominator = sum(row.edit_calls for row in rows)
    submit_denominator = sum(row.submit_calls for row in rows)
    protocol_breakage = sum(_protocol_breakage(row) for row in rows)
    metrics = [
        rate(
            "missing_tool_calls",
            sum(row.missing_tool_calls for row in rows),
            tool_denominator,
        ),
        rate(
            "malformed_tool_calls",
            sum(row.malformed_tool_calls for row in rows),
            tool_denominator,
        ),
        rate(
            "unknown_tool_calls",
            sum(row.unknown_tool_calls for row in rows),
            tool_denominator,
        ),
        rate(
            "denied_tool_calls",
            sum(row.denied_tool_calls for row in rows),
            tool_denominator,
        ),
        rate(
            "tool_argument_parse_errors",
            sum(row.tool_argument_parse_errors for row in rows),
            tool_denominator,
        ),
        rate("edit_calls", edit_denominator, total),
        rate("edit_errors", sum(row.edit_errors for row in rows), edit_denominator),
        rate("submit_calls", submit_denominator, total),
        rate(
            "verifier_rejections",
            sum(row.verifier_rejections for row in rows),
            submit_denominator,
        ),
        rate("nudges", sum(row.nudges for row in rows), total),
        rate("turn_cap_hits", sum(row.model_turns >= _TURN_CAP for row in rows), total),
        rate("stable_at_1", sum(_stable_pass(row) for row in rows), total),
        rate("timeouts", sum(row.timed_out for row in rows), total),
        rate(
            "exhaustion",
            sum(row.terminal_cause in _EXHAUSTION_CAUSES for row in rows),
            total,
        ),
        rate("protocol_tool_breakage", protocol_breakage, total),
        rate(
            "protocol_nudge",
            sum(_protocol_breakage(row) or row.nudges > 0 for row in rows),
            total,
        ),
    ]
    metrics.extend(
        rate(
            f"terminal/{cause}",
            sum(row.terminal_cause == cause for row in rows),
            total,
        )
        for cause in _TERMINAL_CAUSES
    )
    failure_kinds = sorted({kind for row in rows for kind in row.edit_failure_kinds})
    metrics.extend(
        rate(
            f"edit_failure/{kind}",
            sum(row.edit_failure_kinds.count(kind) for row in rows),
            edit_denominator,
            diagnostic=True,
        )
        for kind in failure_kinds
    )
    return tuple(metrics)


def reward_summary(rows: tuple[EvaluationTrajectory, ...]) -> RewardSummary:
    rewards = tuple(row.reward_v2 for row in rows if row.reward_v2 is not None)
    by_prompt: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.reward_v2 is not None:
            by_prompt[row.prompt_id].append(row.reward_v2)
    positive = sum(len(set(values)) > 1 for values in by_prompt.values())
    components: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for component in row.reward_components:
            components[component.name].append(component.value)
    component_metrics = tuple(
        ComponentMetric(
            name=name,
            total=sum(values),
            valid_denominator=len(values),
            mean=fmean(values) if values else None,
        )
        for name, values in sorted(components.items())
    )
    if not rewards:
        return RewardSummary(
            scored=0,
            none_exclusions=len(rows),
            mean=None,
            p50=None,
            p95=None,
            p99=None,
            positive_variance_groups=positive,
            component_metrics=component_metrics,
        )
    values = quantiles(rewards)
    return RewardSummary(
        scored=len(rewards),
        none_exclusions=len(rows) - len(rewards),
        mean=values.mean,
        p50=values.p50,
        p95=values.p95,
        p99=values.p99,
        positive_variance_groups=positive,
        component_metrics=component_metrics,
    )


def prompt_metric(
    rows: tuple[EvaluationTrajectory, ...], name: PairedName
) -> tuple[float, ...]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row.prompt_id].append(_row_metric(row, name))
    return tuple(fmean(grouped[prompt_id]) for prompt_id in sorted(grouped))


def paired_bootstrap(
    baseline: tuple[float, ...], candidate: tuple[float, ...]
) -> BootstrapInterval:
    if not baseline or len(baseline) != len(candidate):
        raise EvaluationError(_BOOTSTRAP_PAIRING)
    deltas = tuple(
        right - left for left, right in zip(baseline, candidate, strict=True)
    )
    generator = random.Random(42)
    estimates = tuple(
        fmean(deltas[generator.randrange(len(deltas))] for _ in deltas)
        for _ in range(1000)
    )
    return BootstrapInterval(
        delta=fmean(deltas),
        lower=_quantile(estimates, 0.025),
        upper=_quantile(estimates, 0.975),
    )


def _row_metric(row: EvaluationTrajectory, name: PairedName) -> float:
    match name:  # noqa: MATCH_OK - PairedName union is statically exhaustive.
        case "stable_at_1":
            return float(_stable_pass(row))
        case "exhaustion":
            return float(row.terminal_cause in _EXHAUSTION_CAUSES)
        case "protocol_nudge":
            return float(_protocol_breakage(row) or row.nudges > 0)
        case "model_turns":
            return float(row.model_turns)


def _protocol_breakage(row: EvaluationTrajectory) -> bool:
    return bool(
        row.missing_tool_calls
        + row.malformed_tool_calls
        + row.unknown_tool_calls
        + row.denied_tool_calls
        + row.tool_argument_parse_errors
        or row.terminal_cause in {"protocol_error", "protocol_broken"}
    )


def _stable_pass(row: EvaluationTrajectory) -> bool:
    return row.passed and row.terminal_cause == "pass"


def _quantile(values: tuple[float, ...], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _mean_or_none(values: tuple[float, ...]) -> float | None:
    return fmean(values) if values else None


def hybrid_summary(rows: tuple[EvaluationTrajectory, ...]) -> HybridSummary | None:
    """Judge-aware reward over rows a judge saw; None when no row was judged."""
    judged = tuple(row for row in rows if row.judge_status not in (None, "skipped"))
    if not judged:
        return None
    verdicts = tuple(row.judge_verdict for row in judged if row.judge_verdict)
    scored = tuple(row.reward_hybrid for row in rows if row.reward_hybrid is not None)
    return HybridSummary(
        judged=len(judged),
        judge_errors=sum(row.judge_status == "error" for row in judged),
        judge_pass_rate=(
            sum(verdict == "pass" for verdict in verdicts) / len(verdicts)
            if verdicts
            else None
        ),
        scored=len(scored),
        mean=_mean_or_none(scored),
    )


def _stable_rate(rows: tuple[EvaluationTrajectory, ...]) -> float:
    return sum(_stable_pass(row) for row in rows) / len(rows)


def _judge_pass_rate(rows: tuple[EvaluationTrajectory, ...]) -> float | None:
    verdicts = tuple(row.judge_verdict for row in rows if row.judge_verdict)
    return (
        sum(verdict == "pass" for verdict in verdicts) / len(verdicts)
        if verdicts
        else None
    )


def language_summaries(
    rows: tuple[EvaluationTrajectory, ...],
    baseline: tuple[EvaluationTrajectory, ...],
) -> tuple[LanguageSummary, ...]:
    """Per-language slices, in descending trajectory count then name.

    Rows without a recorded language contribute nothing; a language present in
    the candidate but absent from the baseline is a pairing error.
    """
    by_language: dict[str, list[EvaluationTrajectory]] = defaultdict(list)
    for row in rows:
        if row.language is not None:
            by_language[row.language].append(row)
    baseline_by_prompt: dict[str, list[EvaluationTrajectory]] = defaultdict(list)
    for row in baseline:
        baseline_by_prompt[row.prompt_id].append(row)
    summaries: list[LanguageSummary] = []
    for language, slice_rows in by_language.items():
        prompt_ids = {row.prompt_id for row in slice_rows}
        base_rows = tuple(
            row for prompt_id in prompt_ids for row in baseline_by_prompt[prompt_id]
        )
        if not base_rows:
            raise EvaluationError(_BOOTSTRAP_PAIRING)
        candidate = tuple(slice_rows)
        stable = _stable_rate(candidate)
        base_stable = _stable_rate(base_rows)
        summaries.append(
            LanguageSummary(
                language=language,
                prompt_count=len(prompt_ids),
                trajectory_count=len(candidate),
                stable_at_1=stable,
                baseline_stable_at_1=base_stable,
                stable_delta=stable - base_stable,
                reward_v2_mean=_mean_or_none(
                    tuple(r.reward_v2 for r in candidate if r.reward_v2 is not None)
                ),
                reward_hybrid_mean=_mean_or_none(
                    tuple(
                        r.reward_hybrid
                        for r in candidate
                        if r.reward_hybrid is not None
                    )
                ),
                judge_pass_rate=_judge_pass_rate(candidate),
            )
        )
    return tuple(
        sorted(summaries, key=lambda item: (-item.trajectory_count, item.language))
    )


def language_aggregates(
    summaries: tuple[LanguageSummary, ...],
) -> tuple[LanguageAggregate, ...]:
    """Macro (equal weight per language) and micro (equal weight per input) roll-ups."""
    if not summaries:
        return ()
    total = sum(item.trajectory_count for item in summaries)

    def micro(values: tuple[float | None, ...]) -> float | None:
        paired = tuple(
            (value, item.trajectory_count)
            for value, item in zip(values, summaries, strict=True)
            if value is not None
        )
        if not paired:
            return None
        return sum(value * weight for value, weight in paired) / sum(
            weight for _, weight in paired
        )

    def macro(values: tuple[float | None, ...]) -> float | None:
        present = tuple(value for value in values if value is not None)
        return fmean(present) if present else None

    stable = tuple(item.stable_at_1 for item in summaries)
    base = tuple(item.baseline_stable_at_1 for item in summaries)
    hybrid = tuple(item.reward_hybrid_mean for item in summaries)
    judge = tuple(item.judge_pass_rate for item in summaries)
    weights = tuple(item.trajectory_count for item in summaries)
    macro_stable = fmean(stable)
    macro_base = fmean(base)
    micro_stable = sum(s * w for s, w in zip(stable, weights, strict=True)) / total
    micro_base = sum(b * w for b, w in zip(base, weights, strict=True)) / total
    return (
        LanguageAggregate(
            unit="macro_language",
            stable_at_1=macro_stable,
            baseline_stable_at_1=macro_base,
            stable_delta=macro_stable - macro_base,
            reward_hybrid_mean=macro(hybrid),
            judge_pass_rate=macro(judge),
        ),
        LanguageAggregate(
            unit="micro_input",
            stable_at_1=micro_stable,
            baseline_stable_at_1=micro_base,
            stable_delta=micro_stable - micro_base,
            reward_hybrid_mean=micro(hybrid),
            judge_pass_rate=micro(judge),
        ),
    )
