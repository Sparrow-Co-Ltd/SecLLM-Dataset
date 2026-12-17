from __future__ import annotations

from typing import Final, Literal, Protocol, final

from secllm_grpo.evaluation.evaluation_metrics import (
    aggregate_rates,
    hybrid_summary,
    language_aggregates,
    language_summaries,
    paired_bootstrap,
    prompt_metric,
    quantiles,
    reward_summary,
)
from secllm_grpo.evaluation.evaluation_schema import (
    BootstrapInterval,
    EvaluationError,
    EvaluationReport,
    EvaluationRequest,
    EvaluationTrajectory,
    GenerationPlan,
    GenerationReceipt,
    PairedMetric,
    RateMetric,
    StopDecision,
    ToleranceSummary,
)

_MONITORING_G: Final = 4
_MODEL_MISMATCH: Final = "model_mismatch"
_PAIRED_KEYS: Final = "paired_keys"
_GROUP_SIZE: Final = "group_size"
_METRIC_DENOMINATOR: Final = "metric_denominator"
_PAIRED_METRIC_MISSING: Final = "paired_metric_missing"
_DUPLICATE_CHECKPOINT: Final = "duplicate_checkpoint"
StopName = Literal[
    "stable_regression",
    "rate_regression",
    "turn_regression",
    "low_variance",
    "stagnation",
]

__all__ = [
    "EvaluationError",
    "EvaluationRunner",
    "derive_monitoring_baseline",
    "early_stop_decision",
    "evaluate_cohort",
    "paired_bootstrap",
    "rank_checkpoints",
    "subset_by_prompts",
]


class EvaluationAdapter(Protocol):
    def generate(self, plan: GenerationPlan) -> tuple[EvaluationTrajectory, ...]: ...


@final
class EvaluationRunner:
    def __init__(self, adapter: EvaluationAdapter) -> None:
        """Create an injected generator with an initially empty request ledger."""
        self._adapter = adapter
        self._receipts: list[GenerationReceipt] = []

    @property
    def receipts(self) -> tuple[GenerationReceipt, ...]:
        return tuple(self._receipts)

    def generate(self, plan: GenerationPlan) -> tuple[EvaluationTrajectory, ...]:
        rows = self._adapter.generate(plan)
        _validate_layout(rows, plan.group_size, plan.prompt_ids)
        self._receipts.append(
            GenerationReceipt(
                run_id=plan.run_id,
                model_id=plan.model_id,
                group_size=plan.group_size,
                request_count=len(rows),
            )
        )
        return rows


def derive_monitoring_baseline(
    base_g8: tuple[EvaluationTrajectory, ...],
) -> tuple[EvaluationTrajectory, ...]:
    prompt_ids = tuple(sorted({row.prompt_id for row in base_g8}))
    _validate_layout(base_g8, 8, prompt_ids)
    return tuple(row for row in base_g8 if row.seed_slot < _MONITORING_G)


def evaluate_cohort(request: EvaluationRequest) -> EvaluationReport:
    if request.model_id != request.baseline_model_id:
        raise EvaluationError(_MODEL_MISMATCH)
    if _keys(request.trajectories) != _keys(request.baseline):
        raise EvaluationError(_PAIRED_KEYS)
    prompt_ids = tuple(sorted({row.prompt_id for row in request.trajectories}))
    _validate_layout(request.trajectories, 4, prompt_ids)
    _validate_layout(request.baseline, 4, prompt_ids)
    rates = aggregate_rates(request.trajectories)
    baseline_rates = aggregate_rates(request.baseline)
    completion = quantiles(
        tuple(float(row.completion_tokens) for row in request.trajectories)
    )
    model_turns = quantiles(
        tuple(float(row.model_turns) for row in request.trajectories)
    )
    wall_clock = quantiles(tuple(row.elapsed_seconds for row in request.trajectories))
    baseline_turns = quantiles(
        tuple(float(row.model_turns) for row in request.baseline)
    )
    paired = tuple(
        PairedMetric(
            name=name,
            interval=paired_bootstrap(
                prompt_metric(request.baseline, name),
                prompt_metric(request.trajectories, name),
            ),
        )
        for name in ("stable_at_1", "exhaustion", "protocol_nudge", "model_turns")
    )
    baseline_exhaustion = _metric_rate(baseline_rates, "exhaustion")
    baseline_protocol_nudge = _metric_rate(baseline_rates, "protocol_nudge")
    baseline_nudge = _metric_rate(baseline_rates, "nudges")
    languages = language_summaries(request.trajectories, request.baseline)
    return EvaluationReport(
        model_id=request.model_id,
        checkpoint_id=request.checkpoint_id,
        source_base_run_id=request.source_base_run_id,
        group_size=4,
        prompt_count=len(prompt_ids),
        trajectory_count=len(request.trajectories),
        seed_slots=(0, 1, 2, 3),
        selection_label=request.selection_label,
        sampling_label=request.sampling_label,
        max_completion_tokens=request.max_completion_tokens,
        model_sha256=request.model_sha256,
        checkpoint_sha256=request.checkpoint_sha256,
        data_sha256=request.data_sha256,
        runtime_sha256=request.runtime_sha256,
        sampling_sha256=request.sampling_sha256,
        rates=rates,
        model_turns=model_turns,
        completion_length=completion,
        wall_clock=wall_clock,
        reward=reward_summary(request.trajectories),
        paired=paired,
        tolerances=ToleranceSummary(
            baseline_stable_at_1=_metric_rate(baseline_rates, "stable_at_1"),
            exhaustion_max=_rate_tolerance(baseline_exhaustion),
            protocol_nudge_max=_rate_tolerance(baseline_protocol_nudge),
            nudge_max=_rate_tolerance(baseline_nudge),
            mean_turns_max=baseline_turns.mean * 1.10,
            p95_turns_max=baseline_turns.p95 + 2,
        ),
        evaluation_set=request.evaluation_set,
        hybrid=hybrid_summary(request.trajectories),
        languages=languages,
        language_aggregates=language_aggregates(languages),
    )


def subset_by_prompts(
    rows: tuple[EvaluationTrajectory, ...], prompt_ids: frozenset[str]
) -> tuple[EvaluationTrajectory, ...]:
    """The rows of ``prompt_ids`` only; every requested prompt must be present."""
    selected = tuple(row for row in rows if row.prompt_id in prompt_ids)
    if frozenset(row.prompt_id for row in selected) != prompt_ids:
        raise EvaluationError(_PAIRED_KEYS)
    return selected


def early_stop_decision(history: tuple[EvaluationReport, ...]) -> StopDecision:
    names: tuple[StopName, ...] = (
        "stable_regression",
        "rate_regression",
        "turn_regression",
        "low_variance",
        "stagnation",
    )
    limits = (2, 2, 2, 3, 3)
    counts = tuple((name, _trailing_count(history, name)) for name in names)
    reasons = tuple(
        name
        for (name, count), limit in zip(counts, limits, strict=True)
        if count >= limit
    )
    return StopDecision(
        should_stop=bool(reasons),
        reasons=reasons,
        consecutive_counts=counts,
    )


def rank_checkpoints(
    reports: tuple[EvaluationReport, ...],
) -> tuple[EvaluationReport, ...]:
    if len({report.model_id for report in reports}) > 1:
        raise EvaluationError(_MODEL_MISMATCH)
    if len({report.checkpoint_id for report in reports}) != len(reports):
        raise EvaluationError(_DUPLICATE_CHECKPOINT)
    return tuple(
        sorted(
            reports,
            key=lambda report: (
                -_metric_rate(report.rates, "stable_at_1"),
                _metric_rate(report.rates, "exhaustion"),
                _metric_rate(report.rates, "protocol_nudge"),
                report.model_turns.mean,
                report.completion_length.mean,
                report.checkpoint_id,
            ),
        )
    )


def _validate_layout(
    rows: tuple[EvaluationTrajectory, ...],
    group_size: int,
    prompt_ids: tuple[str, ...],
) -> None:
    expected_slots = set(range(group_size))
    grouped: dict[str, set[int]] = {prompt_id: set() for prompt_id in prompt_ids}
    for row in rows:
        if row.prompt_id not in grouped or row.seed_slot in grouped[row.prompt_id]:
            raise EvaluationError(_PAIRED_KEYS)
        grouped[row.prompt_id].add(row.seed_slot)
    if not grouped or any(slots != expected_slots for slots in grouped.values()):
        raise EvaluationError(_GROUP_SIZE)


def _keys(rows: tuple[EvaluationTrajectory, ...]) -> set[tuple[str, int]]:
    return {(row.prompt_id, row.seed_slot) for row in rows}


def _metric_rate(metrics: tuple[RateMetric, ...], name: str) -> float:
    matching = tuple(metric.rate for metric in metrics if metric.name == name)
    if len(matching) != 1 or matching[0] is None:
        raise EvaluationError(_METRIC_DENOMINATOR)
    return matching[0]


def _paired(report: EvaluationReport, name: str) -> BootstrapInterval:
    matching = tuple(metric.interval for metric in report.paired if metric.name == name)
    if len(matching) != 1:
        raise EvaluationError(_PAIRED_METRIC_MISSING)
    return matching[0]


def _rate_tolerance(baseline: float) -> float:
    return baseline + max(0.005, baseline * 0.5)


def _trailing_count(history: tuple[EvaluationReport, ...], name: StopName) -> int:
    results = tuple(_stop_signal(report, name) for report in history)
    count = 0
    for result in reversed(results):
        if not result:
            break
        count += 1
    return count


def _stop_signal(report: EvaluationReport, name: StopName) -> bool:
    match name:  # noqa: MATCH_OK - StopName union is statically exhaustive.
        case "stable_regression":
            return _paired(report, "stable_at_1").upper < 0
        case "rate_regression":
            return (
                _metric_rate(report.rates, "exhaustion")
                > report.tolerances.exhaustion_max
                or _metric_rate(report.rates, "protocol_nudge")
                > report.tolerances.protocol_nudge_max
                or _metric_rate(report.rates, "nudges") > report.tolerances.nudge_max
            )
        case "turn_regression":
            return (
                report.model_turns.mean > report.tolerances.mean_turns_max
                or report.model_turns.p95 > report.tolerances.p95_turns_max
            )
        case "low_variance":
            return (
                report.reward.positive_variance_groups / report.prompt_count
                < report.tolerances.variance_positive_min
            )
        case "stagnation":
            return _paired(report, "stable_at_1").delta <= 0
