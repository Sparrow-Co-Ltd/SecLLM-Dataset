from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, ClassVar, Final, Protocol, final, override

if TYPE_CHECKING:
    from collections.abc import Mapping

    from secllm_grpo.evaluation.evaluation_schema import (
        EvaluationReport,
        RateMetric,
        RewardSummary,
    )

_SAFE_NAME: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_TOOL_CALL_METRICS: Final = {
    "missing_tool_calls",
    "malformed_tool_calls",
    "unknown_tool_calls",
    "denied_tool_calls",
    "tool_argument_parse_errors",
    "edit_calls",
    "edit_errors",
    "submit_calls",
    "verifier_rejections",
}
_REWARD_METRICS: Final = {"stable_at_1"}
_AGENT_LOOP_METRICS: Final = {
    "nudges",
    "turn_cap_hits",
    "timeouts",
    "exhaustion",
    "protocol_tool_breakage",
    "protocol_nudge",
    "model_turns",
}
_TERMINAL_METRICS: Final = {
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
}
# Component names as `readiness.baseline_convert._components` emits them.
_REWARD_COMPONENTS: Final = {
    "terminal",
    "verifier",
    "edit",
    "protocol",
    "nudge",
    "turn",
}
_RATE_FIELDS: Final = {"count", "valid_denominator", "rate"}
# Curve keys: one compact series per fixed evaluation set, so the monitor curve
# stays continuous through the 100-step full evaluations (which derive it too).
_EVALUATION_SETS: Final = {"monitor_20", "full_100_final", "legacy"}
_LANGUAGES: Final = {"java", "javascript", "c", "cpp", "go", "python", "typescript"}
_CURVE_FIELDS: Final = (
    "stable_at_1",
    "stable_delta",
    "reward_hybrid_mean",
    "judge_pass_rate",
)
_LANGUAGE_FIELDS: Final = (*_CURVE_FIELDS, "prompt_count")
_SET_FIELDS: Final = (
    *_CURVE_FIELDS,
    "reward_v2_mean",
    "judge_errors",
    "prompt_count",
)


@final
class ArtifactSafetyError(ValueError):
    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain one stable content-free safety rejection code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"artifact safety rejected ({self.code})"


class WandbRun(Protocol):
    def log(self, data: Mapping[str, float], *, step: int) -> None: ...


@final
class WandbSafeLogger:
    def __init__(self, run: WandbRun) -> None:
        """Bind aggregate-only telemetry to one W&B-compatible run."""
        self._run = run

    def log_evaluation(
        self, report: EvaluationReport, *, step: int
    ) -> dict[str, float]:
        payload = wandb_payload(report)
        self._run.log(payload, step=step)
        return payload


def wandb_payload(report: EvaluationReport) -> dict[str, float]:
    payload: dict[str, float] = {}
    for metric in report.rates:
        if metric.diagnostic_only:
            _validate_local_diagnostic(metric.name)
            continue
        _add_rate(payload, metric)
    for paired in report.paired:
        prefix = _metric_prefix(paired.name)
        payload[f"{prefix}/paired_delta"] = paired.interval.delta
        payload[f"{prefix}/ci_lower"] = paired.interval.lower
        payload[f"{prefix}/ci_upper"] = paired.interval.upper
    for name, value in (
        ("mean", report.model_turns.mean),
        ("p50", report.model_turns.p50),
        ("p95", report.model_turns.p95),
        ("p99", report.model_turns.p99),
    ):
        payload[f"eval/agent_loop/model_turns/{name}"] = value
    _add_reward(payload, report.reward)
    validate_wandb_payload(payload)
    return payload


def curve_payload(report: EvaluationReport) -> dict[str, float]:
    """Per-set, per-language series for one report (numbers only).

    Keys are ``eval/<set>/...`` so a derived monitor report logged at a full
    step lands on the monitor series. Values that have no denominator are left
    out rather than logged as zero.
    """
    prefix = f"eval/{report.evaluation_set}"
    payload = _set_series(prefix, report)
    for language in report.languages:
        if language.language not in _LANGUAGES:
            code = "metric_name_invalid"
            raise ArtifactSafetyError(code)
        head = f"{prefix}/language/{language.language}"
        payload[f"{head}/prompt_count"] = float(language.prompt_count)
        _add_curve(
            payload,
            head,
            language.stable_at_1,
            language.stable_delta,
            language.reward_hybrid_mean,
            language.judge_pass_rate,
        )
    for aggregate in report.language_aggregates:
        _add_curve(
            payload,
            f"{prefix}/{aggregate.unit}",
            aggregate.stable_at_1,
            aggregate.stable_delta,
            aggregate.reward_hybrid_mean,
            aggregate.judge_pass_rate,
        )
    validate_wandb_payload(payload)
    return payload


def _set_series(prefix: str, report: EvaluationReport) -> dict[str, float]:
    payload: dict[str, float] = {f"{prefix}/prompt_count": float(report.prompt_count)}
    stable = next(
        (metric.rate for metric in report.rates if metric.name == "stable_at_1"), None
    )
    hybrid = report.hybrid
    _add_curve(
        payload,
        prefix,
        stable,
        None if stable is None else stable - report.tolerances.baseline_stable_at_1,
        None if hybrid is None else hybrid.mean,
        None if hybrid is None else hybrid.judge_pass_rate,
    )
    if report.reward.mean is not None:
        payload[f"{prefix}/reward_v2_mean"] = report.reward.mean
    if hybrid is not None:
        payload[f"{prefix}/judge_errors"] = float(hybrid.judge_errors)
    return payload


def _add_curve(  # noqa: PLR0913 - the four series of one curve head
    payload: dict[str, float],
    head: str,
    stable_at_1: float | None,
    stable_delta: float | None,
    reward_hybrid_mean: float | None,
    judge_pass_rate: float | None,
) -> None:
    for field, value in zip(
        _CURVE_FIELDS,
        (stable_at_1, stable_delta, reward_hybrid_mean, judge_pass_rate),
        strict=True,
    ):
        if value is not None:
            payload[f"{head}/{field}"] = value


def validate_wandb_payload(payload: Mapping[str, float]) -> None:
    allowed = _allowed_wandb_keys()
    for key, value in payload.items():
        if key not in allowed:
            code = "wandb_field_invalid"
            raise ArtifactSafetyError(code)
        if type(value) not in {int, float} or not math.isfinite(value):
            code = "wandb_value_invalid"
            raise ArtifactSafetyError(code)


def _add_rate(payload: dict[str, float], metric: RateMetric) -> None:
    prefix = _metric_prefix(metric.name)
    payload[f"{prefix}/count"] = float(metric.count)
    payload[f"{prefix}/valid_denominator"] = float(metric.valid_denominator)
    payload[f"{prefix}/rate"] = 0.0 if metric.rate is None else metric.rate


def _add_reward(payload: dict[str, float], reward: RewardSummary) -> None:
    payload["eval/reward/scored"] = float(reward.scored)
    payload["eval/reward/none_exclusions"] = float(reward.none_exclusions)
    payload["eval/reward/positive_variance_groups"] = float(
        reward.positive_variance_groups
    )
    for name, value in (
        ("mean", reward.mean),
        ("p50", reward.p50),
        ("p95", reward.p95),
        ("p99", reward.p99),
    ):
        if value is not None:
            payload[f"eval/reward/reward_v2/{name}"] = value
    for component in reward.component_metrics:
        if component.name not in _REWARD_COMPONENTS:
            code = "metric_name_invalid"
            raise ArtifactSafetyError(code)
        prefix = f"eval/reward/component_{component.name}"
        payload[f"{prefix}/total"] = component.total
        payload[f"{prefix}/valid_denominator"] = float(component.valid_denominator)
        if component.mean is not None:
            payload[f"{prefix}/mean"] = component.mean


def _metric_prefix(name: str) -> str:
    if name.startswith("terminal/"):
        leaf = name.removeprefix("terminal/")
        if leaf not in _TERMINAL_METRICS:
            code = "metric_name_invalid"
            raise ArtifactSafetyError(code)
        return f"eval/terminal/{leaf}"
    if _SAFE_NAME.fullmatch(name) is None:
        code = "metric_name_invalid"
        raise ArtifactSafetyError(code)
    if name in _TOOL_CALL_METRICS:
        return f"eval/tool_call/{name}"
    if name in _REWARD_METRICS:
        return f"eval/reward/{name}"
    if name in _AGENT_LOOP_METRICS:
        return f"eval/agent_loop/{name}"
    code = "metric_name_invalid"
    raise ArtifactSafetyError(code)


def _validate_local_diagnostic(name: str) -> None:
    prefix = "edit_failure/"
    leaf = name.removeprefix(prefix)
    sensitive = ("api_key", "prompt", "source", "code", "tool_output", "reasoning")
    if (
        not name.startswith(prefix)
        or _SAFE_NAME.fullmatch(leaf) is None
        or any(token in leaf for token in sensitive)
    ):
        code = "metric_name_invalid"
        raise ArtifactSafetyError(code)


def _allowed_wandb_keys() -> frozenset[str]:
    rate_prefixes = (
        *(f"eval/tool_call/{name}" for name in _TOOL_CALL_METRICS),
        *(f"eval/agent_loop/{name}" for name in _AGENT_LOOP_METRICS - {"model_turns"}),
        *(f"eval/terminal/{name}" for name in _TERMINAL_METRICS),
        *(f"eval/reward/{name}" for name in _REWARD_METRICS),
    )
    rate_keys = {
        f"{prefix}/{field}" for prefix in rate_prefixes for field in _RATE_FIELDS
    }
    paired_keys = {
        f"{_metric_prefix(name)}/{field}"
        for name in ("stable_at_1", "exhaustion", "protocol_nudge", "model_turns")
        for field in ("paired_delta", "ci_lower", "ci_upper")
    }
    fixed_keys = {
        *(
            f"eval/agent_loop/model_turns/{name}"
            for name in ("mean", "p50", "p95", "p99")
        ),
        "eval/reward/scored",
        "eval/reward/none_exclusions",
        "eval/reward/positive_variance_groups",
        *(f"eval/reward/reward_v2/{name}" for name in ("mean", "p50", "p95", "p99")),
        *(
            f"eval/reward/component_{component}/{field}"
            for component in _REWARD_COMPONENTS
            for field in ("total", "valid_denominator", "mean")
        ),
    }
    curve_keys = {
        f"eval/{name}/{field}" for name in _EVALUATION_SETS for field in _SET_FIELDS
    }
    curve_keys |= {
        f"eval/{name}/language/{language}/{field}"
        for name in _EVALUATION_SETS
        for language in _LANGUAGES
        for field in _LANGUAGE_FIELDS
    }
    curve_keys |= {
        f"eval/{name}/{unit}/{field}"
        for name in _EVALUATION_SETS
        for unit in ("macro_language", "micro_input")
        for field in _CURVE_FIELDS
    }
    return frozenset(rate_keys | paired_keys | fixed_keys | curve_keys)
