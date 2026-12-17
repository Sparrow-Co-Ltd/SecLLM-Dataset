"""Convert live agent outcomes into content-free evaluation aggregates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from secllm_grpo.evaluation.evaluation_metrics import (
    aggregate_rates,
    quantiles,
    reward_summary,
)
from secllm_grpo.evaluation.evaluation_schema import (
    EvaluationTrajectory,
    RewardComponent,
)
from secllm_grpo.readiness.readiness_schema import CohortSummary
from secllm_grpo.rewards.rewards import RewardInput, TerminalCause, reward_v2

if TYPE_CHECKING:
    from secllm_grpo.harness.port import FixOutcome

_PROTOCOL_CAUSES: Final = {"protocol_error", "protocol_broken"}
_PROMPTS: Final = 315


def evaluation_row(
    outcome: FixOutcome, *, prompt_id: str, seed_slot: int
) -> EvaluationTrajectory:
    """Project a live result without retaining prompt, code, or response text."""
    passed = bool(outcome.response.is_success)
    terminal = TerminalCause(outcome.terminal_cause)
    rejects = sum(not attempt["passed"] for attempt in outcome.attempts)
    protocol_error = outcome.terminal_cause in _PROTOCOL_CAUSES
    reward_input = RewardInput(
        terminal_cause=terminal,
        passed=passed,
        verifier_rejects=rejects,
        edit_errors=outcome.edit_errors,
        protocol_error=protocol_error,
        nudged=outcome.nudges > 0,
        turns=outcome.model_turns,
    )
    reward = reward_v2(reward_input)
    return EvaluationTrajectory(
        prompt_id=prompt_id,
        seed_slot=seed_slot,
        missing_tool_calls=outcome.nudges,
        malformed_tool_calls=0,
        unknown_tool_calls=0,
        denied_tool_calls=0,
        tool_argument_parse_errors=0,
        tool_call_opportunities=outcome.model_turns,
        edit_calls=outcome.edit_calls,
        edit_errors=outcome.edit_errors,
        edit_failure_kinds=tuple(outcome.edit_failure_kinds),
        submit_calls=len(outcome.attempts),
        verifier_rejections=rejects,
        nudges=outcome.nudges,
        model_turns=outcome.model_turns,
        completion_tokens=outcome.output_tokens,
        elapsed_seconds=outcome.graph_elapsed_sec,
        terminal_cause=outcome.terminal_cause,
        passed=passed,
        timed_out=outcome.terminal_cause == "wall_clock",
        reward_v2=reward,
        reward_components=_components(reward_input, reward),
    )


def summarize(
    rows: tuple[EvaluationTrajectory, ...],
    *,
    group_size: Literal[4, 8],
    trajectory_count: Literal[1260, 2520],
) -> CohortSummary:
    """Aggregate one complete 315-prompt G8 or G4 cohort."""
    if (
        len(rows) != trajectory_count
        or len({row.prompt_id for row in rows}) != _PROMPTS
    ):
        detail = "baseline cohort cardinality mismatch"
        raise ValueError(detail)
    return CohortSummary(
        group_size=group_size,
        prompt_count=315,
        trajectory_count=trajectory_count,
        rates=aggregate_rates(rows),
        model_turns=quantiles(tuple(float(row.model_turns) for row in rows)),
        completion_length=quantiles(
            tuple(float(row.completion_tokens) for row in rows)
        ),
        wall_clock=quantiles(tuple(row.elapsed_seconds for row in rows)),
        reward=reward_summary(rows),
    )


def _components(
    value: RewardInput, reward: float | None
) -> tuple[RewardComponent, ...]:
    if reward is None:
        return ()
    if value.terminal_cause is not TerminalCause.PASS:
        return (RewardComponent(name="terminal", value=reward),)
    return (
        RewardComponent(name="terminal", value=1.0),
        RewardComponent(name="verifier", value=-0.10 * min(value.verifier_rejects, 2)),
        RewardComponent(name="edit", value=-0.08 * min(value.edit_errors, 3)),
        RewardComponent(name="protocol", value=-0.15 * value.protocol_error),
        RewardComponent(name="nudge", value=-0.10 * value.nudged),
        RewardComponent(
            name="turn",
            value=-0.10 * min(max((value.turns - 4) / 8, 0), 1),
        ),
    )
