from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from secllm_grpo.rewards.rewards import (
    GroupVariance,
    InternalErrorKind,
    RewardInput,
    TerminalCause,
    classify_group_variance,
    reward_v2,
)


@pytest.mark.parametrize(
    ("terminal", "passed", "error_kind", "expected"),
    [
        (TerminalCause.PASS, True, None, 1.0),
        (TerminalCause.RECURSION_LIMIT, True, None, -0.30),
        (TerminalCause.BUDGET_EXHAUSTED, False, None, -0.30),
        (TerminalCause.WALL_CLOCK, False, None, -0.30),
        (TerminalCause.EDIT_EXHAUSTED, False, None, -0.20),
        (TerminalCause.AGENT_STOP, False, None, -0.20),
        (TerminalCause.PROTOCOL_ERROR, False, None, -0.05),
        (TerminalCause.PROTOCOL_BROKEN, True, None, -0.05),
        (TerminalCause.CONNECTION_ERROR, True, None, None),
        (TerminalCause.UNSUPPORTED_INPUT, False, None, None),
        (TerminalCause.INTERNAL_ERROR, False, None, None),
        (TerminalCause.INTERNAL_ERROR, False, "model_protocol_error", -0.05),
    ],
)
def test_reward_v2_uses_terminal_precedence(
    terminal: TerminalCause,
    *,
    passed: bool,
    error_kind: InternalErrorKind | None,
    expected: float | None,
) -> None:
    # Given: every terminal category, including misleading passed flags.
    reward_input = RewardInput(
        terminal_cause=terminal,
        passed=passed,
        verifier_rejects=0,
        edit_errors=0,
        protocol_error=False,
        nudged=False,
        turns=4,
        internal_error_kind=error_kind,
    )

    # When: reward_v2 applies explicit terminal precedence.
    actual = reward_v2(reward_input)

    # Then: the terminal category controls scoring.
    assert actual == expected


@pytest.mark.parametrize(
    "case",
    [
        (1, 1, False, False, 4, 0.82),
        (9, 9, True, True, 12, 0.51),
        (0, 0, False, False, 8, 0.95),
        (0, 0, False, False, 20, 0.90),
    ],
)
def test_reward_v2_applies_exact_caps_floor_and_turn_penalty(
    case: tuple[int, int, bool, bool, int, float],
) -> None:
    # Given: a stable PASS with specified process telemetry.
    rejects, edits, protocol, nudged, turns, expected = case
    reward_input = RewardInput(
        terminal_cause=TerminalCause.PASS,
        passed=True,
        verifier_rejects=rejects,
        edit_errors=edits,
        protocol_error=protocol,
        nudged=nudged,
        turns=turns,
    )

    # When: the deterministic formula is evaluated.
    actual = reward_v2(reward_input)

    # Then: caps, floor, and fractional turn cost are exact.
    assert actual == expected


def test_reward_input_rejects_unknown_terminal_and_invalid_counts() -> None:
    # Given/When/Then: malformed boundary values fail before calculation.
    with pytest.raises(ValidationError):
        _ = RewardInput.model_validate(
            {
                "terminal_cause": "future_terminal",
                "passed": True,
                "verifier_rejects": -1,
                "edit_errors": 0,
                "protocol_error": False,
                "nudged": False,
                "turns": math.inf,
            },
        )


@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ((None, None, None, None), GroupVariance.ALL_NONE),
        ((None, 0.5, 0.5, None), GroupVariance.ZERO),
        ((None, 0.5, 0.6, None), GroupVariance.POSITIVE),
    ],
)
def test_group_variance_excludes_none_without_hiding_all_none(
    rewards: tuple[float | None, ...],
    expected: GroupVariance,
) -> None:
    # Given/When: a reward group may contain excluded completions.
    actual = classify_group_variance(rewards)

    # Then: all-None, zero, and positive variance remain distinct.
    assert actual is expected
