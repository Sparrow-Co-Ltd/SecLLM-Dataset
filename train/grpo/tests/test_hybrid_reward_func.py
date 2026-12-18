from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from secllm_grpo.training.reward_func import AgentRewardFunc, RewardFieldError

if TYPE_CHECKING:
    from pydantic import JsonValue


def columns() -> dict[str, list[JsonValue]]:
    return {
        "terminal_cause": ["pass", "pass", "agent_stop", "internal_error", "pass"],
        "passed": [True, True, False, False, True],
        "verifier_rejects": [0, 1, 0, 0, 0],
        "edit_errors": [0, 0, 0, 0, 0],
        "protocol_error": [False] * 5,
        "internal_error_kind": [None] * 5,
        "nudged": [False] * 5,
        "turns": [4] * 5,
        "reward_v2": [1.0, 0.9, -0.2, None, 1.0],
        "judge_verdict": ["pass", "fail", None, None, None],
        "judge_status": ["scored", "cached", "skipped", "skipped", "error"],
        "reward_hybrid": [1.0, 0.4, -0.2, None, None],
    }


def test_hybrid_reward_consumes_one_validated_score_per_row() -> None:
    # Given: scored, cached, generation-failed, infrastructure and judge-error rows.
    reward = AgentRewardFunc("hybrid")
    # When: TRL passes the published columns to its only reward function.
    scores = reward([], [], [[1]] * 5, log_metric=None, **columns())
    # Then: tiered scores and exclusions survive without adding v2 again.
    assert scores == [1.0, 0.4, -0.2, None, None]
    assert reward.__name__ == "reward_hybrid"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reward_hybrid", 0.7),
        ("reward_v2", 0.7),
        ("judge_status", "disabled"),
        ("judge_verdict", None),
        ("reward_hybrid", float("nan")),
        ("passed", "false"),
    ],
)
def test_hybrid_reward_rejects_inconsistent_publication(
    field: str,
    value: JsonValue,
) -> None:
    # Given: one tampered successful row in an otherwise aligned publication.
    fields = columns()
    fields[field][0] = value
    # When/Then: trainer rejects it before optimization.
    with pytest.raises(RewardFieldError):
        _ = AgentRewardFunc("hybrid")([], [], [[1]] * 5, log_metric=None, **fields)


def test_v2_preserves_model_protocol_internal_error() -> None:
    # Given: the error kind distinguishes policy failure from infrastructure.
    fields = columns()
    fields["internal_error_kind"][3] = "model_protocol_error"
    # When: v2 is selected explicitly.
    scores = AgentRewardFunc("v2")([], [], [[1]] * 5, log_metric=None, **fields)
    # Then: it remains a scored -0.05 instead of becoming None.
    assert scores[3] == -0.05
