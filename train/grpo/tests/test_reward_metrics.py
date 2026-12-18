from __future__ import annotations

import math
from typing import TYPE_CHECKING

from secllm_grpo.training.reward_func import AgentRewardFunc

if TYPE_CHECKING:
    from pydantic import JsonValue


def test_trainer_callback_logs_tiers_and_group_variance() -> None:
    # Given scored/cached, generation failure, infrastructure, and judge error rows.
    columns: dict[str, list[JsonValue]] = {
        "terminal_cause": ["pass", "pass", "agent_stop", "internal_error", "pass"],
        "passed": [True, True, False, False, True],
        "verifier_rejects": [0, 1, 0, 0, 0],
        "edit_errors": [0] * 5,
        "protocol_error": [False] * 5,
        "internal_error_kind": [None] * 5,
        "nudged": [False] * 5,
        "turns": [4] * 5,
        "reward_v2": [1.0, 0.9, -0.2, None, 1.0],
        "judge_verdict": ["pass", "fail", None, None, None],
        "judge_status": ["scored", "cached", "skipped", "skipped", "error"],
        "reward_hybrid": [1.0, 0.4, -0.2, None, None],
        "group_id": ["a", "a", "b", "c", "c"],
    }
    logged: dict[str, float] = {}
    # When TRL provides its scalar logging callback.
    scores = AgentRewardFunc("hybrid")(
        [],
        [],
        [[1]] * 5,
        log_metric=logged.__setitem__,
        **columns,
    )
    # Then aggregates retain all exclusions without exposing group identities.
    assert scores == [1.0, 0.4, -0.2, None, None]
    expected = {
        "reward/v2_mean": 0.675,
        "reward/hybrid_mean": 0.4,
        "judge/pass_rate": 0.5,
        "judge/error_count": 1.0,
        "judge/skipped_count": 2.0,
        "judge/cache_hits": 1.0,
        "rollout/nudged_rows": 0.0,
        "reward/nudge_floor_count": 0.0,
        "reward/excluded_count": 2.0,
        "reward/group_variance_mean": 0.045,
        "reward/group_zero_count": 1.0,
        "reward/group_positive_count": 1.0,
        "reward/group_all_none_count": 1.0,
    }
    assert logged.keys() == expected.keys()
    assert all(math.isclose(logged[name], value) for name, value in expected.items())
    assert all(math.isfinite(value) for value in logged.values())


def test_v2_callback_omits_rates_without_judged_candidates() -> None:
    # Given an infrastructure-only group in legacy mode.
    columns: dict[str, list[JsonValue]] = {
        "terminal_cause": ["internal_error"],
        "passed": [False],
        "verifier_rejects": [0],
        "edit_errors": [0],
        "protocol_error": [False],
        "nudged": [False],
        "turns": [1],
        "group_id": ["private-id"],
    }
    logged: dict[str, float] = {}
    # When training logs an entirely excluded batch.
    scores = AgentRewardFunc()([], [], [[1]], log_metric=logged.__setitem__, **columns)
    # Then undefined means and rates are omitted rather than NaN or zero.
    assert scores == [None]
    assert "judge/pass_rate" not in logged
    assert "reward/v2_mean" not in logged
    assert "reward/hybrid_mean" not in logged
    assert "reward/group_variance_mean" not in logged
    assert logged["reward/group_all_none_count"] == 1.0
