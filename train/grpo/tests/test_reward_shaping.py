"""GRPO-LEAD length shaping and difficulty weighting (arXiv 2504.09696)."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import pstdev
from typing import TYPE_CHECKING, cast, final

import pytest
from pydantic import ValidationError

from secllm_grpo.cli.backends import BackendError, LiveSession
from secllm_grpo.rewards.hybrid import judge_accepted
from secllm_grpo.rewards.length import LengthShaping, length_bonus
from secllm_grpo.training.difficulty import (
    ZERO_ADVANTAGE,
    DifficultyRows,
    DifficultyWeightError,
    DifficultyWeighting,
    difficulty_inputs,
    difficulty_trainer_class,
    group_pass_rates,
    logistic_weight,
    weight_advantages,
)
from secllm_grpo.training.nudge_policy import NUDGE_FLOOR
from secllm_grpo.training.reward_func import AgentRewardFunc, RewardFieldError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pydantic import JsonValue

    from secllm_grpo.training.kl_diagnostics import ScoringBase

_LIVE = Path(__file__).parents[1] / "configs/live"
_PAPER = DifficultyWeighting(renormalize=False, nudged_positive_cap=None)


def _close(actual: float, expected: float, tolerance: float = 1e-9) -> bool:
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance)


def _all_close(actual: tuple[float, ...], expected: list[float]) -> bool:
    return len(actual) == len(expected) and all(
        _close(left, right) for left, right in zip(actual, expected, strict=True)
    )


def _expected_bonus(
    lengths: list[int], index: int, alpha: float, floor: float
) -> float:
    mean = sum(lengths) / len(lengths)
    spread = max(pstdev(lengths), floor * mean)
    return round(math.exp(-alpha * (lengths[index] - mean) / spread) - 1.0, 10)


# --- length bonus -------------------------------------------------------------------


def test_length_bonus_follows_the_grpo_lead_curve_among_accepted_rows() -> None:
    # Given: three accepted rows and one rejected row of one prompt group.
    accepted = [400, 600, 800]
    # When: the default shaping scores the group.
    bonus = length_bonus(
        ["g"] * 4, [True, True, True, False], [*accepted, 50], LengthShaping()
    )
    # Then: exp(-0.05 z) - 1 over the accepted rows; shorter gains, longer loses.
    assert bonus[:3] == [_expected_bonus(accepted, i, 0.05, 0.10) for i in range(3)]
    assert bonus[0] > 0.0
    assert bonus[1] == 0.0
    assert bonus[2] < 0.0
    assert bonus[3] == 0.0


def test_rejected_rows_and_a_lone_accepted_row_are_not_shaped() -> None:
    # Given: group a has one accepted row, group b none; lengths differ widely.
    groups = ["a", "a", "a", "b", "b"]
    accepted = [True, False, False, False, False]
    # When: shaping runs.
    bonus = length_bonus(groups, accepted, [10, 9000, 50, 1, 2], LengthShaping())
    # Then: nothing to compare means no bonus for anyone.
    assert bonus == [0.0] * 5


def test_sigma_floor_keeps_near_identical_lengths_from_a_full_unit_of_z() -> None:
    # Given: two accepted rows 9 tokens apart.
    groups, accepted, lengths = ["g", "g"], [True, True], [551, 560]
    # When: shaping with the default floor and with no floor.
    floored = length_bonus(groups, accepted, lengths, LengthShaping())
    plain = length_bonus(groups, accepted, lengths, LengthShaping(sigma_floor=0.0))
    # Then: the floor shrinks the signal to well under a hundredth.
    assert max(abs(value) for value in floored) < 0.005
    assert min(abs(value) for value in plain) > 0.04


def test_every_accepted_row_stays_above_any_judge_fail() -> None:
    # Given: the most lopsided group of eight, one huge outlier among accepted rows.
    lengths = [100] * 7 + [100_000]
    # When: shaping with the default strength.
    bonus = length_bonus(["g"] * 8, [True] * 8, lengths, LengthShaping())
    # Then: |z| <= sqrt(7) bounds the bonus, so 0.8 + bonus > 0.5.
    assert _close(min(bonus), math.exp(-0.05 * math.sqrt(7)) - 1.0)
    assert 0.8 + min(bonus) > 0.5
    assert max(bonus) < 0.15


def test_alpha_is_capped_where_the_ordering_still_holds() -> None:
    # Then: 0.13 keeps the longest of eight accepted rows above a judge fail; 0.14 not.
    assert 0.8 + math.exp(-0.13 * math.sqrt(7)) - 1.0 > 0.5
    assert 0.8 + math.exp(-0.14 * math.sqrt(7)) - 1.0 < 0.5
    _ = LengthShaping(alpha=0.13)
    with pytest.raises(ValidationError):
        _ = LengthShaping(alpha=0.14)


def test_length_bonus_rejects_misaligned_or_negative_lengths() -> None:
    with pytest.raises(ValueError, match="length_columns_mismatch"):
        _ = length_bonus(["g"], [True, True], [1, 2], LengthShaping())
    with pytest.raises(ValueError, match="length_negative"):
        _ = length_bonus(["g", "g"], [True, True], [1, -2], LengthShaping())


def test_acceptance_is_the_judge_verdict_on_a_scored_row() -> None:
    assert judge_accepted("pass", 0.68)
    assert not judge_accepted("fail", 0.5)
    assert not judge_accepted(None, NUDGE_FLOOR)
    assert not judge_accepted("pass", None)


# --- reward function ----------------------------------------------------------------


def _columns() -> dict[str, list[JsonValue]]:
    """One group: two judge passes, a judge fail, and a failed generation."""
    return {
        "terminal_cause": ["pass", "pass", "pass", "agent_stop"],
        "passed": [True, True, True, False],
        "verifier_rejects": [0] * 4,
        "edit_errors": [0] * 4,
        "protocol_error": [False] * 4,
        "internal_error_kind": [None] * 4,
        "nudged": [False] * 4,
        "turns": [4] * 4,
        "reward_v2": [1.0, 1.0, 1.0, -0.2],
        "judge_verdict": ["pass", "pass", "fail", None],
        "judge_status": ["scored", "cached", "scored", "skipped"],
        "reward_hybrid": [1.0, 1.0, 0.5, -0.2],
        "group_id": ["7:p"] * 4,
        "server_generated_tokens": [300, 500, 200, 900],
    }


def test_length_shaping_moves_only_accepted_rows_and_keeps_hybrid_canonical() -> None:
    # Given: the published columns of one group and a metric sink.
    logged: dict[str, float] = {}
    reward = AgentRewardFunc("hybrid", length_shaping=LengthShaping())
    # When: TRL scores the batch.
    scores = reward([], [], [[1]] * 4, log_metric=logged.__setitem__, **_columns())
    # Then: 300 vs 500 tokens is z = -1/+1; the fail and the failure are untouched.
    assert scores == [
        round(1.0 + math.exp(0.05) - 1.0, 10),
        round(1.0 + math.exp(-0.05) - 1.0, 10),
        0.5,
        -0.2,
    ]
    assert _close(logged["reward/hybrid_mean"], (1.0 + 1.0 + 0.5 - 0.2) / 4)
    assert logged["reward/accepted_tokens_mean"] == 400.0
    assert _close(
        logged["reward/length_bonus_abs_mean"], (math.exp(0.05) - math.exp(-0.05)) / 2
    )


def test_without_length_shaping_the_hybrid_reward_is_unchanged() -> None:
    reward = AgentRewardFunc("hybrid")
    scores = reward([], [], [[1]] * 4, log_metric=None, **_columns())
    assert scores == [1.0, 1.0, 0.5, -0.2]


def test_nudge_floored_rows_are_never_shaped() -> None:
    # Given: under the autonomy floor, a nudged pass is published at the floor.
    fields = _columns()
    fields["nudged"][1] = True
    fields["reward_v2"][1] = 0.9
    fields["judge_verdict"][1] = None
    fields["judge_status"][1] = "nudge_floor"
    fields["reward_hybrid"][1] = NUDGE_FLOOR
    reward = AgentRewardFunc("hybrid", "autonomy_floor", LengthShaping())
    # When: TRL scores the batch.
    scores = reward([], [], [[1]] * 4, log_metric=None, **fields)
    # Then: the floor stays exact and the lone remaining pass has no comparison.
    assert scores == [1.0, NUDGE_FLOOR, 0.5, -0.2]


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("server_generated_tokens", None, "length_tokens_missing"),
        ("server_generated_tokens", [300, 500, 200], "length_tokens_invalid"),
        ("server_generated_tokens", [300, -1, 200, 900], "length_tokens_invalid"),
        ("server_generated_tokens", [300, True, 200, 900], "length_tokens_invalid"),
        ("group_id", None, "length_group_missing"),
    ],
)
def test_length_shaping_rejects_missing_or_invalid_columns(
    field: str, value: list[JsonValue] | None, code: str
) -> None:
    fields = _columns()
    if value is None:
        del fields[field]
    else:
        fields[field] = value
    reward = AgentRewardFunc("hybrid", length_shaping=LengthShaping())
    with pytest.raises(RewardFieldError, match=code):
        _ = reward([], [], [[1]] * 4, log_metric=None, **fields)


def test_length_shaping_requires_the_hybrid_reward() -> None:
    with pytest.raises(RewardFieldError, match="length_shaping_requires_hybrid"):
        _ = AgentRewardFunc("v2", length_shaping=LengthShaping())


# --- difficulty weighting -----------------------------------------------------------


def _rows(
    rates: Sequence[float | None],
    accepted: list[bool],
    *,
    nudged: list[bool] | None = None,
    trained: list[bool] | None = None,
) -> DifficultyRows:
    size = len(rates)
    return DifficultyRows(
        rates=tuple(rates),
        accepted=tuple(accepted),
        nudged=tuple(nudged or [False] * size),
        trained=tuple(trained or [True] * size),
    )


def test_logistic_weight_reproduces_the_paper_curve() -> None:
    # Then: A=0.4, B=1.5, rho0=0.75, k=10 as published.
    assert _close(logistic_weight(0.0, _PAPER), 1.4994, 1e-4)
    assert _close(logistic_weight(0.75, _PAPER), 0.95)
    assert _close(logistic_weight(1.0, _PAPER), 0.4834, 1e-4)
    assert logistic_weight(0.25, _PAPER) > logistic_weight(0.5, _PAPER)


def test_group_pass_rates_count_only_scored_rows() -> None:
    rates = group_pass_rates(
        ["a", "a", "a", "a", "b", "b"],
        [True, False, False, False, False, False],
        [True, True, True, False, False, False],
    )
    assert rates == [1 / 3] * 4 + [None, None]


def test_binary_outcomes_reproduce_the_paper_weights() -> None:
    # Given: a hard group (1 of 4 solved) and an easy group (3 of 4 solved), 0/1-like.
    hard = [0.75, -0.25, -0.25, -0.25]
    easy = [0.25, 0.25, 0.25, -0.75]
    rows = _rows(
        [0.25] * 4 + [0.75] * 4,
        [True, False, False, False, True, True, True, False],
    )
    # When: the paper's weights are applied without renormalising.
    weighted = weight_advantages(hard + easy, rows, _PAPER)
    # Then: successes take w(rho), failures w(1 - rho), exactly as GRPO-LEAD.
    w_hard, w_easy = logistic_weight(0.25, _PAPER), logistic_weight(0.75, _PAPER)
    assert _all_close(
        weighted.values,
        [0.75 * w_hard, *(-0.25 * w_easy,) * 3, *(0.25 * w_easy,) * 3, -0.75 * w_hard],
    )
    assert weighted.scale == 1.0


def test_an_accepted_row_below_its_group_mean_is_still_weighted_as_a_success() -> None:
    # Given: an easy group where a penalised pass (0.8) sits under the mean.
    advantages = [0.1, 0.1, -0.1, -0.1]
    rows = _rows([0.75] * 4, [True, True, True, False])
    # When: weights are applied.
    weighted = weight_advantages(advantages, rows, _PAPER)
    # Then: the accepted row takes the success weight w(0.75), not the failure one.
    success, failure = logistic_weight(0.75, _PAPER), logistic_weight(0.25, _PAPER)
    assert _all_close(
        weighted.values, [0.1 * success, 0.1 * success, -0.1 * success, -0.1 * failure]
    )


def test_single_outcome_groups_keep_weight_one_and_stay_zero_sum() -> None:
    # Given: an all-pass group spread only by length shaping, an all-fail graded group.
    all_pass = [0.05, -0.02, -0.03]
    all_fail = [0.4, -0.2, -0.2]
    rows = _rows([1.0] * 3 + [0.0] * 3, [True] * 3 + [False] * 3)
    # When: weights are applied.
    weighted = weight_advantages(all_pass + all_fail, rows, _PAPER)
    # Then: nothing changes, so each group still sums to zero.
    assert _all_close(weighted.values, all_pass + all_fail)
    assert _close(sum(weighted.values[:3]), 0.0)
    assert weighted.weight_mean == 1.0


def test_float32_leftovers_of_equal_rewards_count_as_zero() -> None:
    # Given: TRL's float32 group mean of eight equal rewards is not exact.
    rows = _rows([0.5] * 8, [True] * 4 + [False] * 4)
    # When: weights are applied.
    weighted = weight_advantages([-5.96e-08] * 8, rows, DifficultyWeighting())
    # Then: the rows are exactly zero and do not enter the weight statistics.
    assert weighted.values == (0.0,) * 8
    assert weighted.weight_mean is None
    assert weighted.scale == 1.0
    assert ZERO_ADVANTAGE > 5.96e-08


def test_renormalising_keeps_the_loss_bearing_total_absolute_advantage() -> None:
    # Given: a hard group, an easy group, and one truncated row the loss never sees.
    advantages = [0.6, -0.2, -0.2, -0.2, 0.1, 0.1, 0.1, -0.3, 5.0]
    rows = _rows(
        [0.25] * 4 + [0.75] * 4 + [0.5],
        [True, False, False, False, True, True, True, False, True],
        trained=[True] * 8 + [False],
    )
    # When: the default weighting renormalises.
    weighted = weight_advantages(advantages, rows, DifficultyWeighting())
    # Then: the trained rows' total |A| is unchanged; the untrained row is ignored.
    assert _close(
        sum(abs(value) for value in weighted.values[:8]),
        sum(abs(value) for value in advantages[:8]),
    )
    assert weighted.scale != 1.0


def test_an_accepted_nudged_success_never_gets_a_weight_above_the_cap() -> None:
    # Given: a nudged success and a nudged failure in a hard group.
    weighting = DifficultyWeighting(renormalize=False)
    rows = _rows([0.125, 0.125], [True, False], nudged=[True, True])
    # When: weights are applied.
    weighted = weight_advantages([0.5, -0.5], rows, weighting)
    # Then: the success is capped at 1.0, the failure keeps w(1 - rho).
    assert _close(weighted.values[0], 0.5)
    assert _close(weighted.values[1], -0.5 * logistic_weight(0.875, weighting))
    assert weighted.capped_rows == 1


def test_weighting_rejects_misaligned_or_non_finite_advantages() -> None:
    with pytest.raises(DifficultyWeightError, match="difficulty_rows_mismatch"):
        _ = weight_advantages([0.1], _rows([0.5, 0.5], [True, False]), _PAPER)
    with pytest.raises(DifficultyWeightError, match="advantage_not_finite"):
        _ = weight_advantages([math.nan], _rows([0.5], [True]), _PAPER)


def test_weighting_parameters_are_bounded() -> None:
    with pytest.raises(ValidationError):
        _ = DifficultyWeighting(low=1.5, high=0.4)
    with pytest.raises(ValidationError):
        _ = DifficultyWeighting(steepness=1000.0)


def _meta(
    verdicts: list[str | None], rewards: list[float | None], nudged: list[bool]
) -> list[dict[str, object]]:
    return [
        {
            "group_id": "3:p",
            "judge_verdict": verdict,
            "reward_hybrid": reward,
            "nudged": was_nudged,
        }
        for verdict, reward, was_nudged in zip(verdicts, rewards, nudged, strict=True)
    ]


def test_difficulty_inputs_read_the_rollout_row_metadata() -> None:
    # Given: a pass, a fail, a nudge-floored row, an excluded judge error, and a
    # truncated row that was not kept for prefix training.
    meta = _meta(
        ["pass", "fail", None, None, "pass"],
        [1.0, 0.5, NUDGE_FLOOR, None, 1.0],
        [False, False, True, False, False],
    )
    meta[4] |= {"truncated": True, "prefix_trained": False}
    # When: the trainer derives its weighting inputs.
    rows = difficulty_inputs(meta)
    # Then: 2 accepted of 4 scored rows; the excluded row does not count.
    assert rows.rates == (0.5,) * 5
    assert rows.accepted == (True, False, False, False, True)
    assert rows.nudged == (False, False, True, False, False)
    assert rows.trained == (True, True, True, True, False)


def test_difficulty_inputs_reject_rows_without_reward_fields() -> None:
    with pytest.raises(DifficultyWeightError, match="difficulty_meta_invalid"):
        _ = difficulty_inputs([{"group_id": "3:p", "nudged": False}])


@final
class _Tensor:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        return list(self.values)

    def new_tensor(self, data: list[float]) -> _Tensor:
        return _Tensor(data)


class _FakeTrainer:
    def __init__(self, advantages: list[float]) -> None:
        self.advantages: list[float] = advantages
        self._metrics: dict[str, dict[str, list[float]]] = {
            "train": {
                "adv/difficulty_scale": [],
                "adv/difficulty_weight_mean": [],
                "adv/difficulty_capped_rows": [],
                "adv/group_pass_rate_mean": [],
            }
        }

    def _generate_and_score_completions(self, inputs: object) -> dict[str, object]:
        return {"advantages": _Tensor(self.advantages), "inputs": inputs}


def test_difficulty_trainer_replaces_the_scored_batch_advantages() -> None:
    # Given: a hard group with one success, as TRL would score it.
    advantages = [0.75, -0.25, -0.25, -0.25]
    meta = _meta(["pass", "fail", "fail", "fail"], [1.0, 0.5, 0.5, 0.5], [False] * 4)
    trainer_class = cast(
        "type[_FakeTrainer]",
        difficulty_trainer_class(
            cast("type[ScoringBase]", _FakeTrainer), _PAPER, lambda: meta
        ),
    )
    trainer = trainer_class(advantages)
    # When: the trainer scores a batch.
    output = cast(
        "Mapping[str, object]",
        trainer._generate_and_score_completions({"x": 1}),  # pyright: ignore[reportPrivateUsage]
    )
    # Then: the loss sees weighted advantages and the metrics record the weighting.
    tensor = cast("_Tensor", output["advantages"])
    expected = weight_advantages(advantages, difficulty_inputs(meta), _PAPER)
    assert tensor.values == list(expected.values)
    assert output["inputs"] == {"x": 1}
    store = trainer._metrics["train"]  # pyright: ignore[reportPrivateUsage]
    assert store["adv/difficulty_scale"] == [1.0]
    assert store["adv/group_pass_rate_mean"] == [0.25]
    assert store["adv/difficulty_weight_mean"] == [expected.weight_mean]


def test_difficulty_trainer_rejects_rows_that_do_not_pair_with_advantages() -> None:
    meta = _meta(["pass"], [1.0], [False])
    trainer_class = cast(
        "type[_FakeTrainer]",
        difficulty_trainer_class(
            cast("type[ScoringBase]", _FakeTrainer), _PAPER, lambda: meta
        ),
    )
    trainer = trainer_class([0.5, -0.5])
    with pytest.raises(DifficultyWeightError, match="difficulty_rows_mismatch"):
        _ = trainer._generate_and_score_completions(None)  # pyright: ignore[reportPrivateUsage]


# --- session wiring -----------------------------------------------------------------


def test_main_run_config_enables_both_shapings_on_the_hybrid_reward() -> None:
    session = LiveSession.model_validate_json(
        (_LIVE / "qwen35-9b-sft-lead-pool.json").read_bytes()
    )
    assert session.reward_mode == "hybrid"
    assert session.length_shaping == LengthShaping()
    assert session.difficulty_weighting == DifficultyWeighting()


def test_absent_shaping_keys_keep_shaping_off() -> None:
    raw = LiveSession.model_validate_json(
        (_LIVE / "qwen35-9b-sft-lead-pool.json").read_bytes()
    ).model_dump()
    del raw["length_shaping"], raw["difficulty_weighting"]
    session = LiveSession.model_validate(raw)
    assert session.length_shaping is None
    assert session.difficulty_weighting is None


def test_shaping_requires_the_hybrid_reward_mode() -> None:
    raw = LiveSession.model_validate_json(
        (_LIVE / "qwen35-9b-sft-lead-pool.json").read_bytes()
    ).model_dump()
    raw["reward_mode"] = "v2"
    raw["judge"] = None
    with pytest.raises((BackendError, ValidationError)):
        _ = LiveSession.model_validate(raw)
