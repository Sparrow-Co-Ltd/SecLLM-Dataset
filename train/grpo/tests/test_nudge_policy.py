from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, final

import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError
from secllm_judge.online import OnlineJudgeResult
from secllm_judge.schemas import CodeModification, IssueInput, Verdict

from secllm_grpo.chat.chat_model import AdapterProtocolError, SamplingVllmChatModel
from secllm_grpo.cli.backends import LiveSession
from secllm_grpo.rewards.hybrid import reward_hybrid
from secllm_grpo.rewards.rewards import RewardInput, TerminalCause, reward_v2
from secllm_grpo.rollout.rollout_judge import RolloutJudge, RolloutJudgeError
from secllm_grpo.training.config import build_config
from secllm_grpo.training.kl_diagnostics import batch_gap_summary, group_rewards
from secllm_grpo.training.live_run import stop_on_nudges
from secllm_grpo.training.nudge_policy import NUDGE_FLOOR, NudgeStopRule, floor_rows
from secllm_grpo.training.reward_func import AgentRewardFunc, RewardFieldError
from secllm_grpo.training.trl_config import build_trl_plan
from secllm_grpo.training.trl_rollout import (
    TrlAgentRollout,
    cap_completions,
    record_call_statistics,
)
from tests.agent_row_fixtures import REQUEST_LINE, FakePolicySync, decision
from tests.test_chat_model import (
    RolloutFakeHandler,
    rollout_identity,
    rollout_response,
    rollout_server,
)

if TYPE_CHECKING:
    from pydantic import JsonValue

    from secllm_grpo.rollout.rollout import GroupedRollout
    from secllm_grpo.rollout.rollout_publish import RolloutOutput
    from secllm_grpo.rollout.rollout_schema import RawRolloutResult
    from secllm_grpo.training.trl_rollout import RebindableRunner, RolloutBinding

_EOS = 248046
_REQUEST = REQUEST_LINE.replace('"locale": "ko"', '"locale": "ko", "checkerId": 1')
_SESSION = Path(__file__).parents[1] / "configs/live/qwen35-9b-sft-lead-pool.json"


def _advantages(rewards: list[float | None]) -> list[float | None]:
    scored = [value for value in rewards if value is not None]
    mean = sum(scored) / len(scored)
    return [None if value is None else value - mean for value in rewards]


def test_the_floor_is_the_lowest_reward_any_scorable_trajectory_receives() -> None:
    # Given: every terminal cause, with and without the penalties a pass can carry.
    rewards: list[float] = []
    for cause in TerminalCause:
        for nudged in (False, True):
            for kind in (None, "model_protocol_error"):
                evidence = RewardInput(
                    terminal_cause=cause,
                    passed=cause is TerminalCause.PASS,
                    verifier_rejects=2,
                    edit_errors=3,
                    protocol_error=True,
                    nudged=nudged,
                    turns=40,
                    internal_error_kind=kind,
                )
                value = reward_v2(evidence)
                if value is None:
                    continue
                rewards.append(value)
                if cause is TerminalCause.PASS:
                    rewards.append(
                        cast(
                            "float", reward_hybrid(value, is_pass=True, verdict="fail")
                        )
                    )

    # Then: nothing scores below the floor, so a floored row is never above its group
    # mean, and the floor is attained (it is not an arbitrary extra penalty).
    assert min(rewards) == NUDGE_FLOOR


def test_floored_rows_never_get_a_positive_advantage_where_minus_point_two_did() -> (
    None
):
    # Given: the step-189 group of the collapsed run — one excluded row, one row that
    # hit a resource limit, and six nudged rows that later passed.
    nudged = [True, True, True, True, False, True, True, True]
    observed: list[float | None] = [None, 0.9, 0.4, 0.9, -0.3, 0.9, 0.9, 0.4]

    # When: those passes are rescored at agent_stop's -0.20 versus at the floor.
    stop_value = [
        None if r is None else (-0.2 if n else r)
        for r, n in zip(observed, nudged, strict=True)
    ]
    rows = floor_rows(nudged, observed, "autonomy_floor")
    floored = [NUDGE_FLOOR if index in rows else r for index, r in enumerate(observed)]

    # Then: -0.20 sits above the group mean and would be reinforced; the floor cannot.
    stop_advantage = _advantages(stop_value)
    assert any(value is not None and value > 0 for value in stop_advantage)
    assert all(
        value is not None and value <= 0
        for index, value in enumerate(_advantages(floored))
        if index in rows
    )
    assert 0 not in rows


def test_floor_rows_keep_excluded_rows_and_are_off_by_default() -> None:
    nudged = [True, True, False]
    rewards: list[float | None] = [0.9, None, 1.0]
    assert floor_rows(nudged, rewards, "autonomy_floor") == frozenset({0})
    assert floor_rows(nudged, rewards, "recovery_credit") == frozenset()


def _columns(*, status: str, reward: float | None) -> dict[str, list[JsonValue]]:
    # One nudged trajectory that passed after the nudge, then one clean pass.
    return {
        "terminal_cause": ["pass", "pass"],
        "passed": [True, True],
        "verifier_rejects": [0, 0],
        "edit_errors": [0, 0],
        "protocol_error": [False, False],
        "internal_error_kind": [None, None],
        "nudged": [True, False],
        "turns": [4, 4],
        "reward_v2": [0.9, 1.0],
        "judge_verdict": [None if status == "nudge_floor" else "pass", "pass"],
        "judge_status": [status, "scored"],
        "reward_hybrid": [reward, 1.0],
        "group_id": ["g", "g"],
    }


def test_autonomy_rewards_accept_only_the_floor_for_nudged_rows() -> None:
    reward = AgentRewardFunc("hybrid", "autonomy_floor")
    logged: dict[str, float] = {}

    # When: the judge stage published the floor for the nudged pass.
    scores = reward(
        [],
        [],
        [[1], [1]],
        log_metric=logged.__setitem__,
        **_columns(status="nudge_floor", reward=NUDGE_FLOOR),
    )

    # Then: the trainer optimises the floor; the outcome columns stay as observed.
    assert scores == [NUDGE_FLOOR, 1.0]
    assert logged["rollout/nudged_rows"] == 1.0
    assert logged["reward/nudge_floor_count"] == 1.0

    # And: a judged pass reward for the same nudged row is a contract violation.
    with pytest.raises(RewardFieldError):
        _ = reward(
            [], [], [[1], [1]], log_metric=None, **_columns(status="scored", reward=0.9)
        )


def test_recovery_credit_rejects_a_floor_and_v2_cannot_select_autonomy() -> None:
    with pytest.raises(RewardFieldError):
        _ = AgentRewardFunc("hybrid")(
            [],
            [],
            [[1], [1]],
            log_metric=None,
            **_columns(status="nudge_floor", reward=NUDGE_FLOOR),
        )
    with pytest.raises(RewardFieldError, match="nudge_policy_requires_hybrid"):
        _ = AgentRewardFunc("v2", "autonomy_floor")


@final
class _CountingJudge:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(
        self, issue: IssueInput, modifications: tuple[CodeModification, ...]
    ) -> OnlineJudgeResult:
        del issue, modifications
        self.calls += 1
        return OnlineJudgeResult(verdict=Verdict.PASS, status="scored")


def _passed_result() -> object:
    return SimpleNamespace(
        passed=True, terminal_cause=TerminalCause.PASS, judge_modifications=()
    )


def test_floored_rows_skip_the_judge_and_publish_the_floor() -> None:
    # Given: two passes, the first of which needed a nudge.
    judge = _CountingJudge()
    output = cast(
        "RolloutOutput",
        cast(
            "object",
            {
                "reward_v2": [0.9, 1.0],
                "judge_verdict": [None, None],
                "example_id": ["example-P1", "example-P1"],
            },
        ),
    )
    results = cast("tuple[RawRolloutResult, ...]", (_passed_result(), _passed_result()))

    # When: the judge stage runs with the first row floored.
    RolloutJudge(judge, {"example-P1": _REQUEST}, concurrency=1).score(
        output, results, floor=frozenset({0})
    )

    # Then: only the clean pass is judged; the nudged pass is published at the floor.
    assert judge.calls == 1
    assert output["judge_status"] == ["nudge_floor", "scored"]
    assert output["reward_hybrid"] == [NUDGE_FLOOR, 1.0]
    assert output["judge_verdict"] == [None, "pass"]


def test_an_unscorable_row_cannot_be_floored() -> None:
    output = cast(
        "RolloutOutput",
        cast("object", {"reward_v2": [None], "judge_verdict": [None]}),
    )
    results = cast("tuple[RawRolloutResult, ...]", (_passed_result(),))
    with pytest.raises(RolloutJudgeError, match="nudge_floor_unscorable_row"):
        RolloutJudge(_CountingJudge(), {}, concurrency=1).score(
            output, results, floor=frozenset({0})
        )


def _long_output() -> RolloutOutput:
    return cast(
        "RolloutOutput",
        cast(
            "object",
            {
                "completion_ids": [[7, 8, 9, 10, 11, _EOS], [1, 2, 3, 4, 5, _EOS]],
                "logprobs": [[-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]] * 2,
                "env_mask": [[1, 1, 0, 1, 1, 1], [1, 1, 0, 1, 1, 1]],
            },
        ),
    )


def test_a_floored_long_row_keeps_its_prefix_under_a_masked_end_token() -> None:
    # Given: two rows over a cap of 4; only the first is floored.
    capped = cap_completions(
        _long_output(), 4, keep_prefix=frozenset({0}), terminal_token_id=_EOS
    )

    # Then: the floored row ends on the end token (so the trainer does not mask the
    # row) with mask 0 and logprob 0 there; the other row is cut as before.
    assert capped["completion_ids"][0] == [7, 8, 9, _EOS]
    assert capped["env_mask"][0] == [1, 1, 0, 0]
    assert capped["logprobs"][0] == [-0.1, -0.2, -0.3, 0.0]
    assert capped["completion_ids"][1] == [1, 2, 3, 4]
    assert capped["env_mask"][1] == [0, 0, 0, 0]
    assert capped.get("truncated") == [True, True]
    assert capped.get("prefix_trained") == [True, False]
    assert capped.get("assistant_tokens") == [5, 5]


def test_keeping_a_prefix_requires_a_terminal_token() -> None:
    with pytest.raises(ValueError, match="keep_prefix_requires_terminal_token"):
        _ = cap_completions(_long_output(), 4, keep_prefix=frozenset({0}))


def test_autonomy_rollout_requires_a_judge_and_a_terminal_token() -> None:
    with pytest.raises(ValueError, match="nudge_policy_requires_judge"):
        _ = TrlAgentRollout(
            cast("GroupedRollout", object()),
            runner=cast("RebindableRunner", object()),
            generations=8,
            binding=cast("RolloutBinding", object()),
            policy_sync=FakePolicySync(),
            max_completion_length=10240,
            nudge_policy="autonomy_floor",
        )


def test_call_statistics_count_dropped_calls_and_the_longest_call() -> None:
    def result(lengths: list[int], dropped: int) -> object:
        return SimpleNamespace(
            calls=tuple(SimpleNamespace(output_token_ids=(0,) * n) for n in lengths),
            env_mask_request=SimpleNamespace(dropped_calls=dropped),
        )

    output = cast("RolloutOutput", cast("object", {"completion_ids": [[1], [1]]}))
    results = cast(
        "tuple[RawRolloutResult, ...]", (result([8994, 16384], 1), result([], 0))
    )
    record_call_statistics(output, results)
    assert output.get("max_call_tokens") == [16384, 0]
    assert output.get("server_generated_tokens") == [25378, 0]
    assert output.get("dropped_calls") == [1, 0]


def test_prefix_trained_rows_count_as_learned_in_diagnostics() -> None:
    meta: list[dict[str, object]] = [
        {"group_id": "g", "reward_hybrid": NUDGE_FLOOR, "truncated": True,
         "prefix_trained": True, "nudged": True, "tokens": 9},
        {"group_id": "g", "reward_hybrid": 0.9, "truncated": True,
         "prefix_trained": False, "nudged": False, "tokens": 0},
    ]  # fmt: skip
    rows = group_rewards(meta, 0)
    assert [row["excluded"] for row in rows] == [False, True]
    summary = batch_gap_summary(meta)
    assert summary["prefix_trained_rows"] == 1.0
    assert summary["nudged_rows"] == 1.0
    assert summary["truncated_rows"] == 2.0


def test_the_stop_rule_needs_consecutive_steps_at_the_threshold() -> None:
    rule = NudgeStopRule(4, 2)
    assert [rule.observe(value) for value in (3.0, 4.0, 2.0, 5.0, None)] == [
        False,
        False,
        False,
        False,
        False,
    ]
    assert rule.observe(7.0) is True
    with pytest.raises(ValueError, match="nudge_stop_rule_invalid"):
        _ = NudgeStopRule(0, 2)


def test_a_lower_per_call_limit_reaches_the_request_and_the_plan() -> None:
    # Given/When: a training rollout model with a lower per-call limit.
    with rollout_server([rollout_response()]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
            max_tokens_override=8192,
        )
        _ = model.invoke([HumanMessage("hello")])

    # Then: the server is asked for 8,192 and the plan records the same limit.
    assert RolloutFakeHandler.captured_requests[0]["max_tokens"] == 8192
    plan = build_trl_plan(
        build_config("b4-full", decision("Qwen/Qwen3.5-9B", 218)),
        measured_completion_p99=10240,
        per_call_max_tokens=8192,
    )
    assert plan.per_call_max_tokens == 8192
    assert plan.max_completion_length == 10240


def test_a_per_call_limit_above_the_profile_is_refused() -> None:
    with pytest.raises(AdapterProtocolError):
        _ = SamplingVllmChatModel(
            endpoint="http://127.0.0.1:1/v1/chat/completions",
            identity=rollout_identity(),
            seed=1,
            max_tokens_override=16385,
        )
    with pytest.raises(ValueError, match="per_call_max_tokens_invalid"):
        _ = build_trl_plan(
            build_config("b4-full", decision("Qwen/Qwen3.5-9B", 218)),
            measured_completion_p99=10240,
            per_call_max_tokens=16385,
        )


def test_the_autonomy_policy_needs_the_hybrid_reward_mode() -> None:
    session = cast(
        "dict[str, JsonValue]", json.loads(_SESSION.read_text(encoding="utf-8"))
    )
    session.update(nudge_policy="autonomy_floor", rollout_max_tokens=8192)
    assert LiveSession.model_validate_json(json.dumps(session)).nudge_policy == (
        "autonomy_floor"
    )
    session.update(reward_mode="v2", judge=None)
    with pytest.raises(ValidationError, match="nudge_policy_requires_hybrid"):
        _ = LiveSession.model_validate_json(json.dumps(session))


@dataclass
class _Control:
    should_save: bool = False
    should_training_stop: bool = False


def test_the_stop_rule_saves_and_stops_the_trainer_when_it_fires() -> None:
    # Given: the live run's rule and a trainer control object, as TRL passes them.
    rule = NudgeStopRule(4, 2)
    control = _Control()
    reasons: list[str] = []

    # When: two optimizer steps log 5 and 7 nudged rows (non-step logs are ignored).
    stop_on_nudges(rule, {"rollout/nudged_rows": 9.0}, control, 177, reasons)
    stop_on_nudges(
        rule, {"loss": 0.1, "rollout/nudged_rows": 5.0}, control, 177, reasons
    )
    assert not control.should_training_stop
    stop_on_nudges(
        rule, {"loss": 0.1, "rollout/nudged_rows": 7.0}, control, 178, reasons
    )

    # Then: the step is saved and training stops, with the reason recorded.
    assert control.should_save
    assert control.should_training_stop
    assert reasons == ["nudge_stop_rule@178"]


def test_a_cut_that_lands_on_an_end_token_is_still_masked() -> None:
    # Given: an unfloored row whose cap position holds the end token, as happened to
    # step 165 row 78 of the original run (trained on 4,251 tokens with reward 0.9).
    output = cast(
        "RolloutOutput",
        cast(
            "object",
            {
                "completion_ids": [[7, 8, 9, _EOS, 11, _EOS]],
                "logprobs": [[-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]],
                "env_mask": [[1, 1, 1, 0, 1, 1]],
            },
        ),
    )

    # When: it is capped at 4 tokens.
    capped = cap_completions(output, 4)

    # Then: the trainer would not flag it truncated (it ends on the end token), so
    # the mask itself must exclude it.
    assert capped["completion_ids"][0][-1] == _EOS
    assert capped["env_mask"][0] == [0, 0, 0, 0]
    assert capped.get("prefix_trained") == [False]
