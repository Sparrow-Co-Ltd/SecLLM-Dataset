from __future__ import annotations

from typing import TYPE_CHECKING, cast, final

import pytest
from pydantic import JsonValue, TypeAdapter
from secllm_judge.diff_render import apply_modifications
from secllm_judge.online import OnlineJudgeResult
from secllm_judge.schemas import CodeModification, IssueInput, ModificationType, Verdict

from secllm_grpo.rewards.hybrid import reward_hybrid as canonical_hybrid
from secllm_grpo.rewards.reward_inputs import RewardRecord, reward_input_from_record
from secllm_grpo.rewards.rewards import TerminalCause, reward_v2
from secllm_grpo.rollout.agent_row_runner import AgentRowRunner, AgentRunnerConfig
from secllm_grpo.rollout.rollout import GroupedRollout
from secllm_grpo.rollout.rollout_judge import RolloutJudge, RolloutJudgeError
from secllm_grpo.training.reward_func import AgentRewardFunc
from secllm_grpo.training.trl_rollout import PromptSpec, RolloutBinding, TrlAgentRollout
from tests.agent_row_fixtures import (
    REQUEST_LINE,
    FakePolicySync,
    FakeTrainerHandle,
    patch_verifier,
    retry_calls,
    rollout_calls,
)
from tests.fake_harness import FAKE_HARNESS
from tests.test_chat_model import rollout_identity, rollout_response, rollout_server

if TYPE_CHECKING:
    from secllm_grpo.rollout.rollout_publish import RolloutOutput
    from secllm_grpo.rollout.rollout_schema import RawRolloutResult

_REQUEST = REQUEST_LINE.replace('"locale": "ko"', '"locale": "ko", "checkerId": 1')


def reward_v2_from_record(record: dict[str, object]) -> float | None:
    """Offline v2 score of one raw generation row, as the reward scripts compute it."""
    return reward_v2(reward_input_from_record(RewardRecord.model_validate(record)))


def reward_hybrid(
    reward_v2_value: float | None, *, is_pass: bool, verdict: Verdict | None
) -> float | None:
    """Offline hybrid score from a v2 score and a judge verdict."""
    return canonical_hybrid(
        reward_v2_value,
        is_pass=is_pass,
        verdict=None if verdict is None else verdict.value,
    )


_BINDING = RolloutBinding(
    model_id="Qwen/Qwen3.5-9B",
    model_revision="revision-1",
    sampling_profile="train_explore_qwen35",
    sampling_fingerprint="sampling-1",
    runtime_fingerprint="runtime-1",
    weight_fingerprint="weights-1",
    base_seed=42,
    epoch=0,
    window=0,
)
_PROMPT = PromptSpec(
    example_id="example-P1",
    prompt_id="P1",
    prompt_ids=(11, 20),
    payload_key="payload-P1",
).model_dump_json()


@final
class PatchSensitiveJudge:
    """Record current patches and produce deterministic verdicts from their contents."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, str]] = []

    def evaluate(
        self, issue: IssueInput, modifications: tuple[CodeModification, ...]
    ) -> OnlineJudgeResult:
        patched = "\n".join(
            apply_modifications(issue.entire_code.splitlines(), modifications)
        )
        self.calls.append((issue.idx, patched))
        if "return 402;" in patched:
            return OnlineJudgeResult(verdict=None, status="error", error_kind="timeout")
        verdict = Verdict.FAIL if "return 401;" in patched else Verdict.PASS
        return OnlineJudgeResult(verdict=verdict, status="scored")


def _bridge(endpoint: str, judge: PatchSensitiveJudge) -> TrlAgentRollout:
    requests = {"example-P1": _REQUEST}
    runner = AgentRowRunner(
        AgentRunnerConfig(
            endpoint=endpoint,
            identity=rollout_identity(),
            wall_clock_seconds=30.0,
            requests=requests,
            capture_judge_patch=True,
        )
    )
    return TrlAgentRollout(
        GroupedRollout(runner, timeout_seconds=60.0, max_concurrency=1),
        runner=runner,
        generations=2,
        binding=_BINDING,
        policy_sync=FakePolicySync(),
        max_completion_length=10240,
        judge=RolloutJudge(judge, requests, concurrency=1),
    )


def _trainer_rewards(output: RolloutOutput) -> list[float | None]:
    fields = (
        "terminal_cause",
        "passed",
        "verifier_rejects",
        "edit_errors",
        "protocol_error",
        "internal_error_kind",
        "nudged",
        "turns",
        "reward_v2",
        "reward_hybrid",
        "judge_verdict",
        "judge_status",
    )
    published = TypeAdapter(dict[str, list[JsonValue]]).validate_python(output)
    columns = {name: published[name] for name in fields}
    return AgentRewardFunc("hybrid")(
        prompts=[_PROMPT] * 2,
        completions=["", ""],
        completion_ids=output["completion_ids"],
        log_metric=None,
        **columns,
    )


def test_current_patches_are_judged_and_published_rewards_match_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two successive policy windows generating different patches for idx 8.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [
        rollout_response(tool_calls=calls)
        for cycle in range(4)
        for calls in rollout_calls(cycle)
    ]
    judge = PatchSensitiveJudge()

    # When: the real harness, publisher, judge adapter, and trainer reward run.
    with rollout_server(responses) as endpoint:
        bridge = _bridge(endpoint, judge)
        first = bridge([_PROMPT] * 2, FakeTrainerHandle(2, 0))
        second = bridge([_PROMPT] * 2, FakeTrainerHandle(2, 1))
    first_rewards = _trainer_rewards(first)
    second_rewards = _trainer_rewards(second)

    # Then: online success/failure rewards equal offline scoring of these trajectories.
    offline_base = reward_v2_from_record(
        {
            "terminal_cause": "pass",
            "passed": True,
            "model_turns": 3,
            "trace": {"attempts": [{"passed": True}]},
        }
    )
    expected = [
        reward_hybrid(offline_base, is_pass=True, verdict=Verdict.PASS),
        reward_hybrid(offline_base, is_pass=True, verdict=Verdict.FAIL),
    ]
    assert first["reward_v2"] == [offline_base, offline_base]
    assert first_rewards == first["reward_hybrid"] == expected
    assert first["judge_status"] == ["scored", "scored"]
    assert second_rewards == second["reward_hybrid"] == [None, expected[0]]
    assert second["judge_status"] == ["error", "scored"]
    assert second["judge_verdict"] == [None, "pass"]
    assert sum(second["env_mask"][0]) == 0
    assert sum(second["env_mask"][1]) > 0
    assert [idx for idx, _ in judge.calls] == [8] * 4
    assert len({patched for _, patched in judge.calls}) == 4
    for cycle, (_, patched) in enumerate(judge.calls):
        assert f"return 40{cycle};" in patched


def test_generation_failures_skip_judge_and_preserve_existing_reward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two generated candidates rejected by the actual harness verifier seam.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=False)
    responses = [
        rollout_response(tool_calls=calls) for _ in range(2) for calls in retry_calls(3)
    ]
    judge = PatchSensitiveJudge()

    # When: both real agent rollouts finish and feed the hybrid reward function.
    with rollout_server(responses) as endpoint:
        output = _bridge(endpoint, judge)([_PROMPT] * 2, FakeTrainerHandle(2, 0))
    rewards = _trainer_rewards(output)

    # Then: failed generation is trainable at v2 reward, without a judge verdict.
    assert output["passed"] == [False, False]
    assert output["judge_status"] == ["skipped", "skipped"]
    assert output["judge_verdict"] == [None, None]
    assert rewards == output["reward_v2"] == output["reward_hybrid"]
    assert all(reward is not None for reward in rewards)
    assert all(sum(mask) > 0 for mask in output["env_mask"])
    assert judge.calls == []


def test_all_judge_errors_reject_batch_before_trainer_receives_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: successful current patches whose judge evaluations both fail.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [
        rollout_response(tool_calls=calls)
        for _ in range(2)
        for calls in rollout_calls(2)
    ]
    judge = PatchSensitiveJudge()

    # When/Then: the bridge refuses publication before any optimizer can consume it.
    with rollout_server(responses) as endpoint:
        bridge = _bridge(endpoint, judge)
        with pytest.raises(RolloutJudgeError, match="^hybrid_batch_unscorable$"):
            _ = bridge([_PROMPT] * 2, FakeTrainerHandle(2, 0))
    assert len(judge.calls) == 2
    assert all("return 402;" in patched for _, patched in judge.calls)


@final
class FlakyTransportJudge:
    """Fail with a transport error a fixed number of times, then score."""

    def __init__(self, failures: int, kind: str = "ReadTimeout") -> None:
        self.failures = failures
        self.kind = kind
        self.calls = 0

    def evaluate(
        self, issue: IssueInput, modifications: tuple[CodeModification, ...]
    ) -> OnlineJudgeResult:
        del issue, modifications
        self.calls += 1
        if self.calls <= self.failures:
            return OnlineJudgeResult(verdict=None, status="error", error_kind=self.kind)
        return OnlineJudgeResult(verdict=Verdict.PASS, status="scored")


@final
class _PassedResult:
    """The three attributes ``RolloutJudge.score`` reads from a raw result."""

    passed: bool = True
    terminal_cause: TerminalCause = TerminalCause.PASS
    judge_modifications: tuple[CodeModification, ...] = (
        CodeModification(type=ModificationType.ADD, start_line=1, content="// noop"),
    )


def _passing_output(rows: int) -> tuple[RolloutOutput, tuple[RawRolloutResult, ...]]:
    """One passed row per slot with a trivial current patch, ready for scoring."""
    raw: dict[str, object] = {
        "reward_v2": [1.0] * rows,
        "example_id": ["example-P1"] * rows,
        "env_mask": [[1, 1]] * rows,
        "judge_verdict": [None] * rows,
    }
    output = cast("RolloutOutput", cast("object", raw))
    results = cast(
        "tuple[RawRolloutResult, ...]", tuple(_PassedResult() for _ in range(rows))
    )
    return output, results


def test_judge_transport_retry_repeats_only_transport_errors() -> None:
    import secllm_grpo.rollout.rollout_judge as judge_module  # noqa: PLC0415

    original = judge_module._RETRY_BACKOFF_SECONDS  # pyright: ignore[reportPrivateUsage]
    judge_module._RETRY_BACKOFF_SECONDS = (0.0,)  # pyright: ignore[reportPrivateUsage]
    try:
        # Given: the first judge call fails at the transport; retry budget 1.
        flaky = FlakyTransportJudge(failures=1)
        scorer = RolloutJudge(
            flaky, {"example-P1": _REQUEST}, concurrency=1, transport_retries=1
        )
        output, results = _passing_output(1)
        # When
        scorer.score(output, results)
        # Then: the row is scored on the second call and the retry is counted.
        assert output["judge_status"] == ["scored"]
        assert output["reward_hybrid"] == [1.0]
        assert output.get("judge_retries") == [1]
        assert scorer.last_retries == 1
        assert flaky.calls == 2

        # Given: a parse failure is not a transport error.
        parse = FlakyTransportJudge(failures=5, kind="JudgeParseError")
        scorer = RolloutJudge(
            parse, {"example-P1": _REQUEST}, concurrency=1, transport_retries=2
        )
        output, results = _passing_output(1)
        scorer.score(output, results)
        assert output["judge_status"] == ["error"]
        assert output["reward_hybrid"] == [None]
        assert parse.calls == 1

        # Given: retries exhausted on persistent transport failure.
        dead = FlakyTransportJudge(failures=5)
        scorer = RolloutJudge(
            dead, {"example-P1": _REQUEST}, concurrency=1, transport_retries=2
        )
        output, results = _passing_output(1)
        scorer.score(output, results)
        assert output["judge_status"] == ["error"]
        assert output.get("judge_retries") == [2]
        assert dead.calls == 3
    finally:
        judge_module._RETRY_BACKOFF_SECONDS = original  # pyright: ignore[reportPrivateUsage]
