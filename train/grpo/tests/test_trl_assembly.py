from __future__ import annotations

from typing import TYPE_CHECKING, cast, final

import pytest

from secllm_grpo.rollout.agent_row_runner import AgentRowRunner, AgentRunnerConfig
from secllm_grpo.rollout.rollout import GroupedRollout
from secllm_grpo.rollout.rollout_schema import RolloutPromptRow
from secllm_grpo.training.config import build_config
from secllm_grpo.training.reward_func import AgentRewardFunc, RewardFieldError
from secllm_grpo.training.trl_config import build_trl_plan, grpo_config_kwargs
from secllm_grpo.training.trl_launcher import verify_terminal_token
from secllm_grpo.training.trl_rollout import (
    PromptExpansionError,
    PromptSpec,
    RolloutBinding,
    TrlAgentRollout,
    cap_completions,
    expand_prompt_rows,
)
from tests.agent_row_fixtures import (
    REQUEST_LINE,
    FakePolicySync,
    FakeTrainerHandle,
    decision,
    patch_verifier,
    rollout_calls,
)
from tests.fake_harness import FAKE_HARNESS
from tests.test_chat_model import rollout_identity, rollout_response, rollout_server

if TYPE_CHECKING:
    from pathlib import Path

    from secllm_grpo.rollout.rollout_publish import RolloutOutput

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


# Measured 32x8 preflight p99 for the whole multi-turn completion.
_MEASURED_P99 = 10240


def _spec(name: str) -> str:
    return PromptSpec(
        example_id=f"example-{name}",
        prompt_id=name,
        prompt_ids=(11, 20),
        payload_key=f"payload-{name}",
    ).model_dump_json()


def test_trl_plan_pins_every_frozen_training_contract() -> None:
    # Given: the validated full B16 preset for the 218-step decision.
    config = build_config("b16-full", decision("Qwen/Qwen3.5-9B", 218))

    # When: the pinned-TRL plan is derived.
    plan = build_trl_plan(config, measured_completion_p99=_MEASURED_P99)
    kwargs = grpo_config_kwargs(plan, "outputs/run", "run-name")

    # Then: loss, reference, sampling, and batch contracts are exact.
    assert plan.generation_batch_size == 256
    assert plan.generation_batch_size // plan.num_generations == plan.groups_per_step
    assert (plan.loss_type, plan.beta, plan.scale_rewards) == ("dapo", 0.005, "none")
    assert (plan.epsilon, plan.epsilon_high) == (0.2, 0.28)
    assert plan.sync_ref_model is False
    assert plan.use_vllm is False
    assert plan.log_completions is False
    assert plan.mask_truncated_completions is True
    assert (plan.temperature, plan.top_p, plan.top_k) == (1.0, 0.95, 20)
    assert kwargs["eval_strategy"] == "no"
    assert kwargs["save_steps"] == 20
    assert kwargs["max_steps"] == 218


def test_pilot_plan_uses_eight_groups_per_optimizer_step() -> None:
    # Given: the pilot preset.
    config = build_config("b16-pilot", decision("Qwen/Qwen3.5-9B", 218))

    # When: the plan is derived.
    plan = build_trl_plan(config, measured_completion_p99=_MEASURED_P99)

    # Then: one generation batch is exactly 8 groups of 8 completions.
    assert plan.generation_batch_size == 64
    assert plan.groups_per_step == 8


def test_prompt_slice_expands_into_slotted_group_major_rows() -> None:
    # Given: TRL's contiguous duplicate slice for two prompts at G=4.
    prompts = [_spec("P1")] * 4 + [_spec("P2")] * 4

    # When: the bridge expands it into rollout rows.
    rows = expand_prompt_rows(prompts, generations=4, binding=_BINDING)

    # Then: slots are assigned per group and order is preserved.
    parsed = [_load(row) for row in rows]
    assert [row.completion_slot for row in parsed] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert [row.prompt_id for row in parsed] == ["P1"] * 4 + ["P2"] * 4
    assert {row.expected_generations for row in parsed} == {4}


@pytest.mark.parametrize(
    "prompts",
    [
        [_spec("P1")] * 3,
        [_spec("P1"), _spec("P2"), _spec("P1"), _spec("P2")],
        ["not-json", "not-json"],
    ],
)
def test_malformed_generation_slice_is_rejected(prompts: list[str]) -> None:
    # Given/When/Then: a non-grouped or malformed slice fails typed.
    with pytest.raises(PromptExpansionError):
        _ = expand_prompt_rows(prompts, generations=2, binding=_BINDING)


def test_reward_func_scores_rows_and_excludes_infrastructure() -> None:
    # Given: two published rows, one PASS and one connection failure.
    reward = AgentRewardFunc()

    # When: TRL calls the reward function with the rollout's extra fields.
    values = reward(
        prompts=["p", "p"],
        completions=["c", "c"],
        completion_ids=[[1], [2]],
        terminal_cause=["pass", "connection_error"],
        passed=[True, False],
        verifier_rejects=[0, 0],
        edit_errors=[0, 0],
        protocol_error=[False, False],
        nudged=[False, False],
        turns=[4, 0],
    )

    # Then: the failed row is excluded with None and the pass keeps full credit.
    assert values[0] == 1.0
    assert values[1] is None


def test_reward_func_rejects_a_missing_column() -> None:
    # Given/When/Then: omitting a required field fails typed, never silently zero.
    with pytest.raises(RewardFieldError):
        _ = AgentRewardFunc()(
            prompts=["p"], completions=["c"], completion_ids=[[1]], passed=[True]
        )


def test_end_to_end_rollout_func_returns_trl_required_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the real agent runner behind the TRL rollout bridge at G=2.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [
        rollout_response(tool_calls=item) for _ in range(2) for item in rollout_calls()
    ]
    prompts = [_spec("P1")] * 2

    # When: the bridge is invoked exactly as GRPOTrainer would invoke it.
    with rollout_server(responses) as endpoint:
        runner = AgentRowRunner(
            AgentRunnerConfig(
                endpoint=endpoint,
                identity=rollout_identity(),
                wall_clock_seconds=30.0,
                requests={"example-P1": REQUEST_LINE},
            )
        )
        policy_sync = FakePolicySync()
        bridge = TrlAgentRollout(
            # The canned HTTP fake serves responses in one shared order, so this
            # end-to-end check stays serial; concurrency is proved with a fake runner
            # in tests/test_rollout_concurrency.py.
            GroupedRollout(runner, timeout_seconds=60.0, max_concurrency=1),
            runner=runner,
            generations=2,
            binding=_BINDING,
            policy_sync=policy_sync,
            max_completion_length=_MEASURED_P99,
        )
        output = bridge(prompts, FakeTrainerHandle(2, 7))

    # And: the policy was synchronised before generation and every row carries
    # the served adapter's fingerprint, so the batch is on-policy by construction.
    assert policy_sync.calls == [7]
    fingerprint = policy_sync.authorize().adapter_fingerprint
    assert set(output["weight_fingerprint"]) == {fingerprint}
    assert set(output["policy_fingerprint"]) == {fingerprint}
    assert runner.identity.served_name == "policy-step-000007"

    # Then: TRL's required keys plus the reward columns are present and aligned.
    for key in ("prompt_ids", "completion_ids", "logprobs", "env_mask"):
        assert len(output[key]) == len(prompts)
    rewards = AgentRewardFunc()(
        prompts=prompts,
        completions=["", ""],
        completion_ids=output["completion_ids"],
        terminal_cause=output["terminal_cause"],
        passed=output["passed"],
        verifier_rejects=output["verifier_rejects"],
        edit_errors=output["edit_errors"],
        protocol_error=output["protocol_error"],
        nudged=output["nudged"],
        turns=output["turns"],
    )
    assert all(value is not None for value in rewards)


def _load(row: str) -> RolloutPromptRow:
    return RolloutPromptRow.model_validate_json(row)


def test_plan_requires_the_liger_fused_grpo_loss() -> None:
    # Given: a 248k-vocabulary policy whose unfused logits do not fit in one GPU.
    plan = build_trl_plan(
        build_config("b16-full", decision("Qwen/Qwen3.5-9B", 218)),
        measured_completion_p99=_MEASURED_P99,
    )

    # When: the trainer arguments are rendered.
    kwargs = grpo_config_kwargs(plan, "outputs/run", "run-name")

    # Then: the fused chunked loss is always on, and lm_head stays outside LoRA.
    assert plan.use_liger_kernel is True
    assert kwargs["use_liger_kernel"] is True
    assert "lm_head" not in plan.lora_target_modules


def test_a_terminal_token_the_trainer_would_clip_is_rejected() -> None:
    # Given: a tokenizer whose end and pad tokens differ from the terminal token.
    @final
    class Tokenizer:
        eos_token_id: int = 248046
        pad_token_id: int = 248044

    # When/Then: a foreign terminal token fails before any optimizer step, because
    # mask_truncated_completions would otherwise mask every row and zero the loss.
    verify_terminal_token(248046, Tokenizer())
    verify_terminal_token(248044, Tokenizer())
    with pytest.raises(ValueError, match="terminal token"):
        verify_terminal_token(151645, Tokenizer())


def test_trajectory_cap_is_measured_not_the_per_call_budget() -> None:
    # Given: the sampling profile allows 16,384 tokens for one model call.
    plan = build_trl_plan(
        build_config("b4-full", decision("Qwen/Qwen3.5-9B", 218)),
        measured_completion_p99=_MEASURED_P99,
    )

    # Then: the whole-trajectory cap comes from measurement, not from that budget.
    assert plan.per_call_max_tokens == 16384
    assert plan.max_completion_length == _MEASURED_P99
    assert plan.max_completion_length < plan.per_call_max_tokens


def test_an_unmeasured_trajectory_cap_is_refused() -> None:
    # Given/When/Then: without a preflight measurement the plan cannot be built,
    # because an unbounded trajectory exhausts the GPU in the logprob pass.
    with pytest.raises(ValueError, match="measured_completion_p99_required"):
        _ = build_trl_plan(
            build_config("b4-full", decision("Qwen/Qwen3.5-9B", 218)),
            measured_completion_p99=0,
        )


def test_over_long_rows_are_capped_and_lose_their_terminal_token() -> None:
    # Given: two published rows, one longer than the trajectory cap.
    eos = 248046
    output = cast(
        "RolloutOutput",
        cast(
            "object",
            {
                "prompt_ids": [[1], [1]],
                "completion_ids": [[5, 6, eos], [7, 8, 9, 10, 11, eos]],
                "logprobs": [
                    [-0.1, -0.2, -0.3],
                    [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
                ],
                "env_mask": [[1, 1, 1], [1, 0, 1, 1, 1, 1]],
            },
        ),
    )

    # When: the cap is applied.
    capped = cap_completions(output, 4)

    # Then: the short row is untouched, the long row is cut to the cap in all three
    # arrays and carries no loss tokens, whatever token the cut happens to end on.
    assert capped["completion_ids"][0] == [5, 6, eos]
    assert capped["env_mask"][0] == [1, 1, 1]
    assert capped["completion_ids"][1] == [7, 8, 9, 10]
    assert capped["logprobs"][1] == [-0.1, -0.2, -0.3, -0.4]
    assert capped["env_mask"][1] == [0, 0, 0, 0]
    assert capped.get("truncated") == [False, True]
    # Pre-cap lengths are kept so truncated rows can be measured afterwards.
    assert capped.get("completion_tokens") == [3, 6]
    assert capped.get("assistant_tokens") == [3, 5]


@final
class _PromptTok:
    def encode_prompt(self, system: str, user: str) -> tuple[int, ...]:
        return (len(system), len(user))


@pytest.mark.parametrize("report_to_wandb", [False, True])
def test_session_forwards_the_wandb_switch_to_the_trainer_config(
    tmp_path: Path, *, report_to_wandb: bool
) -> None:
    # Given: a session built with the W&B switch set either way.
    from secllm_grpo.data.data import (  # noqa: PLC0415
        CodeHash,
        ExampleId,
        PolicyExample,
    )
    from secllm_grpo.training.trl_session import (  # noqa: PLC0415
        SessionInputs,
        build_session,
    )

    inputs = SessionInputs(
        endpoint="http://127.0.0.1:1/v1/chat/completions",
        identity=rollout_identity(),
        wall_clock_seconds=30.0,
        requests={"example-P1": REQUEST_LINE},
        prompt_tokenizer=_PromptTok(),
        output_dir=tmp_path,
        run_name="r8-test",
        policy_sync=FakePolicySync(),
        measured_completion_p99=_MEASURED_P99,
        report_to_wandb=report_to_wandb,
    )
    examples = tuple(
        PolicyExample(
            ExampleId(f"example-P{i}"), CodeHash(f"hash-P{i}"), "system", "user"
        )
        for i in range(32)
    )

    # When: the session is derived.
    session = build_session(
        build_config("b4-pilot", decision("Qwen/Qwen3.5-9B", 218)),
        examples,
        inputs,
        binding=_BINDING,
        row_timeout_seconds=60.0,
        max_concurrency=1,
    )

    # Then: the TRL config reports to W&B exactly when asked.
    expected = ["wandb"] if report_to_wandb else "none"
    assert session.config_kwargs["report_to"] == expected


def test_bridge_records_the_phase_split_of_each_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the real runner behind the bridge, one window of two rows.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [
        rollout_response(tool_calls=item) for _ in range(2) for item in rollout_calls()
    ]
    with rollout_server(responses) as endpoint:
        runner = AgentRowRunner(
            AgentRunnerConfig(
                endpoint=endpoint,
                identity=rollout_identity(),
                wall_clock_seconds=30.0,
                requests={"example-P1": REQUEST_LINE},
            )
        )
        bridge = TrlAgentRollout(
            GroupedRollout(runner, timeout_seconds=60.0, max_concurrency=1),
            runner=runner,
            generations=2,
            binding=_BINDING,
            policy_sync=FakePolicySync(),
            max_completion_length=_MEASURED_P99,
        )
        assert bridge.last_timing is None

        # When: one window runs.
        _ = bridge([_spec("P1")] * 2, FakeTrainerHandle(2, 0))

    # Then: the sync and rollout phases are timed separately for the step ledger.
    timing = bridge.last_timing
    assert timing is not None
    assert timing.rows == 2
    assert timing.adapter_sync_seconds >= 0.0
    assert timing.rollout_seconds > 0.0


def test_reporting_is_enabled_only_when_asked() -> None:
    # Given: the same plan rendered with and without telemetry.
    plan = build_trl_plan(
        build_config("b16-full", decision("Qwen/Qwen3.5-9B", 218)),
        measured_completion_p99=_MEASURED_P99,
    )

    # When/Then: report_to follows the flag and completions stay off either way.
    enabled = grpo_config_kwargs(plan, "outputs/run", "name", report_to_wandb=True)
    disabled = grpo_config_kwargs(plan, "outputs/run", "name")
    assert enabled["report_to"] == ["wandb"]
    assert disabled["report_to"] == "none"
    assert enabled["log_completions"] is False
