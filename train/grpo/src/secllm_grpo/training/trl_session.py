"""Assemble the pinned TRL GRPO trainer over the real agent rollout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from secllm_judge.online import OnlineJudge

from secllm_grpo.data.data import build_training_windows
from secllm_grpo.rollout.agent_row_runner import AgentRowRunner, AgentRunnerConfig
from secllm_grpo.rollout.rollout import GroupedRollout
from secllm_grpo.rollout.rollout_judge import RolloutJudge
from secllm_grpo.training.reward_func import AgentRewardFunc, RewardFieldError
from secllm_grpo.training.trl_config import build_trl_plan, grpo_config_kwargs
from secllm_grpo.training.trl_rollout import (
    PromptSpec,
    RolloutBinding,
    TrlAgentRollout,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from pydantic import JsonValue
    from secllm_judge.online_config import OnlineJudgeConfig

    from secllm_grpo.chat.chat_protocol import RolloutIdentity
    from secllm_grpo.data.data import PolicyExample
    from secllm_grpo.rewards.length import LengthShaping
    from secllm_grpo.training.config import TrainerConfig
    from secllm_grpo.training.difficulty import DifficultyWeighting
    from secllm_grpo.training.nudge_policy import NudgePolicy
    from secllm_grpo.training.reward_publication import RewardMode
    from secllm_grpo.training.trl_config import TrlPlan
    from secllm_grpo.training.trl_rollout import PolicySync


class PromptTokenizer(Protocol):
    """Render the policy chat prompt into exact token ids."""

    def encode_prompt(self, system: str, user: str) -> tuple[int, ...]: ...


@dataclass(frozen=True, slots=True)
class SessionInputs:
    """Everything one live GRPO session needs beyond the validated preset."""

    endpoint: str
    identity: RolloutIdentity
    wall_clock_seconds: float
    requests: Mapping[str, str]
    prompt_tokenizer: PromptTokenizer
    output_dir: Path
    run_name: str
    policy_sync: PolicySync
    measured_completion_p99: int
    report_to_wandb: bool = False
    reward_mode: RewardMode = "v2"
    judge: OnlineJudgeConfig | None = None
    judge_transport_retries: int = 0
    rollout_max_attempts: int = 1
    nudge_policy: NudgePolicy = "recovery_credit"
    rollout_max_tokens: int | None = None
    # Training-only GRPO-LEAD shaping (rewards/length.py, training/difficulty.py).
    length_shaping: LengthShaping | None = None
    difficulty_weighting: DifficultyWeighting | None = None
    # Loss-preserving padding trim (training/padding_trim.py).
    padding_trim: bool = False


@dataclass(frozen=True, slots=True)
class TrainingSession:
    """A fully derived, still model-free description of one training run."""

    plan: TrlPlan
    binding: RolloutBinding
    dataset_rows: tuple[str, ...]
    synthetic_eos_token_id: int
    rollout_func: TrlAgentRollout
    reward_funcs: tuple[AgentRewardFunc, ...]
    config_kwargs: dict[str, JsonValue]
    # Applied by the launcher, which owns the GRPOTrainer subclasses.
    difficulty_weighting: DifficultyWeighting | None = None
    padding_trim: bool = False


def build_dataset_rows(
    examples: tuple[PolicyExample, ...],
    *,
    steps: int,
    tokenizer: PromptTokenizer,
) -> tuple[str, ...]:
    """Flatten the deterministic 32-example windows into ordered prompt specs."""
    windows = build_training_windows(examples, steps=steps)
    return tuple(
        PromptSpec(
            example_id=str(example.example_id),
            prompt_id=str(example.example_id),
            prompt_ids=tokenizer.encode_prompt(
                example.system_prompt, example.initial_message
            ),
            payload_key=str(example.code_hash),
        ).model_dump_json()
        for window in windows
        for example in window
    )


def build_session(  # noqa: PLR0913 - one call site binds preset, data, and runtime
    config: TrainerConfig,
    examples: tuple[PolicyExample, ...],
    inputs: SessionInputs,
    *,
    binding: RolloutBinding,
    row_timeout_seconds: float,
    max_concurrency: int,
) -> TrainingSession:
    """Derive the plan, dataset, rollout function, and trainer keyword arguments."""
    plan = build_trl_plan(
        config,
        measured_completion_p99=inputs.measured_completion_p99,
        per_call_max_tokens=inputs.rollout_max_tokens,
    )
    if (inputs.reward_mode == "hybrid") != (inputs.judge is not None):
        msg = "judge_reward_mode_mismatch"
        raise RewardFieldError(msg)
    shaped = (
        inputs.length_shaping is not None or inputs.difficulty_weighting is not None
    )
    if shaped and inputs.reward_mode != "hybrid":
        msg = "reward_shaping_requires_hybrid"
        raise RewardFieldError(msg)
    judge = (
        RolloutJudge(
            OnlineJudge(inputs.judge),
            inputs.requests,
            concurrency=inputs.judge.concurrency,
            transport_retries=inputs.judge_transport_retries,
        )
        if inputs.judge is not None
        else None
    )
    runner = AgentRowRunner(
        AgentRunnerConfig(
            endpoint=inputs.endpoint,
            identity=inputs.identity,
            wall_clock_seconds=inputs.wall_clock_seconds,
            requests=inputs.requests,
            capture_judge_patch=judge is not None,
            rollout_max_attempts=inputs.rollout_max_attempts,
            max_tokens=inputs.rollout_max_tokens,
        )
    )
    rollout = TrlAgentRollout(
        GroupedRollout(
            runner,
            timeout_seconds=row_timeout_seconds,
            max_concurrency=max_concurrency,
        ),
        runner=runner,
        generations=plan.num_generations,
        binding=binding,
        policy_sync=inputs.policy_sync,
        max_completion_length=plan.max_completion_length,
        judge=judge,
        nudge_policy=inputs.nudge_policy,
        terminal_token_id=inputs.identity.eos_token_ids[0],
    )
    return TrainingSession(
        plan=plan,
        binding=binding,
        dataset_rows=build_dataset_rows(
            examples, steps=plan.max_steps, tokenizer=inputs.prompt_tokenizer
        ),
        synthetic_eos_token_id=inputs.identity.eos_token_ids[0],
        rollout_func=rollout,
        reward_funcs=(
            AgentRewardFunc(
                inputs.reward_mode, inputs.nudge_policy, inputs.length_shaping
            ),
        ),
        config_kwargs=grpo_config_kwargs(
            plan,
            str(inputs.output_dir),
            inputs.run_name,
            report_to_wandb=inputs.report_to_wandb,
        ),
        difficulty_weighting=inputs.difficulty_weighting,
        padding_trim=inputs.padding_trim,
    )
