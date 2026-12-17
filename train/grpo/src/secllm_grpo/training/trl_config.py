"""Map one validated preset onto the pinned TRL 1.12.0 GRPO knobs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from secllm_grpo.sampling.sampling import SAMPLING_PROFILES, SamplingProfile

if TYPE_CHECKING:
    from typing import ClassVar

    from secllm_grpo.training.config import TrainerConfig

_LORA_TARGETS: Final = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_WARMUP_STEPS: Final = 10
_MAX_GRAD_NORM: Final = 0.2
_EPSILON: Final = 0.2
_EPSILON_HIGH: Final = 0.28


class TrlPlan(BaseModel):
    """Exact GRPOConfig and LoraConfig values derived from one preset."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    schema_version: Literal["secllm-trl-plan.v1"] = "secllm-trl-plan.v1"
    model_id: str = Field(min_length=1)
    num_generations: Literal[8]
    per_device_train_batch_size: int = Field(ge=4)
    gradient_accumulation_steps: int = Field(gt=0)
    steps_per_generation: int = Field(gt=0)
    generation_batch_size: int = Field(gt=0)
    groups_per_step: int = Field(gt=0)
    max_steps: Literal[218, 300, 394]
    save_steps: Literal[20]
    loss_type: Literal["dapo"]
    beta: float = Field(ge=0.005, le=0.1)
    scale_rewards: Literal["none"]
    epsilon: float
    epsilon_high: float
    mask_truncated_completions: Literal[True]
    use_liger_kernel: Literal[True]
    sync_ref_model: Literal[False]
    use_vllm: Literal[False]
    log_completions: Literal[False]
    num_iterations: Literal[1]
    learning_rate: float = Field(gt=0)
    lr_scheduler_type: Literal["constant_with_warmup"]
    warmup_steps: int = Field(ge=0)
    max_grad_norm: float = Field(gt=0)
    bf16: Literal[True]
    gradient_checkpointing: Literal[True]
    disable_dropout: Literal[True]
    seed: int
    temperature: float = Field(gt=0)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(gt=0)
    repetition_penalty: float = Field(gt=0)
    max_completion_length: int = Field(gt=0)
    per_call_max_tokens: int = Field(gt=0)
    lora_rank: Literal[32]
    lora_alpha: Literal[64]
    lora_dropout: float = Field(ge=0.0, le=0.0)
    lora_target_modules: tuple[str, ...] = Field(min_length=7)


def build_trl_plan(
    config: TrainerConfig,
    *,
    measured_completion_p99: int,
    seed: int = 42,
    per_call_max_tokens: int | None = None,
) -> TrlPlan:
    """Translate the validated preset into exact pinned-TRL parameters.

    `max_completion_length` bounds the whole multi-turn completion and is not the
    per-call token budget: the sampling profile's limit applies to one model call,
    while a trajectory concatenates many calls plus environment turns. It must come
    from a measured preflight p99, because the loss materialises a vocabulary-wide
    logits tensor per completion token and an unbounded trajectory exhausts the GPU.
    """
    if measured_completion_p99 <= 0:
        detail = "measured_completion_p99_required"
        raise ValueError(detail)
    profile = _profile(config.sampling_profile)
    if per_call_max_tokens is not None and not (
        0 < per_call_max_tokens <= profile.max_completion_tokens
    ):
        detail = "per_call_max_tokens_invalid"
        raise ValueError(detail)
    knobs = profile.knobs
    generation_batch_size = config.per_device_batch_size * config.steps_per_generation
    return TrlPlan(
        model_id=config.model_id,
        num_generations=config.num_generations,
        per_device_train_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        steps_per_generation=config.steps_per_generation,
        generation_batch_size=generation_batch_size,
        groups_per_step=config.groups_per_step,
        max_steps=config.max_steps,
        save_steps=config.save_steps,
        loss_type=config.loss_type,
        beta=config.beta,
        scale_rewards=config.scale_rewards,
        epsilon=_EPSILON,
        epsilon_high=_EPSILON_HIGH,
        mask_truncated_completions=True,
        use_liger_kernel=True,
        sync_ref_model=config.sync_ref_model,
        use_vllm=False,
        log_completions=False,
        num_iterations=1,
        learning_rate=config.learning_rate,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=_WARMUP_STEPS,
        max_grad_norm=_MAX_GRAD_NORM,
        bf16=True,
        gradient_checkpointing=config.gradient_checkpointing,
        disable_dropout=True,
        seed=seed,
        temperature=knobs.temperature,
        top_p=knobs.top_p,
        top_k=knobs.top_k,
        repetition_penalty=knobs.repetition_penalty,
        max_completion_length=measured_completion_p99,
        per_call_max_tokens=per_call_max_tokens or profile.max_completion_tokens,
        lora_rank=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.0,
        lora_target_modules=_LORA_TARGETS,
    )


def grpo_config_kwargs(
    plan: TrlPlan,
    output_dir: str,
    run_name: str,
    *,
    report_to_wandb: bool = False,
) -> dict[str, JsonValue]:
    """Render the GRPOConfig keyword arguments for the pinned trainer."""
    return {
        "output_dir": output_dir,
        "run_name": run_name,
        "logging_steps": 1,
        "report_to": ["wandb"] if report_to_wandb else "none",
        "log_completions": plan.log_completions,
        "num_generations": plan.num_generations,
        "per_device_train_batch_size": plan.per_device_train_batch_size,
        "gradient_accumulation_steps": plan.gradient_accumulation_steps,
        "steps_per_generation": plan.steps_per_generation,
        "num_iterations": plan.num_iterations,
        "loss_type": plan.loss_type,
        "scale_rewards": plan.scale_rewards,
        "epsilon": plan.epsilon,
        "epsilon_high": plan.epsilon_high,
        "mask_truncated_completions": plan.mask_truncated_completions,
        "use_liger_kernel": plan.use_liger_kernel,
        "beta": plan.beta,
        "sync_ref_model": plan.sync_ref_model,
        "learning_rate": plan.learning_rate,
        "lr_scheduler_type": plan.lr_scheduler_type,
        "warmup_steps": plan.warmup_steps,
        "max_grad_norm": plan.max_grad_norm,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.0,
        "bf16": plan.bf16,
        "disable_dropout": plan.disable_dropout,
        "gradient_checkpointing": plan.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "temperature": plan.temperature,
        "top_p": plan.top_p,
        "top_k": plan.top_k,
        "repetition_penalty": plan.repetition_penalty,
        "max_completion_length": plan.max_completion_length,
        "max_steps": plan.max_steps,
        "shuffle_dataset": False,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": plan.save_steps,
        "save_total_limit": 5,
        "seed": plan.seed,
        "use_vllm": plan.use_vllm,
    }


def _profile(name: str) -> SamplingProfile:
    matches = tuple(item for item in SAMPLING_PROFILES if item.name == name)
    if len(matches) != 1:
        detail = "sampling_profile_unknown"
        raise ValueError(detail)
    return matches[0]
