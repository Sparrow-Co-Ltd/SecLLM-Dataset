"""Construct the live PEFT GRPO trainer; imports torch and TRL only when used."""

# pyright: basic
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from secllm_grpo.training.difficulty import difficulty_trainer_class
from secllm_grpo.training.kl_diagnostics import ScoringBase, build_diagnostic_trainer
from secllm_grpo.training.padding_trim import (
    TrimmingBase,
    padding_trim_trainer_class,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from secllm_grpo.training.kl_diagnostics import KlDiagnostics
    from secllm_grpo.training.trl_session import TrainingSession

_ALLOWED_BACKENDS: Final = ("trl-grpo", "cpu-harness")


class _EndTokens(Protocol):
    eos_token_id: int
    pad_token_id: int


def verify_terminal_token(synthetic_eos_token_id: int, tokenizer: _EndTokens) -> None:
    """Reject a terminal token the trainer would not recognise as an end of text.

    TRL marks a completion truncated when its last token is neither the tokenizer's
    EOS nor its PAD, and `mask_truncated_completions` then masks every token in that
    row. A mismatch here silently zeroes the entire training signal, so it must fail
    before the first optimizer step rather than after it.
    """
    accepted = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    if synthetic_eos_token_id not in accepted:
        detail = "synthetic terminal token is not the tokenizer end or pad token"
        raise ValueError(detail)


def build_live_trainer(
    session: TrainingSession,
    *,
    model_path: str | Path,
    kl_diagnostics: KlDiagnostics | None = None,
) -> tuple[Any, Any]:
    """Build a fresh-LoRA GRPOTrainer bound to the real agent rollout.

    With ``kl_diagnostics`` the trainer is the diagnostic subclass, which records
    per-row KL statistics after every scored batch without touching the loss.
    With ``session.difficulty_weighting`` the scored batch's advantages are weighted
    first, so the diagnostics see the advantages the loss uses. With
    ``session.padding_trim`` every forward (reference, diagnostic and loss) runs on its
    attended columns only; it is the innermost subclass, beneath both.
    """
    import torch  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415
    from peft import LoraConfig  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    from trl import GRPOConfig, GRPOTrainer  # noqa: PLC0415

    plan = session.plan
    arguments = GRPOConfig(**cast("dict[str, Any]", session.config_kwargs))
    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=plan.lora_rank,
        lora_alpha=plan.lora_alpha,
        lora_dropout=plan.lora_dropout,
        bias="none",
        target_modules=list(plan.lora_target_modules),
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), dtype=torch.bfloat16, local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    verify_terminal_token(session.synthetic_eos_token_id, tokenizer)
    dataset = Dataset.from_dict({"prompt": list(session.dataset_rows)})
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "reward_funcs": list(session.reward_funcs),
        "args": arguments,
        "train_dataset": dataset,
        "processing_class": tokenizer,
        "peft_config": peft_config,
        "rollout_func": cast("Any", session.rollout_func),
    }
    base = cast("type[ScoringBase]", GRPOTrainer)
    if session.padding_trim:
        trimmed = padding_trim_trainer_class(cast("type[TrimmingBase]", GRPOTrainer))
        base = cast("type[ScoringBase]", trimmed)
    if session.difficulty_weighting is not None:
        rollout = session.rollout_func
        base = difficulty_trainer_class(
            base, session.difficulty_weighting, lambda: rollout.last_meta
        )
    if kl_diagnostics is None:
        trainer = cast("Callable[..., Any]", base)(**trainer_kwargs)
    else:
        trainer = build_diagnostic_trainer(base, kl_diagnostics, **trainer_kwargs)
    return trainer, arguments
