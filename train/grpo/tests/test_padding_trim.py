from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from secllm_grpo.training.padding_trim import (
    PaddingTrimError,
    TrimWindow,
    check_preconditions,
    length_order,
    trim_window,
)


def test_window_keeps_exactly_the_attended_span() -> None:
    # Given: prompt columns 0..9 (left padded) and completion columns 10..19.
    # When: rows attend columns 3..14.
    window = trim_window(3, 14, prompt_width=10, width=20)

    # Then: both padded edges are cut; the completion keeps columns 10..14.
    assert window == TrimWindow(start=3, stop=15, prompt_width=10)
    assert window.completion_width == 5


def test_window_keeps_last_prompt_and_first_completion_column() -> None:
    # Given: a chunk whose completions are all masked (truncated rows).
    # When / Then: the last prompt column still scores the first completion column.
    assert trim_window(4, 9, prompt_width=10, width=20) == TrimWindow(4, 11, 10)
    # And a chunk with nothing attended keeps the minimal two-column window.
    assert trim_window(None, None, prompt_width=10, width=20) == TrimWindow(9, 11, 10)


@pytest.mark.parametrize(
    ("first", "last", "prompt_width", "width", "code"),
    [
        (0, 5, 0, 20, "trim_shape"),
        (0, 5, 20, 20, "trim_shape"),
        (None, 5, 10, 20, "trim_bounds"),
        (6, 5, 10, 20, "trim_bounds"),
        (0, 20, 10, 20, "trim_bounds"),
    ],
)
def test_window_rejects_inconsistent_shapes(
    first: int | None, last: int | None, prompt_width: int, width: int, code: str
) -> None:
    with pytest.raises(PaddingTrimError) as caught:
        _ = trim_window(first, last, prompt_width=prompt_width, width=width)
    assert caught.value.code == code


def test_length_order_is_longest_first_ties_by_index() -> None:
    assert length_order([3, 9, 3, 1, 9]) == [1, 4, 0, 2, 3]
    assert length_order([]) == []


def test_length_order_ties_follow_generation_positions_after_a_shuffle() -> None:
    # Given: rows at generation positions 0..3, then shuffled as TRL does.
    lengths = [5, 9, 5, 9]
    shuffled = [2, 0, 3, 1]

    # When: the unshuffled and the shuffled rows are sorted.
    direct = length_order(lengths)
    moved = length_order([lengths[i] for i in shuffled], shuffled)

    # Then: both name the same rows in the same sequence.
    assert direct == [1, 3, 0, 2]
    assert [shuffled[i] for i in moved] == direct
    with pytest.raises(PaddingTrimError, match="order_positions_mismatch"):
        _ = length_order([1, 2], [1])


@dataclass
class _Args:
    gradient_accumulation_steps: int = 64
    steps_per_generation: int = 64
    eval_strategy: str = "no"


@dataclass
class _Trainer:
    args: _Args = field(default_factory=_Args)
    loss_type: str = "dapo"
    top_entropy_quantile: float = 1.0
    _entropy_bonus_enabled: bool = False
    aux_loss_enabled: bool = False


def test_preconditions_accept_the_training_configuration() -> None:
    check_preconditions(_Trainer())
    check_preconditions(_Trainer(args=_Args(gradient_accumulation_steps=128)))
    check_preconditions(_Trainer(loss_type="cispo"))


@pytest.mark.parametrize(
    ("trainer", "code"),
    [
        (_Trainer(loss_type="bnpo"), "loss_type_unsupported"),
        (_Trainer(loss_type="luspo"), "loss_type_unsupported"),
        (
            _Trainer(args=_Args(gradient_accumulation_steps=32)),
            "generation_window_unsupported",
        ),
        (_Trainer(top_entropy_quantile=0.2), "entropy_mask_unsupported"),
        (_Trainer(_entropy_bonus_enabled=True), "entropy_bonus_unsupported"),
        (_Trainer(aux_loss_enabled=True), "aux_loss_unsupported"),
        (_Trainer(args=_Args(eval_strategy="steps")), "eval_unsupported"),
    ],
)
def test_preconditions_reject_settings_that_change_the_loss(
    trainer: _Trainer, code: str
) -> None:
    with pytest.raises(PaddingTrimError) as caught:
        check_preconditions(trainer)
    assert caught.value.code == code


_RUNTIME_PROOF = r"""
import sys
# CPU has no Triton driver: block the fused kernels so the Gated DeltaNet layers run
# their torch reference path, which is what the padding argument is about.
sys.modules["fla"] = None
sys.modules["causal_conv1d"] = None
import tempfile

import torch
from datasets import Dataset
from liger_kernel.chunked_loss.grpo_loss import LigerFusedLinearGRPOLoss
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from trl import GRPOConfig, GRPOTrainer
from trl.models.utils import _ForwardRedirection
from trl.trainer.utils import split_tensor_dict

from secllm_grpo.training.padding_trim import (
    GROUPED_KEY, INTERNAL_KEYS, ROW_KEY, PaddingTrimError, group_micro_batches,
    padding_trim_trainer_class, trim_micro_batch,
)

torch.set_num_threads(1)
torch.manual_seed(7)
vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "prompt": 3}
vocab.update({f"t{i}": i for i in range(4, 48)})
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
    pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
)
model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
    vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
    linear_value_head_dim=8, linear_conv_kernel_dim=4,
    layer_types=["linear_attention", "full_attention"] * 2,
    max_position_embeddings=256, pad_token_id=0, eos_token_id=1, bos_token_id=1,
)).float()

# Eight rows of very different prompt and completion lengths; row 5 is truncated
# (no end token, so TRL masks its whole completion), rows 1 and 6 carry tool tokens
# that are attended but not trained. Rows 3, 4 and 7 tie on attended length (9)
# across the chunk boundary of the sorted order, rows 0 and 2 (5) inside a chunk.
prompt_lengths = [2, 9, 4, 1, 7, 3, 8, 5]
completion_lengths = [3, 12, 1, 8, 2, 14, 9, 4]
generator = torch.Generator().manual_seed(11)


def tokens(count):
    return torch.randint(4, 48, (count,), generator=generator).tolist()


prompt_ids = [tokens(n) for n in prompt_lengths]
completion_ids = []
env_mask = []
for row, n in enumerate(completion_lengths):
    ids = tokens(n - 1) + ([7] if row == 5 else [1])
    completion_ids.append(ids)
    mask = [1] * n
    if row in (1, 6):
        mask[2:4] = [0, 0]
    env_mask.append(mask)
rewards = [1.0, 0.5, 0.2, 0.9, 0.4, 0.0, 1.0, 0.3]


def rollout(prompts, trainer):
    return {
        "prompt_ids": prompt_ids, "completion_ids": completion_ids,
        "logprobs": [[-1.5] * len(ids) for ids in completion_ids],
        "env_mask": env_mask,
    }


def reward_func(prompts, completions, **kwargs):
    return rewards


def grads(net):
    return torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])


def plain(part):
    return {k: v for k, v in part.items() if k not in INTERNAL_KEYS}


def make_args(output, **overrides):
    settings = dict(
        output_dir=output, use_cpu=True, bf16=False, fp16=False,
        use_vllm=False, use_liger_kernel=False, report_to="none",
        per_device_train_batch_size=4, gradient_accumulation_steps=2,
        steps_per_generation=2, num_generations=4,
        max_completion_length=16, beta=0.005, scale_rewards="none",
        loss_type="dapo", gradient_checkpointing=False,
        mask_truncated_completions=True,
    )
    settings.update(overrides)
    return GRPOConfig(**settings)


with tempfile.TemporaryDirectory() as output:
    model.save_pretrained(output + "/model")
    model.config._name_or_path = output + "/model"
    trainer_class = padding_trim_trainer_class(GRPOTrainer)
    common = dict(
        model=model, reward_funcs=[reward_func], rollout_func=rollout,
        train_dataset=Dataset.from_dict({"prompt": ["prompt"] * 8}),
        processing_class=tokenizer,
    )
    try:
        trainer_class(args=make_args(output, loss_type="bnpo"), **common)
        raise AssertionError("bnpo must be rejected")
    except PaddingTrimError as error:
        assert error.code == "loss_type_unsupported"
    trainer = trainer_class(args=make_args(output), **common)
    trainer.current_gradient_accumulation_steps = 2
    model.train()
    batch = trainer._generate_and_score_completions([{"prompt": "prompt"}] * 8)
    assert batch[ROW_KEY].tolist() == list(range(8))
    assert batch["completion_mask"][5].sum().item() == 0, "row 5 must be truncated"
    # Reference divergence and nonzero advantages make every loss term active.
    batch["ref_per_token_logps"] = batch["ref_per_token_logps"] - 0.3
    loss_mask = (batch["completion_mask"] * batch["tool_mask"]).bool()

    # 1. Scoring pass: trimmed, length-sorted chunks equal TRL's padded chunks.
    ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
    attention = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
    keep = batch["completion_ids"].size(1)
    with torch.no_grad():
        full, _, _ = GRPOTrainer._get_per_token_logps_and_entropies(
            trainer, model, ids, attention, keep, batch_size=4)
        trimmed, _, _ = trainer._get_per_token_logps_and_entropies(
            model, ids, attention, keep, batch_size=4)
    assert trimmed.shape == full.shape
    torch.testing.assert_close(trimmed[loss_mask], full[loss_mask], rtol=0, atol=1e-5)

    # 2. Loss micro-batches: same loss and gradient on both production loss paths;
    # a micro-batch that skipped the regroup is refused.
    trainer.liger_loss = LigerFusedLinearGRPOLoss(
        beta=0.005, compiled=False, loss_type="dapo", temperature=trainer.temperature,
    )
    trainer._forward_redirection = _ForwardRedirection()
    micro = split_tensor_dict(dict(batch), 2)
    try:
        trainer.compute_loss(model, micro[0])
        raise AssertionError("an ungrouped micro-batch must be refused")
    except PaddingTrimError as error:
        assert error.code == "ungrouped_micro_batch"
    grouped = group_micro_batches(micro)
    assert all(part[GROUPED_KEY] is True for part in grouped)
    assert trim_micro_batch(grouped[1]).kept_fraction < 1.0, "nothing to trim"
    assert not set(INTERNAL_KEYS) & set(trim_micro_batch(grouped[0]).inputs)
    for liger in (False, True):
        trainer.use_liger_kernel = liger
        for part in grouped:
            model.zero_grad(set_to_none=True)
            reference = GRPOTrainer.compute_loss(trainer, model, plain(part))
            reference.backward()
            reference_grad = grads(model)
            model.zero_grad(set_to_none=True)
            loss = trainer.compute_loss(model, part)
            loss.backward()
            torch.testing.assert_close(loss, reference, rtol=0, atol=1e-6)
            torch.testing.assert_close(grads(model), reference_grad, rtol=0, atol=1e-6)
    assert trainer._metrics["train"]["pad/kept_fraction"], "kept fraction not logged"

    # 3. Regrouped micro-batches: every row kept once; summed gradient unchanged.
    def row_keys(parts):
        return sorted(
            tuple(p["prompt_ids"][i].tolist() + p["completion_ids"][i].tolist())
            for p in parts for i in range(p["prompt_ids"].size(0)))
    assert row_keys(grouped) == row_keys(micro)
    assert [len(p["prompt_ids"]) for p in grouped] == [4, 4]
    lengths = [(p["prompt_mask"].sum(1) + p["completion_mask"].sum(1)).tolist()
               for p in grouped]
    assert min(lengths[0]) >= max(lengths[1]), lengths
    for p, g in zip(micro, grouped):
        torch.testing.assert_close(g["num_items_in_batch"], p["num_items_in_batch"])
    for liger in (False, True):
        trainer.use_liger_kernel = liger
        model.zero_grad(set_to_none=True)
        for part in micro:
            GRPOTrainer.compute_loss(trainer, model, plain(part)).backward()
        before = grads(model)
        model.zero_grad(set_to_none=True)
        for part in grouped:
            trainer.compute_loss(model, part).backward()
        torch.testing.assert_close(grads(model), before, rtol=0, atol=1e-6)

    # 4. Shuffled and regrouped micro-batches hold the same rows, in the same chunks,
    # as the length-sorted scoring pass, so a row's policy and reference log-probs
    # come from identically shaped forwards (bitwise equal here, adapter-free).
    trainer.use_liger_kernel = False
    def key(p, i):
        return tuple(p["prompt_ids"][i].tolist() + p["completion_ids"][i].tolist())
    with torch.no_grad():
        scored = trainer._get_per_token_logps_and_entropies(
            model, ids, attention, keep, batch_size=4)[0]
    scored_by_row = {key(batch, i): scored[i] for i in range(8)}
    permutation = torch.tensor([6, 2, 7, 0, 5, 3, 1, 4])
    shuffled = {k: (v[permutation] if torch.is_tensor(v) and v.ndim > 0 else v)
                for k, v in batch.items()}
    for part in group_micro_batches(split_tensor_dict(shuffled, 2)):
        cut = trim_micro_batch(part).inputs
        part_ids = torch.cat([cut["prompt_ids"], cut["completion_ids"]], dim=1)
        part_mask = torch.cat([cut["prompt_mask"], cut["completion_mask"]], dim=1)
        width = cut["completion_ids"].size(1)
        with torch.no_grad():
            policy = GRPOTrainer._get_per_token_logps_and_entropies(
                trainer, model, part_ids, part_mask, width, batch_size=4)[0]
        for i in range(4):
            reference = scored_by_row[key(part, i)][:width]
            row_mask = (cut["completion_mask"][i] * cut["tool_mask"][i]).bool()
            same = torch.equal(policy[i][row_mask], reference[row_mask])
            assert same, "layout differs"

    # 5. The real training step: generation, buffering, regroup and the loss.
    trainer._step = 0
    trainer._buffered_inputs = None
    loss = trainer.training_step(model, [{"prompt": "prompt"}] * 8, None)
    assert torch.isfinite(loss)
    first = trainer._buffered_inputs[0]
    assert first[GROUPED_KEY] is True
    sizes = [(p["prompt_mask"].sum(1) + p["completion_mask"].sum(1)).tolist()
             for p in trainer._buffered_inputs]
    assert min(sizes[0]) >= max(sizes[1]), sizes
    loss = trainer.training_step(model, [{"prompt": "prompt"}] * 8, None)
    assert torch.isfinite(loss)
print("padding trim CPU: scoring, both loss paths, regrouping and training step PASS")
"""


def test_padding_trim_matches_trl_on_cpu() -> None:
    # Given: the pinned runtime, a tiny Qwen3.5 text model (linear and full attention
    # layers) and rows of very different lengths, with GPU and network disabled.
    project = Path(__file__).parents[1]
    runtime = project / "envs/qwen35/.venv/bin/python"
    if not runtime.is_file():
        pytest.skip("the runtime environment envs/qwen35 is not installed")
    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )

    # When: TRL's padded forwards and the trimmed ones run on the same batch.
    completed = subprocess.run(
        [str(runtime), "-c", _RUNTIME_PROOF],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        timeout=300.0,
    )

    # Then: log-probs, losses and gradients agree, and regrouping keeps every row.
    assert completed.returncode == 0, completed.stdout + completed.stderr[-4000:]
    assert "regrouping and training step PASS" in completed.stdout
