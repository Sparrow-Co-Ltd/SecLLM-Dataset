from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_RUNTIME_PROOF = r"""
import tempfile

import torch
from datasets import Dataset
from liger_kernel.chunked_loss.grpo_loss import LigerFusedLinearGRPOLoss
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer

torch.set_num_threads(1)
torch.manual_seed(42)
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer(WordLevel({
        "<pad>": 0, "<eos>": 1, "<unk>": 2, "prompt": 3,
        "pass": 4, "fail": 5, "error": 6, "changed": 7,
    }, unk_token="<unk>")),
    pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
)
model = GPT2LMHeadModel(GPT2Config(
    vocab_size=8, n_positions=16, n_embd=8, n_layer=1, n_head=1,
    resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
    bos_token_id=1, eos_token_id=1, pad_token_id=0,
))
rewards = [1.0, 0.5, None, None]


def rollout(prompts, trainer):
    return {
        "prompt_ids": [[3]] * 4,
        "completion_ids": [[4, 1], [5, 1], [6, 1], [6, 1]],
        "logprobs": [[-2.0, -2.0]] * 4,
        "env_mask": [[1, 1] if reward is not None else [0, 0]
                     for reward in rewards],
    }


def reward_func(prompts, completions, **kwargs):
    return rewards


with tempfile.TemporaryDirectory() as output:
    model.save_pretrained(output + "/model")
    model.config._name_or_path = output + "/model"
    trainer = GRPOTrainer(
        model=model,
        args=GRPOConfig(
            output_dir=output, use_cpu=True, bf16=False, fp16=False,
            use_vllm=False, use_liger_kernel=False, report_to="none",
            per_device_train_batch_size=4, num_generations=4,
            max_completion_length=2, beta=0.005, scale_rewards="none",
            loss_type="dapo", gradient_checkpointing=False,
        ),
        reward_funcs=[reward_func], rollout_func=rollout,
        train_dataset=Dataset.from_dict({"prompt": ["prompt"] * 4}),
        processing_class=tokenizer,
    )
    trainer.current_gradient_accumulation_steps = 1
    model.train()
    batch = trainer._generate_and_score_completions(
        [{"prompt": "prompt"} for _ in range(4)]
    )
    torch.testing.assert_close(batch["advantages"], torch.tensor([0.25, -0.25, 0., 0.]))
    assert trainer._metrics["train"]["reward"][-1] == 0.75
    assert batch["tool_mask"].tolist() == [[1, 1], [1, 1], [0, 0], [0, 0]]
    assert batch["num_items_in_batch"].item() == 4

    # Nonzero reference divergence makes the exclusion proof cover the KL term.
    batch["ref_per_token_logps"] = batch["ref_per_token_logps"] - 0.7
    trainer.liger_loss = LigerFusedLinearGRPOLoss(
        beta=0.005, compiled=False, loss_type="dapo", temperature=trainer.temperature,
    )
    for loss_fn in (trainer._compute_loss, trainer.compute_liger_loss):
        model.zero_grad(set_to_none=True)
        baseline_loss = loss_fn(model, batch)
        baseline_loss.backward()
        baseline_grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        assert baseline_grad.norm() > 0

        # Change only excluded rows, including their reference log probabilities.
        changed = {key: value.clone() if torch.is_tensor(value) else value
                   for key, value in batch.items()}
        changed["prompt_ids"][2:] = 7
        changed["completion_ids"][2:] = 7
        changed["ref_per_token_logps"][2:] += 1.4
        model.zero_grad(set_to_none=True)
        changed_loss = loss_fn(model, changed)
        changed_loss.backward()
        changed_grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        torch.testing.assert_close(changed_loss, baseline_loss, rtol=0, atol=0)
        torch.testing.assert_close(changed_grad, baseline_grad, rtol=0, atol=0)

        # Without the zero mask, zero advantage alone still updates through KL.
        changed["tool_mask"][2:] = 1
        model.zero_grad(set_to_none=True)
        loss_fn(model, changed).backward()
        unmasked_grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        assert not torch.allclose(unmasked_grad, baseline_grad)

    rewards[:] = [None] * 4
    empty_batch = trainer._generate_and_score_completions(
        [{"prompt": "prompt"} for _ in range(4)]
    )
    assert torch.equal(empty_batch["advantages"], torch.zeros(4))
    empty_batch["ref_per_token_logps"] -= 0.7
    for loss_fn in (trainer._compute_loss, trainer.compute_liger_loss):
        model.zero_grad(set_to_none=True)
        empty_loss = loss_fn(model, empty_batch)
        assert empty_loss.item() == 0.0
        empty_loss.backward()
        assert all(torch.count_nonzero(p.grad) == 0 for p in model.parameters())
    # Drive the actual configured optimizer with a valid signal before testing momentum.
    optimizer = trainer.create_optimizer()
    assert trainer.args.weight_decay == 0.0
    for loss_fn in (trainer._compute_loss, trainer.compute_liger_loss):
        optimizer.zero_grad(set_to_none=True)
        before = torch.cat([p.detach().flatten() for p in model.parameters()])
        step_loss = loss_fn(model, batch)
        assert torch.isfinite(step_loss)
        step_loss.backward()
        optimizer.step()
        after = torch.cat([p.detach().flatten() for p in model.parameters()])
        assert torch.isfinite(after).all()
        assert not torch.equal(before, after)

        # Characterize why an all-excluded batch must never reach optimizer.step().
        optimizer.zero_grad(set_to_none=True)
        excluded_loss = loss_fn(model, empty_batch)
        assert excluded_loss.item() == 0.0
        excluded_loss.backward()
        assert all(torch.count_nonzero(p.grad) == 0 for p in model.parameters())
        optimizer.step()
        drifted = torch.cat([p.detach().flatten() for p in model.parameters()])
        assert not torch.equal(after, drifted), "AdamW momentum moves masked weights"
print("TRL and Liger CPU: None baseline, masked KL gradients, all-excluded batch PASS")
print("Optimizer CPU: zero-gradient AdamW momentum drift confirmed")
"""


def test_hybrid_exclusion_uses_installed_trl_and_liger_on_cpu() -> None:
    # Given: the pinned runtime and synthetic model, with GPU and network disabled.
    project = Path(__file__).parents[1]
    runtime = project / "envs/qwen35/.venv/bin/python"
    if not runtime.is_file():
        pytest.skip("the runtime environment envs/qwen35 is not installed")
    environment = os.environ.copy()
    environment.update(
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )

    # When: actual TRL scoring and both production loss paths run with autograd.
    completed = subprocess.run(
        [str(runtime), "-c", _RUNTIME_PROOF],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        timeout=60.0,
    )

    # Then: excluded rows affect neither the group baseline nor policy/KL gradients.
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "all-excluded batch PASS" in completed.stdout
    assert "zero-gradient AdamW momentum drift confirmed" in completed.stdout
