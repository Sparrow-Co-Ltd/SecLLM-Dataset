#!/usr/bin/env python3
"""Check a merge_adapter.py result: the merged model equals base + adapter, and vLLM really serves it.

Three checks:
  1. Files: weights that are not LoRA targets are bit-identical to the base, and each target weight
     is W + scale·B@A within bf16 rounding. Config and tokenizer files equal the base's.
  2. HF: validation trajectories are teacher-forced with the training tokenization, and the merged
     model is compared with base + adapter (PEFT): next-token top-1 agreement and the difference in
     the gold token's logprob. The verdict uses the training targets (assistant tokens); all
     positions (tool results and prompts included) are kept for reference. The same numbers are
     measured against the base with the adapter disabled, to see whether the merge error is small
     next to the adapter's effect (noise to signal).
  3. vLLM (with --vllm-url): the server that serves the merged model generates greedy tokens, and
     their server logprobs are compared with the logprobs of the HF merged model and of the base.
     This probes that the outputs changed like the merged model's, not just that the model is
     listed.

    train/.venv/bin/python train/sft/verify_merge.py --merged merged/<run_name> \
        --adapter adapters/<run_name> [--vllm-url http://127.0.0.1:18096/v1]
The report goes to <merged>/merge_verify.json. The exit code is 1 if any check fails.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import urllib.request
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_adapter import base_snapshot, load_lora, lora_delta  # noqa: E402
from srft_masking import IGNORE, build_example  # noqa: E402

DEFAULT_VAL = "datas/sft/select/export/val.jsonl"
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")

# Pass criteria
MIN_TOP1_AGREE = 0.99        # next-token top-1 agreement, merged vs PEFT
MAX_NOISE_TO_SIGNAL = 0.10   # (merged vs PEFT difference) / (base vs PEFT difference)
MAX_VLLM_GAP = 0.05          # mean absolute difference, vLLM server logprob vs HF merged logprob


def pick_rows(rows: list[dict], n: int) -> list[dict]:
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_lang[row.get("language", "?")].append(row)
    return [r for g in zip_longest(*by_lang.values()) for r in g if r is not None][:n]


# ---------------------------------------------------------------- 1. files

def check_files(merged: Path, adapter: Path, base: Path) -> dict:
    from safetensors.torch import load_file

    pairs, scale, _ = load_lora(adapter)
    index = json.loads((merged / "model.safetensors.index.json").read_text())
    base_index = json.loads((base / "model.safetensors.index.json").read_text())
    same_map = index["weight_map"] == base_index["weight_map"]
    identical = changed = 0
    worst_err = 0.0
    rel_norms: list[float] = []
    bad: list[str] = []
    for shard in sorted(set(index["weight_map"].values())):
        mt, bt = load_file(str(merged / shard)), load_file(str(base / shard))
        if mt.keys() != bt.keys():
            bad.append(f"{shard}: key sets differ")
            continue
        for key, w_base in bt.items():
            w_merged = mt[key]
            if w_merged.dtype != w_base.dtype or w_merged.shape != w_base.shape:
                bad.append(f"{key}: dtype/shape differ")
                continue
            if key not in pairs:
                identical += torch.equal(w_merged, w_base)
                if not torch.equal(w_merged, w_base):
                    bad.append(f"{key}: changed although it is not a target")
                continue
            a, b = pairs[key]
            delta = lora_delta(a, b, scale, "cpu")
            expected = w_base.float() + delta
            # must be within one bf16 rounding (relative 2^-8)
            err = ((w_merged.float() - expected).abs() / (expected.abs() + 1e-6)).max().item()
            worst_err = max(worst_err, err)
            if err > 2 ** -7:
                bad.append(f"{key}: differs from W+ΔW (relative error {err:.2e})")
            rel_norms.append((delta.norm() / w_base.float().norm()).item())
            changed += 1
    files_same = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "preprocessor_config.json", "vocab.json", "merges.txt"):
        files_same[name] = (merged / name).read_bytes() == (base / name).resolve().read_bytes()
    gen_cfg = json.loads((merged / "generation_config.json").read_text())
    ok = (not bad and same_map and changed == len(pairs) and all(files_same.values())
          and gen_cfg.get("eos_token_id", [None])[0] == 248046)
    return {
        "ok": ok, "weight_map_same_as_base": same_map, "unchanged_weights_identical": identical,
        "lora_targets_changed": changed, "lora_targets_expected": len(pairs),
        "max_rel_err_vs_W_plus_dW": worst_err,
        "delta_rel_norm_mean": sum(rel_norms) / max(len(rel_norms), 1),
        "delta_rel_norm_max": max(rel_norms, default=0.0),
        "files_same_as_base": files_same, "generation_config": gen_cfg, "problems": bad[:20],
    }


# ---------------------------------------------------------------- 2, 3. models

def next_token_stats(model, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-1 prediction at each position and the logprob of the actual next token (positions 0..L-2)."""
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, :-1].float()
    logp = torch.log_softmax(logits, dim=-1)
    gold = ids[0, 1:]
    out = logits.argmax(-1).cpu(), logp.gather(1, gold[:, None])[:, 0].cpu()
    del logits, logp
    torch.cuda.empty_cache()
    return out


def query_vllm(url: str, model_name: str, prompts: list[list[int]], max_tokens: int) -> list[dict]:
    results = []
    for ids in prompts:
        body = json.dumps({
            "model": model_name, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0,
            "logprobs": 1, "return_tokens_as_token_ids": True, "skip_special_tokens": False,
        }).encode()
        req = urllib.request.Request(f"{url}/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            choice = json.load(resp)["choices"][0]
        lp = choice["logprobs"]
        toks = [int(t.split(":", 1)[1]) for t in lp["tokens"]]
        results.append({"tokens": toks, "logprobs": lp["token_logprobs"], "text": choice["text"],
                        "finish_reason": choice.get("finish_reason")})
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merged", required=True, type=Path)
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--base", type=Path, default=None)
    p.add_argument("--val-file", default=DEFAULT_VAL)
    p.add_argument("--n", type=int, default=8, help="number of validation trajectories to teacher-force")
    p.add_argument("--max-length", type=int, default=12288)
    p.add_argument("--vllm-url", default="", help="OpenAI-compatible server serving the merged model (for example http://127.0.0.1:18096/v1)")
    p.add_argument("--vllm-model", default="merged", help="the server's served-model-name")
    p.add_argument("--vllm-tokens", type=int, default=128)
    p.add_argument("--skip-files", action="store_true")
    args = p.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = args.base or base_snapshot()
    report: dict = {"merged": str(args.merged), "adapter": str(args.adapter), "base": str(base)}
    verdicts: dict[str, bool] = {}

    if not args.skip_files:
        print("[1] checking files ...", flush=True)
        report["files"] = check_files(args.merged, args.adapter, base)
        verdicts["files"] = report["files"]["ok"]
        f = report["files"]
        print(f"    targets changed {f['lora_targets_changed']}/{f['lora_targets_expected']}, non-targets identical {f['unchanged_weights_identical']}, "
              f"max relative error vs W+ΔW {f['max_rel_err_vs_W_plus_dW']:.2e}, mean ‖ΔW‖/‖W‖ {f['delta_rel_norm_mean']:.4f}, "
              f"files identical {all(f['files_same_as_base'].values())} -> {'PASS' if f['ok'] else 'FAIL'} {f['problems'][:3]}")

    tok = AutoTokenizer.from_pretrained(str(args.merged))
    rows = pick_rows([json.loads(l) for l in open(args.val_file, encoding="utf-8")], args.n)
    # Tokenization and labels as in training. target_masks[i][j]: whether the next token at
    # position j is a training target (assistant).
    full_ids, target_masks = [], []
    for row in rows:
        ex = build_example(row, tok, args.max_length)
        if ex is None:
            raise SystemExit(f"cannot render the validation row in the training format: {row.get('dataset_id')}:{row['idx']}")
        full_ids.append(torch.tensor([ex["input_ids"]]))
        target_masks.append(torch.tensor(ex["labels"][1:]) != IGNORE)
    # Prompts for the vLLM probe: the first turn (system+user) and right after the first tool result
    probe_prompts: list[list[int]] = []
    for row in rows:
        ms = row["messages"]
        for cut in (2, 4):
            if cut < len(ms):
                text = tok.apply_chat_template(ms[:cut], tools=row["tools"], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                probe_prompts.append(tok(text).input_ids)

    vllm_out: list[dict] = []
    if args.vllm_url:
        print(f"[3a] vLLM greedy generation for {len(probe_prompts)} prompts ...", flush=True)
        vllm_out = query_vllm(args.vllm_url, args.vllm_model, probe_prompts, args.vllm_tokens)

    print("[2] loading the HF models ...", flush=True)
    peft = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.bfloat16, device_map="cuda:0"),
        str(args.adapter),
    ).eval()

    def peft_stats(ids, adapter_on: bool):
        if adapter_on:
            return next_token_stats(peft, ids)
        with peft.disable_adapter():
            return next_token_stats(peft, ids)

    stats = {"peft": [], "base": []}
    for ids in full_ids:
        ids = ids.to("cuda:0")
        stats["peft"].append(peft_stats(ids, True))
        stats["base"].append(peft_stats(ids, False))
    vllm_hf = {"peft": [], "base": []}
    for prompt, out in zip(probe_prompts, vllm_out):
        seq = torch.tensor([prompt + out["tokens"]], device="cuda:0")
        for name, on in (("peft", True), ("base", False)):
            _, lp = peft_stats(seq, on)
            vllm_hf[name].append(lp[len(prompt) - 1:])
    del peft
    gc.collect()
    torch.cuda.empty_cache()

    merged = AutoModelForCausalLM.from_pretrained(str(args.merged), dtype=torch.bfloat16, device_map="cuda:0").eval()
    stats["merged"] = [next_token_stats(merged, ids.to("cuda:0")) for ids in full_ids]
    vllm_hf["merged"] = []
    for prompt, out in zip(probe_prompts, vllm_out):
        seq = torch.tensor([prompt + out["tokens"]], device="cuda:0")
        vllm_hf["merged"].append(next_token_stats(merged, seq)[1][len(prompt) - 1:])

    # HF greedy generation (for reference): does the merged model's first turn match vLLM's?
    stop_ids = [tok.convert_tokens_to_ids(t) for t in STOP_TOKENS]
    hf_greedy = []
    if vllm_out:
        for prompt in probe_prompts:
            ids = torch.tensor([prompt], device="cuda:0")
            with torch.no_grad():
                g = merged.generate(input_ids=ids, max_new_tokens=args.vllm_tokens, do_sample=False,
                                    eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
            hf_greedy.append(g[0, len(prompt):].tolist())
    del merged
    gc.collect()

    def compare(ref: str, other: str, targets_only: bool) -> dict:
        agree = total = 0
        diffs = []
        for (t_ref, lp_ref), (t_o, lp_o), mask in zip(stats[ref], stats[other], target_masks):
            keep = mask if targets_only else torch.ones_like(mask)
            agree += (t_ref == t_o)[keep].sum().item()
            total += keep.sum().item()
            diffs.append((lp_ref - lp_o).abs()[keep])
        d = torch.cat(diffs)
        return {"top1_agree": agree / total, "gold_logprob_absdiff_mean": d.mean().item(),
                "gold_logprob_absdiff_p99": d.quantile(0.99).item(), "positions": total}

    hf = {}
    for scope, only in (("assistant_targets", True), ("all_positions", False)):
        m, b = compare("peft", "merged", only), compare("peft", "base", only)
        ratio = m["gold_logprob_absdiff_mean"] / max(b["gold_logprob_absdiff_mean"], 1e-9)
        hf[scope] = {"merged_vs_peft": m, "base_vs_peft": b, "noise_to_signal": ratio}
        print(f"    [{scope}] merged vs PEFT: top-1 agreement {m['top1_agree']:.4%}, mean |Δlogp| {m['gold_logprob_absdiff_mean']:.4f}"
              f" / base vs PEFT: top-1 agreement {b['top1_agree']:.4%}, mean |Δlogp| {b['gold_logprob_absdiff_mean']:.4f}"
              f" / noise to signal {ratio:.3f} ({m['positions']} positions)")
    report["hf"] = hf
    # The verdict uses the training targets (what the policy actually generates); all positions
    # are for reference.
    t = hf["assistant_targets"]
    verdicts["hf"] = t["merged_vs_peft"]["top1_agree"] >= MIN_TOP1_AGREE and t["noise_to_signal"] <= MAX_NOISE_TO_SIGNAL
    print(f"    -> {'PASS' if verdicts['hf'] else 'FAIL'} (assistant tokens)")

    if vllm_out:
        gaps = {name: [] for name in ("merged", "peft", "base")}
        for i, out in enumerate(vllm_out):
            server = torch.tensor(out["logprobs"], dtype=torch.float32)
            for name in gaps:
                gaps[name].append((server - vllm_hf[name][i]).abs())
        summary = {f"server_vs_hf_{k}_absdiff_mean": torch.cat(v).mean().item() for k, v in gaps.items()}
        exact = sum(1 for out, g in zip(vllm_out, hf_greedy) if out["tokens"] == g[: len(out["tokens"])])
        summary.update({
            "prompts": len(vllm_out), "tokens": sum(len(o["tokens"]) for o in vllm_out),
            "greedy_exact_match_vs_hf_merged": exact,
            "samples": [{"text": o["text"][:200], "finish_reason": o["finish_reason"]} for o in vllm_out[:4]],
        })
        report["vllm"] = summary
        verdicts["vllm"] = (summary["server_vs_hf_merged_absdiff_mean"] <= MAX_VLLM_GAP
                            and summary["server_vs_hf_merged_absdiff_mean"] < summary["server_vs_hf_base_absdiff_mean"] / 5)
        print(f"[3b] mean difference from the vLLM server logprobs: merged {summary['server_vs_hf_merged_absdiff_mean']:.4f}, "
              f"PEFT {summary['server_vs_hf_peft_absdiff_mean']:.4f}, base {summary['server_vs_hf_base_absdiff_mean']:.4f}; "
              f"greedy exact match {exact}/{len(vllm_out)} -> {'PASS' if verdicts['vllm'] else 'FAIL'}")

    report["verdicts"] = verdicts
    report["criteria"] = {"min_top1_agree": MIN_TOP1_AGREE, "max_noise_to_signal": MAX_NOISE_TO_SIGNAL,
                          "max_vllm_gap": MAX_VLLM_GAP}
    out_path = args.merged / "merge_verify.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"\nresult: {verdicts} -> {out_path}")
    sys.exit(0 if all(verdicts.values()) else 1)


if __name__ == "__main__":
    main()
