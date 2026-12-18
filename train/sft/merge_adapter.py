#!/usr/bin/env python3
"""Merge a LoRA adapter into a full checkpoint (the GRPO start model, and the published model).

Instead of PEFT's merge_and_unload, this copies the base model's safetensors shards and replaces
only the LoRA target weights with W + (alpha/r)·B@A. The result keeps the base's architecture
(Qwen3_5ForConditionalGeneration), weight names (model.language_model.*), vision tower, MTP head
and shard layout, so vLLM and transformers read it exactly as they read the base.

Adapter keys follow the training model (Qwen3_5ForCausalLM): base_model.model.model.layers.N.<mod>
corresponds to model.language_model.layers.N.<mod>.weight in the base. A key with no counterpart,
an unpaired lora_A/B, a shape mismatch, or an unsupported setting (DoRA, rsLoRA, fan_in_fan_out,
bias, modules_to_save) stops the merge.

Tokenizer, chat template and preprocessing files are copied from the base (training rendered the
same tokens with them). generation_config.json is written anew with the end tokens only: with
just the config's eos (<|endoftext|>), transformers' generate() does not stop at the end of a turn
(<|im_end|>). No sampling defaults are written, so vLLM's default sampling stays the base's.

The MTP head (mtp.*) was not trained and does not match the merged weights. Do not serve a merged
model with speculative decoding (MTP); the rollout server runs without it.

    train/.venv/bin/python train/sft/merge_adapter.py --adapter adapters/<run_name>
    # -> merged/<run_name>/ (+ merge_manifest.json). Check it with train/sft/verify_merge.py.
    # A GRPO adapter was trained on a merged SFT model: pass that folder as --base.
    train/.venv/bin/python train/sft/merge_adapter.py --adapter <grpo_output_dir>/checkpoint-<step> \
        --base merged/<sft_run_name> --out merged/<name>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE_MODEL = "Qwen/Qwen3.5-9B"
TURN_END_ID = 248046  # <|im_end|>
TEXT_END_ID = 248044  # <|endoftext|> (config eos, tokenizer pad)
LORA_KEY = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_(?P<ab>[AB])\.weight$")
TEXT_ONLY_PREFIX = "model."
WRAPPER_PREFIX = "model.language_model."


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def base_key(module: str) -> str:
    """Adapter module path -> weight name in the base checkpoint."""
    if module.startswith(WRAPPER_PREFIX):
        return module + ".weight"
    if module.startswith(TEXT_ONLY_PREFIX):
        return WRAPPER_PREFIX + module[len(TEXT_ONLY_PREFIX):] + ".weight"
    raise SystemExit(f"adapter key is not a language-model layer: {module}")


def load_lora(adapter: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, dict]:
    """Return {base weight name: (A, B)} and the scale. Stops on an unsupported setting."""
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    unsupported = {
        "peft_type": cfg.get("peft_type") != "LORA",
        "use_dora": bool(cfg.get("use_dora")),
        "use_rslora": bool(cfg.get("use_rslora")),
        "fan_in_fan_out": bool(cfg.get("fan_in_fan_out")),
        "bias": cfg.get("bias", "none") != "none" or bool(cfg.get("lora_bias")),
        "modules_to_save": bool(cfg.get("modules_to_save")),
        "rank_pattern": bool(cfg.get("rank_pattern")),
        "alpha_pattern": bool(cfg.get("alpha_pattern")),
        "trainable_token_indices": bool(cfg.get("trainable_token_indices")),
    }
    bad = [k for k, v in unsupported.items() if v]
    if bad:
        raise SystemExit(f"unsupported adapter settings: {bad}")
    scale = cfg["lora_alpha"] / cfg["r"]

    tensors = load_file(str(adapter / "adapter_model.safetensors"))
    halves: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in tensors.items():
        m = LORA_KEY.match(key)
        if not m:
            raise SystemExit(f"adapter key is not a LoRA A/B weight: {key}")
        halves.setdefault(base_key(m["module"]), {})[m["ab"]] = value
    pairs = {}
    for target, ab in halves.items():
        if set(ab) != {"A", "B"}:
            raise SystemExit(f"lora_A/lora_B do not pair up: {target} {sorted(ab)}")
        if ab["A"].shape[0] != cfg["r"] or ab["B"].shape[1] != cfg["r"]:
            raise SystemExit(f"rank mismatch: {target} A{tuple(ab['A'].shape)} B{tuple(ab['B'].shape)}")
        pairs[target] = (ab["A"], ab["B"])
    return pairs, scale, cfg


def lora_delta(a: torch.Tensor, b: torch.Tensor, scale: float, device: str) -> torch.Tensor:
    return (b.to(device, torch.float32) @ a.to(device, torch.float32)) * scale


def base_snapshot() -> Path:
    """Snapshot folder of the base model in the local HF cache. (Not snapshot_download with
    local_files_only: it can reject a cache that lacks files unrelated to the weights, such as
    the README.)"""
    found = try_to_load_from_cache(BASE_MODEL, "model.safetensors.index.json")
    if not isinstance(found, str):
        raise SystemExit(f"{BASE_MODEL} is not in the local cache (pass --base)")
    return Path(found).parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", required=True, type=Path, help="adapters/<run_name>")
    p.add_argument("--base", type=Path, default=None, help=f"base snapshot folder (default: {BASE_MODEL} in the local cache)")
    p.add_argument("--out", type=Path, default=None, help="default: merged/<run_name>")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="device for B@A")
    args = p.parse_args()

    adapter = args.adapter
    base = args.base or base_snapshot()
    out = args.out or Path("merged") / adapter.name
    if out.exists():
        raise SystemExit(f"output folder already exists: {out} (remove it and run again)")
    cfg_base = json.loads((adapter / "adapter_config.json").read_text()).get("base_model_name_or_path")
    # A GRPO adapter is trained on a merged SFT folder, so its config names that folder as the
    # base. Pass the same folder with --base in that case.
    local_base = args.base is not None and cfg_base is not None and Path(cfg_base).resolve() == args.base.resolve()
    if cfg_base != BASE_MODEL and not local_base:
        raise SystemExit(f"adapter base is {cfg_base!r} (expected {BASE_MODEL!r}, or the same folder passed with --base)")
    base_name = str(base.resolve()) if local_base else BASE_MODEL

    pairs, scale, cfg = load_lora(adapter)
    index = json.loads((base / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    missing = sorted(k for k in pairs if k not in weight_map)
    if missing:
        raise SystemExit(f"{len(missing)} target weights are not in the base: {missing[:5]}")
    print(f"base: {base}\nadapter: {adapter} (r={cfg['r']}, alpha={cfg['lora_alpha']}, scale={scale})")
    print(f"{len(pairs)} target weights / {len(weight_map)} base weights -> {out}")

    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    t0 = time.time()
    merged_keys: list[str] = []
    for shard in sorted(set(weight_map.values())):
        src = base / shard
        with safe_open(str(src), "pt") as f:
            metadata = f.metadata()
        tensors = load_file(str(src))
        for key in tensors:
            if key not in pairs:
                continue
            w = tensors[key]
            a, b = pairs[key]
            delta = lora_delta(a, b, scale, args.device)
            if delta.shape != w.shape:
                raise SystemExit(f"shape mismatch: {key} W{tuple(w.shape)} ΔW{tuple(delta.shape)}")
            tensors[key] = (w.to(args.device, torch.float32) + delta).to(w.dtype).cpu()
            merged_keys.append(key)
        save_file(tensors, str(tmp / shard), metadata=metadata)
        (tmp / shard).chmod(0o644)  # save_file creates 0600; let other users and containers read it
        print(f"  {shard}: {sum(1 for k in tensors if k in pairs)} merged ({time.time() - t0:.0f}s)")
    if sorted(merged_keys) != sorted(pairs):
        raise SystemExit(f"merged weight count mismatch: {len(merged_keys)} != {len(pairs)}")

    copied = []
    for item in sorted(base.iterdir()):
        # When the base is itself a merged model, its merge records (manifest, verify) do not
        # describe the new result, so they are not copied.
        if item.suffix == ".safetensors" or item.name in ("generation_config.json", "merge_manifest.json", "merge_verify.json"):
            continue
        shutil.copyfile(item.resolve(), tmp / item.name)  # snapshot entries are symlinks: copy the real file
        copied.append(item.name)
    (tmp / "generation_config.json").write_text(json.dumps({
        "eos_token_id": [TURN_END_ID, TEXT_END_ID],
        "pad_token_id": TEXT_END_ID,
    }, indent=2) + "\n")
    (tmp / "merge_manifest.json").write_text(json.dumps({
        "base_model": base_name,
        "base_snapshot": str(base),
        "base_revision": base.name,
        "adapter": str(adapter),
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "lora_r": cfg["r"],
        "lora_alpha": cfg["lora_alpha"],
        "scale": scale,
        "merged_weights": len(merged_keys),
        "merge_dtype": "fp32 accumulate -> base dtype (bf16)",
        "copied_from_base": copied,
        "note": "MTP head (mtp.*) is the untrained base copy; do not serve with speculative decoding.",
    }, ensure_ascii=False, indent=2) + "\n")
    for name in ("training_args.json", "data_stats.json", "smoke_test.json"):
        if (adapter / name).exists():
            shutil.copyfile(adapter / name, tmp / f"sft_{name}")
    tmp.rename(out)
    print(f"done: {out} ({len(merged_keys)} weights, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
