"""merge_adapter.py and the file check of verify_merge.py on a tiny synthetic checkpoint (CPU only)."""

import json
import sys

import pytest
import torch
from merge_adapter import main as merge_main
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from verify_merge import check_files

R, ALPHA = 2, 4
TARGETS = {
    # base weight name -> (adapter module path as PEFT writes it, out_features, in_features)
    "model.language_model.layers.0.self_attn.q_proj.weight": ("model.layers.0.self_attn.q_proj", 8, 6),
    "model.language_model.layers.1.mlp.down_proj.weight": ("model.layers.1.mlp.down_proj", 6, 8),
}
OTHERS = {
    "model.language_model.embed_tokens.weight": (10, 6),
    "model.visual.blocks.0.attn.qkv.weight": (9, 6),
    "mtp.fc.weight": (6, 12),
}
SHARDS = {
    "model-00001-of-00002.safetensors": [
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.embed_tokens.weight",
    ],
    "model-00002-of-00002.safetensors": [
        "model.language_model.layers.1.mlp.down_proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "mtp.fc.weight",
    ],
}
COPIED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                "preprocessor_config.json", "vocab.json", "merges.txt")


@pytest.fixture
def base(tmp_path):
    gen = torch.Generator().manual_seed(0)
    shapes = {name: shape[1:] for name, shape in TARGETS.items()} | OTHERS
    folder = tmp_path / "base"
    folder.mkdir()
    weight_map = {}
    for shard, names in SHARDS.items():
        tensors = {n: torch.randn(*shapes[n], generator=gen).to(torch.bfloat16) for n in names}
        save_file(tensors, str(folder / shard), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(names, shard))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    for name in COPIED_FILES:
        (tmp_path / f"real_{name}").write_text(f"{name} contents\n")
        (folder / name).symlink_to(tmp_path / f"real_{name}")  # HF snapshots hold symlinks
    (folder / "generation_config.json").write_text(json.dumps({"eos_token_id": 248044}))
    return folder


def make_adapter(folder, base_name="Qwen/Qwen3.5-9B", **config):
    gen = torch.Generator().manual_seed(1)
    folder.mkdir(parents=True)
    tensors = {}
    for module, out_f, in_f in TARGETS.values():
        tensors[f"base_model.model.{module}.lora_A.weight"] = torch.randn(R, in_f, generator=gen)
        tensors[f"base_model.model.{module}.lora_B.weight"] = torch.randn(out_f, R, generator=gen)
    save_file(tensors, str(folder / "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "r": R, "lora_alpha": ALPHA, "bias": "none",
           "base_model_name_or_path": base_name} | config
    (folder / "adapter_config.json").write_text(json.dumps(cfg))
    return folder


def run_merge(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["merge_adapter.py", *map(str, args), "--device", "cpu"])
    merge_main()


def test_merge_changes_only_targets(monkeypatch, tmp_path, base):
    adapter = make_adapter(tmp_path / "adapter")
    out = tmp_path / "merged"
    run_merge(monkeypatch, "--adapter", adapter, "--base", base, "--out", out)

    lora = load_file(str(adapter / "adapter_model.safetensors"))
    for shard in SHARDS:
        before, after = load_file(str(base / shard)), load_file(str(out / shard))
        assert before.keys() == after.keys()
        with safe_open(str(out / shard), "pt") as f:
            assert f.metadata() == {"format": "pt"}
        for name, w in before.items():
            if name in TARGETS:
                module = TARGETS[name][0]
                a = lora[f"base_model.model.{module}.lora_A.weight"]
                b = lora[f"base_model.model.{module}.lora_B.weight"]
                expected = (w.float() + (b @ a) * (ALPHA / R)).to(torch.bfloat16)
                assert after[name].dtype == torch.bfloat16
                assert torch.equal(after[name], expected)
                assert not torch.equal(after[name], w)
            else:
                assert torch.equal(after[name], w)

    assert json.loads((out / "generation_config.json").read_text()) == {
        "eos_token_id": [248046, 248044], "pad_token_id": 248044}
    for name in (*COPIED_FILES, "model.safetensors.index.json"):
        assert not (out / name).is_symlink()
        assert (out / name).read_bytes() == (base / name).resolve().read_bytes()
    manifest = json.loads((out / "merge_manifest.json").read_text())
    assert manifest["base_model"] == "Qwen/Qwen3.5-9B"
    assert (manifest["merged_weights"], manifest["scale"]) == (len(TARGETS), ALPHA / R)
    assert not (tmp_path / "merged.partial").exists()

    report = check_files(out, adapter, base)
    assert report["ok"], report["problems"]
    assert report["lora_targets_changed"] == len(TARGETS)
    assert report["unchanged_weights_identical"] == len(OTHERS)


def test_file_check_flags_a_changed_non_target(monkeypatch, tmp_path, base):
    adapter = make_adapter(tmp_path / "adapter")
    out = tmp_path / "merged"
    run_merge(monkeypatch, "--adapter", adapter, "--base", base, "--out", out)
    shard = "model-00002-of-00002.safetensors"
    tensors = load_file(str(out / shard))
    tensors["mtp.fc.weight"] = tensors["mtp.fc.weight"] + 1
    save_file(tensors, str(out / shard), metadata={"format": "pt"})

    report = check_files(out, adapter, base)
    assert not report["ok"]
    assert any(p.startswith("mtp.fc.weight") for p in report["problems"])


def test_merge_onto_a_merged_folder(monkeypatch, tmp_path, base):
    # A GRPO adapter names the merged SFT folder as its base; that folder is passed as --base.
    adapter = make_adapter(tmp_path / "adapter", base_name=str(base))
    out = tmp_path / "merged"
    run_merge(monkeypatch, "--adapter", adapter, "--base", base, "--out", out)
    assert json.loads((out / "merge_manifest.json").read_text())["base_model"] == str(base.resolve())


@pytest.mark.parametrize("config", [{"use_dora": True}, {"use_rslora": True}, {"bias": "all"},
                                    {"modules_to_save": ["lm_head"]}, {"r": 4}])
def test_merge_refuses_unsupported_adapters(monkeypatch, tmp_path, base, config):
    adapter = make_adapter(tmp_path / "adapter", **config)
    with pytest.raises(SystemExit):
        run_merge(monkeypatch, "--adapter", adapter, "--base", base, "--out", tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


def test_merge_refuses_an_adapter_for_another_base(monkeypatch, tmp_path, base):
    adapter = make_adapter(tmp_path / "adapter", base_name=str(tmp_path / "elsewhere"))
    with pytest.raises(SystemExit, match="adapter base"):
        run_merge(monkeypatch, "--adapter", adapter, "--base", base, "--out", tmp_path / "merged")


def test_merge_refuses_an_unpaired_lora_weight(monkeypatch, tmp_path, base):
    adapter = make_adapter(tmp_path / "adapter")
    tensors = load_file(str(adapter / "adapter_model.safetensors"))
    del tensors["base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"]
    save_file(tensors, str(adapter / "adapter_model.safetensors"))
    with pytest.raises(SystemExit, match="do not pair up"):
        run_merge(monkeypatch, "--adapter", adapter, "--base", base, "--out", tmp_path / "merged")


def test_merge_keeps_an_existing_output(monkeypatch, tmp_path, base):
    adapter = make_adapter(tmp_path / "adapter")
    (tmp_path / "merged").mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        run_merge(monkeypatch, "--adapter", adapter, "--base", base, "--out", tmp_path / "merged")
