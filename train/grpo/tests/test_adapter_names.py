from __future__ import annotations

import hashlib
import json
import struct
from typing import TYPE_CHECKING

import pytest

from secllm_grpo.training.adapter_names import (
    ADAPTER_FILE,
    AdapterNameError,
    base_module_names,
    convert_adapter_for_vllm,
    lora_b_is_nonzero,
    module_names,
    read_header,
    served_key,
)

if TYPE_CHECKING:
    from pathlib import Path


def write_safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    """Minimal safetensors writer: bf16 vectors, one per key."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for key, data in tensors.items():
        header[key] = {
            "dtype": "BF16",
            "shape": [len(data) // 2],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    with path.open("wb") as handle:
        _ = handle.write(struct.pack("<Q", len(encoded)) + encoded)
        for data in tensors.values():
            _ = handle.write(data)


def fake_model_index(path: Path) -> Path:
    weight_map = {
        "model.language_model.layers.0.mlp.gate_proj.weight": "a.safetensors",
        "model.language_model.layers.0.self_attn.q_proj.weight": "a.safetensors",
        "model.language_model.embed_tokens.weight": "a.safetensors",
    }
    _ = path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    return path


def test_text_only_keys_gain_the_wrapper_prefix_and_others_are_untouched() -> None:
    assert served_key(
        "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight"
    ) == ("base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight")
    already = "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight"
    assert served_key(already) == already
    assert served_key("something.else") == "something.else"


def test_conversion_renames_keys_and_copies_tensor_bytes(tmp_path: Path) -> None:
    # Given: a PEFT adapter in text-only naming with non-zero lora_B bytes.
    source = tmp_path / "policy-step-000001"
    source.mkdir()
    a = bytes([1, 2, 3, 4])
    b = bytes([0, 0, 5, 0])
    write_safetensors(
        source / ADAPTER_FILE,
        {
            "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": a,
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": b,
        },
    )
    _ = (source / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    index = fake_model_index(tmp_path / "model.safetensors.index.json")

    # When: the served copy is written.
    digest = convert_adapter_for_vllm(source, source / "vllm", model_index=index)

    # Then: keys carry the wrapper prefix, bytes are identical, config is copied.
    header, start = read_header(source / "vllm" / ADAPTER_FILE)
    assert module_names(header) == {"model.language_model.layers.0.mlp.gate_proj"}
    served_bytes = (source / "vllm" / ADAPTER_FILE).read_bytes()
    assert served_bytes[start:] == a + b
    assert digest == hashlib.sha256(served_bytes).hexdigest()
    assert (source / "vllm" / "adapter_config.json").read_text(encoding="utf-8") == (
        '{"r": 32}'
    )
    assert lora_b_is_nonzero(source / ADAPTER_FILE)
    assert lora_b_is_nonzero(source / "vllm" / ADAPTER_FILE)


def test_conversion_rejects_modules_absent_from_the_base_model(tmp_path: Path) -> None:
    source = tmp_path / "adapter"
    source.mkdir()
    write_safetensors(
        source / ADAPTER_FILE,
        {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": (
                b"\x00\x00"
            )
        },
    )
    _ = (source / "adapter_config.json").write_text("{}", encoding="utf-8")
    index = fake_model_index(tmp_path / "index.json")
    with pytest.raises(AdapterNameError, match="adapter_modules_unmapped"):
        _ = convert_adapter_for_vllm(source, source / "vllm", model_index=index)
    with pytest.raises(AdapterNameError, match="adapter_file_missing"):
        _ = convert_adapter_for_vllm(
            tmp_path / "absent", tmp_path / "x", model_index=index
        )


def test_fresh_adapter_has_all_zero_lora_b(tmp_path: Path) -> None:
    path = tmp_path / ADAPTER_FILE
    write_safetensors(
        path,
        {
            "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": b"\x01\x02",
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": b"\x00\x00",
        },
    )
    assert not lora_b_is_nonzero(path)
    names = base_module_names(fake_model_index(tmp_path / "index.json"))
    assert "model.language_model.layers.0.mlp.gate_proj" in names
