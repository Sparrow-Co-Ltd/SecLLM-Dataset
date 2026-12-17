"""Make a PEFT adapter trained on the text-only model loadable by vLLM's wrapper.

The trainer builds ``Qwen3_5ForCausalLM``, so PEFT saves keys such as
``base_model.model.model.layers.N.mlp.gate_proj.lora_A.weight``. vLLM serves
``Qwen3_5ForConditionalGeneration``, whose weight mapper only rewrites the
``model.language_model.`` prefix to ``language_model.model.``; a key that keeps
``model.layers.`` therefore names no vLLM module, the load still succeeds
(vLLM validates only the last name component), and the adapter is silently
inert. This module rewrites the safetensors header so every key carries the
``model.language_model.`` prefix, and checks the result against the base
model's weight map so an unmapped key is rejected before it is served.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
from typing import TYPE_CHECKING, Final, cast, final

if TYPE_CHECKING:
    from pathlib import Path

ADAPTER_FILE: Final = "adapter_model.safetensors"
ADAPTER_CONFIG: Final = "adapter_config.json"
SERVED_SUBDIR: Final = "vllm"
_PEFT_PREFIX: Final = "base_model.model."
_TEXT_ONLY_PREFIX: Final = "model."
_WRAPPER_PREFIX: Final = "model.language_model."
_LORA_SUFFIX: Final = re.compile(r"\.(lora_A|lora_B)\.weight$")
_HEADER_ALIGN: Final = 8
_LENGTH_BYTES: Final = 8


@final
class AdapterNameError(RuntimeError):
    """The adapter cannot be made to address the served model's modules."""

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code: str = code
        super().__init__(code)


def served_key(key: str) -> str:
    """Rewrite one PEFT key from text-only naming to the wrapper's naming."""
    if not key.startswith(_PEFT_PREFIX):
        return key
    rest = key[len(_PEFT_PREFIX) :]
    if rest.startswith(_WRAPPER_PREFIX):
        return key
    if rest.startswith(_TEXT_ONLY_PREFIX):
        return _PEFT_PREFIX + _WRAPPER_PREFIX + rest[len(_TEXT_ONLY_PREFIX) :]
    return key


def read_header(path: Path) -> tuple[dict[str, object], int]:
    """Return the safetensors header and the byte offset where tensor data begins."""
    with path.open("rb") as handle:
        raw = handle.read(_LENGTH_BYTES)
        if len(raw) != _LENGTH_BYTES:
            code = "adapter_file_truncated"
            raise AdapterNameError(code)
        length = int(cast("tuple[int]", struct.unpack("<Q", raw))[0])
        header = cast("dict[str, object]", json.loads(handle.read(length)))
    return header, _LENGTH_BYTES + length


def module_names(header: dict[str, object]) -> set[str]:
    """Module names (without the PEFT prefix or the lora suffix) present in a header."""
    names: set[str] = set()
    for key in header:
        if key == "__metadata__":
            continue
        stripped = key.removeprefix(_PEFT_PREFIX)
        names.add(_LORA_SUFFIX.sub("", stripped))
    return names


def base_module_names(model_index: Path) -> set[str]:
    """Linear modules of the base model, in the wrapper's naming, from its index."""
    weight_map = cast(
        "dict[str, str]",
        json.loads(model_index.read_text(encoding="utf-8"))["weight_map"],
    )
    return {key[: -len(".weight")] for key in weight_map if key.endswith(".weight")}


def convert_adapter_for_vllm(source: Path, target: Path, *, model_index: Path) -> str:
    """Write a served copy of ``source`` under ``target`` and return its SHA-256.

    Only the safetensors header changes (keys are renamed); tensor bytes are
    copied verbatim. Every renamed module must exist in the base model's weight
    map under the wrapper's naming, otherwise the adapter would be inert.
    """
    adapter = source / ADAPTER_FILE
    if not adapter.is_file():
        code = "adapter_file_missing"
        raise AdapterNameError(code)
    header, data_start = read_header(adapter)
    renamed: dict[str, object] = {}
    for key, value in header.items():
        renamed[key if key == "__metadata__" else served_key(key)] = value
    missing = module_names(renamed) - base_module_names(model_index)
    if missing:
        code = "adapter_modules_unmapped"
        raise AdapterNameError(code)
    target.mkdir(parents=True, exist_ok=True)
    config = source / ADAPTER_CONFIG
    if not config.is_file():
        code = "adapter_config_missing"
        raise AdapterNameError(code)
    _ = shutil.copy2(config, target / ADAPTER_CONFIG)
    encoded = json.dumps(renamed, separators=(",", ":")).encode()
    padding = (-len(encoded)) % _HEADER_ALIGN
    encoded += b" " * padding
    digest = hashlib.sha256()
    with adapter.open("rb") as src, (target / ADAPTER_FILE).open("wb") as dst:
        prefix = struct.pack("<Q", len(encoded)) + encoded
        _ = dst.write(prefix)
        digest.update(prefix)
        _ = src.seek(data_start)
        while chunk := src.read(1 << 20):
            _ = dst.write(chunk)
            digest.update(chunk)
    return digest.hexdigest()


def lora_b_is_nonzero(adapter: Path) -> bool:
    """True when any ``lora_B`` tensor holds a non-zero byte (a trained adapter)."""
    header, data_start = read_header(adapter)
    with adapter.open("rb") as handle:
        for key, value in header.items():
            if key == "__metadata__" or ".lora_B." not in key:
                continue
            offsets = cast("dict[str, object]", value)["data_offsets"]
            start, end = cast("list[int]", offsets)
            _ = handle.seek(data_start + start)
            if any(handle.read(end - start)):
                return True
    return False
