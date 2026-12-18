from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, final, override

import pytest

from secllm_grpo.training.adapter_names import ADAPTER_FILE, module_names, read_header
from secllm_grpo.training.adapter_sync import (
    AdapterSyncError,
    VllmLoraSync,
)
from tests.test_adapter_names import fake_model_index, write_safetensors

if TYPE_CHECKING:
    from collections.abc import Iterator

from pydantic import JsonValue, TypeAdapter

_BODY = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue])
_BASE = "a" * 64
_RUNTIME = "vllm==0.27.1;trl==1.12.0;mode=server"


@final
class FakeLoraServer(BaseHTTPRequestHandler):
    """Stock vLLM LoRA surface: load, unload, and the served-model listing."""

    loaded: ClassVar[dict[str, str]] = {}
    calls: ClassVar[list[tuple[str, str]]] = []
    refuse_load: ClassVar[bool] = False
    # When True the server answers every probe like the base model (the bug).
    inert: ClassVar[bool] = False

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = _BODY.validate_json(self.rfile.read(length) or b"{}")
        name = str(body.get("lora_name", ""))
        FakeLoraServer.calls.append((self.path, name))
        if self.path == "/v1/completions":
            model = str(body.get("model", ""))
            shift = 0.0 if FakeLoraServer.inert or model == "Qwen/Qwen3.5-9B" else 0.3
            payload = {
                "choices": [
                    {
                        "logprobs": {
                            "tokens": ["<tool_call>"],
                            "token_logprobs": [-0.5 - shift],
                            "top_logprobs": [
                                {"<tool_call>": -0.5 - shift, "Sure": -1.4 + shift}
                            ],
                        }
                    }
                ]
            }
            self._reply(200, json.dumps(payload).encode())
        elif self.path == "/v1/load_lora_adapter" and not FakeLoraServer.refuse_load:
            FakeLoraServer.loaded[name] = str(body.get("lora_path", ""))
            self._reply(200, b"Success: LoRA adapter loaded")
        elif self.path == "/v1/unload_lora_adapter" and name in FakeLoraServer.loaded:
            del FakeLoraServer.loaded[name]
            self._reply(200, b"Success")
        else:
            self._reply(404, b'{"error":{"message":"not found"}}')

    def do_GET(self) -> None:
        ids = ["Qwen/Qwen3.5-9B", *sorted(FakeLoraServer.loaded)]
        payload = {"object": "list", "data": [{"id": item} for item in ids]}
        self._reply(200, json.dumps(payload).encode())

    def _reply(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        del format, args


@pytest.fixture
def server() -> Iterator[str]:
    FakeLoraServer.loaded = {}
    FakeLoraServer.calls = []
    FakeLoraServer.refuse_load = False
    FakeLoraServer.inert = False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeLoraServer)
    thread = threading.Thread(target=httpd.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@final
class FakeAdapter:
    """Stands in for a PeftModel: writes a small text-only-named PEFT adapter."""

    def __init__(self, payload: bytes, *, trained: bool = True) -> None:
        """Hold the lora_A bytes to emit; lora_B is all zero when untrained."""
        self.payload = payload
        self.trained = trained

    def save_pretrained(self, path: str, *, safe_serialization: bool) -> None:
        assert safe_serialization is True
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        lora_b = bytes([0, 7]) if self.trained else bytes([0, 0])
        write_safetensors(
            target / ADAPTER_FILE,
            {
                "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": (
                    self.payload
                ),
                "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": lora_b,
            },
        )
        _ = (target / "adapter_config.json").write_text("{}", encoding="utf-8")


def adapter_bytes(payload: bytes, *, trained: bool = True) -> bytes:
    """The exact file a FakeAdapter writes, for hash expectations."""
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as folder:
        FakeAdapter(payload, trained=trained).save_pretrained(
            folder, safe_serialization=True
        )
        return (Path(folder) / ADAPTER_FILE).read_bytes()


@final
class _State:
    def __init__(self, step: int) -> None:
        """Hold the optimizer step the sync reads."""
        self.global_step = step


@final
class FakeTrainer:
    def __init__(self, model: FakeAdapter, step: int) -> None:
        """Expose the two attributes the sync reads from GRPOTrainer."""
        self.model = model
        self.state = _State(step)


def _sync(server: str, tmp_path: Path) -> VllmLoraSync:
    return VllmLoraSync(
        base_url=server,
        adapter_root=tmp_path / "adapters",
        base_checkpoint_fingerprint=_BASE,
        server_runtime=_RUNTIME,
        model_index=fake_model_index(tmp_path / "model.safetensors.index.json"),
    )


def test_sync_saves_loads_verifies_and_publishes_the_file_hash(
    server: str, tmp_path: Path
) -> None:
    # Given: a policy whose adapter bytes are known.
    sync = _sync(server, tmp_path)
    payload = b"lora-step-1"

    # When: the policy is synchronised before generation.
    synced = sync.sync(FakeTrainer(FakeAdapter(payload), 1))

    # Then: the served name is listed, and provenance carries the real file hash.
    expected = hashlib.sha256(adapter_bytes(payload)).hexdigest()
    assert synced.adapter_fingerprint == expected
    assert synced.adapter_name in FakeLoraServer.loaded
    assert synced.provenance.adapter_fingerprint == expected
    assert synced.provenance.policy_step == 1
    assert synced.provenance.sync_generation == 1
    assert sync.authorize() == synced.provenance
    # And: the server was given the wrapper-named copy, whose keys vLLM can map,
    # and the probe saw the adapter change the outputs.
    assert synced.served_dir is not None
    assert synced.served_dir == synced.adapter_dir / "vllm"
    assert FakeLoraServer.loaded[synced.adapter_name] == str(synced.served_dir)
    header, _ = read_header(synced.served_dir / ADAPTER_FILE)
    assert module_names(header) == {"model.language_model.layers.0.mlp.gate_proj"}
    assert synced.effect is not None
    assert synced.effect.delta > synced.effect.noise_floor == 0.0
    assert synced.served_fingerprint != synced.adapter_fingerprint


def test_each_sync_replaces_the_previous_adapter_on_the_server(
    server: str, tmp_path: Path
) -> None:
    # Given: two consecutive policy steps.
    sync = _sync(server, tmp_path)
    first = sync.sync(FakeTrainer(FakeAdapter(b"one"), 1))

    # When: the next step is synchronised.
    second = sync.sync(FakeTrainer(FakeAdapter(b"two"), 2))

    # Then: only the newest adapter stays loaded and the generation advances.
    assert set(FakeLoraServer.loaded) == {second.adapter_name}
    assert first.adapter_name != second.adapter_name
    assert second.provenance.sync_generation == 2
    assert ("/v1/unload_lora_adapter", first.adapter_name) in FakeLoraServer.calls


def test_a_stale_or_repeated_step_is_rejected(server: str, tmp_path: Path) -> None:
    # Given: step 2 already synchronised.
    sync = _sync(server, tmp_path)
    _ = sync.sync(FakeTrainer(FakeAdapter(b"two"), 2))

    # When/Then: an older or equal step cannot overwrite the served policy.
    with pytest.raises(AdapterSyncError, match="policy_step_reordered"):
        _ = sync.sync(FakeTrainer(FakeAdapter(b"one"), 1))
    with pytest.raises(AdapterSyncError, match="policy_step_reordered"):
        _ = sync.sync(FakeTrainer(FakeAdapter(b"two-again"), 2))


def test_a_server_that_does_not_list_the_adapter_blocks_generation(
    server: str, tmp_path: Path
) -> None:
    # Given: the server accepts nothing.
    FakeLoraServer.refuse_load = True
    sync = _sync(server, tmp_path)

    # When/Then: no provenance is issued and authorization stays closed.
    with pytest.raises(AdapterSyncError):
        _ = sync.sync(FakeTrainer(FakeAdapter(b"one"), 1))
    with pytest.raises(AdapterSyncError, match="sync_receipt_missing"):
        _ = sync.authorize()


def test_authorization_is_closed_until_the_first_sync(
    server: str, tmp_path: Path
) -> None:
    # Given/When/Then: authorisation needs a sync receipt; without one it is refused.
    with pytest.raises(AdapterSyncError, match="sync_receipt_missing"):
        _ = _sync(server, tmp_path).authorize()


def test_an_adapter_the_server_ignores_is_rejected(server: str, tmp_path: Path) -> None:
    """A trained adapter that leaves every probe unchanged is not being applied."""
    FakeLoraServer.inert = True
    sync = _sync(server, tmp_path)
    with pytest.raises(AdapterSyncError, match="adapter_inert"):
        _ = sync.sync(FakeTrainer(FakeAdapter(b"\x01\x02"), 1))


def test_a_fresh_zero_adapter_passes_the_probe_without_an_effect(
    server: str, tmp_path: Path
) -> None:
    FakeLoraServer.inert = True  # a zero lora_B cannot change anything either way
    sync = _sync(server, tmp_path)
    synced = sync.sync(FakeTrainer(FakeAdapter(b"\x01\x02", trained=False), 0))
    assert synced.effect is not None
    assert synced.effect.delta == 0.0
    assert synced.effect.token_changed is False


def test_serve_once_converts_and_probes_a_checkpoint(
    server: str, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "checkpoint-20"
    FakeAdapter(b"\x03\x04").save_pretrained(str(checkpoint), safe_serialization=True)
    sync = _sync(server, tmp_path)
    effect = sync.serve_once("eval-checkpoint-000020-abc", checkpoint)
    assert effect is not None
    assert effect.delta > 0.0
    served = tmp_path / "adapters" / "eval-checkpoint-000020-abc" / "vllm"
    assert FakeLoraServer.loaded["eval-checkpoint-000020-abc"] == str(served)
    FakeLoraServer.inert = True
    with pytest.raises(AdapterSyncError, match="adapter_inert"):
        _ = sync.serve_once("eval-checkpoint-000040-abc", checkpoint)
