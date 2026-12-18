"""Push the current LoRA policy to the rollout server before every generation."""

from __future__ import annotations

import hashlib
import json
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, NoReturn, Protocol, final, override

import httpx2
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from secllm_grpo.training.adapter_names import (
    ADAPTER_FILE,
    SERVED_SUBDIR,
    AdapterNameError,
    convert_adapter_for_vllm,
    lora_b_is_nonzero,
)
from secllm_grpo.weight_sync.weight_sync_schema import RolloutWeightProvenance

if TYPE_CHECKING:
    from pathlib import Path

_ADAPTER_FILE: Final = ADAPTER_FILE
_MODELS_PATH: Final = "/models"
_LOAD_PATH: Final = "/load_lora_adapter"
_UNLOAD_PATH: Final = "/unload_lora_adapter"
_COMPLETIONS_PATH: Final = "/completions"
BASE_MODEL_ID: Final = "Qwen/Qwen3.5-9B"
# Fixed, content-free probe prompts: one greedy token each, top-5 logprobs compared
# between the base model and the adapter. An adapter whose lora_B is non-zero but
# leaves every number unchanged is not being applied by the server.
_USER_OPEN: Final = "<|im_start|>user\n"
_ASSISTANT_OPEN: Final = "<|im_end|>\n<|im_start|>assistant\n"
EVAL_ADAPTER_PREFIX: Final = "eval-"
_PROBE_PROMPTS: Final[tuple[str, ...]] = tuple(
    _USER_OPEN + text + _ASSISTANT_OPEN
    for text in (
        "Review this Java method for input validation issues.",
        "Which line of the file should change to close the SQL injection?",
        "Summarize the fix you will apply, then call the edit tool.",
        "The verifier rejected the previous edit. What next?",
    )
)
_PROBE_TOP: Final = 5
EFFECT_MIN: Final = 1e-2


class _ServedModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    id: str = Field(min_length=1)


class _ServedModels(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    data: tuple[_ServedModel, ...]


class _ProbeLogprobs(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")
    tokens: tuple[str, ...]
    token_logprobs: tuple[float | None, ...]
    top_logprobs: tuple[dict[str, float] | None, ...] | None = None


class _ProbeChoice(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")
    logprobs: _ProbeLogprobs


class _ProbeResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")
    choices: tuple[_ProbeChoice, ...]


@dataclass(frozen=True, slots=True)
class AdapterEffect:
    """Summed |logprob| change over the probes, and whether a greedy token moved.

    ``noise_floor`` is the same measurement between two base-model probes; an
    adapter whose delta does not exceed it is indistinguishable from the base.
    """

    delta: float
    token_changed: bool
    prompts: int
    noise_floor: float = 0.0


@final
class AdapterSyncError(RuntimeError):
    """The rollout server does not verifiably serve the current policy."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"adapter sync rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise AdapterSyncError(code)


def _top_distance(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    return sum(abs(left.get(key, -50.0) - right.get(key, -50.0)) for key in keys)


class SavesAdapter(Protocol):
    """The subset of PeftModel the sync needs."""

    def save_pretrained(self, path: str, *, safe_serialization: bool) -> None: ...


class TrainerState(Protocol):
    @property
    def global_step(self) -> int: ...


class SyncableTrainer(Protocol):
    """The two GRPOTrainer attributes read at the rollout boundary."""

    @property
    def model(self) -> SavesAdapter: ...

    @property
    def state(self) -> TrainerState: ...


@dataclass(frozen=True, slots=True)
class SyncedPolicy:
    """What the server now serves, bound to the bytes on disk."""

    adapter_name: str
    adapter_dir: Path
    adapter_fingerprint: str
    provenance: RolloutWeightProvenance
    served_dir: Path | None = None
    served_fingerprint: str | None = None
    effect: AdapterEffect | None = None


@final
class VllmLoraSync:
    """Save, hot-load, and independently verify one LoRA adapter per step.

    Stock vLLM cannot sign receipts, so trust rests on what this host can check
    itself: the adapter bytes it wrote, the served-model listing the server returns,
    and a monotonic policy step. The provenance therefore proves that the server was
    asked to serve exactly these bytes and confirmed the name; it does not prove
    anything a co-operating signer would.
    """

    __slots__ = (
        "_base_fingerprint",
        "_base_model_id",
        "_base_url",
        "_current",
        "_generation",
        "_model_index",
        "_probe",
        "_root",
        "_runtime",
        "_timeout",
    )

    def __init__(  # noqa: PLR0913 - one construction site binds the whole server
        self,
        *,
        base_url: str,
        adapter_root: Path,
        base_checkpoint_fingerprint: str,
        server_runtime: str,
        model_index: Path,
        timeout_seconds: float = 120.0,
        probe_effect: bool = True,
        base_model_id: str = BASE_MODEL_ID,
    ) -> None:
        """Bind one rollout server and adapter directory to this policy stream.

        ``model_index`` is the base model's safetensors index; every served adapter
        is rewritten to the wrapper's module names and checked against it.
        """
        self._base_url = base_url.rstrip("/")
        self._root = adapter_root
        self._base_fingerprint = base_checkpoint_fingerprint
        self._runtime = server_runtime
        self._model_index = model_index
        self._probe = probe_effect
        self._base_model_id = base_model_id
        self._timeout = timeout_seconds
        self._generation = 0
        self._current: SyncedPolicy | None = None

    def sync(self, trainer: SyncableTrainer) -> SyncedPolicy:
        """Publish the trainer's current adapter and return verified provenance."""
        step = trainer.state.global_step
        if self._current is not None and step <= self._current.provenance.policy_step:
            _reject("policy_step_reordered")
        directory = self._root / f"policy-step-{step:06d}"
        trainer.model.save_pretrained(str(directory), safe_serialization=True)
        weights = directory / _ADAPTER_FILE
        if not weights.is_file():
            _reject("adapter_file_missing")
        fingerprint = hashlib.sha256(weights.read_bytes()).hexdigest()
        name = f"policy-step-{step:06d}-{fingerprint[:12]}"
        served_dir, served_fingerprint = self._prepare_served(directory, directory)
        trained = lora_b_is_nonzero(weights)
        with self._client() as client:
            self._load(client, name, served_dir)
            served = self._served_models(client)
            if name not in served:
                _reject("adapter_not_served")
            effect = self._verify_effect(client, name, trained=trained)
            if self._current is not None:
                self._unload(client, self._current.adapter_name)
        self._generation += 1
        provenance = RolloutWeightProvenance(
            policy_step=step,
            base_checkpoint_fingerprint=self._base_fingerprint,
            adapter_fingerprint=fingerprint,
            sync_generation=self._generation,
            server_runtime=self._runtime,
            server_fingerprint=hashlib.sha256(
                json.dumps(sorted(served)).encode()
            ).hexdigest(),
        )
        self._current = SyncedPolicy(
            name,
            directory,
            fingerprint,
            provenance,
            served_dir=served_dir,
            served_fingerprint=served_fingerprint,
            effect=effect,
        )
        return self._current

    def serve_once(self, name: str, directory: Path) -> AdapterEffect | None:
        """Load a checkpoint adapter under ``name`` (evaluation use) and verify it.

        The adapter is rewritten for the served wrapper under
        ``adapter_root/<name>/vllm``, must be listed afterwards, and must change
        the probe outputs whenever its lora_B weights are non-zero.
        """
        served_dir, _ = self._prepare_served(directory, self._root / name)
        trained = lora_b_is_nonzero(directory / _ADAPTER_FILE)
        with self._client() as client:
            self._load(client, name, served_dir)
            if name not in self._served_models(client):
                _reject("adapter_not_served")
            return self._verify_effect(client, name, trained=trained)

    def _prepare_served(self, source: Path, parent: Path) -> tuple[Path, str]:
        target = parent / SERVED_SUBDIR
        try:
            digest = convert_adapter_for_vllm(
                source, target, model_index=self._model_index
            )
        except AdapterNameError as error:
            raise AdapterSyncError(error.code) from error
        return target, digest

    def _verify_effect(
        self, client: httpx2.Client, name: str, *, trained: bool
    ) -> AdapterEffect | None:
        if not self._probe:
            return None
        delta = 0.0
        floor = 0.0
        moved = False
        for prompt in _PROBE_PROMPTS:
            base_token, base_top = self._probe_top(client, self._base_model_id, prompt)
            again_token, again_top = self._probe_top(
                client, self._base_model_id, prompt
            )
            lora_token, lora_top = self._probe_top(client, name, prompt)
            moved = moved or base_token != lora_token
            delta += _top_distance(base_top, lora_top)
            floor += _top_distance(base_top, again_top)
            floor += 0.0 if base_token == again_token else EFFECT_MIN
        effect = AdapterEffect(
            delta=delta,
            token_changed=moved,
            prompts=len(_PROBE_PROMPTS),
            noise_floor=floor,
        )
        if trained and not moved and delta <= floor:
            _reject("adapter_inert")
        return effect

    def _probe_top(
        self, client: httpx2.Client, model: str, prompt: str
    ) -> tuple[str, dict[str, float]]:
        """Greedy first token and its top-k logprobs for ``model`` on ``prompt``."""
        try:
            response = client.post(
                _COMPLETIONS_PATH,
                json={
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "seed": 0,
                    "logprobs": _PROBE_TOP,
                },
            )
        except (httpx2.TimeoutException, httpx2.NetworkError) as error:
            code = "sync_transport_failure"
            raise AdapterSyncError(code) from error
        if not response.is_success:
            _reject("adapter_probe_refused")
        try:
            parsed = _ProbeResponse.model_validate_json(response.content)
        except ValidationError as error:
            code = "adapter_probe_invalid"
            raise AdapterSyncError(code) from error
        logprobs = parsed.choices[0].logprobs
        if not logprobs.tokens:
            _reject("adapter_probe_invalid")
        top = (logprobs.top_logprobs or (None,))[0] or {}
        first = logprobs.token_logprobs[0]
        if first is not None:
            top = {**top, logprobs.tokens[0]: first}
        return logprobs.tokens[0], top

    def unload(self, name: str) -> None:
        """Unload one adapter by name; a missing adapter is not an error."""
        with self._client() as client:
            self._unload(client, name)

    def purge_served(self, *, keep: frozenset[str]) -> tuple[str, ...]:
        """Unload every served adapter not in ``keep`` (a crashed run's leftovers).

        Adapters named ``eval-*`` belong to a concurrently running checkpoint
        evaluation and are never touched here.
        """
        with self._client() as client:
            stale = tuple(
                name
                for name in self._served_models(client)
                if name not in keep and not name.startswith(EVAL_ADAPTER_PREFIX)
            )
            for name in stale:
                self._unload(client, name)
            remaining = self._served_models(client)
        if any(name in remaining for name in stale):
            _reject("adapter_purge_failed")
        return stale

    def authorize(self) -> RolloutWeightProvenance:
        """Return the provenance of the policy the server currently serves."""
        if self._current is None:
            _reject("sync_receipt_missing")
        return self._current.provenance

    @property
    def current(self) -> SyncedPolicy | None:
        return self._current

    @property
    def adapter_root(self) -> Path:
        """Where this run's served adapters are written (never deleted)."""
        return self._root

    def _client(self) -> httpx2.Client:
        transport = httpx2.HTTPTransport(
            retries=0,
            socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)],
        )
        return httpx2.Client(
            base_url=self._base_url,
            transport=transport,
            timeout=self._timeout,
            trust_env=False,
        )

    def _load(self, client: httpx2.Client, name: str, directory: Path) -> None:
        try:
            response = client.post(
                _LOAD_PATH, json={"lora_name": name, "lora_path": str(directory)}
            )
        except (httpx2.TimeoutException, httpx2.NetworkError) as error:
            code = "sync_transport_failure"
            raise AdapterSyncError(code) from error
        if not response.is_success:
            _reject("adapter_load_refused")

    def _unload(self, client: httpx2.Client, name: str) -> None:
        try:
            _ = client.post(_UNLOAD_PATH, json={"lora_name": name})
        except (httpx2.TimeoutException, httpx2.NetworkError) as error:
            code = "sync_transport_failure"
            raise AdapterSyncError(code) from error

    def _served_models(self, client: httpx2.Client) -> tuple[str, ...]:
        try:
            response = client.get(_MODELS_PATH)
        except (httpx2.TimeoutException, httpx2.NetworkError) as error:
            code = "sync_transport_failure"
            raise AdapterSyncError(code) from error
        if not response.is_success:
            _reject("served_models_unavailable")
        try:
            listing = _ServedModels.model_validate_json(response.content)
        except ValidationError as error:
            code = "served_models_malformed"
            raise AdapterSyncError(code) from error
        return tuple(item.id for item in listing.data)
