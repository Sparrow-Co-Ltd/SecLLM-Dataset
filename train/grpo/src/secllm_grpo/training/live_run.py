"""Assemble and run the real GRPO training session behind `cli run`.

This is the only path that allocates a GPU trainer. It takes the operator's
validated decision (already gated on readiness, baseline, pilot, calibration,
and cost artifacts), the live-session wiring, and the dataset, and turns them
into the same `TrainingSession` the pilot and calibration ran on. Everything
that reaches the trainer is derived here so a resumed run rebuilds it
identically.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Final,
    NoReturn,
    Protocol,
    cast,
    final,
    override,
)

from pydantic import BaseModel, ConfigDict, Field

from secllm_grpo.cli.backends import validate_start
from secllm_grpo.data.data import build_examples, load_requests, stable_example_id
from secllm_grpo.training.adapter_sync import VllmLoraSync
from secllm_grpo.training.kl_diagnostics import (
    INCOMPLETE_FILE,
    REPRO_DIR,
    ROWS_FILE,
    TOKENS_FILE,
    KlDiagnostics,
    KlRowWriter,
    ReproWriter,
    policy_measurement,
)
from secllm_grpo.training.log_redaction import (
    install_reward_warning_redaction,
    wandb_console_environment,
)
from secllm_grpo.training.nudge_policy import NudgeStopRule
from secllm_grpo.training.run_manifest import (
    build_run_manifest,
    manifest_path,
    write_run_manifest,
)
from secllm_grpo.training.trl_rollout import RolloutBinding
from secllm_grpo.training.trl_session import SessionInputs, build_session

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from secllm_grpo.cli.backends import LiveSession
    from secllm_grpo.data.data import PolicyExample
    from secllm_grpo.training.config import ValidatedRun
    from secllm_grpo.training.trl_rollout import RolloutPhaseTiming
    from secllm_grpo.training.trl_session import PromptTokenizer, TrainingSession

MODEL_INDEX_FILE: Final = "model.safetensors.index.json"
# Published per step by the reward function (see training/reward_metrics.py).
NUDGED_ROWS_METRIC: Final = "rollout/nudged_rows"
STEP_LEDGER_FILE: Final = "steps.jsonl"
REPORT_FILE: Final = "live_run_report.json"
_WRAPPER_DEPTH: Final = 4
_BASE_SEED: Final = 42


@final
class LiveRunError(RuntimeError):
    """The live run could not be assembled or completed as specified."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"live run rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise LiveRunError(code)


def requests_by_example(path: Path) -> dict[str, str]:
    """Map every dataset row's stable example id to its raw JSON line.

    The agent harness consumes the raw line; the trainer identifies the row by
    the stable id. Both come from the same file in the same order.
    """
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    requests = load_requests(path)
    if len(lines) != len(requests):
        _reject("request_line_count_mismatch")
    table: dict[str, str] = {}
    for line, request in zip(lines, requests, strict=True):
        key = str(stable_example_id(request))
        if key in table:
            _reject("duplicate_example_id")
        table[key] = line
    return table


def live_environment(
    session: LiveSession, environ: Mapping[str, str]
) -> dict[str, str]:
    """Environment for the trainer process: W&B routed, console capture off."""
    environment = dict(environ)
    environment.update(wandb_console_environment())
    if session.wandb_project is not None:
        environment["WANDB_PROJECT"] = session.wandb_project
    if session.wandb_dir is not None:
        environment["WANDB_DIR"] = session.wandb_dir
    return environment


def base_checkpoint_fingerprint(model_path: Path) -> str:
    """Identify the frozen base weights by their safetensors index."""
    index = model_path / MODEL_INDEX_FILE
    if not index.is_file():
        _reject("model_index_missing")
    return hashlib.sha256(index.read_bytes()).hexdigest()


class StepRecord(BaseModel):
    """One optimizer step of the live run, numbers only."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    step: int = Field(ge=1)
    metrics: dict[str, float]
    wall_clock_seconds: float = Field(ge=0)
    rollout_seconds: float | None = None
    adapter_sync_seconds: float | None = None
    judge_seconds: float | None = None
    update_seconds: float | None = None
    gpu_peak_mib: int | None = None
    served_adapter: str | None = None
    # Reproduction context: the run this step belongs to and the policy it used.
    run_id: str | None = None
    resumed_from: str | None = None
    policy_step: int | None = None
    adapter_sha256: str | None = None
    optimizer_lr: float | None = None
    trainer_beta: float | None = None
    liger_beta: float | None = None
    served_sha256: str | None = None
    adapter_effect_delta: float | None = None
    adapter_effect_token_changed: bool | None = None


@final
class StepLedger:
    """Collect one numeric record per logged optimizer step.

    Only finite scalars from the trainer's log dictionary are kept; nothing
    textual (prompts, completions, sample tables) can enter the ledger.
    """

    __slots__ = ("_mark", "_path", "records")

    def __init__(self, path: Path, *, started_at: float) -> None:
        """Start the ledger at ``path`` with the clock at ``started_at``."""
        self._path = path
        self._mark = started_at
        self.records: list[StepRecord] = []

    def record(  # noqa: PLR0913 - one observation, all keyword-only
        self,
        *,
        step: int,
        logs: Mapping[str, object],
        now: float,
        timing: RolloutPhaseTiming | None,
        gpu_peak_mib: int | None,
        served_adapter: str | None,
        context: Mapping[str, object] | None = None,
    ) -> StepRecord | None:
        """Append the step if the logs describe an optimizer step."""
        if "loss" not in logs:
            return None
        metrics = {
            key: float(value)
            for key, value in logs.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        wall = now - self._mark
        self._mark = now
        rollout = None if timing is None else timing.rollout_seconds
        sync = None if timing is None else timing.adapter_sync_seconds
        update = (
            None
            if timing is None
            else wall
            - timing.rollout_seconds
            - timing.adapter_sync_seconds
            - timing.judge_seconds
        )
        record = StepRecord(
            step=step,
            metrics=metrics,
            wall_clock_seconds=wall,
            rollout_seconds=rollout,
            adapter_sync_seconds=sync,
            judge_seconds=None if timing is None else timing.judge_seconds,
            update_seconds=update,
            gpu_peak_mib=gpu_peak_mib,
            served_adapter=served_adapter,
            **(dict(context) if context else {}),  # pyright: ignore[reportArgumentType]
        )
        self.records.append(record)
        with self._path.open("a", encoding="utf-8") as sink:
            _ = sink.write(record.model_dump_json() + "\n")
        return record


class LiveRunReport(BaseModel):
    """What one live run produced; numbers, names, and hashes only."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    schema_version: str = "secllm-live-run-report.v1"
    run_name: str
    output_dir: str
    decision_sha256: str
    selected_max_steps: int
    beta: float
    learning_rate: float
    amendment: str | None
    stop_after: int
    preflight: bool
    resumed_from: str | None
    examples: int
    dataset_rows: int
    global_step: int
    steps_recorded: int
    model_load_seconds: float
    train_seconds: float
    served_adapter_last: str | None
    purged_adapters: tuple[str, ...]
    checkpoints: tuple[str, ...]
    stop_reason: str | None = None


class _TrainerStateLike(Protocol):
    @property
    def global_step(self) -> int: ...


class _LiveTrainer(Protocol):
    @property
    def state(self) -> _TrainerStateLike: ...

    def add_callback(self, callback: object) -> None: ...

    def train(self, resume_from_checkpoint: str | None = None) -> object: ...


class ChatTemplateTokenizer(Protocol):
    """The one tokenizer capability the prompt renderer needs."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
        chat_template_kwargs: dict[str, bool],
    ) -> Mapping[str, list[int]]: ...


@dataclass(frozen=True, slots=True)
class LiveAssembly:
    """Everything the trainer needs, derived once from the validated inputs."""

    training_session: TrainingSession
    policy_sync: VllmLoraSync
    examples: tuple[PolicyExample, ...]
    stop_after: int


def assemble_live_run(  # noqa: PLR0913 - keyword-only wiring of one run
    session: LiveSession,
    validated: ValidatedRun,
    *,
    prompt_tokenizer: PromptTokenizer,
    stop_after: int,
    report_to_wandb: bool = True,
    preflight: bool = False,
    run_id: str | None = None,
) -> LiveAssembly:
    """Derive the training session from the live wiring and the decision.

    ``preflight`` is the one-time interruption/resume rehearsal: it keeps every
    contract value but saves a checkpoint at ``stop_after`` so the resumed run
    has something to continue from without waiting for the 20-step cadence.
    """
    if stop_after <= 0:
        _reject("stop_after_invalid")
    model_path = Path(session.model_path)
    requests = requests_by_example(Path(session.requests_path))
    examples = build_examples(load_requests(Path(session.requests_path)))
    identity = session.identity
    # Served adapters live under the run id so a resumed run never overwrites the
    # weights an earlier run's reproduction bundles point at.
    adapter_root = Path(session.adapter_root)
    if run_id is not None:
        adapter_root = adapter_root / run_id
        if adapter_root.exists():
            _reject("run_id_collision")
        adapter_root.mkdir(parents=True)
        write_retention_marker(adapter_root, run_id)
    policy_sync = VllmLoraSync(
        base_url=_api_root(session.rollout_endpoint),
        adapter_root=adapter_root,
        base_checkpoint_fingerprint=base_checkpoint_fingerprint(model_path),
        server_runtime=session.server_runtime,
        model_index=model_path / MODEL_INDEX_FILE,
    )
    inputs = SessionInputs(
        endpoint=session.rollout_endpoint,
        identity=identity,
        wall_clock_seconds=session.wall_clock_seconds,
        rollout_max_attempts=session.rollout_max_attempts,
        judge_transport_retries=session.judge_transport_retries,
        requests=requests,
        prompt_tokenizer=prompt_tokenizer,
        output_dir=Path(session.output_dir),
        run_name=session.run_name,
        policy_sync=policy_sync,
        measured_completion_p99=session.measured_completion_p99,
        report_to_wandb=report_to_wandb,
        reward_mode=session.reward_mode,
        judge=session.judge,
        nudge_policy=session.nudge_policy,
        rollout_max_tokens=session.rollout_max_tokens,
        length_shaping=session.length_shaping,
        difficulty_weighting=session.difficulty_weighting,
        padding_trim=session.padding_trim,
    )
    binding = RolloutBinding(
        model_id=identity.model_id,
        model_revision=identity.model_revision,
        sampling_profile=identity.sampling_profile,
        sampling_fingerprint=identity.sampling_fingerprint,
        runtime_fingerprint=identity.runtime_fingerprint,
        weight_fingerprint=identity.weight_fingerprint,
        base_seed=_BASE_SEED,
        epoch=0,
        window=0,
    )
    training_session = build_session(
        validated.config,
        examples,
        inputs,
        binding=binding,
        row_timeout_seconds=session.row_timeout_seconds,
        max_concurrency=session.max_concurrency,
    )
    planned = training_session.plan.max_steps
    if stop_after > planned:
        _reject("stop_after_exceeds_decision")
    if stop_after < planned:
        training_session.config_kwargs["max_steps"] = stop_after
    if preflight:
        if stop_after >= planned:
            _reject("preflight_must_stop_early")
        training_session.config_kwargs["save_steps"] = stop_after
    training_session.config_kwargs["logging_steps"] = 1
    return LiveAssembly(training_session, policy_sync, examples, stop_after)


def apply_learning_rate(optimizer: object, scheduler: object, rate: float) -> int:
    """Set ``rate`` on every optimizer group and on the scheduler's base rates.

    Returns how many parameter groups were updated. A checkpoint restores the
    optimizer's stored rate and the scheduler's ``base_lrs``; without this the
    amended rate in the config would never reach the parameters.
    """
    optimizer = _unwrap(optimizer, "optimizer", "param_groups")
    scheduler = _unwrap(scheduler, "scheduler", "base_lrs")
    groups = cast(
        "list[dict[str, object]] | None", getattr(optimizer, "param_groups", None)
    )
    if not groups:
        return 0
    for group in groups:
        group["lr"] = rate
        group["initial_lr"] = rate
    if scheduler is not None and hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [rate] * len(groups)  # pyright: ignore[reportAttributeAccessIssue]
    return len(groups)


RETENTION_MARKER: Final = "DO_NOT_DELETE.md"


def new_run_id(run_name: str) -> str:
    """Run name, second-resolution launch time, and a random suffix (no collisions)."""
    return f"{run_name}@{time.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}"


def write_retention_marker(directory: Path, run_id: str) -> None:
    """Explain, next to retained weights or bundles, why they must not be deleted."""
    note = " ".join(
        (
            f"Run {run_id}: KL reproduction bundles reference the files in this",
            "directory by path and SHA-256. Deleting or rewriting them makes those",
            "bundles unreproducible. Nothing in the training code deletes them.\n",
        )
    )
    _ = (directory / RETENTION_MARKER).write_text(note, encoding="utf-8")


def observed_runtime(trainer: object, *, lora_dropout: float) -> dict[str, object]:
    """What the built trainer actually runs with (kernels, dtype, dropout, beta)."""
    from transformers.utils.import_utils import (  # noqa: PLC0415
        is_causal_conv1d_available,
        is_flash_linear_attention_available,
    )

    model = getattr(trainer, "model", None)
    dtype = _first_parameter_dtype(model)
    return {
        "weights_dtype": dtype,
        "logprob_dtype": "float32",
        # transformers' own runtime predicates (the ones its kernel fallback uses);
        # both require CUDA in this process, so they are evaluated after the build.
        "flash_linear_attention_available": bool(is_flash_linear_attention_available()),
        "causal_conv1d_available": bool(is_causal_conv1d_available()),
        "lora_dropout": lora_dropout,
        "trainer_beta": _float_attr(trainer, "beta"),
        "liger_beta": _float_attr(getattr(trainer, "liger_loss", None), "beta"),
        "use_liger_kernel": bool(getattr(trainer, "use_liger_kernel", False)),
        "num_iterations": getattr(trainer, "num_iterations", None),
        "temperature": _float_attr(trainer, "temperature"),
    }


def _first_parameter_dtype(model: object) -> str | None:
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    try:
        first = next(iter(cast("Iterable[object]", parameters())))
    except (StopIteration, TypeError):
        return None
    dtype = cast("object", getattr(first, "dtype", None))
    return None if dtype is None else str(dtype)


def optimizer_learning_rate(optimizer: object) -> float | None:
    """The rate the optimizer will actually apply (first parameter group)."""
    groups = cast(
        "list[dict[str, object]] | None",
        getattr(_unwrap(optimizer, "optimizer", "param_groups"), "param_groups", None),
    )
    if not groups:
        return None
    rate = groups[0].get("lr")
    return float(rate) if isinstance(rate, (int, float)) else None


def _float_attr(target: object, name: str) -> float | None:
    value = getattr(target, name, None)
    return float(value) if isinstance(value, (int, float)) else None


def _unwrap(target: object, inner: str, marker: str) -> object:
    """Reach through accelerate's optimizer/scheduler wrappers to the torch object.

    ``AcceleratedScheduler`` exposes neither ``base_lrs`` nor ``__getattr__``; the
    LambdaLR it wraps sits on ``.scheduler``. Stop at the first object carrying
    ``marker`` so a bare torch object passes through untouched.
    """
    seen = 0
    while target is not None and not hasattr(target, marker) and seen < _WRAPPER_DEPTH:
        target = getattr(target, inner, None)
        seen += 1
    return target


def amended_learning_rate_callback(rate: float) -> object:
    """Callback that re-applies an amended learning rate to a resumed trainer.

    transformers restores optimizer and scheduler state inside the epoch loop,
    after ``on_train_begin``, so the rate is applied again at the first
    ``on_step_begin`` (which follows the restore). Applying to nothing is an error:
    a silent miss would train the whole resumed run at the checkpoint's old rate.
    """
    from transformers.trainer_callback import TrainerCallback  # noqa: PLC0415

    class _AmendedLearningRate(TrainerCallback):
        def __init__(self) -> None:
            super().__init__()
            self.applied_steps: int = 0

        def _apply(self, kwargs: Mapping[str, object]) -> None:
            optimizer = kwargs.get("optimizer")
            scheduler = kwargs.get("lr_scheduler")
            if apply_learning_rate(optimizer, scheduler, rate) == 0:
                _reject("amended_learning_rate_not_applied")

        @override
        def on_train_begin(
            self, args: object, state: object, control: object, **kwargs: object
        ) -> None:
            del args, state, control
            self._apply(kwargs)

        @override
        def on_step_begin(
            self, args: object, state: object, control: object, **kwargs: object
        ) -> None:
            del args, state, control
            if self.applied_steps == 0:
                self._apply(kwargs)
            self.applied_steps += 1

    return _AmendedLearningRate()


def nudge_stop_rule(session: LiveSession) -> NudgeStopRule | None:
    """The session's nudge stop rule, when one is configured."""
    if session.nudge_stop_rows is None:
        return None
    return NudgeStopRule(session.nudge_stop_rows, session.nudge_stop_consecutive)


def nudge_stop_fires(rule: NudgeStopRule | None, logs: Mapping[str, object]) -> bool:
    """Feed one optimizer step's nudged-row count to the rule; True when it fires."""
    if rule is None or "loss" not in logs:
        return False
    value = logs.get(NUDGED_ROWS_METRIC)
    return rule.observe(float(value) if isinstance(value, (int, float)) else None)


def stop_on_nudges(
    rule: NudgeStopRule | None,
    logs: Mapping[str, object],
    control: object,
    step: int,
    reasons: list[str],
) -> None:
    """Save and stop the trainer at ``step`` when the nudge rule fires.

    The checkpoint is written before stopping so the run can be inspected or
    resumed from exactly where the rule fired.
    """
    if not nudge_stop_fires(rule, logs):
        return
    reasons.append(f"nudge_stop_rule@{step}")
    control.should_save = True  # pyright: ignore[reportAttributeAccessIssue]
    control.should_training_stop = True  # pyright: ignore[reportAttributeAccessIssue]


def _api_root(chat_endpoint: str) -> str:
    marker = "/chat/completions"
    if not chat_endpoint.endswith(marker):
        _reject("rollout_endpoint_invalid")
    return chat_endpoint[: -len(marker)]


def run_live_training(
    session: LiveSession,
    validated: ValidatedRun,
    *,
    stop_after: int,
    resume: Path | None,
    preflight: bool = False,
) -> LiveRunReport:
    """Allocate the trainer, train to ``stop_after``, and write the report."""
    validate_start(session, resume)
    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415
    from transformers.trainer_callback import TrainerCallback  # noqa: PLC0415

    from secllm_grpo.training.trl_launcher import build_live_trainer  # noqa: PLC0415

    for key, value in live_environment(session, os.environ).items():
        os.environ[key] = value
    _ = install_reward_warning_redaction()
    if resume is not None and not (resume / "trainer_state.json").is_file():
        _reject("resume_checkpoint_invalid")
    tokenizer = cast(
        "ChatTemplateTokenizer",
        AutoTokenizer.from_pretrained(session.model_path, local_files_only=True),  # pyright: ignore[reportUnknownMemberType]
    )
    run_id = new_run_id(session.run_name)
    assembly = assemble_live_run(
        session,
        validated,
        prompt_tokenizer=HfPromptTokenizer(tokenizer),
        stop_after=stop_after,
        preflight=preflight,
        run_id=run_id,
    )
    purged = assembly.policy_sync.purge_served(
        keep=frozenset({session.identity.model_id})
    )
    output_dir = Path(session.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    measurement = policy_measurement(assembly.training_session.plan.lora_dropout)
    ledger = StepLedger(output_dir / STEP_LEDGER_FILE, started_at=time.monotonic())
    rollout = assembly.training_session.rollout_func
    policy_sync = assembly.policy_sync
    trainer_ref: dict[str, object] = {}
    stop_rule = nudge_stop_rule(session)
    stop_reason: list[str] = []

    def step_context(optimizer: object) -> dict[str, object]:
        current = policy_sync.current
        live = trainer_ref.get("trainer")
        return {
            "run_id": run_id,
            "resumed_from": None if resume is None else str(resume),
            "policy_step": None if current is None else current.provenance.policy_step,
            "adapter_sha256": None if current is None else current.adapter_fingerprint,
            "served_sha256": None if current is None else current.served_fingerprint,
            "adapter_effect_delta": (
                None
                if current is None or current.effect is None
                else current.effect.delta
            ),
            "adapter_effect_token_changed": (
                None
                if current is None or current.effect is None
                else current.effect.token_changed
            ),
            "optimizer_lr": optimizer_learning_rate(optimizer),
            "trainer_beta": _float_attr(live, "beta"),
            "liger_beta": _float_attr(getattr(live, "liger_loss", None), "beta"),
        }

    def adapter_info() -> dict[str, object]:
        current = policy_sync.current
        if current is None:
            return {}
        return {
            "served_name": current.adapter_name,
            "adapter_dir": str(current.adapter_dir),
            "adapter_sha256": current.adapter_fingerprint,
            "served_dir": None
            if current.served_dir is None
            else str(current.served_dir),
            "served_sha256": current.served_fingerprint,
            "effect_delta": None if current.effect is None else current.effect.delta,
            "effect_token_changed": (
                None if current.effect is None else current.effect.token_changed
            ),
            "policy_step": current.provenance.policy_step,
            "sync_generation": current.provenance.sync_generation,
        }

    class _Callback(TrainerCallback):
        @override
        def on_log(
            self,
            args: object,
            state: _TrainerStateLike,
            control: object,
            logs: Mapping[str, object] | None = None,
            **kwargs: object,
        ) -> None:
            del args
            if not logs:
                return
            stop_on_nudges(
                stop_rule, logs, control, int(state.global_step), stop_reason
            )
            current = policy_sync.current
            _ = ledger.record(
                step=int(state.global_step),
                logs=logs,
                now=time.monotonic(),
                timing=rollout.last_timing,
                gpu_peak_mib=round(torch.cuda.max_memory_allocated() / 1024**2),
                served_adapter=None if current is None else current.adapter_name,
                context=step_context(kwargs.get("optimizer")),
            )
            torch.cuda.reset_peak_memory_stats()

    load_started = time.monotonic()
    diagnostics = None
    if session.kl_diagnostics:
        diagnostics = KlDiagnostics(
            writer=KlRowWriter(output_dir / ROWS_FILE),
            row_meta=lambda: rollout.last_meta,
            token_writer=KlRowWriter(output_dir / TOKENS_FILE),
            repro=(
                ReproWriter(
                    output_dir / REPRO_DIR, run_id=run_id, measurement=measurement
                )
                if session.kl_repro
                else None
            ),
            results_source=lambda: rollout.last_results,
            adapter_info=adapter_info,
            incomplete_writer=KlRowWriter(output_dir / INCOMPLETE_FILE),
            run_id=run_id,
        )
    built = build_live_trainer(
        assembly.training_session,
        model_path=session.model_path,
        kl_diagnostics=diagnostics,
    )
    trainer = cast("_LiveTrainer", built[0])
    trainer_ref["trainer"] = trainer
    write_run_manifest(
        manifest_path(output_dir, run_id),
        build_run_manifest(
            session=session,
            run_id=run_id,
            resumed_from=resume,
            trainer_config=assembly.training_session.config_kwargs,
            code_root=Path(__file__).resolve().parents[3],
            measurement=measurement,
            runtime=observed_runtime(
                trainer, lora_dropout=assembly.training_session.plan.lora_dropout
            ),
        ),
    )
    trainer.add_callback(_Callback())
    if resume is not None and validated.config.amendment is not None:
        trainer.add_callback(
            amended_learning_rate_callback(assembly.training_session.plan.learning_rate)
        )
    model_load_seconds = time.monotonic() - load_started
    train_started = time.monotonic()
    _ = trainer.train(resume_from_checkpoint=None if resume is None else str(resume))
    train_seconds = time.monotonic() - train_started
    current = policy_sync.current
    report = LiveRunReport(
        run_name=session.run_name,
        output_dir=str(output_dir),
        decision_sha256=validated.decision_sha256,
        selected_max_steps=validated.decision.selected_max_steps,
        beta=assembly.training_session.plan.beta,
        learning_rate=assembly.training_session.plan.learning_rate,
        amendment=validated.config.amendment,
        stop_after=assembly.stop_after,
        preflight=preflight,
        resumed_from=None if resume is None else str(resume),
        examples=len(assembly.examples),
        dataset_rows=len(assembly.training_session.dataset_rows),
        global_step=int(trainer.state.global_step),
        steps_recorded=len(ledger.records),
        model_load_seconds=model_load_seconds,
        train_seconds=train_seconds,
        served_adapter_last=None if current is None else current.adapter_name,
        purged_adapters=purged,
        stop_reason=next(iter(stop_reason), None),
        checkpoints=tuple(
            sorted(
                str(path) for path in output_dir.glob("checkpoint-*") if path.is_dir()
            )
        ),
    )
    _ = (output_dir / REPORT_FILE).write_text(
        json.dumps(report.model_dump(), indent=2) + "\n", encoding="utf-8"
    )
    return report


@final
class HfPromptTokenizer:
    """Render the first-call chat prompt with the model's own template.

    The dataset row only needs a stable, non-empty token identity; the prompt
    the trainer conditions on is the one the rollout server actually scored.
    """

    __slots__ = ("_tokenizer",)

    def __init__(self, tokenizer: ChatTemplateTokenizer) -> None:
        """Wrap a loaded tokenizer that supports chat templates."""
        self._tokenizer = tokenizer

    def encode_prompt(self, system: str, user: str) -> tuple[int, ...]:
        rendered = self._tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        return tuple(int(token) for token in rendered["input_ids"])
