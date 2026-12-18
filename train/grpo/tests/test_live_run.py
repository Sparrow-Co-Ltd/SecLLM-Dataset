from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import cast, final

import pytest

from secllm_grpo.cli.backends import LiveSession
from secllm_grpo.training.config import ValidatedRun, build_config
from secllm_grpo.training.live_run import (
    LiveRunError,
    StepLedger,
    assemble_live_run,
    base_checkpoint_fingerprint,
    live_environment,
    requests_by_example,
)
from secllm_grpo.training.trl_rollout import RolloutPhaseTiming
from tests.agent_row_fixtures import decision
from tests.test_adapter_sync import (  # noqa: F401 - registers the fixture
    FakeLoraServer,
    server,  # pyright: ignore[reportUnusedImport]
)
from tests.test_chat_model import rollout_identity

_FIRST_LINE = (
    (Path(__file__).parent / "fixtures" / "valid_requests.jsonl")
    .read_text(encoding="utf-8")
    .strip()
)
# 32 distinct examples: one training window must not repeat a prompt.
_LINES = tuple(
    _FIRST_LINE.replace('"checkerId": 101', f'"checkerId": {101 + index}')
    for index in range(32)
)
_SECOND_LINE = _LINES[1]


@pytest.fixture
def lora_server(request: pytest.FixtureRequest) -> str:
    return cast("str", request.getfixturevalue("server"))


@final
class _PromptTok:
    def encode_prompt(self, system: str, user: str) -> tuple[int, ...]:
        return (len(system) % 7 + 1, len(user) % 7 + 1)


def _requests_file(tmp_path: Path) -> Path:
    path = tmp_path / "requests.jsonl"
    _ = path.write_text("".join(line + "\n" for line in _LINES), encoding="utf-8")
    return path


def _model_dir(tmp_path: Path) -> Path:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    index = model / "model.safetensors.index.json"
    if not index.is_file():
        _ = index.write_text('{"weight_map": {}}', encoding="utf-8")
    return model


def _session(tmp_path: Path, endpoint: str, **overrides: object) -> LiveSession:
    payload: dict[str, object] = {
        "schema_version": "secllm-live-session.v1",
        "model_path": str(_model_dir(tmp_path)),
        "rollout_endpoint": endpoint,
        "identity": rollout_identity().model_dump(mode="json"),
        "requests_path": str(_requests_file(tmp_path)),
        "output_dir": str(tmp_path / "out"),
        "run_name": "r9-test",
        "wall_clock_seconds": 300.0,
        "row_timeout_seconds": 1800.0,
        "adapter_root": str(tmp_path / "adapters"),
        "wandb_project": "example-project",
        "wandb_dir": str(tmp_path / "wandb"),
    }
    payload.update(overrides)
    return LiveSession.model_validate_json(json.dumps(payload))


def _validated(steps: int = 218) -> ValidatedRun:
    run_decision = decision("Qwen/Qwen3.5-9B", steps)
    raw = run_decision.model_dump_json().encode()
    return ValidatedRun(
        config=build_config("b4-full", run_decision),
        decision=run_decision,
        decision_sha256=hashlib.sha256(raw).hexdigest(),
    )


def test_requests_are_keyed_by_the_stable_example_id(tmp_path: Path) -> None:
    # Given: two distinct dataset rows.
    path = _requests_file(tmp_path)

    # When: the harness request table is built.
    table = requests_by_example(path)

    # Then: every raw line is reachable under its stable id and nothing is dropped.
    assert len(table) == 32
    assert set(table.values()) == set(_LINES)


def test_duplicate_rows_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.jsonl"
    _ = path.write_text(_FIRST_LINE + "\n" + _FIRST_LINE + "\n", encoding="utf-8")
    with pytest.raises(LiveRunError, match="duplicate_example_id"):
        _ = requests_by_example(path)


def test_environment_routes_wandb_and_disables_console_capture(
    tmp_path: Path,
) -> None:
    # Given: a session that names the real-run project and an inherited .env project.
    session = _session(tmp_path, "http://127.0.0.1:1/v1/chat/completions")
    inherited = {"WANDB_PROJECT": "experiments", "WANDB_API_KEY": "k", "PATH": "/bin"}

    # When: the trainer environment is derived.
    environment = live_environment(session, inherited)

    # Then: the project is overridden, console capture is off, and the key passes.
    assert environment["WANDB_PROJECT"] == "example-project"
    assert environment["WANDB_CONSOLE"] == "off"
    assert environment["WANDB_DIR"] == str(tmp_path / "wandb")
    assert environment["WANDB_API_KEY"] == "k"
    assert environment["PATH"] == "/bin"


def test_environment_keeps_the_inherited_project_when_none_is_named(
    tmp_path: Path,
) -> None:
    session = _session(
        tmp_path, "http://127.0.0.1:1/v1/chat/completions", wandb_project=None
    )
    environment = live_environment(session, {"WANDB_PROJECT": "experiments"})
    assert environment["WANDB_PROJECT"] == "experiments"
    assert environment["WANDB_CONSOLE"] == "off"


def test_base_fingerprint_is_the_index_hash(tmp_path: Path) -> None:
    model = _model_dir(tmp_path)
    expected = hashlib.sha256(
        (model / "model.safetensors.index.json").read_bytes()
    ).hexdigest()
    assert base_checkpoint_fingerprint(model) == expected
    with pytest.raises(LiveRunError, match="model_index_missing"):
        _ = base_checkpoint_fingerprint(tmp_path / "absent")


def test_step_ledger_keeps_only_finite_numbers_and_splits_the_step(
    tmp_path: Path,
) -> None:
    # Given: a ledger and one logged optimizer step with text mixed in.
    ledger = StepLedger(tmp_path / "steps.jsonl", started_at=100.0)
    logs: dict[str, object] = {
        "loss": 0.01,
        "kl": 0.0004,
        "reward": 0.96,
        "epoch": 0.5,
        "sample_text": "public class Leak {}",
        "flag": True,
    }
    timing = RolloutPhaseTiming(
        adapter_sync_seconds=5.0, rollout_seconds=240.0, rows=256
    )

    # When: the step is recorded.
    record = ledger.record(
        step=3,
        logs=logs,
        now=1700.0,
        timing=timing,
        gpu_peak_mib=153686,
        served_adapter="policy-step-000002-abc",
    )

    # Then: the split adds up, no text survives, and the file holds one JSON line.
    assert record is not None
    assert record.wall_clock_seconds == 1600.0
    assert record.update_seconds == 1355.0
    assert set(record.metrics) == {"loss", "kl", "reward", "epoch"}
    written = (tmp_path / "steps.jsonl").read_text(encoding="utf-8")
    assert "Leak" not in written
    assert json.loads(written)["step"] == 3
    assert (
        ledger.record(
            step=4,
            logs={"eval": 1.0},
            now=1800.0,
            timing=None,
            gpu_peak_mib=None,
            served_adapter=None,
        )
        is None
    )


def test_assembly_derives_the_session_from_the_decision(
    tmp_path: Path, lora_server: str
) -> None:
    # Given: a live session pointed at a fake rollout server and a 218-step decision.
    session = _session(tmp_path, f"{lora_server}/chat/completions")

    # When: the run is assembled to stop after two steps.
    assembly = assemble_live_run(
        session, _validated(), prompt_tokenizer=_PromptTok(), stop_after=2
    )

    # Then: the plan is the decision's, the trainer stops early, and the data is ours.
    plan = assembly.training_session.plan
    assert plan.max_steps == 218
    assert plan.num_generations == 8
    assert plan.per_device_train_batch_size == 4
    assert assembly.training_session.config_kwargs["max_steps"] == 2
    assert assembly.training_session.config_kwargs["save_steps"] == 20
    assert assembly.training_session.config_kwargs["report_to"] == ["wandb"]
    assert len(assembly.examples) == 32
    assert len(assembly.training_session.dataset_rows) == 218 * 32
    assert assembly.policy_sync.current is None


def test_assembly_refuses_to_exceed_the_decision(
    tmp_path: Path, lora_server: str
) -> None:
    session = _session(tmp_path, f"{lora_server}/chat/completions")
    with pytest.raises(LiveRunError, match="stop_after_exceeds_decision"):
        _ = assemble_live_run(
            session, _validated(), prompt_tokenizer=_PromptTok(), stop_after=219
        )
    with pytest.raises(LiveRunError, match="rollout_endpoint_invalid"):
        _ = assemble_live_run(
            _session(tmp_path, f"{lora_server}/completions"),
            _validated(),
            prompt_tokenizer=_PromptTok(),
            stop_after=1,
        )


def test_purge_unloads_every_leftover_adapter_but_the_base(
    tmp_path: Path, lora_server: str
) -> None:
    # Given: a server still serving two adapters from a crashed run and one
    # adapter that a concurrent checkpoint evaluation is using.
    FakeLoraServer.loaded = {
        "policy-step-000019-old": "/x",
        "policy-step-000001-y": "/y",
        "eval-checkpoint-000040-abc": "/e",
    }
    session = _session(tmp_path, f"{lora_server}/chat/completions")
    assembly = assemble_live_run(
        session, _validated(), prompt_tokenizer=_PromptTok(), stop_after=1
    )

    # When: the launcher purges before the first sync.
    purged = assembly.policy_sync.purge_served(keep=frozenset({"Qwen/Qwen3.5-9B"}))

    # Then: both leftovers are gone; the base and the evaluation adapter stay.
    assert set(purged) == {"policy-step-000019-old", "policy-step-000001-y"}
    assert FakeLoraServer.loaded == {"eval-checkpoint-000040-abc": "/e"}


def test_preflight_saves_at_the_stop_step_and_never_at_the_full_budget(
    tmp_path: Path, lora_server: str
) -> None:
    session = _session(tmp_path, f"{lora_server}/chat/completions")
    rehearsal = assemble_live_run(
        session,
        _validated(),
        prompt_tokenizer=_PromptTok(),
        stop_after=2,
        preflight=True,
    )
    assert rehearsal.training_session.config_kwargs["save_steps"] == 2
    assert rehearsal.training_session.config_kwargs["max_steps"] == 2
    with pytest.raises(LiveRunError, match="preflight_must_stop_early"):
        _ = assemble_live_run(
            session,
            _validated(),
            prompt_tokenizer=_PromptTok(),
            stop_after=218,
            preflight=True,
        )


def test_contract_amendment_requires_a_rationale_and_stays_in_range() -> None:
    from secllm_grpo.training.config import (  # noqa: PLC0415
        ConfigOverride,
        TrainerConfigError,
    )

    run_decision = decision("Qwen/Qwen3.5-9B", 218)
    amended = build_config(
        "b4-full",
        run_decision,
        ConfigOverride(beta=0.05, amendment="KL reached 10 at step 56; tighten."),
    )
    assert amended.beta == 0.05
    assert amended.learning_rate == 1e-5
    assert amended.amendment is not None
    with pytest.raises(TrainerConfigError):
        _ = build_config("b4-full", run_decision, ConfigOverride(beta=0.05))
    with pytest.raises(TrainerConfigError):
        _ = build_config(
            "b4-full", run_decision, ConfigOverride(beta=0.5, amendment="too strong")
        )
    with pytest.raises(TrainerConfigError):
        _ = build_config(
            "b4-full",
            run_decision,
            ConfigOverride(learning_rate=2e-5, amendment="faster than the contract"),
        )
    untouched = build_config("b4-full", run_decision)
    assert (untouched.beta, untouched.learning_rate) == (0.005, 1e-5)


def test_amended_values_reach_the_trainer_plan(
    tmp_path: Path, lora_server: str
) -> None:
    from secllm_grpo.training.config import ConfigOverride  # noqa: PLC0415

    run_decision = decision("Qwen/Qwen3.5-9B", 218)
    raw = run_decision.model_dump_json().encode()
    validated = ValidatedRun(
        config=build_config(
            "b4-full",
            run_decision,
            ConfigOverride(
                beta=0.05, learning_rate=5e-6, amendment="operator amendment"
            ),
        ),
        decision=run_decision,
        decision_sha256=hashlib.sha256(raw).hexdigest(),
    )
    assembly = assemble_live_run(
        _session(tmp_path, f"{lora_server}/chat/completions"),
        validated,
        prompt_tokenizer=_PromptTok(),
        stop_after=60,
    )
    assert assembly.training_session.config_kwargs["beta"] == 0.05
    assert assembly.training_session.config_kwargs["learning_rate"] == 5e-6


def test_amended_learning_rate_is_reapplied_to_a_restored_optimizer() -> None:
    from secllm_grpo.training.live_run import apply_learning_rate  # noqa: PLC0415

    class _Optimizer:
        def __init__(self) -> None:
            self.param_groups: list[dict[str, object]] = [
                {"lr": 1e-5, "initial_lr": 1e-5},
                {"lr": 1e-5, "initial_lr": 1e-5},
            ]

    class _Scheduler:
        def __init__(self) -> None:
            self.base_lrs: list[float] = [1e-5, 1e-5]

    optimizer, scheduler = _Optimizer(), _Scheduler()
    assert apply_learning_rate(optimizer, scheduler, 5e-6) == 2
    assert all(group["lr"] == 5e-6 for group in optimizer.param_groups)
    assert scheduler.base_lrs == [5e-6, 5e-6]
    assert apply_learning_rate(None, None, 5e-6) == 0


def test_amended_learning_rate_reaches_through_accelerate_wrappers() -> None:
    """AcceleratedScheduler keeps the torch scheduler (and base_lrs) on .scheduler."""
    from secllm_grpo.training.live_run import apply_learning_rate  # noqa: PLC0415

    class _Optimizer:
        def __init__(self) -> None:
            self.param_groups: list[dict[str, object]] = [{"lr": 1e-5}]

    class _Scheduler:
        def __init__(self) -> None:
            self.base_lrs: list[float] = [1e-5]

    class _WrappedOptimizer:
        def __init__(self, optimizer: _Optimizer) -> None:
            self.optimizer: _Optimizer = optimizer

    class _WrappedScheduler:
        def __init__(self, scheduler: _Scheduler) -> None:
            self.scheduler: _Scheduler = scheduler

    inner_optimizer, inner_scheduler = _Optimizer(), _Scheduler()
    applied = apply_learning_rate(
        _WrappedOptimizer(inner_optimizer), _WrappedScheduler(inner_scheduler), 5e-6
    )
    assert applied == 1
    assert inner_optimizer.param_groups[0]["lr"] == 5e-6
    assert inner_scheduler.base_lrs == [5e-6]
    assert apply_learning_rate(_WrappedOptimizer(inner_optimizer), object(), 4e-6) == 1
    assert inner_optimizer.param_groups[0]["lr"] == 4e-6


def test_amended_rate_callback_reapplies_after_checkpoint_restore() -> None:
    """transformers restores optimizer state after on_train_begin; step begin wins."""
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers is not installed in this environment")
    from secllm_grpo.training.live_run import (  # noqa: PLC0415
        amended_learning_rate_callback,
    )

    class _Optimizer:
        def __init__(self) -> None:
            self.param_groups: list[dict[str, object]] = [{"lr": 1e-5}]

    class _Scheduler:
        def __init__(self) -> None:
            self.base_lrs: list[float] = [1e-5]

    optimizer, scheduler = _Optimizer(), _Scheduler()
    callback = amended_learning_rate_callback(5e-6)
    on_train_begin = cast("object", getattr(callback, "on_train_begin"))  # noqa: B009
    on_step_begin = cast("object", getattr(callback, "on_step_begin"))  # noqa: B009
    assert callable(on_train_begin)
    assert callable(on_step_begin)
    _ = on_train_begin(None, None, None, optimizer=optimizer, lr_scheduler=scheduler)
    # The checkpoint restore lands between on_train_begin and the first step.
    optimizer.param_groups[0]["lr"] = 1e-5
    scheduler.base_lrs = [1e-5]
    _ = on_step_begin(None, None, None, optimizer=optimizer, lr_scheduler=scheduler)
    assert optimizer.param_groups[0]["lr"] == 5e-6
    assert scheduler.base_lrs == [5e-6]
    with pytest.raises(LiveRunError, match="amended_learning_rate_not_applied"):
        _ = on_train_begin(None, None, None)


def test_served_adapters_are_scoped_by_run_id(tmp_path: Path, lora_server: str) -> None:
    session = _session(tmp_path, f"{lora_server}/chat/completions")
    assembly = assemble_live_run(
        session,
        _validated(),
        prompt_tokenizer=_PromptTok(),
        stop_after=2,
        run_id="r9-test@20260909T101500",
    )
    assert assembly.policy_sync.adapter_root == (
        tmp_path / "adapters" / "r9-test@20260909T101500"
    )
    assert (assembly.policy_sync.adapter_root / "DO_NOT_DELETE.md").is_file()
    with pytest.raises(LiveRunError, match="run_id_collision"):
        _ = assemble_live_run(
            session,
            _validated(),
            prompt_tokenizer=_PromptTok(),
            stop_after=2,
            run_id="r9-test@20260909T101500",
        )
    plain = assemble_live_run(
        session, _validated(), prompt_tokenizer=_PromptTok(), stop_after=2
    )
    assert plain.policy_sync.adapter_root == tmp_path / "adapters"


def test_step_ledger_keeps_the_reproduction_context(tmp_path: Path) -> None:
    from secllm_grpo.training.live_run import optimizer_learning_rate  # noqa: PLC0415

    ledger = StepLedger(tmp_path / "steps.jsonl", started_at=0.0)
    record = ledger.record(
        step=61,
        logs={"loss": 0.1},
        now=10.0,
        timing=None,
        gpu_peak_mib=None,
        served_adapter="policy-step-000060-abc",
        context={
            "run_id": "r@1",
            "resumed_from": "/ckpt/checkpoint-60",
            "policy_step": 60,
            "adapter_sha256": "ab" * 32,
            "optimizer_lr": 5e-6,
            "trainer_beta": 0.05,
            "liger_beta": 0.05,
        },
    )
    assert record is not None
    assert record.run_id == "r@1"
    assert record.policy_step == 60
    assert record.optimizer_lr == 5e-6
    written = cast(
        "dict[str, object]",
        json.loads((tmp_path / "steps.jsonl").read_text(encoding="utf-8")),
    )
    assert written["liger_beta"] == 0.05

    class _Optimizer:
        def __init__(self) -> None:
            self.param_groups: list[dict[str, object]] = [{"lr": 5e-6}]

    class _Wrapped:
        def __init__(self) -> None:
            self.optimizer: _Optimizer = _Optimizer()

    assert optimizer_learning_rate(_Wrapped()) == 5e-6
    assert optimizer_learning_rate(None) is None


def test_run_ids_do_not_collide_within_one_second() -> None:
    from secllm_grpo.training.live_run import new_run_id  # noqa: PLC0415

    first, second = new_run_id("r9"), new_run_id("r9")
    assert first.startswith("r9@")
    assert first != second
