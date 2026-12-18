from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, cast

import pytest

from secllm_grpo.evaluation.checkpoint_eval import (
    CheckpointEvaluationError,
    CohortSpec,
    EvaluationHashes,
    checkpoint_identity,
    evaluate_checkpoint,
    evaluation_history,
    generate_cohort,
    load_cohort,
    pending_checkpoints,
    save_cohort,
    work_items,
)
from secllm_grpo.evaluation.evaluation_schema import EvaluationTrajectory
from secllm_grpo.readiness.baseline_convert import (
    _components,  # pyright: ignore[reportPrivateUsage]
)
from secllm_grpo.rewards.rewards import RewardInput, TerminalCause
from secllm_grpo.training.adapter_sync import VllmLoraSync
from secllm_grpo.training.wandb_telemetry import (
    _REWARD_COMPONENTS,  # pyright: ignore[reportPrivateUsage]
)
from tests.test_adapter_names import fake_model_index, write_safetensors
from tests.test_adapter_sync import (  # noqa: F401 - registers the fixture
    FakeLoraServer,
    server,  # pyright: ignore[reportUnusedImport]
)

if TYPE_CHECKING:
    from pathlib import Path

    from secllm_grpo.readiness.baseline_live import RunConfig, WorkItem

_SHA = "0" * 64


@pytest.fixture
def lora_server(request: pytest.FixtureRequest) -> str:
    return cast("str", request.getfixturevalue("server"))


def _prompts(path: Path, count: int) -> Path:
    _ = path.write_text(
        "".join(f'{{"row": {i}}}\n' for i in range(count)), encoding="utf-8"
    )
    return path


def _row(item: WorkItem, *, passed: bool, turns: int) -> EvaluationTrajectory:
    return EvaluationTrajectory(
        prompt_id=item.prompt_id,
        seed_slot=item.seed_slot,
        missing_tool_calls=0,
        malformed_tool_calls=0,
        unknown_tool_calls=0,
        denied_tool_calls=0,
        tool_argument_parse_errors=0,
        tool_call_opportunities=turns,
        edit_calls=1,
        edit_errors=0,
        edit_failure_kinds=(),
        submit_calls=1,
        verifier_rejections=0 if passed else 1,
        nudges=0,
        model_turns=turns,
        completion_tokens=400 + turns,
        elapsed_seconds=12.5,
        terminal_cause="pass" if passed else "edit_exhausted",
        passed=passed,
        timed_out=False,
        reward_v2=1.0 if passed else 0.0,
        reward_components=(),
    )


def _fake_run(passed_rate_by_slot: dict[int, bool]):  # noqa: ANN202 - test helper
    calls: list[str] = []

    def run(item: WorkItem, config: RunConfig) -> EvaluationTrajectory:
        calls.append(config.served_model)
        return _row(item, passed=passed_rate_by_slot.get(item.seed_slot, True), turns=3)

    return run, calls


def _checkpoint(root: Path, step: int) -> Path:
    directory = root / f"checkpoint-{step}"
    directory.mkdir(parents=True)
    write_safetensors(
        directory / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": (
                f"weights-{step}".encode() + b"\x00"
            )[:2],
            "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": bytes(
                [0, step]
            ),
        },
    )
    _ = (directory / "adapter_config.json").write_text("{}", encoding="utf-8")
    return directory


def test_checkpoint_identity_names_the_step_and_hashes_the_adapter(
    tmp_path: Path,
) -> None:
    directory = _checkpoint(tmp_path, 40)
    identity = checkpoint_identity(directory)
    assert identity.step == 40
    assert identity.checkpoint_id == "checkpoint-000040"
    expected = hashlib.sha256(
        (directory / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    assert identity.adapter_sha256 == expected
    assert identity.served_name.startswith("eval-checkpoint-000040-")


def test_off_cadence_or_adapterless_checkpoints_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(CheckpointEvaluationError, match="checkpoint_cadence"):
        _ = checkpoint_identity(_checkpoint(tmp_path, 30))
    empty = tmp_path / "checkpoint-60"
    empty.mkdir()
    with pytest.raises(CheckpointEvaluationError, match="checkpoint_adapter_missing"):
        _ = checkpoint_identity(empty)


def test_final_step_admits_one_off_cadence_checkpoint(tmp_path: Path) -> None:
    identity = checkpoint_identity(_checkpoint(tmp_path, 162), final_step=162)
    assert identity.checkpoint_id == "checkpoint-000162"
    with pytest.raises(CheckpointEvaluationError, match="checkpoint_cadence"):
        _ = checkpoint_identity(_checkpoint(tmp_path, 161), final_step=162)


def test_cohort_generation_runs_every_prompt_in_every_slot_against_the_served_model(
    tmp_path: Path,
) -> None:
    spec = CohortSpec(
        _prompts(tmp_path / "p.jsonl", 5), "http://x/v1", 2, 30.0, (0, 1, 2, 3), 5
    )
    run, calls = _fake_run({})
    rows = generate_cohort(spec, served_model="eval-adapter", run_one=run)
    assert len(rows) == 20
    assert set(calls) == {"eval-adapter"}
    assert {(r.prompt_id, r.seed_slot) for r in rows} == {
        (item.prompt_id, item.seed_slot) for item in work_items(spec)
    }
    digest = save_cohort(tmp_path / "c" / "cohort.jsonl", rows)
    assert load_cohort(tmp_path / "c" / "cohort.jsonl") == rows
    assert len(digest) == 64
    assert "row" not in (tmp_path / "c" / "cohort.jsonl").read_text(encoding="utf-8")


def test_checkpoint_is_served_scored_against_the_baseline_and_unloaded(
    tmp_path: Path, lora_server: str
) -> None:
    # Given: a base cohort where slot 3 fails, and a checkpoint that passes everywhere.
    spec = CohortSpec(
        _prompts(tmp_path / "p.jsonl", 6), lora_server, 2, 30.0, (0, 1, 2, 3), 6
    )
    base_run, _ = _fake_run({3: False})
    baseline = generate_cohort(spec, served_model="Qwen/Qwen3.5-9B", run_one=base_run)
    ckpt_run, calls = _fake_run({})
    sync = VllmLoraSync(
        base_url=lora_server,
        adapter_root=tmp_path / "a",
        base_checkpoint_fingerprint=_SHA,
        server_runtime="r",
        model_index=fake_model_index(tmp_path / "model.safetensors.index.json"),
    )
    hashes = EvaluationHashes(
        model_sha256=_SHA, data_sha256=_SHA, runtime_sha256=_SHA, sampling_sha256=_SHA
    )

    # When: the checkpoint is evaluated.
    result = evaluate_checkpoint(
        _checkpoint(tmp_path / "run", 20),
        spec=spec,
        baseline=baseline,
        hashes=hashes,
        sync=sync,
        eval_root=tmp_path / "eval",
        history=(),
        source_base_run_id="base-run",
        run_one=ckpt_run,
    )

    # Then: rows were generated under the served adapter, which is gone afterwards,
    # the report is paired against the baseline, and the artifacts are on disk.
    assert set(calls) == {result.identity.served_name}
    assert result.identity.served_name not in FakeLoraServer.loaded
    assert result.report.checkpoint_id == "checkpoint-000020"
    stable = next(m for m in result.report.paired if m.name == "stable_at_1")
    assert stable.interval.delta > 0
    assert result.stop.should_stop is False
    assert (tmp_path / "eval" / "checkpoint-000020" / "report.json").is_file()
    stop = cast(
        "dict[str, object]",
        json.loads(
            (tmp_path / "eval" / "checkpoint-000020" / "stop_decision.json").read_text()
        ),
    )
    assert stop["checkpoint_id"] == "checkpoint-000020"
    assert evaluation_history(tmp_path / "eval")[0].checkpoint_id == "checkpoint-000020"

    # And: a saved cohort whose report is missing is scored without regeneration,
    # including the terminal off-cadence checkpoint.
    calls.clear()
    saved = tmp_path / "eval" / "checkpoint-000162"
    saved.mkdir()
    _ = (saved / "cohort.jsonl").write_text(
        (tmp_path / "eval" / "checkpoint-000020" / "cohort.jsonl").read_text()
    )
    rescored = evaluate_checkpoint(
        _checkpoint(tmp_path / "run3", 162),
        spec=spec,
        baseline=baseline,
        hashes=hashes,
        sync=sync,
        eval_root=tmp_path / "eval",
        history=(result.report,),
        source_base_run_id="base-run",
        run_one=ckpt_run,
        final_step=162,
    )
    assert calls == []
    assert rescored.report.checkpoint_id == "checkpoint-000162"
    assert rescored.cohort_sha256 == result.cohort_sha256
    assert (saved / "report.json").is_file()
    with pytest.raises(CheckpointEvaluationError, match="checkpoint_already_evaluated"):
        _ = evaluate_checkpoint(
            _checkpoint(tmp_path / "run2", 20),
            spec=spec,
            baseline=baseline,
            hashes=hashes,
            sync=sync,
            eval_root=tmp_path / "eval",
            history=(),
            source_base_run_id="base-run",
            run_one=ckpt_run,
        )


def test_pending_checkpoints_skip_evaluated_and_off_cadence_dirs(
    tmp_path: Path,
) -> None:
    run = tmp_path / "run"
    for step in (20, 30, 40, 60):
        _ = _checkpoint(run, step)
    (run / "checkpoint-80").mkdir()
    (tmp_path / "eval" / "checkpoint-000020").mkdir(parents=True)
    _ = (tmp_path / "eval" / "checkpoint-000020" / "report.json").write_text("{}")
    pending = pending_checkpoints(run, tmp_path / "eval")
    assert [p.name for p in pending] == ["checkpoint-40", "checkpoint-60"]
    _ = _checkpoint(run, 162)
    pending = pending_checkpoints(run, tmp_path / "eval", final_step=162)
    names = [p.name for p in pending]
    assert names == ["checkpoint-40", "checkpoint-60", "checkpoint-162"]


def test_wandb_allowlist_matches_the_reward_component_names() -> None:
    reward_input = RewardInput(
        terminal_cause=TerminalCause.PASS,
        passed=True,
        verifier_rejects=1,
        edit_errors=1,
        protocol_error=False,
        nudged=True,
        turns=5,
    )
    names = {component.name for component in _components(reward_input, 0.5)}
    assert names <= _REWARD_COMPONENTS


def test_patches_are_written_owner_only_when_requested(tmp_path: Path) -> None:
    from secllm_grpo.evaluation.checkpoint_eval import (  # noqa: PLC0415
        PATCHES_FILE,
        generate_cohort_with_patches,
        save_patches,
    )
    from secllm_grpo.readiness.baseline_live import PatchRecord  # noqa: PLC0415

    spec = CohortSpec(
        _prompts(tmp_path / "p.jsonl", 2),
        "http://x/v1",
        2,
        30.0,
        (0, 1),
        2,
        save_patches=True,
    )

    def run_full(item: WorkItem, config: RunConfig):  # noqa: ANN202 - test double
        row = _row(item, passed=True, turns=3)
        patch = PatchRecord(
            prompt_id=item.prompt_id,
            seed_slot=item.seed_slot,
            passed=True,
            terminal_cause="pass",
            request_idx=7,
            checker_id=54646415,
            issue_line_number=3,
            programming_language="Java",
            entire_code="class A {\n  int x;\n}\n",
            code_modifications=(
                {"type": "delete", "startLine": 2, "endLine": 2, "content": None},
                {"type": "add", "startLine": 2, "endLine": None, "content": "  int y;"},
            ),
            desc="필드 이름 변경",
        )
        del config
        return row, patch

    rows, patches = generate_cohort_with_patches(
        spec, served_model="eval-adapter", run_full=run_full
    )
    assert len(rows) == 4
    assert len(patches) == 4
    target = tmp_path / "eval" / "checkpoint-000020"
    written = save_patches(target / PATCHES_FILE, patches)
    assert written == 4
    assert target.stat().st_mode & 0o777 == 0o700
    assert (target / PATCHES_FILE).stat().st_mode & 0o777 == 0o600
    lines = (target / PATCHES_FILE).read_text(encoding="utf-8").splitlines()
    records = [cast("dict[str, object]", json.loads(line)) for line in lines]
    first = records[0]
    assert first["entireCode"] == "class A {\n  int x;\n}\n"
    assert cast("list[object]", first["codeModifications"])[1] == {
        "type": "add",
        "startLine": 2,
        "endLine": None,
        "content": "  int y;",
    }
    assert first["checkerId"] == 54646415
    assert {(r["promptId"], r["seedSlot"]) for r in records} == {
        (r.prompt_id, r.seed_slot) for r in rows
    }
