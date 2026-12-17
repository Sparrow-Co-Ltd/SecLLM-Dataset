from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

from secllm_grpo.cli.backends import LiveSession
from secllm_grpo.training.kl_diagnostics import POLICY_MEASUREMENT
from secllm_grpo.training.run_manifest import (
    build_run_manifest,
    code_identity,
    engine_lines,
    file_record,
    package_versions,
    write_run_manifest,
)
from tests.test_chat_model import rollout_identity

if TYPE_CHECKING:
    from pathlib import Path


def _session(tmp_path: Path, **overrides: object) -> LiveSession:
    payload: dict[str, object] = {
        "schema_version": "secllm-live-session.v1",
        "model_path": str(tmp_path),
        "rollout_endpoint": "http://127.0.0.1:1/v1/chat/completions",
        "identity": rollout_identity().model_dump(mode="json"),
        "requests_path": str(tmp_path / "r.jsonl"),
        "output_dir": str(tmp_path / "out"),
        "run_name": "r9-test",
        "wall_clock_seconds": 300.0,
        "row_timeout_seconds": 1800.0,
        "adapter_root": str(tmp_path / "adapters"),
    }
    payload.update(overrides)
    return LiveSession.model_validate_json(json.dumps(payload))


def test_manifest_records_sampling_server_and_code_provenance(tmp_path: Path) -> None:
    # Given: a launch script and a server log with engine configuration lines.
    script = tmp_path / "serve.sh"
    _ = script.write_text("#!/bin/bash\nvllm --port 18095\n", encoding="utf-8")
    log = tmp_path / "server.log"
    lines = [
        "INFO boot",
        "INFO Initializing a V1 LLM engine (v0.27.1) with config: x",
        "INFO logprobs_mode=raw_logprobs",
        "INFO other",
    ]
    _ = log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    session = _session(tmp_path, server_launch_script=str(script), server_log=str(log))

    # When: the manifest is built and written.
    manifest = build_run_manifest(
        session=session,
        run_id="r9-test@20260909T101500",
        resumed_from=tmp_path / "checkpoint-60",
        trainer_config={"beta": 0.05, "learning_rate": 5e-6},
        code_root=tmp_path,
        measurement=POLICY_MEASUREMENT,
        runtime={"flash_linear_attention_available": True, "lora_dropout": 0.0},
        verify_dependencies=False,
    )
    write_run_manifest(tmp_path / "run_manifest.json", manifest)

    # Then: every provenance source is present and nothing textual leaks.
    loaded = cast(
        "dict[str, object]",
        json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8")),
    )
    sampling = cast("dict[str, object]", loaded["sampling"])
    knobs = cast("dict[str, float]", sampling["knobs"])
    assert knobs["presence_penalty"] == 1.5
    assert knobs["temperature"] == 1.0
    script_record = cast("dict[str, object]", loaded["server_launch_script"])
    assert script_record["path"] == str(script)
    assert len(cast("str", script_record["sha256"])) == 64
    assert cast("list[str]", loaded["server_engine_lines"]) == [
        "INFO Initializing a V1 LLM engine (v0.27.1) with config: x",
        "INFO logprobs_mode=raw_logprobs",
    ]
    assert cast("dict[str, object]", loaded["trainer_config"])["beta"] == 0.05
    assert cast("str", loaded["server_logprobs_mode"]).startswith("raw_logprobs")
    assert loaded["resumed_from"] == str(tmp_path / "checkpoint-60")
    measurement = cast("dict[str, str]", loaded["measurement"])
    assert "absent" in measurement["old_policy_logp"]
    assert "packages" in loaded
    assert cast("dict[str, object]", loaded["runtime"])["lora_dropout"] == 0.0
    assert loaded["modified_dependency_files"] is None
    assert loaded["chat_template_sha256"] is None  # no template in tmp model dir
    assert isinstance(loaded["model_path"], str)
    assert loaded["merge_manifest"] is None  # a base snapshot has no merge manifest
    assert loaded["length_shaping"] is None
    assert loaded["difficulty_weighting"] is None
    assert loaded["padding_trim"] is False


def test_provenance_helpers_degrade_gracefully(tmp_path: Path) -> None:
    assert file_record(None) is None
    assert file_record(tmp_path / "absent.sh") is None
    assert engine_lines(None) == []
    assert engine_lines(tmp_path / "absent.log") == []
    identity = code_identity(tmp_path / "not-a-repo")
    assert identity["git_head"] is None
    versions = package_versions()
    assert "trl" in versions


def test_source_tree_hash_and_logprobs_mode(tmp_path: Path) -> None:
    from secllm_grpo.training.run_manifest import (  # noqa: PLC0415
        server_logprobs_mode,
        source_tree_sha256,
    )

    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "a.py").write_text("x = 1\n", encoding="utf-8")
    first = source_tree_sha256(src)
    _ = (src / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert first != source_tree_sha256(src)
    assert source_tree_sha256(tmp_path / "absent") is None
    assert server_logprobs_mode(None).startswith("raw_logprobs")
    assert server_logprobs_mode("vllm --logprobs-mode processed_logprobs --x") == (
        "processed_logprobs (from --logprobs-mode)"
    )


def test_chat_template_hash_manifest_path_and_dependency_check(tmp_path: Path) -> None:
    from secllm_grpo.training.run_manifest import (  # noqa: PLC0415
        chat_template_sha256,
        manifest_path,
        modified_dependency_files,
    )

    _ = (tmp_path / "chat_template.jinja").write_text("{{ x }}", encoding="utf-8")
    assert chat_template_sha256(tmp_path) is not None
    assert manifest_path(tmp_path, "r9@20260909T101500").name == (
        "run_manifest.r9@20260909T101500.json"
    )
    report = modified_dependency_files(("pytest", "no-such-package-xyz"))
    assert report["no-such-package-xyz"] is None
    assert report["pytest"] == []
