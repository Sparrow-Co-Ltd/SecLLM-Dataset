from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import TypeAdapter

from secllm_grpo.cli.backends import BackendError, load_live_session, select_backend
from tests.full_chain_fixture import run_with_chain

if TYPE_CHECKING:
    from pathlib import Path

from pydantic import JsonValue

_JSON = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue])

_DECISION = "tests/fixtures/run_decision_218.json"


def test_the_real_trainer_is_the_default_backend() -> None:
    # Given/When: no --backend is supplied.
    # Then: the real TRL trainer is selected, never the CPU harness.
    assert select_backend(None) == "trl-grpo"
    assert select_backend("cpu-harness") == "cpu-harness"
    with pytest.raises(BackendError):
        _ = select_backend("fake")


def test_live_session_file_must_be_schema_valid(tmp_path: Path) -> None:
    # Given: a malformed session document.
    path = tmp_path / "session.json"
    _ = path.write_text('{"schema_version": "wrong"}', encoding="utf-8")

    # When/Then: loading it fails typed rather than defaulting anything.
    with pytest.raises(BackendError):
        _ = load_live_session(str(path))
    with pytest.raises(BackendError):
        _ = load_live_session(str(tmp_path / "absent.json"))


def test_run_rejects_the_removed_cpu_harness_after_the_gate() -> None:
    # Given: a complete, valid gate chain that asks for the removed CPU harness.
    result = run_with_chain(
        (
            "run",
            "--preset",
            "b16-full",
            "--decision",
            _DECISION,
            "--stop-after",
            "1",
            "--backend",
            "cpu-harness",
        )
    )

    # Then: the run stops typed before any trainer is built.
    assert result.returncode == 2
    assert _JSON.validate_json(result.stderr) == {
        "allocation_started": False,
        "error_code": "cpu_harness_removed",
    }


def test_run_without_a_live_session_stops_before_training() -> None:
    # Given: a complete, valid gate chain for the default (live) backend.
    result = run_with_chain(
        ("run", "--preset", "b16-full", "--decision", _DECISION, "--stop-after", "1")
    )

    # Then: the live trainer refuses to start without its session wiring.
    assert result.returncode == 2
    assert _JSON.validate_json(result.stderr)["error_code"] == "live_session_missing"
