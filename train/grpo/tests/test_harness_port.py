from __future__ import annotations

import json
from typing import cast

import pytest

from secllm_grpo.cli.cli import main
from secllm_grpo.harness.port import (
    HARNESS_ENV,
    AgentHarness,
    HarnessUnavailableError,
    install_harness,
    load_harness,
)
from tests.fake_harness import FAKE_HARNESS


@pytest.fixture
def no_installed_harness() -> None:
    # The autouse fixture installs the fake; these tests start from the environment.
    install_harness(None)


def test_fake_harness_implements_the_protocol() -> None:
    assert isinstance(FAKE_HARNESS, AgentHarness)


@pytest.mark.usefixtures("no_installed_harness")
def test_environment_names_the_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(HARNESS_ENV, "tests.fake_harness:FAKE_HARNESS")
    assert load_harness() is FAKE_HARNESS


@pytest.mark.usefixtures("no_installed_harness")
@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        ("", "no agent harness"),
        ("json:dumps", "does not implement AgentHarness"),
        ("tests.fake_harness:MISSING", "cannot load"),
        ("no_such_harness_module:HARNESS", "cannot load"),
    ],
)
def test_unusable_harness_is_reported(
    monkeypatch: pytest.MonkeyPatch, spec: str, reason: str
) -> None:
    monkeypatch.setenv(HARNESS_ENV, spec)
    with pytest.raises(HarnessUnavailableError, match=reason):
        _ = load_harness()


def test_cli_reports_a_missing_harness_as_an_error_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unavailable(_: tuple[str, ...]) -> int:
        message = "no agent harness"
        raise HarnessUnavailableError(message)

    monkeypatch.setattr("secllm_grpo.cli.cli._run", unavailable)
    assert main(("run",)) == 2
    payload = cast("dict[str, object]", json.loads(capsys.readouterr().err))
    assert payload == {"allocation_started": False, "error_code": "harness_unavailable"}
