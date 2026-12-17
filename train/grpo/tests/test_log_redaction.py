from __future__ import annotations

import logging
from typing import override

from secllm_grpo.training.log_redaction import (
    TRL_LOGGER_NAMES,
    install_reward_warning_redaction,
    wandb_console_environment,
)

_ROW_CONTENT = 'public class Punctuation { String s = "-1"; }'


def _emit(logger_name: str, message: str) -> list[str]:
    logger = logging.getLogger(logger_name)
    captured: list[str] = []

    class _Sink(logging.Handler):
        @override
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record.getMessage())

    sink = _Sink()
    logger.addHandler(sink)
    try:
        logger.warning(message)
    finally:
        logger.removeHandler(sink)
    return captured


def test_unscorable_row_warning_never_carries_row_content() -> None:
    # Given: the redactor installed on TRL's logger.
    redactor = install_reward_warning_redaction()
    leak = (
        "All reward functions returned None for the following kwargs:\n"
        f"{{'prompt': '{_ROW_CONTENT}', 'completion': 'edit'}}\n"
        "Please ensure that at least one reward function returns a valid reward."
    )

    # When: TRL emits the warning that embeds the prompt and completion.
    captured = _emit(TRL_LOGGER_NAMES[1], leak)

    # Then: handlers only ever see a content-free line, and the event is counted.
    expected = (
        "one completion had no scorable reward (infrastructure exclusion); "
        "row content withheld from logs"
    )
    assert captured == [expected]
    assert _ROW_CONTENT not in captured[0]
    assert redactor.redacted == 1


def test_other_trl_messages_pass_through_unchanged() -> None:
    # Given: the redactor installed.
    _ = install_reward_warning_redaction()

    # When: an unrelated warning is logged.
    captured = _emit(TRL_LOGGER_NAMES[1], "generation took longer than expected")

    # Then: it is untouched.
    assert captured == ["generation took longer than expected"]


def test_installation_is_idempotent() -> None:
    # Given/When: installed twice.
    _ = install_reward_warning_redaction()
    _ = install_reward_warning_redaction()

    # Then: each TRL logger carries exactly one redactor.
    for name in TRL_LOGGER_NAMES:
        filters = [
            item
            for item in logging.getLogger(name).filters
            if type(item).__name__ == "RewardWarningRedactor"
        ]
        assert len(filters) == 1


def test_wandb_console_capture_is_switched_off() -> None:
    assert wandb_console_environment() == {"WANDB_CONSOLE": "off"}
