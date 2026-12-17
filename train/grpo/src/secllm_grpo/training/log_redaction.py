"""Keep raw prompts, code, and completions out of the trainer's log stream.

TRL warns about a completion that no reward function could score by printing the
whole reward-function keyword set, which includes the prompt and completion text.
Our rows are customer source code, so that message must never reach a console,
a log file, or W&B. The filter below rewrites it into a count-only message
before any handler sees it; it is installed by the live launcher and by every
process that reports to W&B.
"""

from __future__ import annotations

import logging
from typing import Final, final, override

TRL_LOGGER_NAMES: Final[tuple[str, ...]] = ("trl", "trl.trainer.grpo_trainer")
_UNSCORED_MARKER: Final = "All reward functions returned None"
_REDACTED_MESSAGE: Final = (
    "one completion had no scorable reward (infrastructure exclusion); "
    "row content withheld from logs"
)


@final
class RewardWarningRedactor(logging.Filter):
    """Replace TRL's unscorable-completion warning with a content-free line."""

    redacted: int

    def __init__(self) -> None:
        """Start with no redactions recorded."""
        super().__init__(name="secllm-reward-warning-redactor")
        self.redacted = 0

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if _UNSCORED_MARKER not in message:
            return True
        record.msg = _REDACTED_MESSAGE
        record.args = ()
        self.redacted += 1
        return True


def install_reward_warning_redaction() -> RewardWarningRedactor:
    """Attach one redactor to the TRL loggers and return it for auditing."""
    redactor = RewardWarningRedactor()
    for name in TRL_LOGGER_NAMES:
        logger = logging.getLogger(name)
        if not any(
            isinstance(existing, RewardWarningRedactor) for existing in logger.filters
        ):
            logger.addFilter(redactor)
    return redactor


def wandb_console_environment() -> dict[str, str]:
    """Environment that stops W&B from mirroring stdout/stderr into the run."""
    return {"WANDB_CONSOLE": "off"}
