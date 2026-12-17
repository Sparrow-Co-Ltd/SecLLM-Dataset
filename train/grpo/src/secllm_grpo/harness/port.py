"""What the trainer needs from the agent harness, and how it finds one.

The agent harness (the tool loop, its prompts, the patch verifier and the
language rules) is not part of this repository. Training, evaluation and the
readiness tools reach it only through ``AgentHarness``. Set
``SECLLM_GRPO_HARNESS=<module>:<attribute>`` to an object that implements it,
or call ``install_harness()`` before the first use.

Beyond the method signatures, the trainer relies on these behaviours:

- ``invoke_config`` reaches every model call and every tool run: the trace
  recorder in its callbacks sees nothing else. Whatever the harness adds
  between two model calls must show up there as a tool result, a tool error or
  a nudge, or the rollout is rejected.
- A message added to steer the model carries
  ``additional_kwargs["harness_nudge"] = <int>``.
- The tools are named ``read_code``, ``edit_code`` and ``submit_fix``; any other
  name is scored as a protocol error.
- An episode that ends in ``internal_error`` stays unscored, unless its error
  response has ``errorType`` ``model_protocol_error`` (scored -0.05).
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.language_models import BaseChatModel
    from pydantic import SecretStr

    from secllm_grpo.harness.contracts import (
        AgentModuleErrorResponse,
        AgentModuleRequest,
        AgentModuleResponse,
    )
    from secllm_grpo.harness.trace import TerminalCause

HARNESS_ENV: Final = "SECLLM_GRPO_HARNESS"


@dataclass(frozen=True, slots=True)
class CodeLanguageHint:
    programming_language: str
    file_extension: str | None = None


class UnsupportedLanguageError(Exception):
    """The harness does not handle the language a request declares."""


@dataclass(frozen=True, slots=True)
class InitialTask:
    """Slots of the first user message; empty sections are left out."""

    issue_line_number: int
    total_lines: int
    meta_json: str
    trace_json: str
    target_chunks: str
    checker_description: str = ""
    dangerous_example: str = ""
    safe_example: str = ""
    # Normalized language name from ``resolve_language``.
    language: str = ""


class VerifierAttempt(TypedDict):
    """One submitted candidate; the harness may add more keys."""

    passed: bool


@dataclass(frozen=True, slots=True)
class FixOutcome:
    """The harness's answer to one request plus its loop counters."""

    response: AgentModuleResponse | AgentModuleErrorResponse
    attempts: Sequence[VerifierAttempt]
    terminal_cause: TerminalCause
    model_turns: int
    output_tokens: int
    graph_elapsed_sec: float
    edit_calls: int = 0
    edit_errors: int = 0
    edit_failure_kinds: Sequence[str] = ()
    nudges: int = 0


@runtime_checkable
class AgentHarness(Protocol):
    """The agent loop the policy is trained in."""

    @property
    def system_prompt(self) -> str: ...

    def build_initial_message(self, task: InitialTask) -> str: ...

    def resolve_language(self, hint: CodeLanguageHint) -> str:
        """Return the normalized language or raise ``UnsupportedLanguageError``."""
        ...

    def run_fix_with_trace(
        self,
        request: AgentModuleRequest,
        model: BaseChatModel,
        *,
        wall_clock_seconds: float,
        invoke_config: dict[str, object] | None = None,
    ) -> FixOutcome:
        """Run one request to its end with ``model`` as the policy.

        ``invoke_config`` goes to the model's ``invoke``; the trainer puts its
        trajectory recorder callback there.
        """
        ...

    def chat_model(  # noqa: PLR0913 - mirrors the OpenAI-compatible client
        self,
        *,
        model: str,
        base_url: str,
        api_key: SecretStr,
        temperature: float,
        extra_body: dict[str, object],
        max_completion_tokens: int,
        timeout: float,
    ) -> BaseChatModel:
        """An OpenAI-compatible chat model configured like the harness's own."""
        ...


class HarnessUnavailableError(RuntimeError):
    """No agent harness is installed or configured."""


@dataclass(slots=True)
class _Slot:
    harness: AgentHarness | None = None


_SLOT: Final = _Slot()


def install_harness(harness: AgentHarness | None) -> None:
    """Use ``harness`` from now on; ``None`` falls back to the environment."""
    _SLOT.harness = harness


def load_harness() -> AgentHarness:
    """Return the installed harness, importing it from the environment once."""
    if _SLOT.harness is None:
        _SLOT.harness = _import_from_environment()
    return _SLOT.harness


def _import_from_environment() -> AgentHarness:
    spec = os.environ.get(HARNESS_ENV, "").strip()
    if not spec:
        message = (
            f"no agent harness: set {HARNESS_ENV}=<module>:<attribute> "
            "(the harness is not part of this repository)"
        )
        raise HarnessUnavailableError(message)
    module_name, _, attribute = spec.partition(":")
    try:
        module = importlib.import_module(module_name)
        candidate: object = getattr(module, attribute) if attribute else module
    except (ImportError, AttributeError) as error:
        message = f"cannot load {spec}: {error}"
        raise HarnessUnavailableError(message) from error
    if not isinstance(candidate, AgentHarness):
        message = f"{spec} does not implement AgentHarness"
        raise HarnessUnavailableError(message)
    return candidate
