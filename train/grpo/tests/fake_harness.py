"""A small stand-in for the private agent harness, used by the test suite.

It runs the same three-tool loop the policy is trained in (``read_code`` ->
``edit_code`` -> ``submit_fix``) through LangChain tools, so the trainer's
trace recorder sees model calls and tool results exactly as it does with the
real harness. The verifier is a switch: ``verifier_passes``.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Final, cast, final

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from secllm_grpo.harness.contracts import (
    AgentModuleErrorResponse,
    AgentModuleResponse,
    CodeModification,
    Timings,
)
from secllm_grpo.harness.port import (
    CodeLanguageHint,
    FixOutcome,
    InitialTask,
    UnsupportedLanguageError,
    VerifierAttempt,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import RunnableConfig
    from pydantic import SecretStr

    from secllm_grpo.harness.contracts import AgentModuleRequest
    from secllm_grpo.harness.trace import TerminalCause

SYSTEM_PROMPT: Final = (
    "You fix one SAST finding in one source file. Read the file with read_code, "
    "change it with edit_code, then call submit_fix with a one-sentence summary."
)
MAX_TURNS: Final = 12
MAX_SUBMISSIONS: Final = 3
_EXTENSIONS: Final = {
    ".java": "java",
    ".js": "javascript",
    ".c": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".go": "go",
    ".py": "python",
    ".ts": "typescript",
}
_NAMES: Final = {
    "java": "java",
    "javascript": "javascript",
    "c": "c",
    "c++": "cpp",
    "cpp": "cpp",
    "go": "go",
    "python": "python",
    "typescript": "typescript",
}


@final
class FakeHarness:
    """Implements ``secllm_grpo.harness.port.AgentHarness`` for tests."""

    def __init__(self) -> None:
        """Start with a verifier that accepts every submission."""
        self.system_prompt = SYSTEM_PROMPT
        self.verifier_passes = True

    def build_initial_message(self, task: InitialTask) -> str:
        line, total = task.issue_line_number, task.total_lines
        fields = {
            "task": f"fix line {line} of {total}",
            "language": task.language,
            "metadata": task.meta_json,
            "checker": task.checker_description,
            "trace": task.trace_json,
            "code": task.target_chunks,
            "bad": task.dangerous_example,
            "good": task.safe_example,
        }
        return "\n".join(f"[{key}] {value}" for key, value in fields.items() if value)

    def resolve_language(self, hint: CodeLanguageHint) -> str:
        extension = (hint.file_extension or "").lower().strip()
        if extension in _EXTENSIONS:
            return _EXTENSIONS[extension]
        name = hint.programming_language.lower().strip()
        if name in _NAMES:
            return _NAMES[name]
        message = f"unsupported language {hint.programming_language!r}"
        raise UnsupportedLanguageError(message)

    def run_fix_with_trace(
        self,
        request: AgentModuleRequest,
        model: BaseChatModel,
        *,
        wall_clock_seconds: float,
        invoke_config: dict[str, object] | None = None,
    ) -> FixOutcome:
        del wall_clock_seconds
        episode = _Episode(request, verifier_passes=self.verifier_passes)
        return episode.run(model, self._messages(request), invoke_config)

    def chat_model(  # noqa: PLR0913 - mirrors AgentHarness.chat_model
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
        del model, base_url, api_key, temperature, extra_body
        del max_completion_tokens, timeout
        message = "the test harness has no OpenAI-compatible client"
        raise NotImplementedError(message)

    def _messages(self, request: AgentModuleRequest) -> list[BaseMessage]:
        finding = request.user_request
        task = InitialTask(
            issue_line_number=finding.issue_line_number,
            total_lines=len(finding.entire_code.split("\n")),
            meta_json="{}",
            trace_json="[]",
            target_chunks=finding.source_code or "",
        )
        return [
            SystemMessage(self.system_prompt),
            HumanMessage(self.build_initial_message(task)),
        ]


@final
class _Episode:
    """One request: the working copy, the tools and the loop counters."""

    def __init__(self, request: AgentModuleRequest, *, verifier_passes: bool) -> None:
        """Copy the request's file into a fresh working copy."""
        self._request = request
        self._original = request.user_request.entire_code.split("\n")
        self._lines = list(self._original)
        self._verifier_passes = verifier_passes
        self._started = time.monotonic()
        self.attempts: list[VerifierAttempt] = []
        self.edit_calls = 0
        self.edit_errors = 0
        self.edit_failure_kinds: list[str] = []
        self.submitted: str | None = None
        self.tools = (
            StructuredTool.from_function(self._read_code, name="read_code"),
            StructuredTool.from_function(self._edit_code, name="edit_code"),
            StructuredTool.from_function(self._submit_fix, name="submit_fix"),
        )

    def run(
        self,
        model: BaseChatModel,
        messages: list[BaseMessage],
        invoke_config: dict[str, object] | None,
    ) -> FixOutcome:
        config: RunnableConfig = dict(invoke_config or {})  # pyright: ignore[reportAssignmentType]
        bound = model.bind_tools(list(self.tools))
        by_name = {tool.name: tool for tool in self.tools}
        turns = 0
        while turns < MAX_TURNS:
            try:
                reply = bound.invoke(messages, config=config)
            except Exception:  # noqa: BLE001 - any model failure ends the episode
                return self._outcome("connection_error", turns)
            turns += 1
            messages.append(reply)
            if not reply.tool_calls:
                return self._outcome("agent_stop", turns)
            for call in reply.tool_calls:
                tool = by_name[call["name"]]
                result = cast("object", tool.invoke(call, config=config))
                if isinstance(result, ToolMessage):
                    messages.append(result)
            if self.submitted is not None:
                return self._outcome("pass", turns)
            if len(self.attempts) >= MAX_SUBMISSIONS:
                return self._outcome("budget_exhausted", turns)
        return self._outcome("recursion_limit", turns)

    def _read_code(self, offset: int, limit: int) -> str:
        """Read ``limit`` lines of the working copy starting at line ``offset``."""
        window = self._lines[offset : offset + limit]
        return "\n".join(
            f"{offset + index + 1}: {line}" for index, line in enumerate(window)
        )

    def _edit_code(self, old_string: str, new_string: str) -> str:
        """Replace one exact occurrence of ``old_string`` with ``new_string``."""
        self.edit_calls += 1
        text = "\n".join(self._lines)
        if text.count(old_string) != 1:
            self.edit_errors += 1
            self.edit_failure_kinds.append("no_unique_match")
            return "ERROR: old_string must occur exactly once"
        self._lines = text.replace(old_string, new_string).split("\n")
        return "OK"

    def _submit_fix(self, desc: str) -> str:
        """Submit the working copy with a one-sentence description."""
        passed = self._verifier_passes
        self.attempts.append({"passed": passed})
        if passed:
            self.submitted = desc
            return f"PASS (attempt {len(self.attempts)}/{MAX_SUBMISSIONS})"
        return f"FAIL (attempt {len(self.attempts)}/{MAX_SUBMISSIONS})"

    def _outcome(self, cause: TerminalCause, turns: int) -> FixOutcome:
        elapsed = time.monotonic() - self._started
        request = self._request
        response: AgentModuleResponse | AgentModuleErrorResponse
        if cause == "pass" and self.submitted is not None:
            response = AgentModuleResponse(
                userId=request.user_id,
                moduleKind=request.module_kind,
                requestIdx=request.request_idx,
                desc=self.submitted,
                codeModifications=self._modifications(),
                timings=Timings(graph_elapsed_time=elapsed),
            )
        else:
            response = AgentModuleErrorResponse(
                userId=request.user_id,
                requestIdx=request.request_idx,
                errorCode="E301" if cause == "budget_exhausted" else "E202",
                errorStage="select" if cause == "budget_exhausted" else "fix",
                errorNode="fix",
                errorType="GenerationError",
                errorMessage=cause,
            )
        return FixOutcome(
            response=response,
            attempts=tuple(self.attempts),
            terminal_cause=cause,
            model_turns=turns,
            output_tokens=0,
            graph_elapsed_sec=elapsed,
            edit_calls=self.edit_calls,
            edit_errors=self.edit_errors,
            edit_failure_kinds=tuple(self.edit_failure_kinds),
            nudges=0,
        )

    def _modifications(self) -> list[CodeModification]:
        """Whole-line replacements for every line that differs."""
        modifications: list[CodeModification] = []
        for number, (before, after) in enumerate(
            zip(self._original, self._lines, strict=False), start=1
        ):
            if before != after:
                modifications.append(
                    CodeModification(type="delete", startLine=number, endLine=number)
                )
                modifications.append(
                    CodeModification(type="add", startLine=number, content=after)
                )
        return modifications


FAKE_HARNESS: Final = FakeHarness()
