"""Synchronous live-patch judging with process-wide admission and exact caches."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import TYPE_CHECKING, Literal, final, override
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from secllm_judge.diff_render import (
    ModificationError,
    apply_modifications,
    render_patch,
)
from secllm_judge.judge_client import (
    JudgeClient,
    JudgeParseError,
    JudgeSettings,
    find_dotenv,
    judge_once,
    load_dotenv,
)
from secllm_judge.prompt import build_messages, prompt_sha256
from secllm_judge.schemas import (
    Verdict,
    judge_output_json_schema,
)
from secllm_judge.syntax_gate import syntax_gate

if TYPE_CHECKING:
    from secllm_judge.online_config import OnlineJudgeConfig
    from secllm_judge.schemas import (
        CodeModification,
        IssueInput,
        RenderedPatch,
        SyntaxGateResult,
    )

_LIMITERS: dict[str, tuple[int, BoundedSemaphore]] = {}
_LIMITERS_LOCK = Lock()


@final
class OnlineJudgeResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Verdict | None
    status: Literal["scored", "cached", "error"]
    cache_key: str | None = None
    error_kind: str | None = None


@final
class _CachedScore(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cache_key: str
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class JudgeConfigurationError(RuntimeError):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def identity_key(
    issue: IssueInput,
    modifications: tuple[CodeModification, ...],
    config: OnlineJudgeConfig,
    endpoint: str,
) -> str:
    """Hash all scoring inputs; dataset row identifiers are deliberately absent."""
    rendered = render_patch(
        issue.entire_code,
        issue_line=issue.issue_line_number,
        modifications=modifications,
    )
    payload = {
        "issue": issue.model_dump(mode="json", exclude={"idx"}),
        "modifications": [mod.model_dump(mode="json") for mod in modifications],
        "prompt_sha256": prompt_sha256(build_messages(issue, rendered)),
        "prompt_version": config.prompt_version,
        "model": config.model,
        "model_revision": config.model_revision,
        "settings": config.model_dump(mode="json", exclude={"cache_path"}),
        "output_schema": judge_output_json_schema(),
        "endpoint": endpoint,
        "sampling": config.sampling.request_fields(),
        "generation": config.sampling.generation_fields(),
        "response_format": (
            None
            if (fmt := config.sampling.response_format(judge_output_json_schema()))
            is None
            else fmt["type"]
        ),
        "syntax_gate_version": "java-javascript-tree-sitter-v2",
        "scoring_version": "judge-once-v2",
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


@final
class OnlineJudge:
    """Own configuration; evaluate in rollout worker threads, never on an event loop."""

    def __init__(self, config: OnlineJudgeConfig) -> None:
        """Resolve credentials and share admission across service instances."""
        self.config = config
        dotenv = find_dotenv(Path.cwd())
        values = load_dotenv(dotenv) if dotenv else {}
        endpoint = os.environ.get(
            config.api_url_env, values.get(config.api_url_env, "")
        )
        key = os.environ.get(config.api_key_env, values.get(config.api_key_env, ""))
        if not endpoint or not key:
            msg = "missing configured judge endpoint or API key"
            raise JudgeConfigurationError(msg)
        self.settings = JudgeSettings(endpoint.rstrip("/"), key, config.model)
        with _LIMITERS_LOCK:
            entry = _LIMITERS.get(self.settings.api_url)
            if entry is None:
                entry = (config.concurrency, BoundedSemaphore(config.concurrency))
                _LIMITERS[self.settings.api_url] = entry
            if entry[0] != config.concurrency:
                msg = "judge concurrency differs for the same endpoint"
                raise JudgeConfigurationError(msg)
            self._limiter = entry[1]

    def evaluate(
        self, issue: IssueInput, modifications: tuple[CodeModification, ...]
    ) -> OnlineJudgeResult:
        """Return an error without a verdict when scoring cannot be completed."""
        try:
            key = identity_key(issue, modifications, self.config, self.settings.api_url)
            rendered = render_patch(
                issue.entire_code,
                issue_line=issue.issue_line_number,
                modifications=modifications,
            )
            original = issue.entire_code.split("\n")
            # The existing tree-sitter parser is shared; serialize its use too.
            with self._limiter:
                with _PARSER_LOCK:
                    gate = syntax_gate(
                        original,
                        apply_modifications(original, modifications),
                        language=issue.language,
                    )
                return self._score(issue, rendered, gate, key)
        except (ModificationError, OSError, ValidationError) as error:
            return OnlineJudgeResult(
                verdict=None, status="error", error_kind=type(error).__name__
            )

    def _score(
        self,
        issue: IssueInput,
        rendered: RenderedPatch,
        gate: SyntaxGateResult,
        key: str,
    ) -> OnlineJudgeResult:
        path = self.config.cache_path / f"{key}.json"
        if path.is_file():
            cached = _CachedScore.model_validate_json(path.read_text(encoding="utf-8"))
            if cached.cache_key == key:
                return OnlineJudgeResult(
                    verdict=cached.verdict, status="cached", cache_key=key
                )
        with closing(
            JudgeClient(
                self.settings,
                timeout=self.config.timeout_seconds,
                sampling=self.config.sampling,
            )
        ) as client:
            for attempt in range(self.config.max_attempts):
                try:
                    record = judge_once(
                        client,
                        cache_key=key[:24],
                        issue=issue,
                        rendered=rendered,
                        gate=gate,
                        max_attempts=1,
                    )
                except (httpx.HTTPError, JudgeParseError) as error:
                    connection_failure = isinstance(
                        error, (httpx.NetworkError, httpx.RemoteProtocolError)
                    )
                    retryable = (
                        self.config.retry_policy == "all_errors" or connection_failure
                    )
                    if not retryable or attempt + 1 == self.config.max_attempts:
                        return OnlineJudgeResult(
                            verdict=None,
                            status="error",
                            cache_key=key,
                            error_kind=type(error).__name__,
                        )
                    continue
                cached = _CachedScore(cache_key=key, verdict=record.verdict)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(f".{uuid4().hex}.tmp")
                try:
                    _ = temporary.write_text(cached.model_dump_json(), encoding="utf-8")
                    _ = temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
                return OnlineJudgeResult(
                    verdict=record.verdict, status="scored", cache_key=key
                )
        msg = "max_attempts must be positive"
        raise JudgeConfigurationError(msg)


_PARSER_LOCK = Lock()
