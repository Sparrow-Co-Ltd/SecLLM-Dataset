"""Configuration for scoring newly generated training patches."""

from pathlib import Path
from typing import Literal, final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from secllm_judge.judge_client import JUDGE_SAMPLING, JudgeSampling
from secllm_judge.prompt import PROMPT_VERSION


@final
class OnlineJudgeConfig(BaseModel):
    """Require an operator-supplied deployment identity; it is not verified remotely."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = "qwen3.8-27b"
    model_revision: str = Field(strict=True, min_length=1)
    api_url_env: str = "JUDGE_API_URL"
    api_key_env: str = "JUDGE_API_KEY"
    prompt_version: str = PROMPT_VERSION
    cache_path: Path = Path("outputs/judge/online-cache")
    concurrency: int = Field(default=4, ge=1, strict=True)
    # Thinking-mode responses run up to ~16k completion tokens (~4 min); the
    # earlier non-thinking default was 120 s.
    timeout_seconds: float = Field(
        default=600.0, gt=0, strict=True, allow_inf_nan=False
    )
    max_attempts: int = Field(default=2, ge=1, le=10, strict=True)
    retry_policy: Literal["all_errors", "connection_only"] = "all_errors"
    failure_policy: Literal["exclude"] = "exclude"
    # Part of the cache identity: a changed sampling setting never reuses a verdict.
    sampling: JudgeSampling = JUDGE_SAMPLING

    @field_validator("model_revision")
    @classmethod
    def require_deployment_identity(cls, value: str) -> str:
        """Reject absent identities without guessing the serving model revision."""
        revision = value.strip()
        if not revision or revision.casefold() == "unversioned":
            msg = "model_revision must identify the deployed judge weights"
            raise ValueError(msg)
        return revision

    @field_validator("prompt_version")
    @classmethod
    def require_implemented_prompt(cls, value: str) -> str:
        """The installed prompt builder implements exactly one version."""
        if value != PROMPT_VERSION:
            msg = f"prompt_version must equal the installed version {PROMPT_VERSION!r}"
            raise ValueError(msg)
        return value
