"""Select and validate the training backend before any GPU allocation."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal, NoReturn, final, override

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from secllm_judge.online_config import OnlineJudgeConfig  # noqa: TC002

from secllm_grpo.chat.chat_protocol import RolloutIdentity  # noqa: TC001
from secllm_grpo.rewards.length import LengthShaping  # noqa: TC001
from secllm_grpo.training.difficulty import DifficultyWeighting  # noqa: TC001
from secllm_grpo.training.nudge_policy import NudgePolicy  # noqa: TC001
from secllm_grpo.training.reward_publication import RewardMode  # noqa: TC001

type BackendName = Literal["trl-grpo", "cpu-harness"]

_BACKENDS: tuple[BackendName, ...] = ("trl-grpo", "cpu-harness")
_DEFAULT_BACKEND: BackendName = "trl-grpo"


@final
class BackendError(ValueError):
    """The requested training backend cannot be used as configured."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"backend rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise BackendError(code)


class LiveSession(BaseModel):
    """Operator-supplied wiring for one real GPU training session."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )

    schema_version: Literal["secllm-live-session.v1"]
    model_path: str = Field(min_length=1)
    rollout_endpoint: str = Field(min_length=1)
    identity: RolloutIdentity
    requests_path: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    run_name: str = Field(min_length=1)
    wall_clock_seconds: float = Field(gt=0)
    row_timeout_seconds: float = Field(gt=0)
    adapter_root: str = Field(min_length=1)
    max_concurrency: int = Field(default=8, ge=1)
    # Transport attempts per rollout model call (timeouts/network errors only).
    rollout_max_attempts: int = Field(default=1, ge=1, le=5)
    # Extra judge attempts after the judge client's own retries (transport errors only).
    judge_transport_retries: int = Field(default=0, ge=0, le=5)
    measured_completion_p99: int = Field(default=10240, gt=0)
    server_runtime: str = Field(
        default="vllm==0.27.1;trl==1.12.0;mode=server", min_length=1
    )
    wandb_project: str | None = Field(default=None, min_length=1)
    wandb_dir: str | None = Field(default=None, min_length=1)
    # Per-row KL diagnostics (numbers only) via one extra no-grad policy pass per step.
    kl_diagnostics: bool = False
    # Reproduction bundles for outlier rows (token ids, local only, mode 0700).
    kl_repro: bool = False
    # Recorded into the run manifest when given (server launch script and its log).
    server_launch_script: str | None = Field(default=None, min_length=1)
    server_log: str | None = Field(default=None, min_length=1)
    reward_mode: RewardMode = "v2"
    judge: OnlineJudgeConfig | None = None
    fresh_start: bool = False
    # Training reward for nudged trajectories (see training/nudge_policy.py).
    nudge_policy: NudgePolicy = "recovery_credit"
    # Per-call generation limit for training rollouts; None keeps the profile's.
    rollout_max_tokens: int | None = Field(default=None, gt=0)
    # Stop (after saving) once this many rows need a nudge on consecutive steps.
    nudge_stop_rows: int | None = Field(default=None, ge=1)
    nudge_stop_consecutive: int = Field(default=2, ge=1)
    # Training-only GRPO-LEAD shaping; absent keys keep the canonical hybrid reward
    # (rewards/length.py) and unweighted advantages (training/difficulty.py).
    length_shaping: LengthShaping | None = None
    difficulty_weighting: DifficultyWeighting | None = None
    # Loss-preserving speed-up: forwards run on each chunk's attended columns only
    # (training/padding_trim.py). False keeps TRL's batch-wide padding.
    padding_trim: bool = False

    @model_validator(mode="after")
    def validate_reward_settings(self) -> LiveSession:
        if (self.reward_mode == "hybrid") != (self.judge is not None):
            _reject("judge_reward_mode_mismatch")
        if self.nudge_policy != "recovery_credit" and self.reward_mode != "hybrid":
            _reject("nudge_policy_requires_hybrid")
        shaped = (
            self.length_shaping is not None or self.difficulty_weighting is not None
        )
        if shaped and self.reward_mode != "hybrid":
            _reject("reward_shaping_requires_hybrid")
        return self


def select_backend(raw: str | None) -> BackendName:
    """Default to the real trainer; the CPU harness must be asked for by name."""
    if raw is None:
        return _DEFAULT_BACKEND
    for candidate in _BACKENDS:
        if candidate == raw:
            return candidate
    _reject("backend_invalid")


def load_live_session(raw: str | None) -> LiveSession:
    """Require a schema-valid session file before the real backend may run."""
    if raw is None:
        _reject("live_session_missing")
    path = Path(raw)
    if not path.is_file():
        _reject("live_session_missing")
    try:
        session = LiveSession.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        code = "live_session_invalid"
        raise BackendError(code) from error
    if not Path(session.requests_path).is_file():
        _reject("live_requests_missing")
    return session


def validate_start(session: LiveSession, resume: Path | None) -> None:
    if session.fresh_start:
        if resume is not None:
            _reject("fresh_run_cannot_resume")
        output = Path(session.output_dir)
        if output.exists() and any(output.iterdir()):
            _reject("fresh_run_output_not_empty")
