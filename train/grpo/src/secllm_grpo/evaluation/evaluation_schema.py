from __future__ import annotations

from typing import ClassVar, Literal, Self, final, override

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

ModelId = Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"]
# Which fixed prompt set a report was scored on. ``monitor_20`` every 20 steps,
# ``full_100_final`` every 100 steps and at the terminal step, ``legacy`` for the
# single-set 315-prompt evaluations recorded before the sets were split.
EvaluationSet = Literal["monitor_20", "full_100_final", "legacy"]
JudgeStatus = Literal["scored", "cached", "error", "skipped"]
JudgeVerdict = Literal["pass", "fail"]
TerminalCause = Literal[
    "pass",
    "budget_exhausted",
    "edit_exhausted",
    "wall_clock",
    "recursion_limit",
    "agent_stop",
    "connection_error",
    "internal_error",
    "unsupported_input",
    "protocol_error",
    "protocol_broken",
]


@final
class EvaluationError(ValueError):
    __slots__ = ("code",)

    def __init__(self, code: str) -> None:
        """Create a content-free typed rejection."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"evaluation rejected ({self.code})"


class EvaluationModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class RewardComponent(EvaluationModel):
    name: str = Field(min_length=1)
    value: float


class EvaluationTrajectory(EvaluationModel):
    prompt_id: str = Field(min_length=1)
    seed_slot: int = Field(ge=0, le=7)
    missing_tool_calls: int = Field(ge=0)
    malformed_tool_calls: int = Field(ge=0)
    unknown_tool_calls: int = Field(ge=0)
    denied_tool_calls: int = Field(ge=0)
    tool_argument_parse_errors: int = Field(ge=0)
    tool_call_opportunities: int = Field(ge=0)
    edit_calls: int = Field(ge=0)
    edit_errors: int = Field(ge=0)
    edit_failure_kinds: tuple[str, ...]
    submit_calls: int = Field(ge=0)
    verifier_rejections: int = Field(ge=0)
    nudges: int = Field(ge=0)
    model_turns: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    terminal_cause: TerminalCause
    passed: bool
    timed_out: bool
    reward_v2: float | None
    reward_components: tuple[RewardComponent, ...]
    # Normalized language of the prompt (``java``, ``cpp``, ...); None on rows
    # written before languages were recorded.
    language: str | None = Field(default=None, pattern=r"^[a-z]{1,16}$")
    # Hybrid (judge-aware) reward and the judge outcome that produced it. None
    # when no judge scored the cohort; ``skipped`` marks rows the judge never sees.
    reward_hybrid: float | None = None
    judge_status: JudgeStatus | None = None
    judge_verdict: JudgeVerdict | None = None

    @model_validator(mode="after")
    def enforce_local_consistency(self) -> Self:
        error_type = "evaluation_row_invalid"
        if self.edit_errors > self.edit_calls:
            raise PydanticCustomError(error_type, "edit_denominator")
        if self.terminal_cause == "pass" and not self.passed:
            raise PydanticCustomError(error_type, "pass_mismatch")
        if self.timed_out and self.terminal_cause != "wall_clock":
            raise PydanticCustomError(error_type, "timeout_mismatch")
        if self.judge_verdict is not None and self.judge_status in (None, "skipped"):
            raise PydanticCustomError(error_type, "judge_verdict_without_score")
        return self


class EvaluationRequest(EvaluationModel):
    model_id: ModelId
    baseline_model_id: ModelId
    checkpoint_id: str = Field(pattern=r"^(?:base-g4-derived|checkpoint-[0-9]{6})$")
    source_base_run_id: str = Field(min_length=1)
    trajectories: tuple[EvaluationTrajectory, ...] = Field(min_length=1)
    baseline: tuple[EvaluationTrajectory, ...] = Field(min_length=1)
    selection_label: Literal["selection-set performance"]
    sampling_label: Literal["production-sampling parity"]
    max_completion_tokens: Literal[16384]
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampling_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    final_step: int | None = Field(default=None, gt=0)
    evaluation_set: EvaluationSet = "legacy"

    @model_validator(mode="after")
    def enforce_save_twenty_cadence(self) -> Self:
        """Steps must sit on the save-20 cadence, except the run's terminal step."""
        if self.checkpoint_id.startswith("checkpoint-"):
            step = int(self.checkpoint_id.removeprefix("checkpoint-"))
            if step == 0 or (step % 20 and step != self.final_step):
                error_type = "evaluation_request_invalid"
                message = "checkpoint_cadence"
                raise PydanticCustomError(
                    error_type,
                    message,
                )
        return self


class RateMetric(EvaluationModel):
    name: str
    count: int = Field(ge=0)
    valid_denominator: int = Field(ge=0)
    rate: float | None
    diagnostic_only: bool = False


class Quantiles(EvaluationModel):
    mean: float
    p50: float
    p95: float
    p99: float


class BootstrapInterval(EvaluationModel):
    unit: Literal["prompt"] = "prompt"
    seed: Literal[42] = 42
    resamples: Literal[1000] = 1000
    delta: float
    lower: float
    upper: float


class PairedMetric(EvaluationModel):
    name: str
    interval: BootstrapInterval


class ComponentMetric(EvaluationModel):
    name: str
    total: float
    valid_denominator: int = Field(ge=0)
    mean: float | None


class RewardSummary(EvaluationModel):
    scored: int = Field(ge=0)
    none_exclusions: int = Field(ge=0)
    mean: float | None
    p50: float | None
    p95: float | None
    p99: float | None
    positive_variance_groups: int = Field(ge=0)
    component_metrics: tuple[ComponentMetric, ...]


class HybridSummary(EvaluationModel):
    """Judge-aware reward over one cohort; present only when a judge scored it."""

    # Rows the judge was asked about (passed trajectories) and how they ended.
    judged: int = Field(ge=0)
    judge_errors: int = Field(ge=0)
    judge_pass_rate: float | None
    # ``reward_hybrid`` over every row that has one (v2 for failures, judge-adjusted
    # for passes); rows the judge could not score are excluded.
    scored: int = Field(ge=0)
    mean: float | None


class LanguageSummary(EvaluationModel):
    """One language's slice of a cohort, paired with the same slice of the baseline."""

    language: str = Field(pattern=r"^[a-z]{1,16}$")
    prompt_count: int = Field(ge=1)
    trajectory_count: int = Field(ge=1)
    stable_at_1: float
    baseline_stable_at_1: float
    stable_delta: float
    reward_v2_mean: float | None
    reward_hybrid_mean: float | None
    judge_pass_rate: float | None


class LanguageAggregate(EvaluationModel):
    """Cross-language roll-up.

    ``macro_language`` averages the per-language values with equal weight;
    ``micro_input`` weights every input equally.
    """

    unit: Literal["macro_language", "micro_input"]
    stable_at_1: float
    baseline_stable_at_1: float
    stable_delta: float
    reward_hybrid_mean: float | None
    judge_pass_rate: float | None


class ToleranceSummary(EvaluationModel):
    baseline_stable_at_1: float
    exhaustion_max: float
    protocol_nudge_max: float
    nudge_max: float
    mean_turns_max: float
    p95_turns_max: float
    variance_positive_min: float = 0.10


class EvaluationReport(EvaluationModel):
    schema_version: Literal["secllm-evaluation-report.v1"] = (
        "secllm-evaluation-report.v1"
    )
    model_id: ModelId
    checkpoint_id: str
    source_base_run_id: str
    group_size: Literal[4]
    prompt_count: int
    trajectory_count: int
    seed_slots: tuple[Literal[0], Literal[1], Literal[2], Literal[3]]
    selection_label: Literal["selection-set performance"]
    sampling_label: Literal["production-sampling parity"]
    max_completion_tokens: Literal[16384]
    model_sha256: str
    checkpoint_sha256: str
    data_sha256: str
    runtime_sha256: str
    sampling_sha256: str
    rates: tuple[RateMetric, ...]
    model_turns: Quantiles
    completion_length: Quantiles
    wall_clock: Quantiles
    reward: RewardSummary
    paired: tuple[PairedMetric, ...]
    tolerances: ToleranceSummary
    evaluation_set: EvaluationSet = "legacy"
    hybrid: HybridSummary | None = None
    languages: tuple[LanguageSummary, ...] = ()
    language_aggregates: tuple[LanguageAggregate, ...] = ()


class StopDecision(EvaluationModel):
    should_stop: bool
    reasons: tuple[str, ...]
    consecutive_counts: tuple[tuple[str, int], ...]


class GenerationPlan(EvaluationModel):
    model_id: ModelId
    run_id: str
    group_size: Literal[4, 8]
    prompt_ids: tuple[str, ...]
    seed_slots: tuple[int, ...]
    max_completion_tokens: Literal[8192, 16384]


class GenerationReceipt(EvaluationModel):
    run_id: str
    model_id: ModelId
    group_size: Literal[4, 8]
    request_count: int = Field(ge=0)


class EvaluationSmokeReport(EvaluationModel):
    status: Literal["pass"] = "pass"
    models: tuple[ModelId, ModelId]
    base_g8_trajectories: int
    monitoring_g4_trajectories: int
    extra_baseline_requests: Literal[0]
    exact_slots: bool
    seed_slots: tuple[Literal[0], Literal[1], Literal[2], Literal[3]]
    model_hashes: tuple[str, str]
    bootstrap_unit: Literal["prompt"]
    bootstrap_seed: Literal[42]
    bootstrap_resamples: Literal[1000]
    paired_ci: tuple[float, float]
    ranked_checkpoints: tuple[str, ...]
    early_stop: bool
    selection_label: Literal["selection-set performance"]
    primary_budget: Literal[16384]
    shadow_budget: Literal[8192]
    primary_run_id: str
    shadow_run_id: str


class EvaluationSmokeFailure(EvaluationModel):
    status: Literal["failed"] = "failed"
    error_code: str
    artifact_written: Literal[False] = False


class EvaluationSmokeCommand(EvaluationModel):
    scenario: Literal["model-paired-selection", "mixed-model", "missing-slot"]
