"""Strict redacted contracts for the 9B readiness boundary."""

from __future__ import annotations

import hashlib
from datetime import datetime  # noqa: TC003 - Pydantic resolves it at runtime.
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from secllm_grpo.evaluation.evaluation_schema import (  # noqa: TC001
    PairedMetric,
    Quantiles,
    RateMetric,
    RewardSummary,
    ToleranceSummary,
)

PhaseName = Literal["load", "generate", "logprob", "backward", "optimizer", "sync"]
BatchSize = Literal[16, 8, 4]
_BASELINE_REQUESTS = 2520
_BASELINE_PROMPTS = 315


class ReadinessModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


def trusted_run_root(
    schema_version: str, model_id: str, artifact_sha256s: tuple[str, ...]
) -> str:
    """Return the deterministic digest for a trusted aggregate-only run identity."""
    values = (schema_version, model_id, *artifact_sha256s)
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


class TrustedRunIdentity(ReadinessModel):
    """Code-trusted immutable identity for the canonical 9B readiness run."""

    schema_version: Literal["secllm-trusted-readiness-run.v1"] = (
        "secllm-trusted-readiness-run.v1"
    )
    model_id: Literal["Qwen/Qwen3.5-9B"] = "Qwen/Qwen3.5-9B"
    verifier_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prior_evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampling_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    logprob_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ledger_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_root_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def artifact_sha256s(self) -> tuple[str, ...]:
        """Return artifact digests in the fixed authorization order."""
        return (
            self.verifier_sha256,
            self.model_sha256,
            self.prior_evidence_sha256,
            self.data_sha256,
            self.runtime_sha256,
            self.sampling_sha256,
            self.logprob_sha256,
            self.parity_sha256,
            self.baseline_sha256,
            self.ledger_sha256,
        )

    @model_validator(mode="after")
    def enforce_run_root(self) -> Self:
        expected = trusted_run_root(
            self.schema_version, self.model_id, self.artifact_sha256s()
        )
        if self.run_root_sha256 != expected:
            error_type = "trusted_run_invalid"
            raise PydanticCustomError(error_type, "run_root_sha256")
        return self


class PriorGates(ReadinessModel):
    historical_compatibility: bool
    reward_contract: bool
    rollout_contract: bool
    trainer_contract: bool
    artifact_contract: bool
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class GpuObservation(ReadinessModel):
    index: Literal[0, 1]
    total_mib: int = Field(gt=0)
    foreign_process_count: int = Field(ge=0)


class ParityMeasurement(ReadinessModel):
    prompt_count: int = Field(ge=30, le=50)
    group_size: Literal[8] = 8
    trajectory_count: int = Field(ge=240, le=400)
    timeout_rate: float = Field(ge=0, le=1)
    timeout_rate_max: float = Field(ge=0, le=1)
    completion_p99: float = Field(ge=0)
    wall_clock_p99_seconds: float = Field(ge=0)
    exact_token_ids: bool
    exact_logprobs: bool
    exact_eos: bool
    sampling_payload_matches: bool

    @model_validator(mode="after")
    def enforce_cardinality(self) -> Self:
        if self.trajectory_count != self.prompt_count * self.group_size:
            error_type = "parity_invalid"
            message = "cardinality"
            raise PydanticCustomError(error_type, message)
        return self


class OwnedParityEvidence(ReadinessModel):
    schema_version: Literal["secllm-live-parity.v1"] = "secllm-live-parity.v1"
    model_id: Literal["Qwen/Qwen3.5-9B"] = "Qwen/Qwen3.5-9B"
    prompt_count: Literal[32] = 32
    group_size: Literal[8] = 8
    trajectory_count: Literal[256] = 256
    internal_errors: int = Field(ge=0)
    timeout_count: int = Field(ge=0)
    completion_p99: float = Field(ge=0)
    wall_clock_p99_seconds: float = Field(ge=0)
    exact_token_ids: Literal[True]
    exact_logprobs: Literal[True]
    exact_eos: Literal[True]
    sampling_payload_matches: Literal[True]
    exact_token_logprob_eos_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampling_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verifier_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PhasePeak(ReadinessModel):
    phase: PhaseName
    peak_mib: int = Field(ge=0)


class BatchFit(ReadinessModel):
    batch_size: BatchSize
    fits: bool


class OptimizerStep(ReadinessModel):
    completed: bool
    finite_loss: bool


class CohortSummary(ReadinessModel):
    group_size: Literal[4, 8]
    prompt_count: Literal[315]
    trajectory_count: Literal[1260, 2520]
    rates: tuple[RateMetric, ...]
    model_turns: Quantiles
    completion_length: Quantiles
    wall_clock: Quantiles
    reward: RewardSummary

    @model_validator(mode="after")
    def enforce_cardinality(self) -> Self:
        if self.trajectory_count != self.prompt_count * self.group_size:
            error_type = "cohort_invalid"
            message = "cardinality"
            raise PydanticCustomError(error_type, message)
        return self


class BaselineEvidence(ReadinessModel):
    run_id: str = Field(min_length=1)
    g8_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    g4_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    g8: CohortSummary
    g4: CohortSummary
    g4_seed_slots: tuple[Literal[0], Literal[1], Literal[2], Literal[3]]
    generated_g8_requests: Literal[2520]
    generated_g4_requests: Literal[0]
    model_id: Literal["Qwen/Qwen3.5-9B"] = "Qwen/Qwen3.5-9B"
    verifier_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampling_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    logprob_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    paired_self: tuple[PairedMetric, ...] = Field(min_length=4, max_length=4)
    tolerances: ToleranceSummary

    @model_validator(mode="after")
    def enforce_views(self) -> Self:
        expected_g8 = 8
        expected_g4 = 4
        if self.g8.group_size != expected_g8 or self.g4.group_size != expected_g4:
            error_type = "baseline_invalid"
            message = "group_size"
            raise PydanticCustomError(error_type, message)
        expected_paired = {
            "stable_at_1",
            "exhaustion",
            "protocol_nudge",
            "model_turns",
        }
        if {item.name for item in self.paired_self} != expected_paired:
            error_type = "baseline_invalid"
            raise PydanticCustomError(error_type, "paired_self")
        for cohort in (self.g8, self.g4):
            internal = tuple(
                item.count
                for item in cohort.rates
                if item.name == "terminal/internal_error"
            )
            if internal != (0,):
                error_type = "baseline_invalid"
                raise PydanticCustomError(error_type, "internal_error")
        return self


class GenerationLedgerEntry(ReadinessModel):
    prompt_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed_slot: int = Field(ge=0, le=7)
    trajectory_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class GenerationLedger(ReadinessModel):
    schema_version: Literal["secllm-generation-ledger.v1"] = (
        "secllm-generation-ledger.v1"
    )
    model_id: Literal["Qwen/Qwen3.5-9B"] = "Qwen/Qwen3.5-9B"
    verifier_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    generated_g8_requests: Literal[2520]
    generated_g4_requests: Literal[0]
    entries: tuple[GenerationLedgerEntry, ...] = Field(min_length=2520, max_length=2520)

    @model_validator(mode="after")
    def enforce_generation(self) -> Self:
        keys = {(item.prompt_id, item.seed_slot) for item in self.entries}
        prompts = {item.prompt_id for item in self.entries}
        if len(keys) != _BASELINE_REQUESTS or len(prompts) != _BASELINE_PROMPTS:
            error_type = "ledger_invalid"
            raise PydanticCustomError(error_type, "cardinality")
        if any(
            {item.seed_slot for item in self.entries if item.prompt_id == prompt}
            != set(range(8))
            for prompt in prompts
        ):
            error_type = "ledger_invalid"
            raise PydanticCustomError(error_type, "seed_slots")
        return self


class ReadinessInput(ReadinessModel):
    schema_version: Literal["secllm-readiness-input.v1"] = "secllm-readiness-input.v1"
    model_id: Literal["Qwen/Qwen3.5-9B"] = "Qwen/Qwen3.5-9B"
    measured_at: datetime
    prior_gates: PriorGates
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampling_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gpu_inventory: tuple[GpuObservation, GpuObservation]
    parity: ParityMeasurement
    phase_peaks: tuple[PhasePeak, ...] = Field(min_length=6, max_length=6)
    safety_margin_mib: int = Field(gt=0)
    batch_fits: tuple[BatchFit, BatchFit, BatchFit]
    optimizer_step: OptimizerStep
    baseline: BaselineEvidence


class ReadinessManifest(ReadinessModel):
    schema_version: Literal["secllm-readiness-manifest.v1"] = (
        "secllm-readiness-manifest.v1"
    )
    status: Literal["training_ready"] = "training_ready"
    model_id: Literal["Qwen/Qwen3.5-9B"]
    measured_at: datetime
    prior_gates: PriorGates
    model_sha256: str
    data_sha256: str
    runtime_sha256: str
    sampling_sha256: str
    parity: ParityMeasurement
    phase_peaks: tuple[PhasePeak, ...]
    safety_margin_mib: int
    selected_batch_size: BatchSize
    automatic_fallback: Literal[False] = False
    optimizer_step: OptimizerStep
    baseline: BaselineEvidence
