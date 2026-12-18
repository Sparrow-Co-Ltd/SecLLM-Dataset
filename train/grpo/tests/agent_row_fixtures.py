from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, final

from secllm_grpo.rollout.rollout_schema import RolloutPromptRow
from secllm_grpo.training.adapter_sync import SyncedPolicy
from secllm_grpo.training.artifacts import RunDecision
from secllm_grpo.weight_sync.weight_sync_schema import RolloutWeightProvenance

if TYPE_CHECKING:
    import pytest
    from pydantic import JsonValue

    from tests.fake_harness import FakeHarness

REQUEST_LINE = (
    '{"userId": 1, "moduleKind": "ActiveSuggestion", "requestIdx": 8,'
    ' "model": "ignored", "provider": "ignored", "serviceHost": "forbidden.invalid",'
    ' "servicePort": "443", "userRequest": {"locale": "ko",'
    ' "programmingLanguage": "java", "issueLineNumber": 2,'
    ' "entireCode": "class Demo {\\n int f() { return 4; }\\n}"}}'
)


def prompt_row(slot: int = 0) -> RolloutPromptRow:
    return RolloutPromptRow(
        example_id="example-A",
        prompt_id="P1",
        group_id="P1",
        completion_slot=slot,
        expected_generations=2,
        base_seed=42,
        epoch=0,
        window=0,
        model_id="Qwen/Qwen3.5-9B",
        model_revision="revision-1",
        sampling_profile="train_explore_qwen35",
        sampling_fingerprint="sampling-1",
        runtime_fingerprint="runtime-1",
        weight_fingerprint="weights-1",
        prompt_ids=(11, 20),
        payload_key="payload-P1",
    )


def rollout_calls(cycle: int = 0) -> tuple[list[JsonValue], ...]:
    """One read/edit/submit turn triple with conversation-unique call ids."""
    return (
        [_call("read_code", '{"offset":0,"limit":3}', f"read-{cycle}")],
        [
            _call(
                "edit_code",
                '{"old_string":"return 4;","new_string":"return 40%d;" }'.replace(
                    "%d", str(cycle)
                ),
                f"edit-{cycle}",
            )
        ],
        [_call("submit_fix", '{"desc":"반환 값을 수정합니다"}', f"submit-{cycle}")],
    )


def retry_calls(cycles: int) -> tuple[list[JsonValue], ...]:
    """read/edit/submit then edit/submit pairs with unique ids per cycle."""
    read, edit, submit = rollout_calls(0)
    sequence: list[list[JsonValue]] = [read, edit, submit]
    for cycle in range(1, cycles):
        _, retry_edit, retry_submit = rollout_calls(cycle)
        sequence.extend((retry_edit, retry_submit))
    return tuple(sequence)


def patch_verifier(
    monkeypatch: pytest.MonkeyPatch, harness: FakeHarness, *, passed: bool
) -> None:
    """Make the test harness's verifier accept or reject every submission."""
    monkeypatch.setattr(harness, "verifier_passes", passed)


def _call(name: str, arguments: str, identifier: str) -> JsonValue:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def trainer_view(generations: int) -> _TrainerView:
    """A minimal TrainerView with a fixed, matching weight authorization."""
    return _TrainerView(generations)


class _Authorization:
    def authorize(self) -> RolloutWeightProvenance:
        """Return a fixed provenance matching the fixture fingerprints."""
        return RolloutWeightProvenance(
            policy_step=1,
            base_checkpoint_fingerprint="a" * 64,
            adapter_fingerprint="b" * 64,
            sync_generation=1,
            server_runtime="vllm==0.27.1;trl==1.12.0;mode=server",
            server_fingerprint="c" * 64,
        )


@final
class _TrainerView:
    def __init__(self, generations: int) -> None:
        """Bind the generation count the rollout boundary must match."""
        self.num_generations = generations

    @property
    def rollout_weight_authorization(self) -> _Authorization:
        return _Authorization()


def decision(model_id: str, steps: int) -> RunDecision:
    """A far-future validated run decision for preset construction tests."""
    return RunDecision.model_validate(
        {
            "schema_version": "secllm-run-decision.v1",
            "calibration_status": "validated",
            "model_id": model_id,
            "measurement_sha256": "0" * 64,
            "selected_max_steps": steps,
            "groups_per_step": 32,
            "warmup_steps": 1,
            "measured_steps": 10,
            "rationale": "fixture decision for preset tests",
            "author": "training-operator",
            "issued_at": datetime(2026, 9, 3, tzinfo=UTC),
            "valid_until": datetime(2099, 1, 1, tzinfo=UTC),
            "signer_id": "local-calibration-gate",
        }
    )


@final
class FakePolicySync:
    """Publishes a deterministic adapter name per step without a server."""

    def __init__(self) -> None:
        """Start with no synchronised policy, exactly like the live sync."""
        self.calls: list[int] = []
        self._provenance: RolloutWeightProvenance | None = None

    def sync(self, trainer: object) -> SyncedPolicy:
        step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
        self.calls.append(step)
        fingerprint = hashlib.sha256(f"adapter-{step}".encode()).hexdigest()
        self._provenance = RolloutWeightProvenance(
            policy_step=step,
            base_checkpoint_fingerprint="a" * 64,
            adapter_fingerprint=fingerprint,
            sync_generation=len(self.calls),
            server_runtime="vllm==0.27.1;trl==1.12.0;mode=server",
            server_fingerprint="c" * 64,
        )
        return SyncedPolicy(
            adapter_name=f"policy-step-{step:06d}",
            adapter_dir=Path(f"/nonexistent/policy-step-{step:06d}"),
            adapter_fingerprint=fingerprint,
            provenance=self._provenance,
        )

    def authorize(self) -> RolloutWeightProvenance:
        if self._provenance is None:
            detail = "sync_receipt_missing"
            raise RuntimeError(detail)
        return self._provenance


@final
class FakeTrainerHandle:
    """What GRPOTrainer exposes to rollout_func: generation count and step."""

    def __init__(self, generations: int, step: int) -> None:
        """Bind the generation count and the current optimizer step."""
        self.num_generations = generations
        self.state = _State(step)


@final
class _State:
    def __init__(self, step: int) -> None:
        """Hold the global step the sync reads."""
        self.global_step = step
