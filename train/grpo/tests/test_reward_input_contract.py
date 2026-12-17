from typing import Literal

import pytest

from secllm_grpo.rewards import rewards
from secllm_grpo.rewards.hybrid import reward_hybrid
from secllm_grpo.rewards.reward_inputs import (
    RewardEvidence,
    RewardRecord,
    derive_reward_input,
    reward_input_from_record,
)


def test_shared_evidence_retains_intermediate_protocol_error() -> None:
    # Given a successful trajectory that recovered from an unknown tool.
    evidence = RewardEvidence(
        terminal_cause=rewards.TerminalCause.PASS,
        passed=True,
        attempt_passed=(False, True),
        tool_names=("unknown", "submit_fix"),
        edit_errors=0,
        nudges=0,
        turns=4,
    )
    # When the shared contract derives reward inputs.
    value = derive_reward_input(evidence)
    # Then both intermediate protocol and verifier penalties survive.
    assert rewards.reward_v2(value) == 0.75


def test_offline_protocol_internal_error_is_model_failure() -> None:
    # Given a serialized model protocol failure.
    record = RewardRecord.model_validate(
        {
            "terminal_cause": "internal_error",
            "passed": False,
            "model_turns": 1,
            "response": {"error_type": "model_protocol_error"},
        }
    )
    # When parsed through the common evidence contract.
    value = reward_input_from_record(record)
    # Then it has a finite model-failure reward.
    assert rewards.reward_v2(value) == -0.05


@pytest.mark.parametrize(
    ("v2", "passed", "verdict", "expected"),
    [
        (0.51, True, "pass", 0.8),
        (0.51, True, "fail", 0.3),
        (-0.3, False, None, -0.3),
        (None, False, None, None),
    ],
)
def test_hybrid_canonical_formula(
    v2: float | None,
    passed: bool,
    verdict: Literal["pass", "fail"] | None,
    expected: float | None,
) -> None:
    # Given a v2 reward and independent judge result.
    # When applying the canonical hybrid formula.
    actual = reward_hybrid(v2, is_pass=passed, verdict=verdict)
    # Then tiering preserves exclusions and failure rewards.
    assert actual == expected


@pytest.mark.parametrize("terminal", list(rewards.TerminalCause))
def test_serialized_and_live_evidence_have_identical_rewards(
    terminal: rewards.TerminalCause,
) -> None:
    # Given matching serialized and live evidence, including recovered bad tools.
    live = RewardEvidence(
        terminal_cause=terminal,
        passed=True,
        attempt_passed=(False, True),
        tool_names=("invalid_tool", "submit_fix"),
        edit_errors=1,
        nudges=1,
        turns=6,
        error_type="model_protocol_error",
    )
    serialized = RewardRecord.model_validate(
        {
            "terminal_cause": terminal.value,
            "passed": True,
            "model_turns": 6,
            "trace": {
                "attempts": [{"passed": False}, {"passed": True}],
                "edit_errors": 1,
                "nudges": 1,
            },
            "response": {"error_type": "model_protocol_error"},
            "timeline": [
                {
                    "ev": "model_turn",
                    "tool_calls": [{"tool": "invalid_tool"}, {"tool": "submit_fix"}],
                }
            ],
        }
    )
    # When both adapter surfaces derive the input.
    online = derive_reward_input(live)
    offline = reward_input_from_record(serialized)
    # Then every reward-bearing input and its resulting reward agree.
    assert online == offline
    assert rewards.reward_v2(online) == rewards.reward_v2(offline)


def test_hybrid_rejects_success_without_verdict() -> None:
    # Given a successful candidate whose judge failed to provide a verdict.
    # When computing a hybrid score.
    # Then evaluation failure cannot become a judge fail reward.
    with pytest.raises(ValueError, match="verdict"):
        _ = reward_hybrid(1.0, is_pass=True, verdict=None)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_hybrid_rejects_nonfinite_v2(score: float) -> None:
    # Given a corrupt serialized reward.
    # When calculating the hybrid value.
    # Then no nonfinite score enters the trainer.
    with pytest.raises(ValueError, match="finite"):
        _ = reward_hybrid(score, is_pass=True, verdict="pass")
