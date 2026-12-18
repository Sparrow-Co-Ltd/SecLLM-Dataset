from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from secllm_grpo.chat.chat_model import RolloutIdentity
from secllm_grpo.harness.trace import (
    AssistantGenerationEvent,
    EventId,
    ModelCallMetadata,
    TerminalEvent,
    TokenProvenance,
    TrajectoryTrace,
)
from secllm_grpo.trajectory.trajectory import (
    ExactTrajectoryRecorder,
    TrajectoryContext,
    TrajectoryContractError,
    serialize_trajectory,
)


def _identity() -> RolloutIdentity:
    return RolloutIdentity(
        model_id="Qwen/Qwen3.8-27B",
        model_revision="model-revision-7654321",
        runtime_fingerprint="runtime-7654321",
        runtime_digest="runtime-digest-7654321",
        sampling_profile="train_explore_qwen38",
        sampling_fingerprint="sampling-7654321",
        sampling_revision="sampling-revision-7654321",
        weight_fingerprint="weight-7654321",
        tokenizer_fingerprint="tokenizer-7654321",
        eos_token_ids=(248046,),
    )


def test_serializer_preserves_policy_tokens_and_hashes_environment_content() -> None:
    # Given: one exact provider assistant event and final harness boundary.
    recorder = ExactTrajectoryRecorder(clock=lambda: 1.0)
    recorder.record_prompt((HumanMessage("private prompt"),))
    message = AIMessage(
        "private answer",
        tool_calls=[
            {
                "name": "submit_fix",
                "args": {"desc": "safe"},
                "id": "call-1",
                "type": "tool_call",
            }
        ],
        response_metadata={
            "finish_reason": "stop",
            "secllm_token_provenance": {
                "source": "provider_exact",
                "input_token_ids": (1, 2),
                "output_token_ids": (3, 248046),
                "output_logprobs": (-0.1, -0.2),
                "emitted_eos_token_id": 248046,
                "identity": _identity().model_dump(mode="python"),
            },
        },
    )
    recorder.record_assistant(message)
    recorder.record_tool_result("submit_fix", "private tool output", "call-1")
    recorder.complete("pass")

    # When: aggregate serialization is requested for committed-safe output.
    result = serialize_trajectory(
        recorder.trace(),
        recorder.exchanges,
        TrajectoryContext(
            group_index=0,
            example_index=0,
            terminal_cause="pass",
            model_turns=1,
            edit_calls=0,
            nudges=0,
            verifier_attempts=1,
            identity=_identity(),
        ),
        aggregate=True,
    )

    # Then: assistant tokens/logprobs/EOS are exact and raw local content is absent.
    assert result.calls[0].completion.token_ids == (3, 248046)
    assert result.calls[0].completion.sampling_logprobs == (-0.1, -0.2)
    assert result.calls[0].completion.emitted_eos_token_id == 248046
    serialized = result.model_dump_json()
    assert "private prompt" not in serialized
    assert "private answer" not in serialized
    assert "private tool output" not in serialized
    assert result.events[-1].kind == "terminal"


def test_serializer_rejects_unavailable_or_stale_provenance() -> None:
    # Given: a trace whose assistant provenance is unavailable.
    trace = TrajectoryTrace(
        events=(
            AssistantGenerationEvent(
                EventId("event-000001"),
                1,
                1.0,
                "model",
                "answer",
                (),
                ModelCallMetadata.unknown(),
                TokenProvenance.unavailable(),
            ),
            TerminalEvent(EventId("event-000002"), 2, 1.0, "harness", "pass"),
        ),
        terminal_cause="pass",
    )
    context = TrajectoryContext(
        group_index=0,
        example_index=0,
        terminal_cause="pass",
        model_turns=1,
        edit_calls=0,
        nudges=0,
        verifier_attempts=0,
        identity=_identity(),
    )

    # When/Then: ambiguity is rejected instead of inferred from assistant text.
    with pytest.raises(TrajectoryContractError):
        _ = serialize_trajectory(trace, (), context, aggregate=True)


def test_trajectory_models_are_strict_frozen_and_noncoercing() -> None:
    # Given: an otherwise valid context with a string group index.
    payload = {
        "group_index": "0",
        "example_index": 0,
        "terminal_cause": "pass",
        "model_turns": 1,
        "edit_calls": 0,
        "nudges": 0,
        "verifier_attempts": 0,
        "identity": _identity().model_dump(mode="json"),
        "extra": "forbidden",
    }

    # When/Then: extra fields and scalar coercion fail at the boundary.
    with pytest.raises(ValidationError):
        _ = TrajectoryContext.model_validate(payload)


def test_serializer_rejects_unknown_tool_result_association() -> None:
    # Given: exact assistant metadata followed by a result for another call ID.
    recorder = ExactTrajectoryRecorder(clock=lambda: 1.0)
    recorder.record_prompt((HumanMessage("safe"),))
    recorder.record_assistant(
        AIMessage(
            "",
            tool_calls=[
                {
                    "name": "submit_fix",
                    "args": {"desc": "safe"},
                    "id": "known-1",
                    "type": "tool_call",
                }
            ],
            response_metadata={
                "finish_reason": "tool_calls",
                "secllm_token_provenance": {
                    "source": "provider_exact",
                    "input_token_ids": (1,),
                    "output_token_ids": (2, 248046),
                    "output_logprobs": (-0.1, -0.2),
                    "emitted_eos_token_id": 248046,
                    "identity": _identity().model_dump(mode="python"),
                },
            },
        )
    )
    recorder.record_tool_result("submit_fix", "safe", "unknown-9")
    recorder.complete("pass")
    context = TrajectoryContext(
        group_index=0,
        example_index=0,
        terminal_cause="pass",
        model_turns=1,
        edit_calls=0,
        nudges=0,
        verifier_attempts=1,
        identity=_identity(),
    )

    # When/Then: no nearest-message or name-based fallback is attempted.
    with pytest.raises(TrajectoryContractError) as captured:
        _ = serialize_trajectory(
            recorder.trace(), recorder.exchanges, context, aggregate=True
        )
    assert captured.value.code == "tool_call_association_unknown"
