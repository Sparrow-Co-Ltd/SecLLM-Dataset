from __future__ import annotations

from typing import TYPE_CHECKING

from secllm_grpo.chat.chat_model import SamplingVllmChatModel
from secllm_grpo.harness.contracts import AgentModuleRequest
from secllm_grpo.trajectory.trajectory import (
    ExactTrajectoryRecorder,
    TrajectoryContext,
    serialize_trajectory,
)
from tests.fake_harness import FAKE_HARNESS
from tests.test_chat_model import rollout_identity, rollout_response, rollout_server

if TYPE_CHECKING:
    import pytest
    from pydantic import JsonValue


def test_direct_run_fix_injection_records_read_edit_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: three real HTTP responses for the harness tools and a passing verifier.
    monkeypatch.setattr(FAKE_HARNESS, "verifier_passes", True)
    calls: list[list[JsonValue]] = [
        [_wire_call("read_code", '{"offset":0,"limit":3}', "read-1")],
        [
            _wire_call(
                "edit_code",
                '{"old_string":"return 4;","new_string":"return 400;"}',
                "edit-1",
            )
        ],
        [_wire_call("submit_fix", '{"desc":"반환 값을 수정합니다"}', "submit-1")],
    ]
    request = AgentModuleRequest.model_validate(
        {
            "userId": 1,
            "moduleKind": "ActiveSuggestion",
            "requestIdx": 8,
            "model": "ignored-by-direct-injection",
            "provider": "ignored",
            "serviceHost": "forbidden.invalid",
            "servicePort": "443",
            "userRequest": {
                "locale": "ko",
                "programmingLanguage": "java",
                "issueLineNumber": 2,
                "entireCode": "class Demo {\n int f() { return 4; }\n}",
            },
        }
    )
    recorder = ExactTrajectoryRecorder(clock=lambda: 1.0)
    responses = [*(rollout_response(tool_calls=item) for item in calls)]
    with rollout_server(responses) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
        )

        # When: the adapter is injected directly into the public harness seam.
        outcome = FAKE_HARNESS.run_fix_with_trace(
            request,
            model,
            wall_clock_seconds=30.0,
            invoke_config={"callbacks": [recorder.callback()]},
        )
    recorder.complete(outcome.terminal_cause)
    trajectory = serialize_trajectory(
        recorder.trace(),
        recorder.exchanges,
        TrajectoryContext(
            group_index=0,
            example_index=0,
            terminal_cause=outcome.terminal_cause,
            model_turns=outcome.model_turns,
            edit_calls=outcome.edit_calls,
            nudges=outcome.nudges,
            verifier_attempts=len(outcome.attempts),
            identity=rollout_identity(),
        ),
        aggregate=True,
    )

    # Then: exact tool/event order is retained and request routing is hidden.
    assert outcome.terminal_cause == "pass"
    assert [event.kind for event in trajectory.events] == [
        "assistant_generation",
        "tool_result",
        "assistant_generation",
        "tool_result",
        "assistant_generation",
        "tool_result",
        "synthetic_termination",
        "terminal",
    ]
    assert [call.completion.tool_call_ids[0] for call in trajectory.calls] == [
        "read-1",
        "edit-1",
        "submit-1",
    ]
    assert "forbidden.invalid" not in trajectory.model_dump_json()


def _wire_call(name: str, arguments: str, identifier: str) -> JsonValue:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
