from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from secllm_grpo.chat.chat_model import AdapterProtocolError, SamplingVllmChatModel
from secllm_grpo.chat.chat_protocol import ExactTokenMetadata
from secllm_grpo.harness.trace import TraceValidationError
from secllm_grpo.trajectory.trajectory import ExactTrajectoryRecorder
from tests.test_chat_model import (
    RolloutFakeHandler,
    rollout_identity,
    rollout_response,
    rollout_server,
)

if TYPE_CHECKING:
    from pydantic import JsonValue


@pytest.mark.parametrize(
    ("body", "statuses", "expected_code"),
    [
        (b"not-json", (200,), "response_schema_invalid"),
        (b'{"partial":true}', (200,), "response_schema_invalid"),
        (b'{"error":"misleading"}', (503,), "http_status_failure"),
    ],
)
def test_http_boundary_rejects_non_json_partial_and_error_status(
    body: bytes,
    statuses: tuple[int, ...],
    expected_code: str,
) -> None:
    # Given: a behavioral server returns malformed or unsuccessful HTTP.
    with rollout_server([body], statuses=statuses) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
        )

        # When: the response crosses the typed adapter boundary.
        with pytest.raises(AdapterProtocolError) as captured:
            _ = model.invoke((HumanMessage("safe"),))

    # Then: no partial assistant result is returned.
    assert captured.value.code == expected_code
    assert "not-json" not in str(captured.value)
    assert endpoint not in str(captured.value)


def test_read_timeout_sends_exactly_one_request_without_retry() -> None:
    # Given: a server accepts one request but withholds the response.
    with rollout_server([rollout_response()], block_response=True) as endpoint:
        recorder = ExactTrajectoryRecorder()
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
            read_timeout_seconds=0.01,
        )

        # When: the bounded read timeout expires.
        with pytest.raises(AdapterProtocolError) as captured:
            _ = model.invoke(
                "safe",
                config={"callbacks": [recorder.callback()]},
            )

    # Then: transport failure occurs after one request with no duplicate turn.
    assert captured.value.code == "transport_failure"
    assert len(RolloutFakeHandler.captured_requests) == 1
    assert recorder.exchanges == ()
    with pytest.raises(TraceValidationError):
        _ = recorder.trace()


def test_served_model_mismatch_fails_closed() -> None:
    # Given: the server answers as a different model than the one configured.
    expected = rollout_identity()
    response = rollout_response()
    response["model"] = "Qwen/Qwen3.8-27B"
    with rollout_server([response], echo_model=False) as endpoint:
        model = SamplingVllmChatModel(endpoint=endpoint, identity=expected, seed=41)

        # When: the mismatched response crosses the boundary.
        with pytest.raises(AdapterProtocolError) as captured:
            _ = model.invoke("safe")

    # Then: the rollout is rejected on the one identity field the server owns.
    assert captured.value.code == "response_model_stale"


def test_disagreeing_token_channels_fail_closed() -> None:
    # Given: choice.token_ids and the logprob tokens describe different sequences.
    response = rollout_response()
    choices = response["choices"]
    assert isinstance(choices, list)
    choice = choices[0]
    assert isinstance(choice, dict)
    choice["token_ids"] = [42, 999]
    with rollout_server([response]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint, identity=rollout_identity(), seed=41
        )

        # When: the two exact-token channels disagree.
        with pytest.raises(AdapterProtocolError) as captured:
            _ = model.invoke("safe")

    # Then: no trajectory is published from an ambiguous token sequence.
    assert captured.value.code == "token_channel_disagreement"


def test_published_provenance_is_the_configured_identity() -> None:
    # Given: a response that carries no provenance of its own, as vLLM does.
    expected = rollout_identity()
    response = rollout_response()
    assert "provenance" not in response
    with rollout_server([response]) as endpoint:
        model = SamplingVllmChatModel(endpoint=endpoint, identity=expected, seed=41)

        # When: the adapter publishes token provenance.
        message = model.invoke("safe")

    # Then: identity comes from local configuration, never from the server.
    metadata = ExactTokenMetadata.model_validate(
        message.response_metadata["secllm_token_provenance"]
    )
    assert metadata.identity == expected


def test_duplicate_provider_tool_call_ids_fail_closed() -> None:
    # Given: two server tool calls share an otherwise valid provider ID.
    calls: list[JsonValue] = [
        _call("alpha", "{}", "duplicate-1"),
        _call("beta", "{}", "duplicate-1"),
    ]
    with rollout_server([rollout_response(tool_calls=calls)]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
        )

        # When: tool calls are parsed into LangChain messages.
        with pytest.raises(AdapterProtocolError) as captured:
            _ = model.invoke("safe")

    # Then: duplicate association is rejected before agent tool execution.
    assert captured.value.code == "tool_call_id_duplicate"


@pytest.mark.parametrize(
    ("name", "arguments", "expected_code"),
    [
        ("unknown", "{}", "tool_name_unknown"),
        ("known", "not-json", "tool_arguments_invalid"),
    ],
)
def test_unknown_tool_name_and_malformed_arguments_fail_closed(
    name: str,
    arguments: str,
    expected_code: str,
) -> None:
    # Given: one known bound schema and an invalid server-selected call.
    @tool
    def known(value: str = "safe") -> str:
        """Return the supplied safe value."""
        return value

    calls = [_call(name, arguments, "call-1")]
    with rollout_server([rollout_response(tool_calls=calls)]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
        ).bind_tools([known])

        # When: the server response is parsed through the public adapter.
        with pytest.raises(AdapterProtocolError) as captured:
            _ = model.invoke("safe")

    # Then: no fallback name or argument parser is used.
    assert captured.value.code == expected_code


def test_mismatched_later_tool_message_fails_before_http() -> None:
    # Given: prompt history contains a result for a different provider call ID.
    assistant = AIMessage(
        "",
        tool_calls=[
            {
                "name": "known",
                "args": {},
                "id": "known-1",
                "type": "tool_call",
            }
        ],
    )
    result = ToolMessage("safe", tool_call_id="unknown-9")
    with rollout_server([rollout_response()]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
        )

        # When: mismatched history reaches request serialization.
        with pytest.raises(AdapterProtocolError) as captured:
            _ = model.invoke([assistant, result])

    # Then: association fails locally and the server receives no request.
    assert captured.value.code == "tool_message_association_unknown"
    assert RolloutFakeHandler.captured_requests == []


def _call(name: str, arguments: str, identifier: str) -> JsonValue:
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def test_transport_retry_is_opt_in_and_bounded() -> None:
    """With max_attempts 2, one timed-out request is followed by exactly one retry."""
    from secllm_grpo.chat import chat_http  # noqa: PLC0415

    # Given: a server that withholds every response, and a client allowed 2 attempts.
    with rollout_server(
        [rollout_response(), rollout_response()], block_response=True
    ) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=rollout_identity(),
            seed=41,
            read_timeout_seconds=0.01,
            max_attempts=2,
        )
        original = chat_http._RETRY_BACKOFF_SECONDS  # pyright: ignore[reportPrivateUsage]
        chat_http._RETRY_BACKOFF_SECONDS = (0.0,)  # pyright: ignore[reportPrivateUsage]
        try:
            # When: both attempts time out.
            with pytest.raises(AdapterProtocolError) as captured:
                _ = model.invoke("safe")
        finally:
            chat_http._RETRY_BACKOFF_SECONDS = original  # pyright: ignore[reportPrivateUsage]

    # Then: the failure code is unchanged and exactly two requests were sent.
    assert captured.value.code == "transport_failure"
    assert len(RolloutFakeHandler.captured_requests) == 2
