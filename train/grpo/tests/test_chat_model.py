from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, ClassVar, Literal

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from secllm_grpo.chat.chat_model import (
    AdapterProtocolError,
    RolloutIdentity,
    SamplingVllmChatModel,
)
from secllm_grpo.chat.chat_protocol import (  # noqa: TC001 - Pydantic runtime schemas
    ExactTokenMetadata,
    OpenAITool,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


class RolloutFakeHandler(BaseHTTPRequestHandler):
    response_bodies: ClassVar[list[bytes]] = []
    response_statuses: ClassVar[list[int]] = []
    captured_requests: ClassVar[list[dict[str, JsonValue]]] = []
    release_response: ClassVar[threading.Event | None] = None
    echo_model: ClassVar[bool] = True
    chain_prompts: ClassVar[bool] = True
    drift_turns: ClassVar[frozenset[int]] = frozenset()
    break_prefix: ClassVar[bool] = False

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        parsed = TypeAdapter(dict[str, JsonValue]).validate_json(
            self.rfile.read(length)
        )
        self.captured_requests.append(parsed)
        if self.release_response is not None:
            _ = self.release_response.wait(timeout=1.0)
        body = self.response_bodies.pop(0)
        requested = parsed.get("model")
        if body.startswith(b"{"):
            try:
                echoed = TypeAdapter(dict[str, JsonValue]).validate_json(body)
            except ValueError:
                echoed = None
            if (
                echoed is not None
                and self.echo_model
                and isinstance(requested, str)
                and "model" in echoed
            ):
                # A real server answers under the name that was requested, including
                # a hot-loaded LoRA adapter name; canned bodies are rewritten to match.
                echoed["model"] = requested
            if (
                echoed is not None
                and self.chain_prompts
                and isinstance(echoed.get("prompt_token_ids"), list)
            ):
                # A real server re-renders the whole conversation: call k's prompt is
                # call k-1's prompt, its sampled output, then template glue.
                echoed["prompt_token_ids"] = chained_prompt_ids(
                    parsed,
                    drift_turns=self.drift_turns,
                    break_prefix=self.break_prefix,
                )
            if echoed is not None:
                body = json.dumps(echoed).encode()
        self.send_response(self.response_statuses.pop(0))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            _ = self.wfile.write(body)
        except BrokenPipeError:
            return


FIRST_PROMPT_IDS: tuple[int, ...] = (10, 11)
CANNED_OUTPUT_IDS: tuple[int, ...] = (42, 248046)
# The same text as CANNED_OUTPUT_IDS on a different token boundary, as a server
# produces when it re-tokenises sampled text while rendering the next prompt.
RERENDERED_OUTPUT_IDS: tuple[int, ...] = (40, 2, 248046)


def chained_prompt_ids(
    request: dict[str, JsonValue],
    *,
    drift_turns: frozenset[int] | None = None,
    break_prefix: bool = False,
) -> list[JsonValue]:
    """Prompt ids a re-rendering server would score for this request."""
    drifted: frozenset[int] = frozenset() if drift_turns is None else drift_turns
    messages = request.get("messages")
    turns = (
        sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant")
        if isinstance(messages, list)
        else 0
    )
    ids: list[JsonValue] = list(FIRST_PROMPT_IDS)
    if break_prefix and turns:
        # A server that forgot the original prompt: nothing downstream is trustworthy.
        ids[0] = 99
    for turn in range(turns):
        ids.extend(RERENDERED_OUTPUT_IDS if turn in drifted else CANNED_OUTPUT_IDS)
        ids.extend((700 + turn, 701))
    return ids


@contextmanager
def rollout_server(  # noqa: PLR0913 - one fake server, several server behaviours
    responses: Sequence[dict[str, JsonValue] | bytes],
    *,
    statuses: tuple[int, ...] | None = None,
    block_response: bool = False,
    echo_model: bool = True,
    chain_prompts: bool = True,
    drift_turns: frozenset[int] | None = None,
    break_prefix: bool = False,
) -> Iterator[str]:
    RolloutFakeHandler.response_bodies = [
        item if isinstance(item, bytes) else json.dumps(item).encode()
        for item in responses
    ]
    RolloutFakeHandler.response_statuses = list(
        (200 for _ in responses) if statuses is None else statuses
    )
    RolloutFakeHandler.captured_requests = []
    RolloutFakeHandler.release_response = threading.Event() if block_response else None
    RolloutFakeHandler.echo_model = echo_model
    RolloutFakeHandler.chain_prompts = chain_prompts
    RolloutFakeHandler.drift_turns = frozenset() if drift_turns is None else drift_turns
    RolloutFakeHandler.break_prefix = break_prefix
    server = ThreadingHTTPServer(("127.0.0.1", 0), RolloutFakeHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    finally:
        if RolloutFakeHandler.release_response is not None:
            RolloutFakeHandler.release_response.set()
        server.shutdown()
        server.server_close()
        thread.join()


def rollout_identity(
    model_id: Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"] = "Qwen/Qwen3.5-9B",
    profile: Literal[
        "train_explore_qwen35",
        "train_explore_qwen38",
        "production_sampling",
        "production_shadow",
    ] = "train_explore_qwen35",
) -> RolloutIdentity:
    return RolloutIdentity(
        model_id=model_id,
        model_revision="model-revision-1234567",
        runtime_fingerprint="runtime-1234567",
        runtime_digest="runtime-digest-1234567",
        sampling_profile=profile,
        sampling_fingerprint="sampling-1234567",
        sampling_revision="sampling-revision-1234567",
        weight_fingerprint="weight-1234567",
        tokenizer_fingerprint="tokenizer-1234567",
        eos_token_ids=(248046,),
    )


def rollout_response(
    *,
    tool_calls: list[JsonValue] | None = None,
    identity: RolloutIdentity | None = None,
) -> dict[str, JsonValue]:
    effective_identity = rollout_identity() if identity is None else identity
    # Mirrors a real vLLM 0.27.1 chat completion with return_token_ids=true, including
    # the vendor-only keys the adapter must ignore. It never echoes our provenance.
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1788505688,
        "model": effective_identity.model_id,
        "service_tier": None,
        "system_fingerprint": None,
        "prompt_logprobs": None,
        "prompt_text": None,
        "kv_transfer_params": None,
        "metrics": None,
        "prompt_token_ids": [10, 11],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning": None,
                    "refusal": None,
                    "annotations": None,
                    "audio": None,
                    "function_call": None,
                    "tool_calls": tool_calls,
                },
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "stop_reason": None,
                "routed_experts": None,
                "token_ids": [42, 248046],
                "logprobs": {
                    "content": [
                        {"token": "token_id:42", "logprob": -0.25, "bytes": [111, 107]},
                        {"token": "token_id:248046", "logprob": -0.5, "bytes": []},
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }


def test_invoke_sends_complete_profile_and_preserves_exact_tokens() -> None:
    # Given: a behavioral local OpenAI endpoint returning native token metadata.
    with rollout_server([rollout_response()]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint, identity=rollout_identity(), seed=41
        )

        # When: LangChain invokes the concrete BaseChatModel.
        result = model.invoke([HumanMessage("hello")])

    # Then: all profile knobs and exact provider IDs/logprobs cross the boundary.
    payload = RolloutFakeHandler.captured_requests[0]
    assert {
        "temperature": payload["temperature"],
        "top_p": payload["top_p"],
        "top_k": payload["top_k"],
        "min_p": payload["min_p"],
        "presence_penalty": payload["presence_penalty"],
        "repetition_penalty": payload["repetition_penalty"],
        "max_tokens": payload["max_tokens"],
        "seed": payload["seed"],
        "logprobs": payload["logprobs"],
        "top_logprobs": payload["top_logprobs"],
        "return_tokens_as_token_ids": payload["return_tokens_as_token_ids"],
    } == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 16384,
        "seed": 41,
        "logprobs": True,
        "top_logprobs": 0,
        "return_tokens_as_token_ids": True,
    }
    captured = CapturedMessage.model_validate_json(result.model_dump_json())
    metadata = captured.response_metadata.secllm_token_provenance
    assert metadata.output_token_ids == (42, 248046)
    assert metadata.output_logprobs == (-0.25, -0.5)


def test_bind_tools_preserves_schema_order_and_openai_call_ids() -> None:
    # Given: two typed tools and one server-parsed tool call.
    @tool
    def alpha(value: int) -> str:
        """Return a numeric value."""
        return str(value)

    @tool
    def beta(text: str) -> str:
        """Return text."""
        return text

    calls: list[JsonValue] = [
        {
            "id": "call-exact-7",
            "type": "function",
            "function": {"name": "beta", "arguments": '{"text":"safe"}'},
        }
    ]
    with rollout_server([rollout_response(tool_calls=calls)]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint, identity=rollout_identity(), seed=9
        )

        # When: tools are bound and invoked through LangChain.
        result = model.bind_tools([alpha, beta], tool_choice="auto").invoke("go")

    # Then: order/schema and the provider call ID are unchanged.
    payload = CapturedToolPayload.model_validate_json(
        json.dumps(RolloutFakeHandler.captured_requests[0])
    )
    assert [item.function.name for item in payload.tools] == ["alpha", "beta"]
    assert '"integer"' in json.dumps(payload.tools[0].function.parameters)
    assert result.tool_calls == [
        {
            "name": "beta",
            "args": {"text": "safe"},
            "id": "call-exact-7",
            "type": "tool_call",
        }
    ]


@pytest.mark.parametrize(
    "mutation",
    [
        {"prompt_token_ids": None},
        {"choices": []},
    ],
)
def test_adapter_fails_closed_on_partial_native_response(
    mutation: dict[str, JsonValue],
) -> None:
    # Given: HTTP 200 with one mandatory native field omitted.
    response = rollout_response()
    response.update(mutation)
    with rollout_server([response]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint, identity=rollout_identity(), seed=1
        )

        # When/Then: rejection occurs without fallback tokenization.
        with pytest.raises(AdapterProtocolError):
            _ = model.invoke("hello")


class CapturedToolPayload(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    tools: tuple[OpenAITool, ...]


class CapturedResponseMetadata(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    secllm_token_provenance: ExactTokenMetadata


class CapturedMessage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", strict=True)
    response_metadata: CapturedResponseMetadata


@pytest.mark.parametrize(
    ("model_id", "profile", "expected_temperature", "expected_presence"),
    [
        ("Qwen/Qwen3.8-27B", "train_explore_qwen38", 1.0, 0.0),
        ("Qwen/Qwen3.5-9B", "production_sampling", 0.7, 1.5),
        ("Qwen/Qwen3.8-27B", "production_shadow", 0.7, 1.5),
    ],
)
def test_named_profiles_resolve_for_both_model_families(
    model_id: Literal["Qwen/Qwen3.5-9B", "Qwen/Qwen3.8-27B"],
    profile: Literal[
        "train_explore_qwen35",
        "train_explore_qwen38",
        "production_sampling",
        "production_shadow",
    ],
    expected_temperature: float,
    expected_presence: float,
) -> None:
    # Given: every non-qwen35-train named profile required by evaluation.
    identity = rollout_identity(model_id, profile)
    with rollout_server([rollout_response(identity=identity)]) as endpoint:
        model = SamplingVllmChatModel(
            endpoint=endpoint,
            identity=identity,
            seed=41,
        )

        # When: the canonical payload crosses the behavioral HTTP boundary.
        _ = model.invoke((HumanMessage("safe"),))
    payload = RolloutFakeHandler.captured_requests[0]

    # Then: family-specific and production knobs are resolved from the profiles.
    assert payload["temperature"] == expected_temperature
    assert payload["presence_penalty"] == expected_presence
