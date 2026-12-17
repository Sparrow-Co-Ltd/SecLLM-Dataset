"""Bounded HTTP transport for exact rollout requests.

A request is sent once by default. When ``max_attempts`` is above one, a
transport failure (timeout or network error, i.e. no response was consumed)
is retried after a short pause; HTTP error statuses and malformed responses
are never retried because the server did answer.
"""

from __future__ import annotations

import socket
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx2

from secllm_grpo.chat.chat_protocol import (
    AdapterProtocolError,
    RolloutIdentity,
    WireResponse,
    reject_adapter,
)

if TYPE_CHECKING:
    from pydantic import JsonValue


@dataclass(frozen=True, slots=True)
class RolloutHttpRequest:
    endpoint: str
    identity: RolloutIdentity
    connect_timeout_seconds: float
    read_timeout_seconds: float
    # 1 = send exactly once (the default); n > 1 = retry transport failures.
    max_attempts: int = 1


# Pause before the second, third, ... attempt (seconds).
_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (2.0, 5.0, 10.0)


def post_rollout(
    request: RolloutHttpRequest,
    payload: dict[str, JsonValue],
) -> WireResponse:
    limits = httpx2.Limits(
        max_connections=50,
        max_keepalive_connections=20,
        keepalive_expiry=5.0,
    )
    timeout = httpx2.Timeout(
        connect=request.connect_timeout_seconds,
        read=request.read_timeout_seconds,
        write=10.0,
        pool=10.0,
    )
    transport = httpx2.HTTPTransport(
        http2=True,
        retries=0,
        limits=limits,
        socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)],
    )
    attempts = max(1, request.max_attempts)
    response: httpx2.Response | None = None
    for attempt in range(attempts):
        try:
            with httpx2.Client(
                transport=transport,
                timeout=timeout,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                response = client.post(request.endpoint, json=payload)
            break
        except (httpx2.TimeoutException, httpx2.NetworkError) as error:
            if attempt + 1 >= attempts:
                code = "transport_failure"
                raise AdapterProtocolError(code) from error
            time.sleep(
                _RETRY_BACKOFF_SECONDS[min(attempt, len(_RETRY_BACKOFF_SECONDS) - 1)]
            )
    if response is None:  # pragma: no cover - loop always breaks or raises
        code = "transport_failure"
        raise AdapterProtocolError(code)
    if not response.is_success:
        reject_adapter("http_status_failure")
    try:
        parsed = WireResponse.model_validate_json(response.content)
    except ValueError as error:
        code = "response_schema_invalid"
        raise AdapterProtocolError(code) from error
    if parsed.model != request.identity.requested_model:
        reject_adapter("response_model_stale")
    _verify_token_agreement(parsed)
    return parsed


def _verify_token_agreement(parsed: WireResponse) -> None:
    """Reject any disagreement between the two token channels the server returns.

    vLLM reports generated tokens twice: as choice.token_ids and as the logprobs
    content. They must be identical, and both must match the reported completion
    length; otherwise the exact-token contract is not met.
    """
    choice = parsed.choices[0]
    try:
        scored = tuple(token.native_id() for token in choice.logprobs.content)
    except ValueError as error:
        code = "token_id_format_invalid"
        raise AdapterProtocolError(code) from error
    if scored != choice.token_ids:
        reject_adapter("token_channel_disagreement")
    if len(scored) != parsed.usage.completion_tokens:
        reject_adapter("token_count_shifted")
