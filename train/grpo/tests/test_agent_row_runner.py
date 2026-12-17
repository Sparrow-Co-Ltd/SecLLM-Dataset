from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from secllm_grpo.masking.env_mask import build_env_mask
from secllm_grpo.rewards.rewards import RewardInput, TerminalCause, reward_v2
from secllm_grpo.rollout.agent_row_runner import (
    AgentRowError,
    AgentRowRunner,
    AgentRunnerConfig,
)
from secllm_grpo.rollout.rollout import (
    GroupedRollout,
    RolloutBatchError,
    verify_group_prompts,
)
from secllm_grpo.rollout.rollout_execution import RowExecution, RowRuntime
from secllm_grpo.rollout.rollout_grouping import PromptGroup, RowIndex
from tests.agent_row_fixtures import (
    REQUEST_LINE,
    patch_verifier,
    prompt_row,
    retry_calls,
    rollout_calls,
    trainer_view,
)
from tests.fake_harness import FAKE_HARNESS
from tests.test_chat_model import (
    CANNED_OUTPUT_IDS,
    FIRST_PROMPT_IDS,
    RERENDERED_OUTPUT_IDS,
    chained_prompt_ids,
    rollout_identity,
    rollout_response,
    rollout_server,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from secllm_grpo.rollout.rollout_schema import RolloutPromptRow


def _run(
    tmp_path: Path,
    responses: list[dict[str, JsonValue]],
    *,
    row: RolloutPromptRow | None = None,
) -> RowExecution:
    used = row or prompt_row()
    with rollout_server(responses) as endpoint:
        runner = AgentRowRunner(
            AgentRunnerConfig(
                endpoint=endpoint,
                identity=rollout_identity(),
                wall_clock_seconds=30.0,
                requests={used.example_id: REQUEST_LINE},
            )
        )
        prepared = runner.prepare(PromptGroup(used.group_id, ((RowIndex(0), used),)))
        runtime = RowRuntime(tmp_path / "row", 7, 30.0)
        runtime.workspace.mkdir(parents=True)
        return runner.run(prepared, used, runtime)


def test_real_agent_row_yields_aligned_assistant_only_mask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a read/edit/submit agent run against the exact-token adapter.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [rollout_response(tool_calls=item) for item in rollout_calls()]

    # When: one completion row is executed through the real runner.
    execution = _run(tmp_path, responses)
    result = execution.result

    # Then: lengths align and only assistant tokens are learnable.
    assert len(result.completion_ids) == len(result.sampling_per_token_logps)
    assert len(result.completion_ids) == len(result.env_mask)
    assert sum(result.env_mask) > 0
    assert set(result.env_mask) == {0, 1}
    assert result.terminal_cause is TerminalCause.PASS
    assert result.passed is True
    assert result.turns == 3
    assert execution.receipt.registered_results == 1


def test_environment_tokens_are_masked_zero_and_carry_zero_logprobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the same run, inspected span by span.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [rollout_response(tool_calls=item) for item in rollout_calls()]

    # When: the published mask request is rebuilt independently.
    result = _run(tmp_path, responses).result
    rebuilt = build_env_mask(result.env_mask_request)

    # Then: every non-assistant token is masked out with a zero logprob.
    assert rebuilt.env_mask == result.env_mask
    for span in result.env_mask_request.spans:
        if span.source == "assistant":
            assert span.logprob_source == "sampling"
        else:
            assert span.logprob_source == "none"
            assert set(span.logprobs) == {0.0}
    assert result.env_mask_request.spans[-1].eos_provenance == "model"


def test_verifier_rejection_is_counted_and_scored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a verifier that rejects the first submission.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=False)
    responses = [rollout_response(tool_calls=item) for item in retry_calls(3)]

    # When: the row runs to a non-pass terminal.
    result = _run(tmp_path, responses).result

    # Then: reward_v2 scores it without raising and the row stays learnable.
    reward = reward_v2(
        RewardInput(
            terminal_cause=result.terminal_cause,
            passed=result.passed,
            verifier_rejects=result.verifier_rejects,
            edit_errors=result.edit_errors,
            protocol_error=result.protocol_error,
            nudged=result.nudged,
            turns=result.turns,
        )
    )
    assert result.passed is False
    assert result.verifier_rejects >= 1
    assert reward is not None


def test_connection_failure_excludes_the_row_from_learning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a server that never answers a valid completion.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)

    # When: the row runs with no usable response.
    result = _run(tmp_path, []).result

    # Then: it is published as an excluded infrastructure row scoring None.
    assert result.env_mask_request.excluded is True
    assert result.internal_error_kind is None or result.protocol_error
    assert (
        reward_v2(
            RewardInput(
                terminal_cause=result.terminal_cause,
                passed=False,
                verifier_rejects=result.verifier_rejects,
                edit_errors=result.edit_errors,
                protocol_error=result.protocol_error,
                nudged=result.nudged,
                turns=result.turns,
            )
        )
        is None
    )


def test_unknown_example_is_rejected_before_any_generation(tmp_path: Path) -> None:
    # Given: a runner whose request table does not contain the row's example.
    runner = AgentRowRunner(
        AgentRunnerConfig(
            endpoint="http://127.0.0.1:9/v1/chat/completions",
            identity=rollout_identity(),
            wall_clock_seconds=5.0,
            requests={},
        )
    )
    row = prompt_row()

    # When/Then: preparation fails typed before a request is issued.
    with pytest.raises(AgentRowError):
        _ = runner.prepare(PromptGroup(row.group_id, ((RowIndex(0), row),)))
    del tmp_path


def test_grouped_rollout_publishes_two_real_rows_in_group_major_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one prompt group of two real agent completions.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    rows = [prompt_row(slot).model_dump_json() for slot in (0, 1)]
    responses = [
        rollout_response(tool_calls=item) for _ in range(2) for item in rollout_calls()
    ]

    # When: the real runner is driven through the published rollout boundary.
    with rollout_server(responses) as endpoint:
        runner = AgentRowRunner(
            AgentRunnerConfig(
                endpoint=endpoint,
                identity=rollout_identity(),
                wall_clock_seconds=30.0,
                requests={"example-A": REQUEST_LINE},
            )
        )
        rollout = GroupedRollout(runner, timeout_seconds=60.0)
        output = rollout(rows, trainer_view(2))

    # Then: exactly two rows are published with aligned masks and no expansion.
    assert len(output["completion_ids"]) == 2
    assert len(output["logprobs"]) == 2
    assert [len(mask) for mask in output["env_mask"]] == [
        len(ids) for ids in output["completion_ids"]
    ]
    assert output["completion_slot"] == [0, 1]
    assert output["passed"] == [True, True]
    assert len(set(output["trajectory_checksum"])) == 2


def test_row_reproduces_exactly_the_sequence_the_server_scored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a three-call run against a server that re-renders history per call.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [rollout_response(tool_calls=item) for item in rollout_calls()]

    # When: the row is projected onto prompt and completion tokens.
    result = _run(tmp_path, responses).result
    spans = result.env_mask_request.spans

    # Then: the prompt is the first served prompt and the completion is exactly what
    # the last call was scored on, so environment glue comes from the server, not
    # from any local tokenizer.
    assert result.prompt_ids == FIRST_PROMPT_IDS
    history: list[JsonValue] = [{"role": "assistant"}, {"role": "assistant"}]
    last_prompt = chained_prompt_ids({"messages": history})
    glue = tuple(
        token
        for token in last_prompt[len(FIRST_PROMPT_IDS) :]
        if isinstance(token, int)
    )
    expected = glue + CANNED_OUTPUT_IDS
    assert result.completion_ids == expected
    assert [span.source for span in spans] == [
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [span.token_ids for span in spans if span.source == "tool"] == [
        (700, 701),
        (701, 701),
    ]
    assert spans[-1].eos_provenance == "model"
    assert result.emitted_eos_token_id == 248046
    # Every server call is kept verbatim for offline reproduction.
    assert len(result.calls) == 3
    assert result.calls[0].input_token_ids == FIRST_PROMPT_IDS
    assert result.calls[-1].input_token_ids == tuple(
        token for token in last_prompt if isinstance(token, int)
    )
    assert all(call.output_token_ids == CANNED_OUTPUT_IDS for call in result.calls)
    assert len(result.calls[0].output_logprobs) == len(CANNED_OUTPUT_IDS)


def test_rerendered_turn_becomes_environment_and_later_turns_stay_exact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a server that re-tokenised the first sampled turn while rendering
    # the second prompt (same text, different token boundary).
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [rollout_response(tool_calls=item) for item in rollout_calls()]
    row = prompt_row()
    with rollout_server(responses, drift_turns=frozenset({0})) as endpoint:
        runner = AgentRowRunner(
            AgentRunnerConfig(
                endpoint=endpoint,
                identity=rollout_identity(),
                wall_clock_seconds=30.0,
                requests={row.example_id: REQUEST_LINE},
            )
        )
        prepared = runner.prepare(PromptGroup(row.group_id, ((RowIndex(0), row),)))
        runtime = RowRuntime(tmp_path / "row", 7, 30.0)
        runtime.workspace.mkdir(parents=True)

        # When: the row is projected.
        result = runner.run(prepared, row, runtime).result

    # Then: the drifted turn is environment, the rest is sampled and learnable, and
    # the whole completion is still exactly what the server scored last.
    spans = result.env_mask_request.spans
    assert [span.source for span in spans] == [
        "assistant_rerendered",
        "assistant",
        "tool",
        "assistant",
    ]
    assert spans[0].token_ids == (*RERENDERED_OUTPUT_IDS, 700, 701)
    assert sum(result.env_mask) == 2 * len(CANNED_OUTPUT_IDS)
    history: list[JsonValue] = [{"role": "assistant"}, {"role": "assistant"}]
    last_prompt = chained_prompt_ids({"messages": history}, drift_turns=frozenset({0}))
    served = tuple(token for token in last_prompt if isinstance(token, int))
    assert result.prompt_ids + result.completion_ids == served + CANNED_OUTPUT_IDS


def test_rerendered_history_keeps_only_the_exact_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a server whose second prompt no longer starts with the first (the
    # chat template re-rendered earlier turns, as it does after a nudge).
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [rollout_response(tool_calls=item) for item in rollout_calls()]
    row = prompt_row()
    with rollout_server(responses, break_prefix=True) as endpoint:
        runner = AgentRowRunner(
            AgentRunnerConfig(
                endpoint=endpoint,
                identity=rollout_identity(),
                wall_clock_seconds=30.0,
                requests={row.example_id: REQUEST_LINE},
            )
        )
        prepared = runner.prepare(PromptGroup(row.group_id, ((RowIndex(0), row),)))
        runtime = RowRuntime(tmp_path / "row", 7, 30.0)
        runtime.workspace.mkdir(parents=True)

        # When: the row is projected.
        result = runner.run(prepared, row, runtime).result

    # Then: only the first call survives, exactly as served, and the drop is counted
    # while the trajectory-level outcome is untouched.
    assert result.prompt_ids == FIRST_PROMPT_IDS
    assert result.completion_ids == CANNED_OUTPUT_IDS
    assert [span.source for span in result.env_mask_request.spans] == ["assistant"]
    assert result.env_mask_request.dropped_calls == 2
    assert result.passed is True
    assert result.turns == 3


def test_group_rows_served_different_prompts_are_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: two learnable rows of one group whose served prompts differ.
    patch_verifier(monkeypatch, FAKE_HARNESS, passed=True)
    responses = [rollout_response(tool_calls=item) for item in rollout_calls()]
    first = _run(tmp_path, responses).result
    second = first.model_copy(update={"prompt_ids": (10, 12)})
    rows = ((RowIndex(0), prompt_row(0)), (RowIndex(1), prompt_row(1)))

    # When / Then: publication refuses the group.
    with pytest.raises(RolloutBatchError, match="prompt_ids_group_mismatch"):
        verify_group_prompts(rows, (first, second))
