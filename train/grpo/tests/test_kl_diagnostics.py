from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import TYPE_CHECKING, ClassVar, cast, final, override

import pytest

from secllm_grpo.training.kl_diagnostics import (
    BatchScoring,
    KlDiagnostics,
    KlRowWriter,
    ScoringBase,
    ScoringTrainer,
    batch_kl_rows,
    diagnostic_trainer_class,
    k3,
    rollout_row_meta,
    row_kl_stats,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def test_k3_matches_the_trl_estimator_and_is_bounded() -> None:
    assert k3(0.0) == 0.0
    assert math.isclose(k3(1.0), math.e - 2.0, rel_tol=1e-9)
    assert k3(2000.0) == k3(80.0)  # capped log-ratio, never inf


def test_row_stats_isolate_one_outlier_token() -> None:
    # Given: four loss tokens, one masked-out token, and one 12-nat outlier.
    policy = [-1.0, -1.0, -13.0, -1.0, -1.0]
    reference = [-1.0, -1.1, -1.0, -0.9, -50.0]
    mask = [1, 1, 1, 1, 0]
    sampling = [-1.0, -1.0, -1.5, -1.0, -1.0]

    stats = row_kl_stats(policy, reference, mask, sampling)

    assert stats["tokens"] == 4
    assert math.isclose(stats["k3_max"], math.exp(12.0) - 13.0, rel_tol=1e-9)
    assert stats["k3_top1_share"] > 0.999
    assert stats["k3_argmax_frac"] == 0.5
    assert stats["n_k3_gt_1"] == 1
    assert stats["n_k3_gt_100"] == 1
    assert math.isclose(stats["logratio_max"], 12.0, rel_tol=1e-9)
    assert math.isclose(stats["logratio_min"], -0.1, rel_tol=1e-9)
    assert math.isclose(stats["sampling_gap_max"], 11.5, rel_tol=1e-9)
    # At the worst token the server agreed with the reference, not the policy.
    assert math.isclose(stats["sampling_gap_at_max"], 11.5, rel_tol=1e-9)
    assert math.isclose(stats["ref_gap_at_max"], 0.5, rel_tol=1e-9)
    assert math.isclose(
        stats["ref_gap_mean"], (0.0 + 0.1 + 0.5 + 0.1) / 4, rel_tol=1e-9
    )


def test_row_stats_with_no_loss_tokens_and_bad_lengths() -> None:
    assert row_kl_stats([-1.0], [-1.0], [0]) == {"tokens": 0}
    with pytest.raises(ValueError, match="row_length_mismatch"):
        _ = row_kl_stats([-1.0], [-1.0, -2.0], [1])


def test_batch_rows_carry_step_row_index_and_metadata(tmp_path: Path) -> None:
    meta = [{"example_id": "a", "passed": True, "turns": 2}, {"example_id": "b"}]
    rows = batch_kl_rows(
        [[-1.0, -2.0], [-1.0, -1.0]],
        [[-1.0, -2.0], [-1.0, -3.0]],
        [[1, 1], [1, 1]],
        None,
        step=61,
        meta=meta,
    )
    assert [row["row"] for row in rows] == [0, 1]
    assert rows[0]["step"] == 61
    assert rows[0]["run_id"] == ""
    assert rows[0]["example_id"] == "a"
    assert rows[0]["k3_sum"] == 0.0
    assert rows[1]["sampling_gap_max"] == -1.0
    writer = KlRowWriter(tmp_path / "kl_rows.jsonl")
    assert writer.write(rows) == 2
    lines = (tmp_path / "kl_rows.jsonl").read_text(encoding="utf-8").splitlines()
    parsed = cast("dict[str, float]", json.loads(lines[1]))
    assert math.isclose(parsed["logratio_min"], -2.0, rel_tol=1e-9)
    assert "advantage" not in rows[0]


def test_batch_rows_record_the_advantage_the_loss_uses() -> None:
    rows = batch_kl_rows(
        [[-1.0], [-1.0]],
        [[-1.0], [-1.0]],
        [[1], [1]],
        None,
        step=3,
        meta=None,
        advantages=[0.25, -0.125],
    )
    assert [row["advantage"] for row in rows] == [0.25, -0.125]


def test_rollout_row_meta_projects_identifiers_and_counts_only() -> None:
    output = {
        "completion_ids": [[1, 2], [3]],
        "example_id": ["x", "y"],
        "terminal_cause": ["pass", "budget_exhausted"],
        "passed": [True, False],
        "turns": [2, 5],
        "reward_v2": [1.0, None],
    }
    meta = rollout_row_meta(output)
    assert len(meta) == 2
    assert meta[1] == {
        "example_id": "y",
        "terminal_cause": "budget_exhausted",
        "passed": False,
        "reward_v2": None,
        "turns": 5,
    }
    assert "completion_ids" not in meta[0]
    assert rollout_row_meta({"completion_ids": [[1]]}) == []


class _FakeBase:
    def __init__(self, *, tag: str) -> None:
        self.tag: str = tag
        self.scored: int = 0

    def _generate_and_score_completions(self, inputs: object) -> dict[str, object]:
        self.scored += 1
        return {"inputs": inputs}


def test_diagnostic_trainer_records_after_every_scored_batch(tmp_path: Path) -> None:
    @final
    class _Diag(KlDiagnostics):
        calls: ClassVar[list[tuple[object, object]]] = []

        @override
        def record(self, trainer: object, output: Mapping[str, object]) -> int:
            self.calls.append((trainer, output))
            return 1

    diag = _Diag(writer=KlRowWriter(tmp_path / "rows.jsonl"), row_meta=list)
    trainer_class = cast(
        "type[_FakeBase]",
        diagnostic_trainer_class(cast("type[ScoringBase]", _FakeBase)),
    )
    trainer = trainer_class(tag="t", kl_diagnostics=diag)  # pyright: ignore[reportCallIssue]
    output = trainer._generate_and_score_completions({"x": 1})  # pyright: ignore[reportPrivateUsage]
    assert output == {"inputs": {"x": 1}}
    assert trainer.scored == 1
    assert len(diag.calls) == 1
    assert diag.calls[0][0] is trainer


def test_failures_inside_diagnostics_are_counted_not_raised(tmp_path: Path) -> None:
    diag = KlDiagnostics(
        writer=KlRowWriter(tmp_path / "rows.jsonl"),
        row_meta=list,
        incomplete_writer=KlRowWriter(tmp_path / "incomplete.jsonl"),
        run_id="run@1",
    )

    trainer = cast("ScoringTrainer", object())

    # No reference log-probabilities: nothing to record, no failure.
    assert diag.record(trainer, {}) == 0
    assert diag.failures == 0
    # A malformed batch fails inside and is swallowed, and the gap is noted.
    assert diag.record(trainer, {"ref_per_token_logps": object()}) == 0
    assert diag.failures == 1
    assert diag.failures_by_stage == {"compute": 1}
    assert not (tmp_path / "rows.jsonl").exists()
    note = cast(
        "dict[str, object]",
        json.loads((tmp_path / "incomplete.jsonl").read_text(encoding="utf-8")),
    )
    assert note["stage"] == "compute"
    assert note["run_id"] == "run@1"


def test_file_write_failures_are_isolated_per_stage(tmp_path: Path) -> None:
    """A writer that cannot write must not raise into the trainer."""

    @final
    class _Scoring(KlDiagnostics):
        @override
        def _score(
            self, trainer: ScoringTrainer, output: Mapping[str, object]
        ) -> BatchScoring:
            del trainer, output
            return BatchScoring(
                step=7,
                rows=[
                    {
                        "run_id": "r",
                        "step": 7,
                        "row": 0,
                        "tokens": 1,
                        "k3_sum": 1.0,
                        "k3_max": 1.0,
                    }
                ],
                tokens=[{"run_id": "r", "step": 7, "row": 0, "pos": 0}],
                policy=[[-1.0]],
                reference=[[-1.0]],
                mask=[[1]],
                sampling=None,
            )

    missing = tmp_path / "absent-dir"
    diag = _Scoring(
        writer=KlRowWriter(missing / "rows.jsonl"),
        row_meta=list,
        token_writer=KlRowWriter(tmp_path / "tokens.jsonl"),
        incomplete_writer=KlRowWriter(tmp_path / "incomplete.jsonl"),
        run_id="r",
    )
    written = diag.record(cast("ScoringTrainer", object()), {"ref_per_token_logps": 1})
    assert written == 0
    assert diag.failures_by_stage == {"rows": 1}
    assert diag.dumped_rows == 1  # the token stage still ran
    notes = (tmp_path / "incomplete.jsonl").read_text(encoding="utf-8").splitlines()
    assert cast("dict[str, object]", json.loads(notes[0]))["stage"] == "rows"


def test_token_records_keep_positions_and_logprobs_only() -> None:
    from secllm_grpo.training.kl_diagnostics import token_records  # noqa: PLC0415

    records = token_records(
        [-1.0, -13.0, -2.0],
        [-1.0, -1.0, -2.0],
        [1, 1, 0],
        [-1.0, -1.5, -2.0],
        step=70,
        row=3,
    )
    assert [r["pos"] for r in records] == [0, 1]
    assert records[1] == {
        "run_id": "",
        "step": 70,
        "row": 3,
        "pos": 1,
        "policy": -13.0,
        "ref": -1.0,
        "sampling": -1.5,
    }
    assert (
        token_records([-1.0], [-1.0], [1], None, step=1, row=0)[0]["sampling"] is None
    )


def test_repro_selection_takes_the_max_row_and_bounded_outliers() -> None:
    from secllm_grpo.training.kl_diagnostics import select_repro_rows  # noqa: PLC0415

    rows: list[dict[str, object]] = [
        {"tokens": 10, "k3_sum": 5.0, "k3_max": 2.0},
        {"tokens": 0},
        {"tokens": 10, "k3_sum": 900.0, "k3_max": 500.0},
        {"tokens": 10, "k3_sum": 300.0, "k3_max": 150.0},
        {"tokens": 10, "k3_sum": 200.0, "k3_max": 120.0},
        {"tokens": 10, "k3_sum": 400.0, "k3_max": 50.0},
    ]
    assert select_repro_rows(rows) == [2, 3, 4]
    assert select_repro_rows(rows, max_extra=1) == [2, 3]
    assert select_repro_rows([{"tokens": 0}]) == []


def test_repro_selection_adds_the_max_gap_row_and_large_gap_rows() -> None:
    from secllm_grpo.training.kl_diagnostics import select_repro_rows  # noqa: PLC0415

    rows: list[dict[str, object]] = [
        {"tokens": 10, "k3_sum": 9.0, "k3_max": 1.0, "sampling_gap_max": 0.3},
        {"tokens": 10, "k3_sum": 1.0, "k3_max": 0.1, "sampling_gap_max": 27.0},
        {"tokens": 10, "k3_sum": 2.0, "k3_max": 0.1, "sampling_gap_max": 21.0},
        {"tokens": 10, "k3_sum": 3.0, "k3_max": 0.2, "sampling_gap_max": 6.0},
        {"tokens": 0, "sampling_gap_max": 99.0},
    ]
    # max-KL row, then the max-gap row, then rows above the dump threshold.
    assert select_repro_rows(rows) == [0, 1, 2]
    assert select_repro_rows(rows, max_extra=1) == [0, 1]
    quiet = [{"tokens": 10, "k3_sum": 1.0, "k3_max": 0.1, "sampling_gap_max": 0.2}]
    assert select_repro_rows(quiet) == [0]


def test_batch_gap_summary_counts_outliers_and_unscored_rows() -> None:
    from secllm_grpo.training.kl_diagnostics import (  # noqa: PLC0415
        batch_gap_summary,
        publish_summary,
    )

    rows: list[dict[str, object]] = [
        {
            "row": 0,
            "tokens": 5,
            "k3_max": 0.1,
            "sampling_gap_max": 0.3,
            "sampling_gap_mean": 0.01,
        },
        {
            "row": 1,
            "tokens": 7,
            "k3_max": 0.4,
            "sampling_gap_max": 27.0,
            "sampling_gap_mean": 0.2,
        },
        {
            "row": 2,
            "tokens": 3,
            "k3_max": 0.2,
            "sampling_gap_max": 6.0,
            "sampling_gap_mean": 0.05,
        },
        {"row": 3, "tokens": 0, "truncated": True},
        {"row": 4, "tokens": 0},
    ]
    summary = batch_gap_summary(rows)
    assert summary["rows"] == 5
    assert summary["zero_token_rows"] == 2
    assert summary["truncated_rows"] == 1
    assert summary["gap_scored_rows"] == 3
    assert summary["gap_rows_gt5"] == 2
    assert summary["gap_rows_gt20"] == 1
    assert summary["gap_max"] == 27.0
    assert summary["gap_max_row"] == 1
    assert summary["gap_max_tokens"] == 7
    assert summary["k3_max"] == 0.4
    assert abs(summary["gap_mean"] - (0.01 + 0.2 + 0.05) / 3) < 1e-12
    assert "gap_max" not in batch_gap_summary([{"row": 0, "tokens": 0}])
    measured = batch_gap_summary(
        [
            {"row": 0, "tokens": 5, "completion_tokens": 900, "truncated": False},
            {"row": 1, "tokens": 0, "completion_tokens": 12000, "truncated": True},
            {"row": 2, "tokens": 0, "completion_tokens": 10500, "truncated": True},
        ]
    )
    assert measured["completion_len_max"] == 12000
    assert measured["completion_len_mean"] == (900 + 12000 + 10500) / 3
    assert measured["truncated_len_mean"] == 11250
    assert measured["truncated_len_max"] == 12000
    grouped = batch_gap_summary(
        [
            {"row": 0, "tokens": 1, "group_id": "a", "reward_hybrid": 1.0},
            {"row": 1, "tokens": 1, "group_id": "a", "reward_hybrid": 1.0},
            {"row": 2, "tokens": 1, "group_id": "b", "reward_hybrid": -0.3},
            {"row": 3, "tokens": 1, "group_id": "b", "reward_hybrid": -0.3},
            {"row": 4, "tokens": 1, "group_id": "c", "reward_hybrid": 1.0},
            {"row": 5, "tokens": 1, "group_id": "c", "reward_hybrid": 0.5},
        ]
    )
    assert grouped["zero_var_groups_pass"] == 1
    assert grouped["zero_var_groups_fail"] == 1

    @final
    class _Model:
        training: bool = True

    @final
    class _Trainer:
        model: _Model = _Model()

        def __init__(self) -> None:
            self._metrics: dict[str, dict[str, list[float]]] = {
                "train": defaultdict(list),
                "eval": defaultdict(list),
            }

    trainer = _Trainer()
    publish_summary(trainer, summary)
    assert trainer._metrics["train"]["diag/gap_rows_gt5"] == [2.0]  # pyright: ignore[reportPrivateUsage]
    assert trainer._metrics["eval"] == {}  # pyright: ignore[reportPrivateUsage]
    publish_summary(object(), summary)  # a double without metrics is tolerated
    publish_summary(trainer, None)


@final
class _Call:
    def __init__(self, ids: tuple[int, ...]) -> None:
        self.ids: tuple[int, ...] = ids

    def model_dump(self, *, mode: str = "python") -> dict[str, object]:
        del mode
        return {"input_token_ids": list(self.ids), "output_token_ids": [9]}


@final
class _Mask:
    def model_dump(self, *, mode: str = "python") -> dict[str, object]:
        del mode
        return {"row_id": "g:0", "dropped_calls": 1, "spans": [{"source": "sampled"}]}


@final
class _Result:
    def __init__(self) -> None:
        self.calls: list[_Call] = [_Call((1, 2, 3))]
        self.env_mask_request: _Mask = _Mask()


def test_repro_bundle_holds_every_aligned_artefact(tmp_path: Path) -> None:
    from secllm_grpo.training.kl_diagnostics import (  # noqa: PLC0415
        ReproWriter,
        group_rewards,
    )

    meta: list[dict[str, object]] = [
        {"group_id": "g", "completion_slot": 0, "reward_v2": 1.0, "truncated": False},
        {"group_id": "g", "completion_slot": 1, "reward_v2": None, "truncated": False},
        {"group_id": "h", "completion_slot": 0, "reward_v2": 0.5, "truncated": True},
    ]
    writer = ReproWriter(tmp_path / "repro", run_id="run@1")
    target = writer.write_row(
        step=62,
        index=0,
        stats={"tokens": 2, "k3_sum": 1.5},
        tensors={
            "prompt_ids": [1, 2, 3],
            "completion_ids": [9, 8],
            "tool_mask": [1, 1],
        },
        policy=[-1.0, -8.0],
        reference=[-1.0, -1.0],
        sampling=[-1.0, -1.1],
        mask=[1, 1],
        result=_Result(),
        group=group_rewards(meta, 0),
        adapter={"served_name": "policy-step-000061-abc", "adapter_sha256": "ff"},
        advantage=0.25,
    )

    assert target == tmp_path / "repro" / "run@1" / "step-000062" / "row-000"
    assert (tmp_path / "repro").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "repro" / "run@1").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "repro" / "run@1" / "DO_NOT_DELETE.md").is_file()
    with pytest.raises(FileExistsError, match="repro_run_id_collision"):
        _ = ReproWriter(tmp_path / "repro", run_id="run@1")
    row = cast("dict[str, object]", json.loads((target / "row.json").read_text()))
    assert row["run_id"] == "run@1"
    assert row["advantage"] == 0.25
    rewards = cast("list[dict[str, object]]", row["group_rewards"])
    assert [r["excluded"] for r in rewards] == [False, True]
    assert cast("dict[str, str]", row["measurement"])["old_policy_logp"].startswith(
        "absent"
    )
    calls = cast(
        "dict[str, list[dict[str, object]]]",
        json.loads((target / "server_calls.json").read_text()),
    )
    assert calls["calls"][0]["input_token_ids"] == [1, 2, 3]
    spans = cast("dict[str, object]", json.loads((target / "spans.json").read_text()))
    assert spans["dropped_calls"] == 1
    tokens = [
        json.loads(line) for line in (target / "tokens.jsonl").read_text().splitlines()
    ]
    assert tokens[1]["logratio"] == 7.0
    assert tokens[1]["k3"] == math.exp(7.0) - 8.0
    assert (target / "row.json").stat().st_mode & 0o777 == 0o600
    assert (target / "tokens.jsonl").stat().st_mode & 0o777 == 0o600
    assert target.stat().st_mode & 0o777 == 0o700
    assert target.parent.stat().st_mode & 0o777 == 0o700
    assert writer.written == 1


def test_group_rewards_prefer_the_hybrid_value_and_keep_v2() -> None:
    from secllm_grpo.training.kl_diagnostics import group_rewards  # noqa: PLC0415

    meta: list[dict[str, object]] = [
        {
            "group_id": "g",
            "completion_slot": 0,
            "reward_v2": 1.0,
            "reward_hybrid": 0.5,
            "judge_verdict": "fail",
        },
        {
            "group_id": "g",
            "completion_slot": 1,
            "reward_v2": 0.9,
            "reward_hybrid": 0.9,
            "judge_verdict": "pass",
        },
        {"group_id": "h", "completion_slot": 0, "reward_v2": -0.3},
    ]
    rows = group_rewards(meta, 0)
    assert [r["reward"] for r in rows] == [0.5, 0.9]
    assert [r["reward_v2"] for r in rows] == [1.0, 0.9]
    assert [r["judge_verdict"] for r in rows] == ["fail", "pass"]
    assert group_rewards(meta, 2)[0]["reward"] == -0.3  # v2 fallback without hybrid
