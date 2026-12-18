"""Per-row KL diagnostics for the live GRPO run, numbers only.

The fused Liger GRPO loss never materialises the per-token KL, so the step
metric ``kl`` cannot say whether a spike is one token, one row, or the whole
batch. This module recomputes the policy's per-token log-probabilities once per
generation batch (no grad, the same routine TRL uses for its reference pass),
forms the k3 estimator per token against the reference log-probabilities TRL
already computed, and appends one numeric summary per row, joined with the
rollout's row metadata. It never touches the loss, and any failure inside it is
reported once and swallowed so a diagnostic can never stop training.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, cast, final, override

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

ROWS_FILE: Final = "kl_rows.jsonl"
TOKENS_FILE: Final = "kl_tokens.jsonl"
REPRO_DIR: Final = "repro"
REPRO_EXTRA_ROWS: Final = 4
TOKEN_DUMP_K3: Final = 100.0
# Server-vs-policy log-probability gap (nats, one token) that marks a row as an
# inference/training mismatch outlier; counted per step and dumped when large.
GAP_OUTLIER: Final = 5.0
GAP_DUMP: Final = 20.0
METRIC_PREFIX: Final = "diag/"
_LOG_RATIO_CAP: Final = 80.0
_K3_LARGE: Final = 1.0
_K3_HUGE: Final = 100.0
_logger = logging.getLogger(__name__)


def k3(log_ratio: float) -> float:
    """TRL's k3 estimator for one token: exp(r) - r - 1 with r = ref - policy."""
    bounded = min(log_ratio, _LOG_RATIO_CAP)
    return math.exp(bounded) - bounded - 1.0


def row_kl_stats(
    policy: Sequence[float],
    reference: Sequence[float],
    mask: Sequence[int],
    sampling: Sequence[float] | None = None,
) -> dict[str, float | int]:
    """Summarise one row's per-token k3 over its loss-masked tokens.

    ``sampling`` are the log-probabilities the rollout server reported for the
    same tokens; the gap to ``policy`` measures training/inference mismatch.
    """
    if not len(policy) == len(reference) == len(mask):
        detail = "row_length_mismatch"
        raise ValueError(detail)
    values: list[float] = []
    ratios: list[float] = []
    gaps: list[float] = []
    ref_gaps: list[float] = []
    gap_at: list[tuple[float, float]] = []
    for index, keep in enumerate(mask):
        if not keep:
            continue
        ratio = reference[index] - policy[index]
        ratios.append(ratio)
        values.append(k3(ratio))
        pair = (-1.0, -1.0)
        if sampling is not None and index < len(sampling):
            sampled = sampling[index]
            if math.isfinite(sampled):
                pair = (abs(policy[index] - sampled), abs(reference[index] - sampled))
                gaps.append(pair[0])
                ref_gaps.append(pair[1])
        gap_at.append(pair)
    tokens = len(values)
    if tokens == 0:
        return {"tokens": 0}
    total = sum(values)
    peak_index = max(range(tokens), key=values.__getitem__)
    return {
        "tokens": tokens,
        "k3_sum": total,
        "k3_mean": total / tokens,
        "k3_max": values[peak_index],
        "k3_top1_share": values[peak_index] / total if total > 0 else 0.0,
        "k3_argmax_frac": peak_index / tokens,
        "n_k3_gt_1": sum(value > _K3_LARGE for value in values),
        "n_k3_gt_100": sum(value > _K3_HUGE for value in values),
        "logratio_max": max(ratios),
        "logratio_min": min(ratios),
        "sampling_gap_max": max(gaps) if gaps else -1.0,
        "sampling_gap_mean": (sum(gaps) / len(gaps)) if gaps else -1.0,
        "ref_gap_mean": (sum(ref_gaps) / len(ref_gaps)) if ref_gaps else -1.0,
        "sampling_gap_at_max": gap_at[peak_index][0],
        "ref_gap_at_max": gap_at[peak_index][1],
    }


def token_records(  # noqa: PLR0913 - one row, every aligned per-token series
    policy: Sequence[float],
    reference: Sequence[float],
    mask: Sequence[int],
    sampling: Sequence[float] | None,
    *,
    step: int,
    row: int,
    run_id: str = "",
) -> list[dict[str, object]]:
    """Per-token log-probabilities of one row's loss tokens (positions, no ids)."""
    records: list[dict[str, object]] = []
    for index, keep in enumerate(mask):
        if not keep:
            continue
        sampled = (
            sampling[index]
            if sampling is not None and index < len(sampling)
            else math.nan
        )
        records.append(
            {
                "run_id": run_id,
                "step": step,
                "row": row,
                "pos": index,
                "policy": policy[index],
                "ref": reference[index],
                "sampling": sampled if math.isfinite(sampled) else None,
            }
        )
    return records


def batch_kl_rows(  # noqa: PLR0913 - one batch, every aligned per-row series
    policy: Sequence[Sequence[float]],
    reference: Sequence[Sequence[float]],
    mask: Sequence[Sequence[int]],
    sampling: Sequence[Sequence[float]] | None,
    *,
    step: int,
    meta: Sequence[Mapping[str, object]] | None,
    run_id: str = "",
    advantages: Sequence[float] | None = None,
) -> list[dict[str, object]]:
    """One numeric record per row of a generation batch.

    ``advantages`` are the ones the loss uses (after any difficulty weighting), so a
    row's training reward and weighting can be audited offline from its metadata.
    """
    if not len(policy) == len(reference) == len(mask):
        detail = "batch_length_mismatch"
        raise ValueError(detail)
    rows: list[dict[str, object]] = []
    for index in range(len(policy)):
        record: dict[str, object] = {"run_id": run_id, "step": step, "row": index}
        if meta is not None and index < len(meta):
            record.update({key: _scalar(value) for key, value in meta[index].items()})
        if advantages is not None and index < len(advantages):
            record["advantage"] = advantages[index]
        record.update(
            row_kl_stats(
                policy[index],
                reference[index],
                mask[index],
                None if sampling is None else sampling[index],
            )
        )
        rows.append(record)
    return rows


def _scalar(value: object) -> object:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


@final
class KlRowWriter:
    """Append numeric row records as JSON lines."""

    __slots__ = ("_path",)

    def __init__(self, path: Path) -> None:
        """Write to ``path``; the parent directory must exist."""
        self._path = path

    def write(self, rows: Sequence[Mapping[str, object]]) -> int:
        """Append every row and return how many were written."""
        with self._path.open("a", encoding="utf-8") as sink:
            for row in rows:
                _ = sink.write(json.dumps(row, allow_nan=False) + "\n")
        return len(rows)


class _TensorLike(Protocol):
    """The slice of ``torch.Tensor`` the diagnostics touch."""

    def size(self, dim: int) -> int: ...
    def float(self) -> _TensorLike: ...
    def long(self) -> _TensorLike: ...
    def cpu(self) -> _TensorLike: ...
    def tolist(self) -> object: ...
    def __mul__(self, other: _TensorLike) -> _TensorLike: ...
    def __getitem__(self, index: int) -> _TensorLike: ...


class _ModelLike(Protocol):
    @property
    def training(self) -> bool: ...
    def eval(self) -> object: ...
    def train(self, mode: bool = True) -> object: ...


class _TrainerArgs(Protocol):
    @property
    def per_device_train_batch_size(self) -> int: ...


class _TrainerState(Protocol):
    @property
    def global_step(self) -> int: ...


class ScoringTrainer(Protocol):
    """What the diagnostics need from a GRPOTrainer."""

    @property
    def model(self) -> object: ...
    @property
    def args(self) -> _TrainerArgs: ...
    @property
    def state(self) -> _TrainerState: ...
    def _get_per_token_logps_and_entropies(
        self,
        model: object,
        input_ids: object,
        attention_mask: object,
        logits_to_keep: int,
        batch_size: int | None = None,
    ) -> tuple[object, object, object]: ...


def _tensor(output: Mapping[str, object], key: str) -> _TensorLike:
    return cast("_TensorLike", output[key])


def policy_measurement(lora_dropout: float) -> dict[str, str]:
    """How each log-probability in the bundles was obtained, from actual settings."""
    dropout = (
        "the adapter has no dropout (lora_dropout=0.0), so train and eval mode agree"
        if lora_dropout == 0.0
        else f"the fused loss trains with lora_dropout={lora_dropout} active"
    )
    return {
        "policy_logp": (
            "diagnostic forward inside the trainer, before the optimizer update, "
            "torch.no_grad, model.eval(), bf16 weights, logits/temperature then "
            "fp32 log_softmax (TRL selective_log_softmax); a separate measurement "
            f"from the fused Liger loss; {dropout}"
        ),
        "reference_logp": (
            "TRL reference pass at generation time (same routine, adapters "
            "disabled, torch.no_grad, bf16 weights, fp32 log_softmax)"
        ),
        "server_logp": (
            "logprob returned by the vLLM rollout server with the sampled token"
        ),
        "old_policy_logp": (
            "absent: num_iterations=1 and use_vllm=False, so TRL uses "
            "per_token_logps.detach() and the importance ratio is identically 1"
        ),
    }


POLICY_MEASUREMENT: Final[dict[str, str]] = policy_measurement(0.0)


class _Dumpable(Protocol):
    def model_dump(self, *, mode: str = "python") -> dict[str, object]: ...


class _RawResultLike(Protocol):
    @property
    def calls(self) -> Sequence[_Dumpable]: ...
    @property
    def env_mask_request(self) -> _Dumpable: ...


def _gap_max(row: Mapping[str, object]) -> float:
    value = row.get("sampling_gap_max")
    return float(cast("float", value)) if isinstance(value, (int, float)) else -1.0


def _zero_variance_by_value(rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Zero-variance groups split by the reward every member shares.

    ``zero_var_groups_pass`` counts groups whose common reward is positive
    (all members passed and drew the same judge verdict), ``zero_var_groups_fail``
    those whose common reward is at most zero (every member failed alike).
    """
    groups: dict[object, list[float]] = {}
    for row in rows:
        reward = row.get("reward_hybrid")
        if "group_id" not in row or not isinstance(reward, (int, float)):
            continue
        groups.setdefault(row["group_id"], []).append(float(reward))
    if not groups:
        return {}
    positive = negative = 0
    for values in groups.values():
        if len(values) > 1 and max(values) - min(values) == 0.0:
            if values[0] > 0.0:
                positive += 1
            else:
                negative += 1
    return {
        "zero_var_groups_pass": float(positive),
        "zero_var_groups_fail": float(negative),
    }


def batch_gap_summary(rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Per-step numbers describing server-vs-policy mismatch across the batch.

    Counts rows whose largest single-token gap exceeds ``GAP_OUTLIER`` and
    ``GAP_DUMP``, the batch-wide maximum gap and the row holding it, the mean of
    per-row mean gaps, and how many rows carried no loss tokens (excluded, or
    truncated without a kept prefix) and therefore have no statistics.
    """
    scored = [
        row
        for row in rows
        if int(cast("int", row.get("tokens", 0))) > 0 and _gap_max(row) >= 0.0
    ]
    zero = sum(1 for row in rows if int(cast("int", row.get("tokens", 0))) == 0)
    truncated = sum(1 for row in rows if bool(row.get("truncated", False)))
    prefix = sum(1 for row in rows if bool(row.get("prefix_trained", False)))
    nudged = sum(1 for row in rows if bool(row.get("nudged", False)))
    summary: dict[str, float] = {
        "rows": float(len(rows)),
        "zero_token_rows": float(zero),
        "truncated_rows": float(truncated),
        "prefix_trained_rows": float(prefix),
        "nudged_rows": float(nudged),
        "gap_scored_rows": float(len(scored)),
        "gap_rows_gt5": float(sum(1 for row in scored if _gap_max(row) > GAP_OUTLIER)),
        "gap_rows_gt20": float(sum(1 for row in scored if _gap_max(row) > GAP_DUMP)),
    }
    lengths = [
        int(cast("int", row["completion_tokens"]))
        for row in rows
        if isinstance(row.get("completion_tokens"), int)
    ]
    if lengths:
        summary["completion_len_mean"] = sum(lengths) / len(lengths)
        summary["completion_len_max"] = float(max(lengths))
        cut = [
            int(cast("int", row["completion_tokens"]))
            for row in rows
            if bool(row.get("truncated", False))
            and isinstance(row.get("completion_tokens"), int)
        ]
        if cut:
            summary["truncated_len_mean"] = sum(cut) / len(cut)
            summary["truncated_len_max"] = float(max(cut))
    summary.update(_zero_variance_by_value(rows))
    if scored:
        peak = max(scored, key=_gap_max)
        means = [float(cast("float", row["sampling_gap_mean"])) for row in scored]
        summary["gap_max"] = _gap_max(peak)
        summary["gap_max_row"] = float(cast("int", peak.get("row", -1)))
        summary["gap_max_tokens"] = float(cast("int", peak.get("tokens", 0)))
        summary["gap_mean"] = sum(means) / len(means)
        summary["k3_max"] = max(float(cast("float", row["k3_max"])) for row in scored)
    return summary


def select_repro_rows(
    rows: Sequence[Mapping[str, object]], *, max_extra: int = REPRO_EXTRA_ROWS
) -> list[int]:
    """Rows worth a reproduction bundle, max-KL row first.

    After the batch's max-KL row come, within ``max_extra``, the row holding the
    batch's largest server-vs-policy token gap when that gap exceeds
    ``GAP_OUTLIER``, then rows with a token k3>100, then rows whose gap exceeds
    ``GAP_DUMP``; each ordered from the largest.
    """
    scored = [
        i for i, row in enumerate(rows) if int(cast("int", row.get("tokens", 0))) > 0
    ]
    if not scored:
        return []
    top = max(scored, key=lambda i: cast("float", rows[i]["k3_sum"]))
    chosen = [top]
    gap_top = max(scored, key=lambda i: _gap_max(rows[i]))
    if gap_top != top and _gap_max(rows[gap_top]) > GAP_OUTLIER:
        chosen.append(gap_top)
    k3_extra = sorted(
        (i for i in scored if cast("float", rows[i]["k3_max"]) > TOKEN_DUMP_K3),
        key=lambda i: -cast("float", rows[i]["k3_sum"]),
    )
    gap_extra = sorted(
        (i for i in scored if _gap_max(rows[i]) > GAP_DUMP),
        key=lambda i: -_gap_max(rows[i]),
    )
    for index in [*k3_extra, *gap_extra]:
        if index not in chosen:
            chosen.append(index)
    return chosen[: 1 + max_extra]


@final
class ReproWriter:
    """Persist everything needed to replay one row offline (token ids included).

    Files are local only and owner-readable; nothing here goes to W&B.
    """

    __slots__ = ("_root", "measurement", "run_id", "written")

    def __init__(
        self,
        root: Path,
        *,
        run_id: str,
        measurement: Mapping[str, str] | None = None,
    ) -> None:
        """Create ``root/<run_id>`` (mode 0700) for this run's reproduction bundles."""
        scoped = root / run_id
        if scoped.exists():
            detail = "repro_run_id_collision"
            raise FileExistsError(detail)
        scoped.mkdir(parents=True)
        root.chmod(0o700)
        scoped.chmod(0o700)
        note = " ".join(
            (
                f"Run {run_id}: reproduction bundles. They reference the served",
                "adapters under the run's adapter root by path and SHA-256;",
                "keep both.\n",
            )
        )
        _ = (scoped / "DO_NOT_DELETE.md").write_text(note, encoding="utf-8")
        self._root = scoped
        self.run_id = run_id
        self.measurement: dict[str, str] = dict(measurement or POLICY_MEASUREMENT)
        self.written = 0

    @property
    def root(self) -> Path:
        return self._root

    def write_row(  # noqa: PLR0913 - one bundle, every aligned artefact
        self,
        *,
        step: int,
        index: int,
        stats: Mapping[str, object],
        tensors: Mapping[str, object],
        policy: Sequence[float],
        reference: Sequence[float],
        sampling: Sequence[float] | None,
        mask: Sequence[int],
        result: _RawResultLike | None,
        group: Sequence[Mapping[str, object]],
        adapter: Mapping[str, object],
        advantage: float | None,
    ) -> Path:
        """Write one row bundle and return its directory."""
        target = self._root / f"step-{step:06d}" / f"row-{index:03d}"
        target.mkdir(parents=True, exist_ok=True)
        # Every directory below the run root is owner-only, like the root itself.
        target.parent.chmod(0o700)
        target.chmod(0o700)
        row: dict[str, object] = {
            "run_id": self.run_id,
            "step": step,
            "row": index,
            "advantage": advantage,
            "group_rewards": list(group),
            "adapter_before_update": dict(adapter),
            "measurement": self.measurement,
            "stats": dict(stats),
        }
        _dump(target / "row.json", row)
        _dump(target / "trainer_tensors.json", dict(tensors))
        if result is not None:
            _dump(
                target / "server_calls.json",
                {"calls": [call.model_dump(mode="json") for call in result.calls]},
            )
            _dump(
                target / "spans.json", result.env_mask_request.model_dump(mode="json")
            )
        tokens_path = target / "tokens.jsonl"
        _ = tokens_path.touch(mode=0o600)
        tokens_path.chmod(0o600)
        with tokens_path.open("w", encoding="utf-8") as sink:
            for record in token_records(
                policy,
                reference,
                mask,
                sampling,
                step=step,
                row=index,
                run_id=self.run_id,
            ):
                ratio = cast("float", record["ref"]) - cast("float", record["policy"])
                record["logratio"] = ratio
                record["k3"] = k3(ratio)
                _ = sink.write(json.dumps(record, allow_nan=False) + "\n")
        self.written += 1
        return target


def _dump(path: Path, payload: Mapping[str, object]) -> None:
    _ = path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    path.chmod(0o600)


def group_rewards(
    meta: Sequence[Mapping[str, object]], index: int
) -> list[dict[str, object]]:
    """Rewards of every row sharing ``index``'s group, with exclusion flags.

    ``reward`` is the value the trainer optimised: the hybrid reward when the
    rollout published one, otherwise v2. ``reward_v2`` is always kept as well.
    """
    if index >= len(meta):
        return []
    group_id = meta[index].get("group_id")
    rows: list[dict[str, object]] = []
    for position, row in enumerate(meta):
        if row.get("group_id") != group_id:
            continue
        v2 = row.get("reward_v2")
        reward = row.get("reward_hybrid", v2)
        truncated = bool(row.get("truncated", False))
        prefix = bool(row.get("prefix_trained", False))
        rows.append(
            {
                "row": position,
                "completion_slot": row.get("completion_slot"),
                "reward": reward,
                "reward_v2": v2,
                "judge_verdict": row.get("judge_verdict"),
                "excluded": reward is None or (truncated and not prefix),
                "truncated": truncated,
                "prefix_trained": prefix,
                "terminal_cause": row.get("terminal_cause"),
            }
        )
    return rows


INCOMPLETE_FILE: Final = "kl_incomplete.jsonl"
_STAGES: Final[tuple[str, ...]] = ("compute", "summary", "rows", "tokens", "repro")


@dataclass(slots=True)
class BatchScoring:
    """Everything one diagnosed batch yields, before any file is touched."""

    step: int
    rows: list[dict[str, object]]
    tokens: list[dict[str, object]]
    policy: list[list[float]]
    reference: list[list[float]]
    mask: list[list[int]]
    sampling: list[list[float]] | None


@dataclass(slots=True)
class KlDiagnostics:
    """Recompute policy log-probabilities for one generation batch and record rows.

    Every stage (compute, row summary, token dump, reproduction bundles) is
    isolated: a failure is counted per stage, noted in ``kl_incomplete.jsonl``
    when possible, and never propagates into the trainer.
    """

    writer: KlRowWriter
    row_meta: Callable[[], Sequence[Mapping[str, object]] | None]
    token_writer: KlRowWriter | None = None
    token_dump_k3: float = TOKEN_DUMP_K3
    repro: ReproWriter | None = None
    results_source: Callable[[], Sequence[object]] = tuple
    adapter_info: Callable[[], Mapping[str, object]] = dict
    incomplete_writer: KlRowWriter | None = None
    run_id: str = ""
    failures: int = 0
    failures_by_stage: dict[str, int] | None = None
    recorded_rows: int = 0
    dumped_rows: int = 0
    # Numbers of the last scored batch (see ``batch_gap_summary``); empty until then.
    last_summary: dict[str, float] | None = None

    def record(self, trainer: ScoringTrainer, output: Mapping[str, object]) -> int:
        """Score the batch under the current policy and append per-row stats.

        Returns the number of rows written; 0 when the batch carries no reference
        log-probabilities (beta 0) or when the compute stage failed.
        """
        if output.get("ref_per_token_logps") is None:
            return 0
        scoring = self._attempt("compute", None, lambda: self._score(trainer, output))
        if scoring is None:
            return 0
        self.last_summary = self._attempt(
            "summary", scoring.step, lambda: batch_gap_summary(scoring.rows)
        )
        written = self._attempt(
            "rows", scoring.step, lambda: self.writer.write(scoring.rows)
        )
        self.recorded_rows += written or 0
        if self.token_writer is not None and scoring.tokens:
            token_writer = self.token_writer
            dumped = self._attempt(
                "tokens", scoring.step, lambda: token_writer.write(scoring.tokens)
            )
            if dumped:
                self.dumped_rows += len({(t["step"], t["row"]) for t in scoring.tokens})
        if self.repro is not None:
            _ = self._attempt(
                "repro", scoring.step, lambda: self._write_repro(output, scoring)
            )
        return written or 0

    def _attempt[T](
        self, stage: str, step: int | None, action: Callable[[], T]
    ) -> T | None:
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - diagnostics must never stop training
            self.failures += 1
            counts = self.failures_by_stage or {}
            counts[stage] = counts.get(stage, 0) + 1
            self.failures_by_stage = counts
            if counts[stage] == 1:
                _logger.warning(
                    "kl diagnostics stage %s failed (%s); records may be incomplete",
                    stage,
                    type(error).__name__,
                )
            self._note_incomplete(stage, step, type(error).__name__)
            return None

    def _note_incomplete(self, stage: str, step: int | None, error: str) -> None:
        if self.incomplete_writer is None:
            return
        with contextlib.suppress(Exception):  # the marker itself must not raise
            _ = self.incomplete_writer.write(
                [{"run_id": self.run_id, "step": step, "stage": stage, "error": error}]
            )

    def _score(
        self, trainer: ScoringTrainer, output: Mapping[str, object]
    ) -> BatchScoring:
        import torch  # noqa: PLC0415

        prompt_ids = cast("torch.Tensor", output["prompt_ids"])
        prompt_mask = cast("torch.Tensor", output["prompt_mask"])
        completion_ids = cast("torch.Tensor", output["completion_ids"])
        completion_mask = cast("torch.Tensor", output["completion_mask"])
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = int(completion_ids.size(1))
        model = cast("_ModelLike", trainer.model)
        was_training = model.training
        _ = model.eval()
        try:
            with torch.no_grad():
                policy, _, _ = trainer._get_per_token_logps_and_entropies(  # noqa: SLF001 # pyright: ignore[reportPrivateUsage]
                    trainer.model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=int(trainer.args.per_device_train_batch_size),
                )
        finally:
            if was_training:
                _ = model.train()
        mask = _tensor(output, "completion_mask")
        if output.get("tool_mask") is not None:
            mask = mask * _tensor(output, "tool_mask")
        sampling = output.get("sampling_per_token_logps")
        step = int(trainer.state.global_step) + 1
        policy_rows = _nested_floats(cast("_TensorLike", policy))
        reference_rows = _nested_floats(_tensor(output, "ref_per_token_logps"))
        mask_rows = cast("list[list[int]]", mask.long().cpu().tolist())
        sampling_rows = (
            None if sampling is None else _nested_floats(cast("_TensorLike", sampling))
        )
        advantages = output.get("advantages")
        rows = batch_kl_rows(
            policy_rows,
            reference_rows,
            mask_rows,
            sampling_rows,
            step=step,
            meta=self.row_meta(),
            run_id=self.run_id,
            advantages=(
                None
                if advantages is None
                else cast(
                    "list[float]",
                    cast("_TensorLike", advantages).float().cpu().tolist(),
                )
            ),
        )
        tokens: list[dict[str, object]] = []
        if self.token_writer is not None:
            for index, row in enumerate(rows):
                peak = row.get("k3_max")
                large_k3 = isinstance(peak, float) and peak > self.token_dump_k3
                if large_k3 or _gap_max(row) > GAP_DUMP:
                    tokens.extend(
                        token_records(
                            policy_rows[index],
                            reference_rows[index],
                            mask_rows[index],
                            None if sampling_rows is None else sampling_rows[index],
                            step=step,
                            row=index,
                            run_id=self.run_id,
                        )
                    )
        return BatchScoring(
            step=step,
            rows=rows,
            tokens=tokens,
            policy=policy_rows,
            reference=reference_rows,
            mask=mask_rows,
            sampling=sampling_rows,
        )

    def _write_repro(self, output: Mapping[str, object], scoring: BatchScoring) -> int:
        writer = self.repro
        if writer is None:
            return 0
        results = self.results_source()
        meta = self.row_meta() or ()
        adapter = self.adapter_info()
        advantages = output.get("advantages")
        bundles = 0
        for index in select_repro_rows(scoring.rows):
            tensors: dict[str, object] = {}
            for key in (
                "prompt_ids",
                "prompt_mask",
                "completion_ids",
                "completion_mask",
                "tool_mask",
            ):
                if output.get(key) is not None:
                    tensors[key] = _tensor(output, key)[index].cpu().tolist()
            advantage = (
                None
                if advantages is None
                else cast(
                    "float",
                    cast("_TensorLike", advantages)[index].float().cpu().tolist(),
                )
            )
            result = results[index] if index < len(results) else None
            _ = writer.write_row(
                step=scoring.step,
                index=index,
                stats=scoring.rows[index],
                tensors=tensors,
                policy=scoring.policy[index],
                reference=scoring.reference[index],
                sampling=None if scoring.sampling is None else scoring.sampling[index],
                mask=scoring.mask[index],
                result=cast("_RawResultLike | None", result),
                group=group_rewards(meta, index),
                adapter=adapter,
                advantage=advantage,
            )
            bundles += 1
        return bundles


def _nested_floats(tensor: _TensorLike) -> list[list[float]]:
    return cast("list[list[float]]", tensor.float().cpu().tolist())


_META_KEYS: Final[tuple[str, ...]] = (
    "example_id",
    "group_id",
    "completion_slot",
    "truncated",
    "prefix_trained",
    "completion_tokens",
    "assistant_tokens",
    "terminal_cause",
    "passed",
    "reward_v2",
    "reward_hybrid",
    "judge_status",
    "judge_verdict",
    "judge_retries",
    "turns",
    "edit_errors",
    "verifier_rejects",
    "protocol_error",
    "nudged",
    "max_call_tokens",
    "server_generated_tokens",
    "dropped_calls",
)


def rollout_row_meta(output: Mapping[str, Sequence[object]]) -> list[dict[str, object]]:
    """Project a rollout output onto per-row metadata (identifiers and counts only)."""
    present = [key for key in _META_KEYS if key in output]
    if not present:
        return []
    count = len(output[present[0]])
    return [{key: output[key][index] for key in present} for index in range(count)]


class ScoringBase:
    """The one GRPOTrainer method the diagnostic subclass wraps (nominal stand-in)."""

    def _generate_and_score_completions(self, inputs: object) -> Mapping[str, object]:
        del inputs
        raise NotImplementedError


def diagnostic_trainer_class(base: type[ScoringBase]) -> type[ScoringBase]:
    """Subclass ``base`` (GRPOTrainer) so every scored batch is also diagnosed."""

    class KlDiagnosticTrainer(base):
        _diagnostics: KlDiagnostics | None

        def __init__(
            self, *args: object, kl_diagnostics: KlDiagnostics, **kwargs: object
        ) -> None:
            super().__init__(*args, **kwargs)
            self._diagnostics = kl_diagnostics

        @override
        def _generate_and_score_completions(
            self, inputs: object
        ) -> Mapping[str, object]:
            output = super()._generate_and_score_completions(inputs)
            diagnostics = self._diagnostics
            if diagnostics is not None:
                trainer = cast("ScoringTrainer", cast("object", self))
                _ = diagnostics.record(trainer, output)
                publish_summary(self, diagnostics.last_summary)
            return output

    return KlDiagnosticTrainer


def publish_summary(
    trainer: object,
    summary: Mapping[str, float] | None,
    *,
    prefix: str = METRIC_PREFIX,
) -> None:
    """Append the batch summary to the trainer's pending metrics (numbers only).

    GRPOTrainer averages ``_metrics[mode][key]`` into its next log call, which
    is how the values reach ``steps.jsonl`` and W&B without any extra channel.
    Missing attributes (a test double) are tolerated.
    """
    if not summary:
        return
    metrics = getattr(trainer, "_metrics", None)
    if not isinstance(metrics, dict):
        return
    model = getattr(trainer, "model", None)
    mode = "train" if getattr(model, "training", True) else "eval"
    bucket = cast("dict[str, object]", metrics).get(mode)
    if not isinstance(bucket, dict):
        return
    store = cast("dict[str, list[float]]", bucket)
    for key, value in summary.items():
        store[prefix + key].append(float(value))


def build_diagnostic_trainer(
    base: type[ScoringBase], kl_diagnostics: KlDiagnostics, **kwargs: object
) -> ScoringBase:
    """Construct the diagnostic subclass of ``base`` with the trainer's keywords."""
    trainer_class = cast("Callable[..., ScoringBase]", diagnostic_trainer_class(base))
    return trainer_class(**kwargs, kl_diagnostics=kl_diagnostics)
