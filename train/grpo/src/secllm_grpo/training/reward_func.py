"""Validate one selected reward per TRL completion and log aggregate metrics."""

from __future__ import annotations

import json
from dataclasses import replace
from statistics import fmean
from typing import TYPE_CHECKING, ClassVar, NoReturn, final, override

from pydantic import (
    JsonValue,
    NonNegativeInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
)

from secllm_grpo.rewards.hybrid import judge_accepted
from secllm_grpo.rewards.length import LengthShaping, length_bonus
from secllm_grpo.rewards.rewards import RewardInput, reward_v2
from secllm_grpo.training.nudge_policy import NudgePolicy
from secllm_grpo.training.reward_metrics import RewardMetricRow, log_reward_metrics
from secllm_grpo.training.reward_publication import (
    HybridPublication,
    PublicationError,
    RewardMode,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_REQUIRED = (
    "terminal_cause",
    "passed",
    "verifier_rejects",
    "edit_errors",
    "protocol_error",
    "nudged",
    "turns",
)
_HYBRID = ("reward_v2", "reward_hybrid", "judge_status", "judge_verdict")


@final
class RewardFieldError(ValueError):
    """A completion row violates the selected reward's publication contract."""

    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain only a stable content-free failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"reward fields rejected ({self.code})"


def _reject(code: str) -> NoReturn:
    raise RewardFieldError(code)


def reward_row(row: dict[str, JsonValue]) -> float | None:
    """Score one row, returning None for infrastructure-excluded trajectories."""
    missing = tuple(name for name in _REQUIRED if name not in row)
    if missing:
        _reject("reward_field_missing")
    try:
        value = RewardInput.model_validate_json(json.dumps(row))
    except (ValidationError, ValueError) as error:
        code = "reward_field_invalid"
        raise RewardFieldError(code) from error
    return reward_v2(value)


def _metric_groups(values: Sequence[JsonValue] | None, size: int) -> list[str | None]:
    if values is None:
        return [None] * size
    try:
        groups = TypeAdapter(list[StrictStr]).validate_python(list(values))
    except ValidationError as error:
        code = "reward_group_invalid"
        raise RewardFieldError(code) from error
    if len(groups) != size:
        _reject("reward_group_invalid")
    return list(groups)


def _generated_tokens(values: Sequence[JsonValue] | None, size: int) -> list[int]:
    if values is None:
        _reject("length_tokens_missing")
    try:
        lengths = TypeAdapter(list[NonNegativeInt]).validate_python(
            list(values), strict=True
        )
    except ValidationError as error:
        code = "length_tokens_invalid"
        raise RewardFieldError(code) from error
    if len(lengths) != size:
        _reject("length_tokens_invalid")
    return lengths


@final
class AgentRewardFunc:
    """Select v2 or validated hybrid rewards from the custom rollout fields.

    With ``length_shaping`` the hybrid reward of each judge-accepted row is shifted by
    its group-relative length bonus (``rewards.length``); the published
    ``reward_hybrid`` column itself stays canonical.
    """

    __slots__ = ("__name__", "_length_shaping", "_mode", "_nudge_policy")

    def __init__(
        self,
        mode: RewardMode = "v2",
        nudge_policy: NudgePolicy = "recovery_credit",
        length_shaping: LengthShaping | None = None,
    ) -> None:
        """Bind exactly one scoring mode for the trainer's reward list."""
        try:
            self._mode = TypeAdapter[RewardMode](RewardMode).validate_python(mode)
            _ = TypeAdapter[NudgePolicy](NudgePolicy).validate_python(nudge_policy)
        except ValidationError as error:
            code = "reward_mode_invalid"
            raise RewardFieldError(code) from error
        self._nudge_policy: NudgePolicy = nudge_policy
        # The floor is published by the judge stage, which only the hybrid mode runs.
        if self._nudge_policy != "recovery_credit" and self._mode != "hybrid":
            _reject("nudge_policy_requires_hybrid")
        # Acceptance is a judge verdict, which only the hybrid mode publishes.
        if length_shaping is not None and self._mode != "hybrid":
            _reject("length_shaping_requires_hybrid")
        self._length_shaping = length_shaping
        self.__name__ = "reward_hybrid" if mode == "hybrid" else "reward_v2"

    def __call__(
        self,
        prompts: Sequence[JsonValue],
        completions: Sequence[JsonValue],
        completion_ids: Sequence[Sequence[int]],
        log_metric: Callable[[str, float], None] | None = None,
        **kwargs: Sequence[JsonValue],
    ) -> list[float | None]:
        """Return one reward per completion in the trainer's row order."""
        del prompts, completions
        size = len(completion_ids)
        group_ids: list[str | None] = [None] * size
        if log_metric is not None or self._length_shaping is not None:
            group_ids = _metric_groups(kwargs.get("group_id"), size)
        names = (*_REQUIRED, "internal_error_kind")
        if self._mode == "hybrid":
            names = (*names, *_HYBRID)
        columns = {name: kwargs.get(name) for name in names}
        if self._mode == "v2" and columns["internal_error_kind"] is None:
            columns["internal_error_kind"] = [None] * size
        if any(value is None or len(value) != size for value in columns.values()):
            _reject("reward_field_missing")
        rows = [
            {name: values[index] for name, values in columns.items() if values}
            for index in range(size)
        ]
        if self._mode == "v2":
            scores = [reward_row(row) for row in rows]
            if log_metric is not None:
                log_reward_metrics(
                    [
                        RewardMetricRow(
                            score, score, None, group_id, nudged=row["nudged"] is True
                        )
                        for score, group_id, row in zip(
                            scores, group_ids, rows, strict=True
                        )
                    ],
                    log_metric,
                )
            return scores
        metrics = self._validated_hybrid(rows, group_ids)
        scores = [row.final for row in metrics]
        if self._length_shaping is not None:
            scores, metrics = _shape_lengths(
                self._length_shaping,
                metrics,
                group_ids,
                kwargs.get("server_generated_tokens"),
                log_metric,
            )
        if log_metric is not None:
            log_reward_metrics(metrics, log_metric)
        return scores

    def _validated_hybrid(
        self,
        rows: list[dict[str, JsonValue]],
        group_ids: list[str | None],
    ) -> list[RewardMetricRow]:
        """Check every row's published hybrid reward against its evidence."""
        metrics: list[RewardMetricRow] = []
        for row, group_id in zip(rows, group_ids, strict=True):
            try:
                evidence = RewardInput.model_validate_json(
                    json.dumps(
                        {
                            name: row[name]
                            for name in (*_REQUIRED, "internal_error_kind")
                        }
                    )
                )
                publication = HybridPublication.model_validate(
                    {name: row[name] for name in _HYBRID}
                )
                metrics.append(
                    RewardMetricRow(
                        publication.reward_v2,
                        publication.checked_reward(evidence, self._nudge_policy),
                        publication,
                        group_id,
                        nudged=evidence.nudged,
                    )
                )
            except (ValidationError, PublicationError, ValueError) as error:
                code = "hybrid_publication_invalid"
                raise RewardFieldError(code) from error
        return metrics


def _shape_lengths(
    shaping: LengthShaping,
    metrics: list[RewardMetricRow],
    group_ids: list[str | None],
    tokens: Sequence[JsonValue] | None,
    log_metric: Callable[[str, float], None] | None,
) -> tuple[list[float | None], list[RewardMetricRow]]:
    """Add each accepted row's length bonus to its validated hybrid reward."""
    groups = [group for group in group_ids if group is not None]
    if len(groups) != len(group_ids):
        _reject("length_group_missing")
    lengths = _generated_tokens(tokens, len(metrics))
    accepted = [
        row.publication is not None
        and judge_accepted(row.publication.judge_verdict, row.final)
        for row in metrics
    ]
    try:
        bonus = length_bonus(groups, accepted, lengths, shaping)
    except ValueError as error:
        code = "length_tokens_invalid"
        raise RewardFieldError(code) from error
    shaped = [
        None if row.final is None else round(row.final + extra, 10)
        for row, extra in zip(metrics, bonus, strict=True)
    ]
    kept = [index for index, is_accepted in enumerate(accepted) if is_accepted]
    if log_metric is not None and kept:
        log_metric("reward/length_bonus_abs_mean", fmean(abs(bonus[i]) for i in kept))
        log_metric("reward/accepted_tokens_mean", fmean(lengths[i] for i in kept))
    return shaped, [
        replace(row, final=value) for row, value in zip(metrics, shaped, strict=True)
    ]
