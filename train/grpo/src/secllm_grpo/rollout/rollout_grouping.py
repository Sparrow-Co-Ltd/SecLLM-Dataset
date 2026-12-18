from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, NewType, final, override

from pydantic import ValidationError

from secllm_grpo.rollout.rollout_schema import RolloutPromptRow

RowIndex = NewType("RowIndex", int)


@dataclass(frozen=True, slots=True)
class PromptGroup:
    key: str
    rows: tuple[tuple[RowIndex, RolloutPromptRow], ...]


@final
class RolloutInputError(ValueError):
    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Store only a redacted stable boundary failure code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"rollout input rejected ({self.code})"


def parse_prompt_groups(prompts: list[str]) -> tuple[PromptGroup, ...]:
    try:
        rows = [RolloutPromptRow.model_validate_json(prompt) for prompt in prompts]
    except ValidationError as error:
        code = "row_schema_invalid"
        raise RolloutInputError(code) from error
    if not rows:
        code = "batch_empty"
        raise RolloutInputError(code)
    identities: set[tuple[str, int]] = set()
    groups: list[PromptGroup] = []
    cursor = 0
    closed: set[str] = set()
    while cursor < len(rows):
        first = rows[cursor]
        if first.group_id in closed:
            code = "group_noncontiguous"
            raise RolloutInputError(code)
        end = cursor
        while end < len(rows) and rows[end].group_id == first.group_id:
            end += 1
        grouped = rows[cursor:end]
        _validate_group(first, grouped, identities)
        groups.append(
            PromptGroup(
                first.group_id,
                tuple((RowIndex(index), rows[index]) for index in range(cursor, end)),
            )
        )
        closed.add(first.group_id)
        cursor = end
    return tuple(groups)


def _validate_group(
    first: RolloutPromptRow,
    rows: list[RolloutPromptRow],
    identities: set[tuple[str, int]],
) -> None:
    if len(rows) != first.expected_generations:
        code = "group_size_invalid"
        raise RolloutInputError(code)
    fingerprint = _fingerprint(first)
    slots: list[int] = []
    for row in rows:
        if row.expected_generations != first.expected_generations:
            code = "group_generation_count_mixed"
            raise RolloutInputError(code)
        if _fingerprint(row) != fingerprint:
            code = "group_fingerprint_mixed"
            raise RolloutInputError(code)
        identity = (row.group_id, row.completion_slot)
        if identity in identities:
            code = "row_identity_duplicate"
            raise RolloutInputError(code)
        identities.add(identity)
        slots.append(row.completion_slot)
    if slots != list(range(first.expected_generations)):
        code = "completion_slots_invalid"
        raise RolloutInputError(code)


def _fingerprint(row: RolloutPromptRow) -> tuple[str, ...]:
    return (
        row.example_id,
        row.prompt_id,
        row.model_id,
        row.model_revision,
        row.sampling_profile,
        row.sampling_fingerprint,
        row.runtime_fingerprint,
        row.weight_fingerprint,
        row.payload_key,
    )
