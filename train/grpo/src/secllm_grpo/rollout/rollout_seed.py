from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from secllm_grpo.rollout.rollout_schema import RolloutPromptRow


def derive_rollout_seed(row: RolloutPromptRow) -> int:
    material = "\x1f".join(
        (
            str(row.base_seed),
            str(row.epoch),
            str(row.window),
            row.group_id,
            str(row.completion_slot),
            row.model_id,
            row.model_revision,
        )
    )
    return int.from_bytes(sha256(material.encode()).digest()[:8], "big")
