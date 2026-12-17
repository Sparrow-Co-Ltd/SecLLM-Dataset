from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from secllm_grpo.weight_sync.weight_sync_schema import (
        RolloutWeightProvenance,
    )


class RolloutAuthorization(Protocol):
    def authorize(self) -> RolloutWeightProvenance: ...


class TrainerView(Protocol):
    num_generations: int

    @property
    def rollout_weight_authorization(self) -> RolloutAuthorization: ...
