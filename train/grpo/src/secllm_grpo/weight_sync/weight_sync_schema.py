from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field


class SyncModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )


class PolicyState(SyncModel):
    policy_step: int = Field(ge=0)
    base_checkpoint_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    adapter_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


class SyncRequest(PolicyState):
    sync_generation: int = Field(gt=0)
    server_runtime: str = Field(min_length=7)
    request_nonce: str = Field(pattern=r"^[0-9a-f]{64}$")


class SyncReceipt(SyncRequest):
    request_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    server_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_mac: str = Field(pattern=r"^[0-9a-f]{64}$")


class RolloutWeightProvenance(PolicyState):
    sync_generation: int = Field(gt=0)
    server_runtime: str = Field(min_length=7)
    server_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


class ReferencePolicyProvenance(SyncModel):
    mode: Literal["adapter_disabled_base"] = "adapter_disabled_base"
    base_checkpoint_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    sync_ref_model: Literal[False] = False
    full_reference_allocations: Literal[0] = 0

    @classmethod
    def for_adapter_disabled_base(cls, base: str) -> ReferencePolicyProvenance:
        return cls(
            base_checkpoint_fingerprint=base,
            reference_fingerprint=base,
        )
