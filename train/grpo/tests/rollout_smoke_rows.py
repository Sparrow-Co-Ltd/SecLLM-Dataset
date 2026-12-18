from __future__ import annotations

from secllm_grpo.rollout.rollout_schema import RolloutPromptRow


def smoke_labels(scenario: str, generations: int) -> tuple[str, ...]:
    if scenario == "malformed-noncontiguous":
        return ("P2", "P3", "P2", "P3")
    return tuple(label for label in ("P2", "P3") for _ in range(generations))


def build_smoke_rows(labels: tuple[str, ...], generations: int) -> list[str]:
    slots: dict[str, int] = {}
    rows: list[str] = []
    for label in labels:
        slot = slots.get(label, 0)
        slots[label] = slot + 1
        row = RolloutPromptRow(
            example_id=f"example-{label}",
            prompt_id=label,
            group_id=label,
            completion_slot=slot,
            expected_generations=generations,
            base_seed=42,
            epoch=3,
            window=7,
            model_id="Qwen/Qwen3.5-9B",
            model_revision="revision-1",
            sampling_profile="train_explore_qwen35",
            sampling_fingerprint="sampling-1",
            runtime_fingerprint="runtime-1",
            weight_fingerprint="weights-1",
            prompt_ids=(10 + ord(label[-1]), 20),
            payload_key=f"payload-{label}",
        )
        rows.append(row.model_dump_json())
    return rows
