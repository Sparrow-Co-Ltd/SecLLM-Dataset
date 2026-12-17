from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from secllm_grpo.cli.backends import BackendError, LiveSession, validate_start
from secllm_grpo.rewards.length import LengthShaping
from secllm_grpo.training.difficulty import DifficultyWeighting

_LIVE = Path(__file__).parents[1] / "configs/live"
# The session behind the 300-step model (GRPO-LEAD on the merged SFT model).
_MAIN = _LIVE / "qwen35-9b-sft-lead-pool.json"


def _main() -> LiveSession:
    return LiveSession.model_validate_json(_MAIN.read_bytes())


def test_main_run_config_is_the_hybrid_lead_wiring() -> None:
    session = _main()
    assert session.fresh_start
    assert session.reward_mode == "hybrid"
    assert session.nudge_policy == "recovery_credit"
    assert session.length_shaping == LengthShaping()
    assert session.difficulty_weighting == DifficultyWeighting()
    assert session.padding_trim is True
    assert session.judge is not None
    assert session.judge.model == "qwen3.8-27b"
    assert session.judge.concurrency == 4
    assert session.judge.failure_policy == "exclude"
    assert session.rollout_max_attempts == 2
    assert session.judge_transport_retries == 2


def test_fresh_run_refuses_resume_and_existing_output(tmp_path: Path) -> None:
    session = _main().model_copy(update={"output_dir": str(tmp_path)})
    validate_start(session, None)
    with pytest.raises(BackendError, match="fresh_run_cannot_resume"):
        validate_start(session, tmp_path / "checkpoint-20")
    (tmp_path / "checkpoint-20").mkdir()
    with pytest.raises(BackendError, match="fresh_run_output_not_empty"):
        validate_start(session, None)


def test_hybrid_requires_judge_and_v2_refuses_unused_judge() -> None:
    raw = _main().model_dump()
    raw["judge"] = None
    with pytest.raises((BackendError, ValidationError)):
        _ = LiveSession.model_validate(raw)
    raw = _main().model_dump()
    raw["reward_mode"] = "v2"
    raw["length_shaping"] = None
    raw["difficulty_weighting"] = None
    with pytest.raises((BackendError, ValidationError)):
        _ = LiveSession.model_validate(raw)
