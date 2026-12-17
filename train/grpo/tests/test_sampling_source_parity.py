from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from secllm_grpo.sampling.sampling import PRIMARY_EVALUATION_LABEL, check_source_parity
from secllm_grpo.sampling.sampling_parity import (
    CONFIG_SOURCE_PATH,
    MODELS_SOURCE_PATH,
    SourceParityError,
)

if TYPE_CHECKING:
    from pathlib import Path

MODELS_SOURCE = MODELS_SOURCE_PATH
CONFIG_SOURCE = CONFIG_SOURCE_PATH

# The check reads the agent harness sources, which are not part of this repository.
pytestmark = pytest.mark.skipif(
    not (MODELS_SOURCE.is_file() and CONFIG_SOURCE.is_file()),
    reason="harness sources not found (set SECLLM_HARNESS_*_SOURCE)",
)


def test_source_parity_records_hash_revision_and_current_values() -> None:
    # Given: the two independently maintained product sampling sources.
    # When: their static literals are checked without importing either package.
    manifest = check_source_parity(MODELS_SOURCE, CONFIG_SOURCE)

    # Then: profile provenance includes non-empty revisions and SHA-256 fingerprints.
    assert manifest.primary_evaluation_label == PRIMARY_EVALUATION_LABEL
    assert len(manifest.sources) == 2
    assert all(len(source.sha256) == 64 for source in manifest.sources)
    assert all(source.revision is not None for source in manifest.sources)
    assert {profile.name for profile in manifest.profiles} == {
        "train_explore_qwen35",
        "train_explore_qwen38",
        "production_sampling",
        "production_shadow",
    }


def test_source_parity_fails_when_qwen38_presence_is_reused_from_qwen35(
    tmp_path: Path,
) -> None:
    # Given: a source fixture that accidentally gives Qwen3.8 the Qwen3.5 penalty.
    models_copy, config_copy = _copies(tmp_path)
    _ = models_copy.write_text(
        MODELS_SOURCE.read_text(encoding="utf-8").replace(
            '"presence_penalty": 0.0,',
            '"presence_penalty": 1.5,',
            1,
        ),
        encoding="utf-8",
    )

    # When: source parity sees the drifted profile value.
    # Then: it fails closed rather than copying a stale training preset.
    with pytest.raises(SourceParityError, match="qwen38"):
        _ = check_source_parity(models_copy, config_copy)


def test_source_parity_fails_when_comment_decoys_qwen38_presence_drift(
    tmp_path: Path,
) -> None:
    # Given: a stale source comment preserving the expected Qwen3.8 literal.
    models_copy, config_copy = _copies(tmp_path)
    drifted = MODELS_SOURCE.read_text(encoding="utf-8").replace(
        "return QWEN38_TEMPERATURE, dict(QWEN38_EXTRA_BODY)",
        """# \"presence_penalty\": 0.0
        return QWEN38_TEMPERATURE, {
            \"top_p\": 0.95,
            \"top_k\": 20,
            \"min_p\": 0.0,
            \"presence_penalty\": 1.5,
            \"repetition_penalty\": 1.0,
        }""",
        1,
    )
    _ = models_copy.write_text(drifted, encoding="utf-8")

    # When: source parity checks the executed Qwen3.8 profile assignment.
    # Then: it rejects drift instead of accepting the comment's old literal.
    with pytest.raises(SourceParityError, match="qwen38"):
        _ = check_source_parity(models_copy, config_copy)


@pytest.mark.parametrize(
    "replacement",
    [
        "return QWEN38_TEMPERATURE, make_body(QWEN38_EXTRA_BODY)",
        "return QWEN38_TEMPERATURE, dict(QWEN38_BODY_ALIAS)",
    ],
)
def test_source_parity_fails_closed_for_dynamic_or_ambiguous_qwen38_body(
    tmp_path: Path,
    replacement: str,
) -> None:
    # Given: an unresolvable call or a duplicated static alias in the active branch.
    models_copy, config_copy = _copies(tmp_path)
    source = MODELS_SOURCE.read_text(encoding="utf-8").replace(
        "return QWEN38_TEMPERATURE, dict(QWEN38_EXTRA_BODY)",
        replacement,
        1,
    )
    if "ALIAS" in replacement:
        alias = "QWEN38_BODY_ALIAS = QWEN38_EXTRA_BODY"
        aliases = f"{alias}\n{alias}\nINSTRUCT_GENERAL_TEMPERATURE"
        source = source.replace(
            "INSTRUCT_GENERAL_TEMPERATURE",
            aliases,
            1,
        )
    _ = models_copy.write_text(source, encoding="utf-8")

    # When: parity resolves the active Qwen3.8 branch.
    # Then: neither dynamic construction nor ambiguous aliases are accepted.
    with pytest.raises(SourceParityError, match="QWEN38|QWEN38_BODY_ALIAS"):
        _ = check_source_parity(models_copy, config_copy)


def test_source_parity_accepts_reformatted_static_qwen38_alias(tmp_path: Path) -> None:
    # Given: equivalent syntax and a static alias at the runtime branch.
    models_copy, config_copy = _copies(tmp_path)
    source = MODELS_SOURCE.read_text(encoding="utf-8").replace(
        '"presence_penalty": 0.0,',
        "'presence_penalty' : 0.0,",
        1,
    )
    source = source.replace(
        "return QWEN38_TEMPERATURE, dict(QWEN38_EXTRA_BODY)",
        "return QWEN38_TEMPERATURE, dict(QWEN38_BODY_ALIAS)",
        1,
    ).replace(
        "INSTRUCT_GENERAL_TEMPERATURE",
        "QWEN38_BODY_ALIAS = QWEN38_EXTRA_BODY\nINSTRUCT_GENERAL_TEMPERATURE",
        1,
    )
    _ = models_copy.write_text(source, encoding="utf-8")

    # When: parity inspects the equivalent static source form.
    # Then: AST structure, not source formatting, preserves the accepted profile.
    assert check_source_parity(models_copy, config_copy).profiles


def test_source_parity_fails_when_a_required_wire_knob_is_removed(
    tmp_path: Path,
) -> None:
    # Given: a source fixture that drops vLLM's min_p request field.
    models_copy, config_copy = _copies(tmp_path)
    _ = models_copy.write_text(
        MODELS_SOURCE.read_text(encoding="utf-8").replace('    "min_p": 0.0,\n', "", 1),
        encoding="utf-8",
    )

    # When: the checker parses the changed static source.
    # Then: the absent field is a typed parity failure.
    with pytest.raises(SourceParityError, match="QWEN35"):
        _ = check_source_parity(models_copy, config_copy)


def _copies(tmp_path: Path) -> tuple[Path, Path]:
    models_copy = tmp_path / "models.py"
    config_copy = tmp_path / "config.py"
    _ = config_copy.write_text(
        CONFIG_SOURCE.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return models_copy, config_copy
