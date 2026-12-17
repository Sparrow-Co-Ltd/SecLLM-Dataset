"""Static source inspection and fingerprints for sampling-profile parity."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

from secllm_grpo.sampling.sampling_source_ast import (
    SourceParityError,
    SourceValues,
    config_values,
    model_values,
    parse_source,
    scalar_value,
)

__all__ = ["SourceParityError"]

# The harness sources are not part of this repository. To run this check, point
# these variables at the harness's model client and agent configuration modules.
MODELS_SOURCE_PATH: Final = Path(
    os.environ.get("SECLLM_HARNESS_MODELS_SOURCE", "harness-source/models.py")
)
CONFIG_SOURCE_PATH: Final = Path(
    os.environ.get("SECLLM_HARNESS_CONFIG_SOURCE", "harness-source/config.py")
)
EXPECTED_MODELS_SHA256: Final = (
    "9123f685865859884cf7ebf6ad1f616b0991e258f1c97133537c713d83767198"
)
EXPECTED_CONFIG_SHA256: Final = (
    "19ca5121c99809f4edc2347cf3a183ac238f09768400f632e8fdf45e5ed6e2a6"
)


class SamplingKnobsView(Protocol):
    """Numeric sampling fields required for static source comparison."""

    @property
    def temperature(self) -> float: ...

    @property
    def top_p(self) -> float: ...

    @property
    def top_k(self) -> int: ...

    @property
    def min_p(self) -> float: ...

    @property
    def presence_penalty(self) -> float: ...

    @property
    def repetition_penalty(self) -> float: ...


class SamplingProfileView(Protocol):
    """Profile fields required by the independent static parity checker."""

    @property
    def name(self) -> str: ...

    @property
    def knobs(self) -> SamplingKnobsView: ...

    @property
    def max_completion_tokens(self) -> int: ...


@dataclass(frozen=True, slots=True)
class SourceFingerprint:
    """SHA-256 and Git revision for one inspected source file."""

    path: str
    sha256: str
    revision: str | None


@dataclass(frozen=True, slots=True)
class SamplingParityManifest:
    """Profiles together with their independently inspected source identities."""

    primary_evaluation_label: Literal["production-sampling parity"]
    profiles: tuple[SamplingProfileView, ...]
    sources: tuple[SourceFingerprint, ...]


def check_source_parity(
    profiles: tuple[SamplingProfileView, ...],
    primary_evaluation_label: Literal["production-sampling parity"],
    models_source: Path = MODELS_SOURCE_PATH,
    config_source: Path = CONFIG_SOURCE_PATH,
) -> SamplingParityManifest:
    """Fail closed on static source-value and canonical fingerprint drift."""
    models = parse_source(_read(models_source), str(models_source))
    config = parse_source(_read(config_source), str(config_source))
    model_budget = scalar_value(models, "FIX_MAX_TOKENS")
    config_budget = scalar_value(config, "FIX_MAX_TOKENS")
    profile_by_name = {profile.name: profile for profile in profiles}
    _verify(profile_by_name["train_explore_qwen35"], model_values(models, "QWEN35"))
    _verify(profile_by_name["train_explore_qwen38"], model_values(models, "QWEN38"))
    production = config_values(config)
    _verify(
        profile_by_name["production_sampling"],
        (*production[:-1], model_budget),
    )
    _verify(
        profile_by_name["production_shadow"],
        (*production[:-1], config_budget),
    )
    sources = (_fingerprint(models_source), _fingerprint(config_source))
    for source, expected, canonical in zip(
        sources,
        (EXPECTED_MODELS_SHA256, EXPECTED_CONFIG_SHA256),
        (MODELS_SOURCE_PATH, CONFIG_SOURCE_PATH),
        strict=True,
    ):
        if source.path == str(canonical) and source.sha256 != expected:
            raise SourceParityError(source.path, expected, source.sha256)
    return SamplingParityManifest(primary_evaluation_label, profiles, sources)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise SourceParityError(
            str(path),
            "readable source",
            type(error).__name__,
        ) from error


def _verify(profile: SamplingProfileView, observed: SourceValues) -> None:
    knobs = profile.knobs
    expected: SourceValues = (
        knobs.temperature,
        knobs.top_p,
        float(knobs.top_k),
        knobs.min_p,
        knobs.presence_penalty,
        knobs.repetition_penalty,
        float(profile.max_completion_tokens),
    )
    fields = (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
        "max_completion_tokens",
    )
    for field, wanted, actual in zip(fields, expected, observed, strict=True):
        if wanted != actual:
            subject = f"{profile.name}.{field}"
            raise SourceParityError(subject, str(wanted), str(actual))


def _fingerprint(path: Path) -> SourceFingerprint:
    return SourceFingerprint(
        str(path),
        hashlib.sha256(path.read_bytes()).hexdigest(),
        _revision(path),
    )


def _revision(path: Path) -> str | None:
    for parent in (path.parent, *path.parents):
        git = parent / ".git"
        if git.is_dir():
            head = (git / "HEAD").read_text(encoding="utf-8").strip()
            if head.startswith("ref: "):
                return (
                    (git / head.removeprefix("ref: "))
                    .read_text(encoding="utf-8")
                    .strip()
                )
            return head
    return None
