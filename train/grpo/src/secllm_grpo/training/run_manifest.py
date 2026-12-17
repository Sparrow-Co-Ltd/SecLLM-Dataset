"""One-per-run manifest of everything a KL reproduction needs to know once.

Sampling knobs, the server's launch script and engine configuration lines,
package versions, the local code identity, dtype and kernel backends, and the
identity hashes of the base model, tokenizer, and chat template. Written next
to the step ledger when the live run starts. Contains paths and hashes, never
prompts, completions, or credentials.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from secllm_grpo.sampling.sampling import SAMPLING_PROFILES

if TYPE_CHECKING:
    from collections.abc import Mapping

    from secllm_grpo.cli.backends import LiveSession

MANIFEST_FILE: Final = "run_manifest.json"
_MODIFIED_FILES_CAP: Final = 50
_PACKAGES: Final[tuple[str, ...]] = (
    "trl",
    "transformers",
    "peft",
    "accelerate",
    "vllm",
    "torch",
    "liger-kernel",
    "flash-linear-attention",
)
_ENGINE_LINE_MARKERS: Final[tuple[str, ...]] = (
    "Initializing a V1 LLM engine",
    "logprobs_mode",
    "backend",
    "Using default LoRA kernel configs",
    "speculative",
    "prefix caching",
)
_VERIFIED_PACKAGES: Final[tuple[str, ...]] = (
    "trl",
    "peft",
    "liger-kernel",
    "flash-linear-attention",
    "accelerate",
    "vllm",
    "transformers",
)


def package_versions() -> dict[str, str | None]:
    """Installed versions of the packages that shape the numbers."""
    versions: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def code_identity(root: Path) -> dict[str, str | None]:
    """Git revision of ``root`` plus a hash of its uncommitted diff (if any)."""
    try:
        head = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(root), "rev-parse", "HEAD"],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        diff = subprocess.run(  # noqa: S603
            ["git", "-C", str(root), "diff", "HEAD", "--", str(root)],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"git_head": None, "uncommitted_diff_sha256": None}
    digest = hashlib.sha256(diff.encode()).hexdigest() if diff else None
    return {"git_head": head, "uncommitted_diff_sha256": digest}


def source_tree_sha256(root: Path) -> str | None:
    """Hash of every ``.py`` under ``root`` (paths and bytes), untracked included."""
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def server_logprobs_mode(script_text: str | None) -> str:
    """What the server returns as token logprobs, read off its launch arguments."""
    if script_text is not None and "--logprobs-mode" in script_text:
        flag = script_text.split("--logprobs-mode", 1)[1].split()[0]
        return f"{flag} (from --logprobs-mode)"
    return "raw_logprobs (vLLM default; --logprobs-mode not set)"


def manifest_path(output_dir: Path, run_id: str) -> Path:
    """Per-run manifest file; a resumed run never overwrites an earlier one."""
    safe = "".join(ch if ch.isalnum() or ch in "-_.@" else "_" for ch in run_id)
    return output_dir / f"run_manifest.{safe}.json"


def chat_template_sha256(model_path: Path) -> str | None:
    """Hash of the chat template actually shipped with the base model."""
    jinja = model_path / "chat_template.jinja"
    if jinja.is_file():
        return hashlib.sha256(jinja.read_bytes()).hexdigest()
    config = model_path / "tokenizer_config.json"
    if config.is_file():
        try:
            loaded = cast("object", json.loads(config.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            return None
        if not isinstance(loaded, dict):
            return None
        template = cast("dict[str, object]", loaded).get("chat_template")
        if isinstance(template, str):
            return hashlib.sha256(template.encode()).hexdigest()
    return None


def modified_dependency_files(
    packages: tuple[str, ...] = _VERIFIED_PACKAGES,
) -> dict[str, list[str] | None]:
    """Installed ``.py`` files whose bytes differ from the wheel's RECORD hashes.

    ``None`` means the package (or its RECORD) is unavailable; an empty list
    means every recorded file is pristine. Capped per package.
    """
    report: dict[str, list[str] | None] = {}
    for name in packages:
        try:
            files = importlib.metadata.distribution(name).files
        except importlib.metadata.PackageNotFoundError:
            report[name] = None
            continue
        if files is None:
            report[name] = None
            continue
        changed: list[str] = []
        for entry in files:
            if not str(entry).endswith(".py") or entry.hash is None:
                continue
            if entry.hash.mode != "sha256":
                continue
            located = Path(str(entry.locate()))
            if not located.is_file():
                changed.append(f"{entry} (missing)")
            else:
                digest = hashlib.sha256(located.read_bytes()).digest()
                encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
                if encoded != entry.hash.value:
                    changed.append(str(entry))
            if len(changed) >= _MODIFIED_FILES_CAP:
                break
        report[name] = changed
    return report


def file_record(path: Path | None) -> dict[str, object] | None:
    """Path, size, hash, and text of a small launch script (no secrets expected)."""
    if path is None or not path.is_file():
        return None
    data = path.read_bytes()
    return {
        "path": str(path),
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "text": data.decode("utf-8", errors="replace"),
    }


def engine_lines(log: Path | None, *, limit: int = 12) -> list[str]:
    """Server-log lines that state the engine configuration (first ``limit``)."""
    if log is None or not log.is_file():
        return []
    found: list[str] = []
    with log.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if any(marker in line for marker in _ENGINE_LINE_MARKERS):
                found.append(line.rstrip("\n"))
                if len(found) >= limit:
                    break
    return found


def build_run_manifest(  # noqa: PLR0913 - one manifest, every provenance source
    *,
    session: LiveSession,
    run_id: str,
    resumed_from: Path | None,
    trainer_config: Mapping[str, object],
    code_root: Path,
    measurement: Mapping[str, str],
    runtime: Mapping[str, object] | None = None,
    verify_dependencies: bool = True,
) -> dict[str, object]:
    """Assemble the manifest as a JSON-ready dictionary."""
    profile = next(
        item
        for item in SAMPLING_PROFILES
        if item.name == session.identity.sampling_profile
    )
    script = file_record(
        None
        if session.server_launch_script is None
        else Path(session.server_launch_script)
    )
    script_text = None if script is None else str(script["text"])
    return {
        "schema_version": "secllm-run-manifest.v1",
        "run_id": run_id,
        "run_name": session.run_name,
        "reward_mode": session.reward_mode,
        "nudge_policy": session.nudge_policy,
        "nudge_stop": (
            None
            if session.nudge_stop_rows is None
            else {
                "rows": session.nudge_stop_rows,
                "consecutive": session.nudge_stop_consecutive,
            }
        ),
        "length_shaping": (
            None
            if session.length_shaping is None
            else session.length_shaping.model_dump(mode="json")
        ),
        "difficulty_weighting": (
            None
            if session.difficulty_weighting is None
            else session.difficulty_weighting.model_dump(mode="json")
        ),
        "padding_trim": session.padding_trim,
        "fresh_start": session.fresh_start,
        "judge": (
            None if session.judge is None else session.judge.model_dump(mode="json")
        ),
        "resumed_from": None if resumed_from is None else str(resumed_from),
        "identity": session.identity.model_dump(mode="json"),
        "model_path": session.model_path,
        # A merged SFT model keeps the base's safetensors index byte for byte, so the
        # base checkpoint fingerprint cannot tell it from the base; its merge manifest
        # (paths and hashes only) can.
        "merge_manifest": file_record(Path(session.model_path) / "merge_manifest.json"),
        "chat_template_sha256": chat_template_sha256(Path(session.model_path)),
        "sampling": {
            "profile": profile.name,
            "max_completion_tokens": profile.max_completion_tokens,
            # What the training rollout actually requested per call.
            "rollout_max_tokens": session.rollout_max_tokens
            or profile.max_completion_tokens,
            "knobs": asdict(profile.knobs),
            "frequency_penalty": 0.0,
        },
        "trainer_config": dict(trainer_config),
        "rollout_endpoint": session.rollout_endpoint,
        "server_runtime": session.server_runtime,
        "server_launch_script": script,
        "server_logprobs_mode": server_logprobs_mode(script_text),
        "server_engine_lines": engine_lines(
            None if session.server_log is None else Path(session.server_log)
        ),
        "packages": package_versions(),
        "modified_dependency_files": (
            modified_dependency_files() if verify_dependencies else None
        ),
        "code": {
            **code_identity(code_root),
            "source_tree_sha256": source_tree_sha256(code_root / "src"),
        },
        # Observed in the trainer process at build time, not inferred from installs.
        "runtime": dict(runtime or {}),
        "measurement": dict(measurement),
    }


def write_run_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    """Write the manifest as indented JSON."""
    _ = path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
