from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, final, override

from pydantic import TypeAdapter, ValidationError

from secllm_grpo.cli.backends import (
    BackendError,
    BackendName,
    load_live_session,
    select_backend,
)
from secllm_grpo.harness.port import HarnessUnavailableError
from secllm_grpo.live.pilot_gate import GatePaths, PilotGateError, validate_gate
from secllm_grpo.training.config import (
    ConfigOverride,
    PresetName,
    TrainerConfigError,
    ValidatedRun,
    validate_run,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_PRESET_ADAPTER = TypeAdapter[PresetName](PresetName)
type Command = Literal["run"]
_COMMAND_ADAPTER = TypeAdapter[Command](Command)


@final
class CliUsageError(ValueError):
    __slots__: ClassVar[tuple[str, ...]] = ("code",)

    def __init__(self, code: str) -> None:
        """Retain a stable redacted CLI usage code."""
        self.code = code
        super().__init__(code)

    @override
    def __str__(self) -> str:
        return f"CLI usage rejected ({self.code})"


def _option(
    arguments: tuple[str, ...], name: str, *, required: bool = False
) -> str | None:
    try:
        index = arguments.index(name)
    except ValueError:
        if required:
            code = "argument_missing"
            raise CliUsageError(code) from None
        return None
    if index + 1 >= len(arguments) or arguments[index + 1].startswith("--"):
        code = "argument_value_missing"
        raise CliUsageError(code)
    return arguments[index + 1]


def _preset(arguments: tuple[str, ...]) -> PresetName:
    raw = _option(arguments, "--preset", required=True)
    try:
        return _PRESET_ADAPTER.validate_python(raw, strict=True)
    except ValidationError as error:
        code = "preset_invalid"
        raise TrainerConfigError(code) from error


def _command(raw: str) -> Command:
    try:
        return _COMMAND_ADAPTER.validate_python(raw, strict=True)
    except ValidationError as error:
        code = "command_invalid"
        raise CliUsageError(code) from error


def _override(arguments: tuple[str, ...]) -> ConfigOverride | None:
    raw = _option(arguments, "--override")
    if raw is None:
        return None
    try:
        return ConfigOverride.model_validate_json(Path(raw).read_bytes())
    except (OSError, ValidationError) as error:
        code = "override_invalid"
        raise TrainerConfigError(code) from error


def _validated(
    arguments: tuple[str, ...], *, measurement_required: bool = False
) -> ValidatedRun:
    decision = _option(arguments, "--decision", required=True)
    if decision is None:
        code = "argument_missing"
        raise CliUsageError(code)
    measurement = _option(arguments, "--measurement")
    if measurement_required and measurement is None:
        code = "measurement_missing"
        raise TrainerConfigError(code)
    measurement_path = None if measurement is None else Path(measurement)
    return validate_run(
        _preset(arguments),
        Path(decision),
        _override(arguments),
        measurement_path,
    )


def _backend(arguments: tuple[str, ...]) -> BackendName:
    return select_backend(_option(arguments, "--backend"))


def _run(arguments: tuple[str, ...]) -> int:
    validated = _validated(arguments, measurement_required=True)
    chain_names = (
        "--readiness",
        "--baseline",
        "--pilot",
        "--calibration",
        "--measurement",
        "--decision",
        "--cost-input",
        "--cost-source",
    )
    chain = tuple(_option(arguments, name, required=True) for name in chain_names)
    if any(value is None for value in chain):
        code = "argument_missing"
        raise CliUsageError(code)
    paths = tuple(Path(value) for value in chain if value is not None)
    _ = validate_gate(
        GatePaths(
            readiness=paths[0],
            baseline=paths[1],
            pilot=paths[2],
            calibration=paths[3],
            measurement=paths[4],
            decision=paths[5],
            cost_input=paths[6],
            cost_source=paths[7],
        )
    )
    stop_raw = _option(arguments, "--stop-after", required=True)
    if stop_raw is None:
        code = "argument_missing"
        raise CliUsageError(code)
    try:
        stop_after = int(stop_raw)
    except ValueError as error:
        code = "argument_invalid"
        raise CliUsageError(code) from error
    resume_raw = _option(arguments, "--resume")
    if _backend(arguments) == "cpu-harness":
        # The CPU test harness was removed; only the live TRL trainer remains.
        code = "cpu_harness_removed"
        raise BackendError(code)
    from secllm_grpo.training.live_run import run_live_training  # noqa: PLC0415

    live = load_live_session(_option(arguments, "--live-session"))
    report = run_live_training(
        live,
        validated,
        stop_after=stop_after,
        resume=None if resume_raw is None else Path(resume_raw),
        preflight="--preflight" in arguments,
    )
    _ = sys.stdout.write(report.model_dump_json() + "\n")
    return 0


def _error(code: str) -> int:
    payload = {"allocation_started": False, "error_code": code}
    _ = sys.stderr.write(json.dumps(payload, sort_keys=True) + "\n")
    return 2


def main(argv: tuple[str, ...] | None = None) -> int:
    arguments = tuple(sys.argv[1:]) if argv is None else argv
    if not arguments:
        return _error("command_missing")
    try:
        command = _command(arguments[0])
        handlers: dict[Command, Callable[[tuple[str, ...]], int]] = {
            "run": _run,
        }
        return handlers[command](arguments[1:])
    except (
        BackendError,
        TrainerConfigError,
        CliUsageError,
        PilotGateError,
    ) as error:
        return _error(error.code)
    except FileExistsError:
        return _error("artifact_exists")
    except HarnessUnavailableError:
        return _error("harness_unavailable")


if __name__ == "__main__":
    raise SystemExit(main())
