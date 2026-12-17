from __future__ import annotations

import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from random import Random
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Literal, Self, final

from secllm_grpo.trajectory.trajectory import ExactTrajectoryRecorder

if TYPE_CHECKING:
    from pathlib import Path

    from secllm_grpo.rollout.rollout_schema import RawRolloutResult

type SignalHandler = (
    Callable[[int, FrameType | None], None] | signal.Handlers | int | None
)


@dataclass(frozen=True, slots=True)
class ExecutionReceipt:
    registered_environments: int
    registered_runtimes: int
    registered_results: int


@dataclass(frozen=True, slots=True)
class RowExecution:
    result: RawRolloutResult
    receipt: ExecutionReceipt


@final
class MonotonicDeadline:
    __slots__ = ("deadline", "started")

    def __init__(self, timeout_seconds: float) -> None:
        """Store a monotonic deadline for one row runtime."""
        self.started = time.monotonic()
        self.deadline = self.started + timeout_seconds


@final
class MutableCounters:
    __slots__ = ("edits", "nudges", "verifier_attempts")

    def __init__(self) -> None:
        """Create mutable counters owned by one row runtime."""
        self.edits = 0
        self.nudges = 0
        self.verifier_attempts = 0


@final
class RowRuntime:
    __slots__ = (
        "agent_state",
        "counters",
        "environment",
        "recorder",
        "rng",
        "timer",
        "workspace",
    )

    def __init__(self, workspace: Path, seed: int, timeout_seconds: float) -> None:
        """Create the mutable state graph for one completion row."""
        self.workspace = workspace
        self.environment: dict[str, int] = {}
        self.agent_state: dict[str, int] = {}
        self.counters = MutableCounters()
        self.timer = MonotonicDeadline(timeout_seconds)
        self.recorder = ExactTrajectoryRecorder()
        self.rng = Random(seed)

    def identity_tuple(self) -> tuple[int, ...]:
        return (
            id(self),
            id(self.environment),
            id(self.agent_state),
            id(self.counters),
            id(self.recorder),
            id(self.timer),
            id(self.rng),
        )


@final
class PosixRowDeadline:
    __slots__ = (
        "_active",
        "_previous_handler",
        "_previous_timer",
        "_started",
        "_timeout",
    )

    def __init__(self, timeout_seconds: float) -> None:
        """Bind one synchronous row call to a restorable POSIX deadline."""
        self._timeout = timeout_seconds
        self._started = 0.0
        self._previous_handler: SignalHandler = None
        self._previous_timer = (0.0, 0.0)
        self._active = False

    def __enter__(self) -> Self:
        self._started = time.monotonic()
        try:
            self._previous_handler = signal.signal(signal.SIGALRM, _raise_timeout)
        except (OSError, ValueError) as error:
            raise TimeoutError from error
        try:
            self._previous_timer = signal.setitimer(signal.ITIMER_REAL, self._timeout)
        except (OSError, ValueError) as error:
            self._restore_handler()
            raise TimeoutError from error
        self._active = True
        return self

    def __exit__(
        self,
        _exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> Literal[False]:
        if self._active:
            self._restore_timer()
            self._restore_handler()
            self._active = False
        return False

    def _restore_timer(self) -> None:
        _ = signal.setitimer(signal.ITIMER_REAL, 0.0)
        delay, interval = self._previous_timer
        remaining = max(0.0, delay - (time.monotonic() - self._started))
        if remaining > 0.0 or interval > 0.0:
            _ = signal.setitimer(signal.ITIMER_REAL, remaining, interval)

    def _restore_handler(self) -> None:
        _ = signal.signal(signal.SIGALRM, self._previous_handler)


def _raise_timeout(_signum: int, _frame: FrameType | None) -> None:
    raise TimeoutError
