from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from secllm_grpo.harness.port import install_harness
from tests.fake_harness import FAKE_HARNESS

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def fake_agent_harness() -> Iterator[None]:
    """Run every test against the stand-in harness with a passing verifier."""
    FAKE_HARNESS.verifier_passes = True
    install_harness(FAKE_HARNESS)
    yield
    install_harness(None)
