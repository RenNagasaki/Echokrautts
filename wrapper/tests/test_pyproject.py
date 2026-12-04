"""The wrapper's own dependency bounds, installed into every engine venv by the bootstrap."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _requirement(name: str) -> Requirement:
    deps = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["dependencies"]
    matches = [r for r in map(Requirement, deps) if r.name == name]
    assert len(matches) == 1, f"{name} listed {len(matches)} times in {deps}"
    return matches[0]


@pytest.mark.parametrize("version, allowed", [("1.44.0", True), ("1.45.2", True), ("1.46.0", False), ("1.47.0", False)])
def test_opentelemetry_api_stays_below_the_release_that_breaks_fastapi(version: str, allowed: bool) -> None:
    assert _requirement("opentelemetry-api").specifier.contains(version) is allowed
