"""The one list of engines this build can run — data only, no heavy imports.

Before this module the set of engines lived in several places that had to agree
by convention: ``engine.KNOWN_BACKENDS``, the branches of the bootstrap's install
and download steps, and ``engines.json`` in the repo root (what the Echokraut
plugin offers in its dropdown). A test now holds ``engines.json`` against this
list, and the bootstrap asks it which venv and which download a given engine
needs (plan ``docs/plans/qwen3-und-lazy-install.md`` §3.1).

Importable from the bootstrap (stdlib-only interpreter) and from both venvs, so
it must stay free of torch/transformers imports.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineSpec:
    id: str
    """Value of ``--tts-backend``; identical to the ``id`` in ``engines.json``."""
    env: str
    """venv group the engine lives in. Engines in one group share a venv and
    must therefore agree on their dependencies (transformers above all)."""
    model_module: str
    """``python -m <module>`` downloads this engine's weights (idempotent)."""
    per_language: bool = False
    """True when the engine loads one model per language (F5's finetunes), so a
    language switch needs a download of its own."""


CLASSIC_ENV = "classic"

ENGINES: dict[str, EngineSpec] = {
    spec.id: spec
    for spec in (
        EngineSpec("f5", CLASSIC_ENV, "src.models", per_language=True),
        EngineSpec("xtts", CLASSIC_ENV, "src.xtts_backend"),
        EngineSpec("moss", CLASSIC_ENV, "src.moss_backend"),
    )
}

KNOWN_BACKENDS: tuple[str, ...] = tuple(ENGINES)


def spec_for(backend: str) -> EngineSpec:
    """The spec of ``backend``; ``ValueError`` listing the valid names otherwise.

    Refusing is deliberate (2026-09-09): F5 used to be both the default and the
    last branch, so an unknown name silently became F5 — wrong voice, no error.
    """
    try:
        return ENGINES[backend]
    except KeyError:
        raise ValueError(
            f"unknown tts_backend {backend!r} — known backends: {', '.join(KNOWN_BACKENDS)}"
        ) from None
