"""What the container entrypoint needs to know about the ONE engine its image carries.

Run by ``docker/entrypoint.sh`` with the base image's system python from cwd
``/app/wrapper`` (``python3 -m src.container <command>``), so stdlib only:

* ``check``    refuses, before any download, what this image cannot serve (exit 2):
               a ``F5W_TTS_BACKEND`` naming another engine, an unknown engine id,
               and everything ``engines.install_refusal`` refuses natively.
* ``env``      prints ``export`` lines for ``F5W_TTS_BACKEND`` and the engine's
               ``EngineSpec.runtime_env``, for the entrypoint to ``eval``.
* ``download`` fetches the engine's weights with the venv python.
* ``venv``     prints the engine's venv directory (used by the Dockerfile).

The image names its engine and variant in ``ECHOKRAUTTS_ENGINE`` and
``ECHOKRAUTTS_VARIANT``; registry and build gpu_backend come from ``images.json``.
Messages are English: they go to the container log, like the entrypoint's own.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence, TextIO

from . import engines, install_state
from .config import WRAPPER_ROOT

IMAGES_FILE = Path("/app/docker/images.json")
SCHEMA_VERSION = 1
VENV_PYTHON = "/opt/venv/bin/python"
ENGINE_VAR = "ECHOKRAUTTS_ENGINE"
VARIANT_VAR = "ECHOKRAUTTS_VARIANT"
BACKEND_VAR = "F5W_TTS_BACKEND"
VARIANT_PREFERENCE = ("cuda", "rocm", "cpu")
EXIT_REFUSED = 2
EXIT_DOWNLOAD_FAILED = 1

Runner = Callable[[Sequence[str], Mapping[str, str]], int]
Detect = Callable[[object], str]


class Refusal(Exception):
    """The container must not start; the message says why and what to do instead."""


def _run(cmd: Sequence[str], env: Mapping[str, str]) -> int:
    return subprocess.call(list(cmd), env=dict(env))


def _detect(config) -> str:
    from . import gpu_detect

    return gpu_detect.detect_backend(config).backend


def load_images(path: Path = IMAGES_FILE) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != SCHEMA_VERSION:
        raise Refusal(f"{path}: unsupported schema version {data.get('version')!r}, expected {SCHEMA_VERSION}")
    return data


def _valid_ids() -> str:
    return ", ".join(engines.KNOWN_BACKENDS)


def image_spec(environ: Mapping[str, str]) -> engines.EngineSpec:
    engine = environ.get(ENGINE_VAR, "")
    if engine not in engines.ENGINES:
        raise Refusal(
            f"{ENGINE_VAR}={engine!r} does not name a known engine; valid ids: {_valid_ids()}. "
            "Use a published per-engine image instead of overriding it."
        )
    return engines.ENGINES[engine]


def _image_entry(images: dict, engine: str, variant: str) -> dict:
    for image in images["images"]:
        if image["engine"] == engine and image["variant"] == variant:
            return image
    published = ", ".join(f"{i['engine']}-{i['variant']}" for i in images["images"])
    raise Refusal(f"no image for engine {engine} on variant {variant!r}; published: {published}")


def image_tag_for(images: dict, engine: str) -> str | None:
    """``<registry>:latest-<engine>-<variant>`` of the first variant (cuda, rocm, cpu) carrying ``engine``."""
    variants = {image["variant"] for image in images["images"] if image["engine"] == engine}
    for variant in VARIANT_PREFERENCE:
        if variant in variants:
            return f"{images['registry']}:latest-{engine}-{variant}"
    return None


def _check_requested(environ: Mapping[str, str], spec: engines.EngineSpec, images: dict) -> None:
    requested = environ.get(BACKEND_VAR, "")
    if not requested or requested == spec.id:
        return
    if requested not in engines.ENGINES:
        raise Refusal(f"{BACKEND_VAR}={requested!r} is not a known engine; valid ids: {_valid_ids()}.")
    tag = image_tag_for(images, requested)
    if tag is None:
        raise Refusal(
            f"{BACKEND_VAR}={requested} asks for {engines.ENGINES[requested].name}, but no published image "
            f"carries it. This image carries {spec.name} ({spec.id})."
        )
    raise Refusal(
        f"{BACKEND_VAR}={requested} asks for {engines.ENGINES[requested].name}, but this image carries "
        f"only {spec.name} ({spec.id}). Every image runs one engine: use {tag} "
        f"or remove {BACKEND_VAR}."
    )


def check(
    environ: Mapping[str, str],
    images_path: Path = IMAGES_FILE,
    detect: Detect = _detect,
    config_path: Path | None = None,
) -> None:
    """Raise :class:`Refusal` when this image must not start with ``environ``."""
    images = load_images(images_path)
    spec = image_spec(environ)
    _check_requested(environ, spec, images)

    from . import i18n
    from .config import load_config

    previous_language = i18n.active()
    try:
        config = load_config([], config_path=config_path, env=dict(environ))
        backend = detect(config)
        i18n.set_language("en")
        reason = engines.install_refusal(spec, backend, config)
    except ValueError as exc:
        raise Refusal(str(exc)) from None
    finally:
        i18n.set_language(previous_language)
    if not reason:
        return
    message = str(reason)
    if environ.get(VARIANT_VAR) == "cuda" and engines.unsupported_device_reason(spec, backend):
        message += (
            " This is a CUDA image: start it with --gpus all "
            "(needs the NVIDIA Container Toolkit on the host)."
        )
    raise Refusal(message)


def engine_env(spec: engines.EngineSpec) -> list[tuple[str, str]]:
    return [(BACKEND_VAR, spec.id), *spec.runtime_env]


def export_lines(spec: engines.EngineSpec) -> str:
    return "".join(f"export {name}={shlex.quote(value)}\n" for name, value in engine_env(spec))


def download_commands(spec: engines.EngineSpec, python: str = VENV_PYTHON) -> tuple[list[str], list[list[str]]]:
    """The required download and the optional ones, as argv lists."""
    required = [python, "-m", spec.model_module]
    if spec.per_language:
        required.append("--active-language")
    return required, [[python, "-m", module] for module in spec.optional_model_modules]


def download(environ: Mapping[str, str], runner: Runner = _run, out: TextIO = sys.stdout) -> int:
    spec = image_spec(environ)
    env = {**environ, **dict(engine_env(spec))}
    required, optional = download_commands(spec)
    print(f"[container] ensuring {spec.name} weights: {' '.join(required[1:])}", file=out, flush=True)
    code = runner(required, env)
    if code != 0:
        print(f"[container] {spec.name} weight download failed (exit {code})", file=sys.stderr, flush=True)
        return EXIT_DOWNLOAD_FAILED
    for cmd in optional:
        print(f"[container] ensuring optional {' '.join(cmd[1:])}", file=out, flush=True)
        code = runner(cmd, env)
        if code != 0:
            print(
                f"[container] optional download {cmd[-1]} failed (exit {code}); {spec.name} runs without it",
                file=out,
                flush=True,
            )
    return 0


def venv_path(environ: Mapping[str, str], images_path: Path = IMAGES_FILE, wrapper_root: Path = WRAPPER_ROOT) -> Path:
    spec = image_spec(environ)
    entry = _image_entry(load_images(images_path), spec.id, environ.get(VARIANT_VAR, ""))
    return install_state.venv_dir(wrapper_root, engines.group_for(spec, entry["gpu_backend"]))


def main(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
    runner: Runner = _run,
    detect: Detect = _detect,
    images_path: Path = IMAGES_FILE,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.container", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "env", "download", "venv"))
    args = parser.parse_args(argv)
    environ = os.environ if environ is None else environ
    out = out or sys.stdout
    err = err or sys.stderr
    try:
        if args.command == "check":
            check(environ, images_path, detect)
        elif args.command == "env":
            out.write(export_lines(image_spec(environ)))
        elif args.command == "download":
            return download(environ, runner, out)
        else:
            print(venv_path(environ, images_path), file=out)
    except Refusal as exc:
        print(f"[container] refused: {exc}", file=err, flush=True)
        return EXIT_REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(main())
