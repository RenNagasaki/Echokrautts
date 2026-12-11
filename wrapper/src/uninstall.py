"""Inventory and uninstall of one engine (plan 2026-12-07-engine-uninstall).

An engine's footprint is its weights (``model_paths`` of its model modules), its
response cache folder ``<response cache root>/<id>`` and, when no other
installed engine shares it, its group's venv. Everything is
computed and guarded before anything is touched; then the markers go first, so
an interrupted uninstall can only ever look "not installed" to the bootstrap,
and each target leaves its place with ONE rename into a trash folder on the same
volume before the trash is deleted.

``GET /engines`` and ``POST /engines/{id}/uninstall`` in :mod:`server` are the
only callers; both run this off the event loop.
"""

from __future__ import annotations

import importlib
import os
import shutil
import stat
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import asr, engines, hfcache, install_state, ndjson

ROOT_WRAPPER = "wrapper"
ROOT_MODELS = "models"
ROOT_CACHE = "cache"

QWEN_DIRNAME = "qwen"
HF_TOKEN_FILES = ("token", "stored_tokens")


class UninstallError(Exception):
    """A refusal before anything was touched; ``reason`` is the HTTP reason code."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True)
class Target:
    path: Path
    root_label: str
    root: Path
    venv: bool = False

    def relative(self) -> str:
        return Path(os.path.relpath(self.path, self.root)).as_posix()


@dataclass
class Plan:
    spec: engines.EngineSpec
    group: str
    venv_goes: bool
    targets: list[Target] = field(default_factory=list)
    blocked: list[tuple[Target, str]] = field(default_factory=list)


@dataclass
class _Context:
    config: object
    wrapper_root: Path
    state_dir: Path
    active_id: str
    backend: str
    installed: list[str]
    models_ok: bool
    cache_ok: bool

    @property
    def models_path(self) -> Path:
        return Path(self.config.models_path)

    @property
    def cache_path(self) -> Path:
        return Path(self.config.response_cache_path)

    @property
    def problem(self) -> Optional[str]:
        if not self.models_ok:
            return "unsafe_models_dir"
        if not self.cache_ok:
            return "unsafe_cache_dir"
        return None


# ----------------------------------------------------------------- the guard
def _norm_entry(path: Path | str) -> str:
    """The parent resolved, the last part kept: a link is judged where it sits."""
    text = os.path.abspath(os.fspath(path))
    return os.path.join(install_state.norm(os.path.dirname(text)), os.path.normcase(os.path.basename(text)))


def guard_target(
    target: Path,
    models_path: Path,
    venv_dirs: list[Path],
    shared: list[Path],
    shared_roots: list[Path],
    cache_path: Optional[Path] = None,
) -> Optional[str]:
    """Why ``target`` must not be deleted; None when it may.

    ``shared``: the target is or sits inside a shared entry (not ours, skip
    quietly). ``outside_models_dir``: neither strictly below ``models_path``,
    nor strictly below ``cache_path`` (the response cache root), nor one of the
    wrapper's venvs. ``shared_root``: a shared root itself
    (``models/.locks``); entries inside one are fine. ``contains_shared``: the
    target holds a shared entry or root.
    """
    t = _norm_entry(target)
    venvs = {_norm_entry(v) for v in venv_dirs}
    allowed = [install_state.norm(models_path)]
    if cache_path is not None:
        allowed.append(install_state.norm(cache_path))
    if t not in venvs and not any(install_state.inside(t, root) for root in allowed):
        return "outside_models_dir"
    for entry in shared:
        s = _norm_entry(entry)
        if t == s or install_state.inside(t, s):
            return "shared"
        if install_state.inside(s, t):
            return "contains_shared"
    for root in shared_roots:
        s = _norm_entry(root)
        if t == s:
            return "shared_root"
        if install_state.inside(s, t):
            return "contains_shared"
    return None


# ------------------------------------------------------------------- sizes
def tree_bytes(path: Path) -> int:
    """Bytes deleting ``path`` would free: links are not followed, a file with
    more than one hard link (uv links venv files from its cache) counts 0, an
    entry that vanishes mid-walk is skipped."""
    start = install_state.long_path(path)
    try:
        st = os.lstat(start)
    except OSError:
        return 0
    if install_state.is_link_stat(st):
        return 0
    if not stat.S_ISDIR(st.st_mode):
        return _file_bytes(st)
    total = 0
    stack = [start]
    while stack:
        folder = stack.pop()
        try:
            it = os.scandir(folder)
        except OSError:
            continue
        with it:
            for entry in it:
                # DirEntry.stat() reports st_nlink == 0 on Windows; lstat has the real count.
                try:
                    st = os.lstat(entry.path)
                except OSError:
                    continue
                if install_state.is_link_stat(st):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    stack.append(entry.path)
                else:
                    total += _file_bytes(st)
    return total


def _file_bytes(st: os.stat_result) -> int:
    return st.st_size if st.st_nlink <= 1 else 0


# ------------------------------------------------------------------ planning
def engine_paths(config, engine_id: str) -> list[Path]:
    """Union of ``model_paths`` of the engine's model modules; ``ValueError`` for a bad config entry."""
    spec = engines.ENGINES[engine_id]
    paths: list[Path] = []
    for module_name in (spec.model_module, *spec.optional_model_modules):
        module = importlib.import_module(module_name)
        paths.extend(Path(p) for p in module.model_paths(config, engine_id))
    return list(dict.fromkeys(paths))


def _context(config, wrapper_root: Path, state_dir: Path, active_id: str) -> _Context:
    installed = install_state.installed_engines(state_dir)
    if active_id in engines.ENGINES and active_id not in installed:
        installed.append(active_id)
    return _Context(
        config=config,
        wrapper_root=Path(wrapper_root),
        state_dir=Path(state_dir),
        active_id=active_id,
        backend=install_state.detection_backend(state_dir),
        installed=installed,
        models_ok=install_state.models_dir_problem(config.models_path, wrapper_root) is None,
        cache_ok=install_state.config_cache_dir_problem(config, wrapper_root) is None,
    )


def _fixed_shared(ctx: _Context) -> list[Path]:
    models = ctx.models_path
    return [
        *hfcache.repo_cache_paths(models, asr.WHISPER_MODEL),
        models / "xet",
        *(models / name for name in HF_TOKEN_FILES),
        Path(ctx.config.custom_model_path),
        Path(ctx.config.samples_path),
    ]


def _shared_roots(ctx: _Context) -> list[Path]:
    models = ctx.models_path
    return [
        models,
        models / ".locks",
        hfcache.modules_cache(models),
        hfcache.remote_code_dir(models),
        models / "tts",
        ctx.cache_path,
    ]


def _plan(ctx: _Context, engine_id: str) -> Plan:
    spec = engines.ENGINES[engine_id]
    others = [e for e in ctx.installed if e != engine_id]
    group = engines.group_for(spec, ctx.backend)
    venv_goes = not any(engines.group_for(engines.ENGINES[o], ctx.backend) == group for o in others)
    plan = Plan(spec=spec, group=group, venv_goes=venv_goes)

    own = engine_paths(ctx.config, engine_id)
    shared = _fixed_shared(ctx)
    for other in others:
        shared.extend(engine_paths(ctx.config, other))
    shared.extend(ctx.cache_path / other for other in engines.ENGINES if other != engine_id)
    if spec.group == engines.QWEN_GROUP and not any(engines.ENGINES[o].group == engines.QWEN_GROUP for o in others):
        own.append(ctx.models_path / QWEN_DIRNAME)

    candidates: list[Target] = []
    if ctx.models_ok:
        candidates += [Target(p, ROOT_MODELS, ctx.models_path) for p in own]
    if ctx.models_ok and ctx.cache_ok:
        candidates.append(Target(ctx.cache_path / engine_id, ROOT_CACHE, ctx.cache_path))
    if venv_goes:
        venv = install_state.venv_dir(ctx.wrapper_root, group)
        candidates.append(Target(venv, ROOT_WRAPPER, ctx.wrapper_root, venv=True))

    venv_dirs = [install_state.venv_dir(ctx.wrapper_root, g) for g in engines.GROUPS]
    roots = _shared_roots(ctx)
    for target in _outermost(candidates):
        if not os.path.lexists(install_state.long_path(target.path)):
            continue
        reason = guard_target(target.path, ctx.models_path, venv_dirs, shared, roots, ctx.cache_path)
        if reason == "shared":
            continue
        if reason is not None:
            plan.blocked.append((target, reason))
        else:
            plan.targets.append(target)
    return plan


def _outermost(targets: list[Target]) -> list[Target]:
    normed = [(_norm_entry(t.path), t) for t in targets]
    keep: dict[str, Target] = {}
    for key, target in normed:
        if any(install_state.inside(key, other) for other, _ in normed if other != key):
            continue
        keep.setdefault(key, target)
    return list(keep.values())


def _contains_prefix(target: Target) -> bool:
    prefix = install_state.norm(Path(sys.prefix).resolve())
    for key in {_norm_entry(target.path), install_state.norm(target.path)}:
        if prefix == key or install_state.inside(prefix, key):
            return True
    return False


def _prepare(config, wrapper_root: Path, state_dir: Path, engine_id: str, active_id: str) -> tuple[_Context, Plan]:
    if engine_id not in engines.ENGINES:
        raise UninstallError("unknown_engine", f"unknown engine {engine_id!r}")
    if not install_state.is_managed(state_dir):
        raise UninstallError("not_managed", "this wrapper is not a bootstrap install (no .state folder)")
    problem = install_state.models_dir_problem(config.models_path, wrapper_root)
    if problem is not None:
        raise UninstallError("unsafe_models_dir", problem)
    problem = install_state.config_cache_dir_problem(config, wrapper_root)
    if problem is not None:
        raise UninstallError("unsafe_cache_dir", problem)
    ctx = _context(config, wrapper_root, state_dir, active_id)
    try:
        plan = _plan(ctx, engine_id)
    except ValueError as exc:
        raise UninstallError("invalid_config", str(exc)) from None
    if engine_id == active_id:
        raise UninstallError("active_engine", f"{plan.spec.name} is the active engine")
    for target in plan.targets:
        if _contains_prefix(target):
            raise UninstallError(
                "active_engine", f"{target.relative()} holds the running interpreter ({sys.prefix})"
            )
    return ctx, plan


def check(config, wrapper_root: Path, state_dir: Path, engine_id: str, active_id: str) -> None:
    """Raise the :class:`UninstallError` :func:`uninstall` would raise, touch nothing."""
    _prepare(config, wrapper_root, state_dir, engine_id, active_id)


# ----------------------------------------------------------------- inventory
def inventory(config, wrapper_root: Path, state_dir: Path, active_id: str) -> dict:
    """What each engine occupies and whether it can be removed now."""
    managed = install_state.is_managed(state_dir)
    ctx = _context(config, wrapper_root, state_dir, active_id)
    sizes: dict[str, int] = {}

    def size(path: Path) -> int:
        key = _norm_entry(path)
        if key not in sizes:
            sizes[key] = tree_bytes(path)
        return sizes[key]

    rows = []
    for engine_id, spec in engines.ENGINES.items():
        installed = engine_id in ctx.installed
        active = engine_id == active_id
        row = {
            "id": engine_id,
            "name": spec.name,
            "group": engines.group_for(spec, ctx.backend),
            "installed": installed,
            "active": active,
            "model_bytes": 0,
            "venv_bytes": 0,
            "cache_bytes": 0,
            "removable": False,
            "blocked_by": [],
            "problem": ctx.problem,
        }
        try:
            plan = _plan(ctx, engine_id)
        except ValueError:
            row["problem"] = "invalid_config"
            rows.append(row)
            continue
        row["model_bytes"] = sum(size(t.path) for t in plan.targets if t.root_label == ROOT_MODELS)
        row["venv_bytes"] = sum(size(t.path) for t in plan.targets if t.venv)
        row["cache_bytes"] = sum(size(t.path) for t in plan.targets if t.root_label == ROOT_CACHE)
        row["blocked_by"] = [t.relative() for t, _ in plan.blocked]
        row["removable"] = (
            managed
            and not active
            and row["problem"] is None
            and not row["blocked_by"]
            and (installed or row["model_bytes"] + row["venv_bytes"] > 0)
        )
        rows.append(row)
    trash = sum(
        size(entry)
        for root in install_state.trash_roots(config, wrapper_root)
        for entry in install_state.trash_entries(Path(root))
    )
    return {"managed": managed, "active": active_id, "trash_bytes": trash, "engines": rows}


# ----------------------------------------------------------------- uninstall
def _rename(src: Path, dst: Path) -> None:
    os.rename(install_state.long_path(src), install_state.long_path(dst))


def _our_trash(root: Path) -> Optional[Path]:
    """The trash folder of ``root``; None when one exists without our marker file,
    which is never adopted: whatever is in it, we did not put there."""
    folder = Path(root) / install_state.TRASH_DIRNAME
    if os.path.lexists(folder) and not install_state.is_our_trash(folder):
        return None
    return install_state.trash_dir(root)


def _volume_roots(roots: list[Path], device: Callable[[Path], int]) -> list[Path]:
    seen: dict[object, Path] = {}
    for root in roots:
        try:
            key: object = device(install_state.existing_parent(root))
        except OSError:
            key = ("unknown", str(root))
        seen.setdefault(key, Path(root))
    return list(seen.values())


def _free(disk_usage, path: Path) -> Optional[int]:
    """Free bytes on the volume of ``path``; None when the OS cannot say, so a
    failed measurement never costs the client the uninstall result."""
    try:
        return int(disk_usage(install_state.existing_parent(path)).free)
    except OSError:
        return None


def uninstall(
    config,
    wrapper_root: Path,
    state_dir: Path,
    engine_id: str,
    active_id: str,
    disk_usage=shutil.disk_usage,
    *,
    rename: Callable[[Path, Path], None] = _rename,
    remove: Callable[[Path], None] = install_state.remove_path,
    device: Callable[[Path], int] = lambda path: os.stat(path).st_dev,
) -> dict:
    """Remove one engine that is not the active one; raises :class:`UninstallError`."""
    ndjson.log(f"engine uninstall start: {engine_id}")
    ctx, plan = _prepare(config, wrapper_root, state_dir, engine_id, active_id)
    wrapper_root, state_dir = ctx.wrapper_root, ctx.state_dir
    volumes = _volume_roots([wrapper_root, ctx.models_path, ctx.cache_path], device)
    free_before = [_free(disk_usage, v) for v in volumes]

    trash_roots = install_state.trash_roots(config, wrapper_root)
    for root in trash_roots:
        install_state.purge_trash(root, remove)

    removed: list[dict] = []
    left: list[dict] = [
        {"path": t.relative(), "root": t.root_label, "reason": reason, "bytes": 0}
        for t, reason in plan.blocked
    ]
    markers = [
        *install_state.model_markers(state_dir, plan.spec),
        install_state.marker_path(state_dir, install_state.engine_marker(engine_id)),
    ]
    if plan.venv_goes:
        markers.append(install_state.marker_path(state_dir, install_state.deps_marker(plan.group)))
    markers_removed: list[str] = []
    marker_failed = False
    for marker in markers:
        try:
            marker.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            marker_failed = True
            left.append({"path": marker.name, "root": "state", "reason": "marker_failed", "bytes": 0})
            continue
        markers_removed.append(marker.name)

    freed = 0
    if marker_failed:
        # A target must never go while a marker still claims it is installed.
        left += [
            {"path": t.relative(), "root": t.root_label, "reason": "marker_failed", "bytes": 0}
            for t in plan.targets
        ]
    else:
        for target in plan.targets:
            nbytes = tree_bytes(target.path)
            try:
                trash = _our_trash(target.root)
            except OSError as exc:
                left.append({"path": target.relative(), "root": target.root_label,
                             "reason": "trash_failed", "bytes": nbytes, "error": str(exc)})
                continue
            if trash is None:
                left.append({"path": target.relative(), "root": target.root_label,
                             "reason": "foreign_trash", "bytes": nbytes})
                continue
            destination = trash / f"{target.path.name}-{uuid.uuid4().hex[:12]}"
            try:
                rename(target.path, destination)
            except OSError as exc:
                left.append({"path": target.relative(), "root": target.root_label,
                             "reason": "rename_failed", "bytes": nbytes, "error": str(exc)})
                continue
            freed += nbytes
            removed.append({"path": target.relative(), "root": target.root_label, "bytes": nbytes,
                            "_trash": destination})
        for root in trash_roots:
            install_state.purge_trash(root, remove)
        for entry in removed:
            destination = entry.pop("_trash")
            if os.path.lexists(install_state.long_path(destination)):
                left.append({"path": entry["path"], "root": entry["root"], "reason": "trash_pending",
                             "bytes": tree_bytes(destination)})

    result = {
        "engine": engine_id,
        "status": "partial" if left else "ok",
        "freed_bytes": freed,
        "disk": [
            {"path": str(v), "free_before": before, "free_after": _free(disk_usage, v)}
            for v, before in zip(volumes, free_before)
        ],
        "removed": removed,
        "left": left,
        "markers": markers_removed,
    }
    ndjson.log(
        f"engine uninstall done: {engine_id} status={result['status']} freed_bytes={freed} "
        f"removed={len(removed)} left={len(left)}",
        level="info" if not left else "warning",
    )
    return result
