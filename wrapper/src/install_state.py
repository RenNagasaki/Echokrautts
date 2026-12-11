"""The install state of a bootstrap-managed wrapper folder, in one place.

The bootstrap writes it (markers in ``.state/``, one venv per group, the cached
hardware detection) and the uninstall code reads and removes it. Both must agree
on every name, so neither keeps its own copy. Every function takes the
directories as parameters: the bootstrap passes its module-level paths, tests
and the server pass their own.

Stdlib only: the bootstrap imports this before any venv exists.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Callable, Iterable

from . import engines

DONE_SUFFIX = ".done"
DETECTION_FILE = "detection.json"
TRASH_DIRNAME = ".echokrautts-trash"
TRASH_MARKER = ".echokrautts-trash.marker"

_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003


# ------------------------------------------------------------------- markers
def deps_marker(group: str) -> str:
    """venv of ``group`` built and its foundation (torch, transformers) verified."""
    return f"deps-{group}{DONE_SUFFIX}"


def engine_marker(engine_id: str) -> str:
    """Engine package installed into its group's venv and verified importable."""
    return f"engine-{engine_id}{DONE_SUFFIX}"


def model_marker(spec: engines.EngineSpec, language: str, config=None) -> str:
    """Weights on disk: per language for engines with one model per language,
    and per variant (``spec.model_variant``, e.g. Pocket's layers + revision;
    long values such as a commit are cut to 12 characters)."""
    marker = f"model-{spec.id}-{language}" if spec.per_language else f"model-{spec.id}"
    if config is not None:
        for field in spec.model_variant:
            marker += f"-{str(getattr(config, field))[:12]}"
    return marker + DONE_SUFFIX


def model_marker_glob(spec: engines.EngineSpec) -> str:
    """Glob of the model markers a (re)install of ``spec`` invalidates."""
    if spec.per_language:
        return f"model-{spec.id}-*{DONE_SUFFIX}"
    return f"model-{spec.id}{DONE_SUFFIX}"


def marker_path(state_dir: Path, name: str) -> Path:
    """The file of marker ``name``; the ``.done`` suffix is added when missing."""
    if not name.endswith(DONE_SUFFIX):
        name += DONE_SUFFIX
    return Path(state_dir) / name


def model_markers(state_dir: Path, spec: engines.EngineSpec) -> list[Path]:
    """Every model marker file of exactly ``spec.id``, whatever its language or variant.

    ``model-<id>-*`` would also match the markers of a longer id that starts with
    ``<id>-``; those are dropped, so removing one engine never touches another's.
    """
    state = Path(state_dir)
    if not state.is_dir():
        return []
    longer = [other for other in engines.ENGINES if other != spec.id and other.startswith(spec.id + "-")]
    found = []
    for path in state.iterdir():
        name = path.name
        if not _is_marker_of(name, spec.id):
            continue
        if any(_is_marker_of(name, other) for other in longer):
            continue
        found.append(path)
    return sorted(found)


def _is_marker_of(name: str, engine_id: str) -> bool:
    return name == f"model-{engine_id}{DONE_SUFFIX}" or (
        name.startswith(f"model-{engine_id}-") and name.endswith(DONE_SUFFIX)
    )


def installed_engines(state_dir: Path) -> list[str]:
    """Known engine ids with an engine marker, in registry order."""
    return [
        engine_id for engine_id in engines.ENGINES
        if marker_path(state_dir, engine_marker(engine_id)).is_file()
    ]


def is_managed(state_dir: Path) -> bool:
    """True for a bootstrap install; the Docker image has no ``.state``."""
    return Path(state_dir).is_dir()


# ------------------------------------------------------------- venv, detection
def venv_dir(wrapper_root: Path, group: str) -> Path:
    """The venv of a group. ``classic`` keeps the historical ``.venv`` so every
    existing install stays valid; any other group gets ``.venv-<group>``."""
    root = Path(wrapper_root)
    return root / ".venv" if group == engines.CLASSIC_GROUP else root / f".venv-{group}"


def detection_path(state_dir: Path) -> Path:
    return Path(state_dir) / DETECTION_FILE


def detection_backend(state_dir: Path) -> str:
    """``backend`` of the cached detection, ``""`` when absent or unreadable."""
    try:
        data = json.loads(detection_path(state_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    backend = data.get("backend") if isinstance(data, dict) else None
    return backend if isinstance(backend, str) else ""


# -------------------------------------------------------------- models folder
def norm(path: Path | str) -> str:
    """``path`` with every link resolved and case folded where the OS ignores case."""
    return os.path.normcase(os.path.realpath(os.fspath(path)))


def inside(child: str, parent: str) -> bool:
    """``child`` lies strictly below ``parent``; both already :func:`norm`-ed."""
    return child.startswith(parent.rstrip(os.sep) + os.sep)


def existing_parent(path: Path) -> Path:
    """``path`` itself or its nearest ancestor that exists."""
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return probe


def models_dir_problem(models_path: Path, wrapper_root: Path) -> str | None:
    """Why deleting below ``models_path`` would be unsafe; None when it is safe.

    A models folder set to a drive root, the home folder or the wrapper itself
    would turn "the engine's own folders" into folders of everything else.
    """
    models = norm(models_path)
    root = norm(wrapper_root)
    if os.path.dirname(models) == models:
        return f"models folder {models_path} is a filesystem root"
    if models == norm(Path.home()):
        return f"models folder {models_path} is the home folder"
    if models == root:
        return f"models folder {models_path} is the wrapper folder"
    if inside(root, models):
        return f"models folder {models_path} contains the wrapper folder"
    return None


def cache_dir_problem(cache_path: Path, models_path: Path, samples_path: Path, wrapper_root: Path) -> str | None:
    """Why deleting an engine folder below the response cache root ``cache_path``
    would be unsafe; None when it is safe.

    The cache root is a user setting that may point anywhere, so it gets the
    models folder's checks plus: it must not hold the models or samples folder.
    """
    cache = norm(cache_path)
    root = norm(wrapper_root)
    if os.path.dirname(cache) == cache:
        return f"response cache folder {cache_path} is a filesystem root"
    if cache == norm(Path.home()):
        return f"response cache folder {cache_path} is the home folder"
    if cache == root:
        return f"response cache folder {cache_path} is the wrapper folder"
    if inside(root, cache):
        return f"response cache folder {cache_path} contains the wrapper folder"
    for name, path in (("models", models_path), ("samples", samples_path)):
        other = norm(path)
        if cache == other:
            return f"response cache folder {cache_path} is the {name} folder"
        if inside(other, cache):
            return f"response cache folder {cache_path} contains the {name} folder"
    return None


def config_cache_dir_problem(config, wrapper_root: Path) -> str | None:
    """:func:`cache_dir_problem` for the folders of ``config``."""
    return cache_dir_problem(config.response_cache_path, config.models_path, config.samples_path, wrapper_root)


# --------------------------------------------------------------------- trash
def trash_roots(config, wrapper_root: Path) -> list[Path]:
    """Folders whose trash may be purged: the wrapper root always, the models
    folder and the response cache root each only when found safe."""
    roots = [Path(wrapper_root)]
    if models_dir_problem(config.models_path, wrapper_root) is None:
        roots.append(Path(config.models_path))
    if config_cache_dir_problem(config, wrapper_root) is None:
        roots.append(Path(config.response_cache_path))
    return roots


def is_our_trash(trash: Path) -> bool:
    """``trash`` carries our marker file, so whatever is in it, we put there."""
    return (Path(trash) / TRASH_MARKER).is_file()


def trash_entries(root: Path) -> list[Path]:
    """What earlier uninstalls left in ``<root>/.echokrautts-trash``; empty when
    the folder is missing, unreadable or not ours."""
    trash = Path(root) / TRASH_DIRNAME
    if not is_our_trash(trash):
        return []
    return [p for p in _entries(trash) if p.name != TRASH_MARKER]


def trash_dir(root: Path) -> Path:
    """``<root>/.echokrautts-trash``, created with the marker file that proves it is ours."""
    trash = Path(root) / TRASH_DIRNAME
    trash.mkdir(parents=True, exist_ok=True)
    marker = trash / TRASH_MARKER
    if not marker.exists():
        marker.write_text("echokrautts trash, safe to delete\n", encoding="utf-8")
    return trash


def long_path(path: Path) -> str:
    """``path`` absolute, with the ``\\\\?\\`` prefix on Windows so paths past 260
    characters (deep venvs) still work."""
    text = os.path.abspath(os.fspath(path))
    if sys.platform == "win32" and not text.startswith("\\\\?\\"):
        return "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text
    return text


def is_link_stat(st: os.stat_result) -> bool:
    """A symlink or a Windows junction, from an ``lstat`` result."""
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT


def _is_link(path: str) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return is_link_stat(st)


def _retry_writable(func, path, _exc) -> None:
    # Windows refuses to delete read-only files; clear the bit and try once more.
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    func(path)


def remove_path(path: Path) -> None:
    """Delete a file, a link (as a link, never its target) or a whole tree.

    Raises ``OSError`` when something stays.
    """
    text = long_path(path)
    if _is_link(text):
        try:
            os.unlink(text)
        except OSError:
            os.rmdir(text)
        return
    if os.path.isdir(text):
        if sys.version_info >= (3, 12):
            shutil.rmtree(text, onexc=_retry_writable)
        else:
            shutil.rmtree(text, onerror=_retry_writable)
        return
    try:
        os.unlink(text)
    except PermissionError:
        os.chmod(text, stat.S_IWRITE | stat.S_IREAD)
        os.unlink(text)


def purge_trash(root: Path, remove: Callable[[Path], None] = remove_path) -> list[Path]:
    """Delete what earlier uninstalls left in ``<root>/.echokrautts-trash``.

    Best effort, never raises for a single entry. Only a folder carrying our
    marker file is touched. Returns the entries that stayed.
    """
    trash = Path(root) / TRASH_DIRNAME
    if not is_our_trash(trash):
        return []
    stayed = []
    for entry in sorted(trash_entries(root)):
        try:
            remove(entry)
        except OSError:
            stayed.append(entry)
            continue
        if os.path.lexists(entry):
            stayed.append(entry)
    if not stayed:
        try:
            (trash / TRASH_MARKER).unlink()
            trash.rmdir()
        except OSError:
            pass
    return stayed


def _entries(folder: Path) -> Iterable[Path]:
    try:
        return list(folder.iterdir())
    except OSError:
        return []
