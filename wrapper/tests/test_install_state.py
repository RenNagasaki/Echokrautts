"""The shared install-state module (plan 2026-12-07-engine-uninstall, T1).

The bootstrap writes the install state and the uninstall code removes it, so
every name here must stay exactly what earlier bootstrap versions wrote: a
renamed marker would make an existing install look uninstalled.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src import engines, install_state
from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = WRAPPER_ROOT.parent


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bootstrap(monkeypatch, tmp_path):
    mod = _load_script(WRAPPER_ROOT / "bootstrap" / "bootstrap.py", "bootstrap_install_state_under_test")
    monkeypatch.setattr(mod, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(mod, "WRAPPER_ROOT", tmp_path)
    logs: list[tuple[str, str]] = []
    monkeypatch.setattr(mod.ndjson, "log", lambda message, level="info": logs.append((level, message)))
    monkeypatch.setattr(mod.ndjson, "progress", lambda *a, **k: None)
    mod._logs = logs
    return mod


def _touch(path: Path, size: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


# ------------------------------------------------------------------- markers
def test_deps_and_engine_marker_names():
    assert install_state.deps_marker("classic") == "deps-classic.done"
    assert install_state.deps_marker("qwen") == "deps-qwen.done"
    assert install_state.engine_marker("qwen-0.6b") == "engine-qwen-0.6b.done"


def test_model_marker_names_per_language_variant_and_single():
    pocket = engines.ENGINES["pocket"]
    config = Config(pocket_layers=24, pocket_revision="0123456789abcdef0123")
    assert install_state.model_marker(engines.ENGINES["f5"], "de") == "model-f5-de.done"
    assert install_state.model_marker(engines.ENGINES["xtts"], "de") == "model-xtts.done"
    assert install_state.model_marker(engines.ENGINES["omnivoice"], "", Config()) == "model-omnivoice.done"
    assert install_state.model_marker(pocket, "de", config) == "model-pocket-de-24-0123456789ab.done"
    assert install_state.model_marker(pocket, "de") == "model-pocket-de.done"


def test_bootstrap_names_are_the_module_names_without_suffix(bootstrap):
    pocket = engines.ENGINES["pocket"]
    config = Config(pocket_layers=6, pocket_revision="abc")
    assert bootstrap._deps_marker("omnivoice") == "deps-omnivoice"
    assert bootstrap._engine_marker("xtts") == "engine-xtts"
    assert bootstrap._model_marker(pocket, "en", config) == "model-pocket-en-6-abc"
    assert bootstrap._marker("deps-omnivoice") == bootstrap.STATE_DIR / "deps-omnivoice.done"


def test_model_marker_glob():
    assert install_state.model_marker_glob(engines.ENGINES["f5"]) == "model-f5-*.done"
    assert install_state.model_marker_glob(engines.ENGINES["moss"]) == "model-moss.done"


def test_marker_path_adds_the_suffix_once(tmp_path):
    assert install_state.marker_path(tmp_path, "python") == tmp_path / "python.done"
    assert install_state.marker_path(tmp_path, "deps-qwen.done") == tmp_path / "deps-qwen.done"


def test_bootstrap_clears_exactly_the_model_markers_of_the_glob(bootstrap):
    state = bootstrap.STATE_DIR
    for name in ("model-f5-de.done", "model-f5-en.done", "model-moss.done", "model-xtts.done"):
        _touch(state / name)
    bootstrap._clear_model_markers(engines.ENGINES["f5"])
    bootstrap._clear_model_markers(engines.ENGINES["moss"])
    assert sorted(p.name for p in state.iterdir()) == ["model-xtts.done"]


def test_model_markers_never_return_those_of_a_longer_id(tmp_path, monkeypatch):
    longer = engines.EngineSpec("pocket-big", "Pocket Big", engines.CLASSIC_GROUP, "src.pocket_backend",
                                per_language=True)
    monkeypatch.setitem(engines.ENGINES, "pocket-big", longer)
    for name in (
        "model-pocket-de-24-abc.done", "model-pocket.done", "model-pocket-en.done",
        "model-pocket-big-de.done", "model-pocket-big.done", "model-pocketx.done",
        "engine-pocket.done", "model-pocket-de.tmp",
    ):
        _touch(tmp_path / name)
    assert [p.name for p in install_state.model_markers(tmp_path, engines.ENGINES["pocket"])] == [
        "model-pocket-de-24-abc.done", "model-pocket-en.done", "model-pocket.done",
    ]
    assert [p.name for p in install_state.model_markers(tmp_path, longer)] == [
        "model-pocket-big-de.done", "model-pocket-big.done",
    ]


def test_model_markers_without_state_dir(tmp_path):
    assert install_state.model_markers(tmp_path / "missing", engines.ENGINES["f5"]) == []


def test_installed_engines_from_marker_files(tmp_path):
    for name in ("engine-xtts.done", "engine-f5.done", "engine-qwen-1.7b.done", "engine-gone.done",
                 "model-moss.done", "deps-classic.done"):
        _touch(tmp_path / name)
    assert install_state.installed_engines(tmp_path) == ["f5", "xtts", "qwen-1.7b"]
    assert install_state.installed_engines(tmp_path / "missing") == []


def test_is_managed(tmp_path):
    assert install_state.is_managed(tmp_path / ".state") is False
    (tmp_path / ".state").mkdir()
    assert install_state.is_managed(tmp_path / ".state") is True


# ---------------------------------------------------------- venv, detection
@pytest.mark.parametrize("group, folder", [
    ("classic", ".venv"), ("qwen", ".venv-qwen"), ("omnivoice", ".venv-omnivoice"), ("cpu", ".venv-cpu"),
])
def test_venv_dir_per_group(tmp_path, group, folder):
    assert install_state.venv_dir(tmp_path, group) == tmp_path / folder


def test_bootstrap_env_dir_delegates(bootstrap, tmp_path):
    assert bootstrap._env_dir("qwen") == tmp_path / ".venv-qwen"
    assert bootstrap._env_dir("cpu") == tmp_path / ".venv-cpu"


def test_detection_backend_reads_what_step_detect_writes(bootstrap, monkeypatch):
    det = bootstrap.gpu_detect.Detection(
        backend="rocm_win", device="cuda", torch_index_url="", extra_packages=[],
        max_workers_hint=1, detail="test",
    )
    monkeypatch.setattr(bootstrap.gpu_detect, "detect_backend", lambda config: det)
    bootstrap.step_detect(Config())
    assert install_state.detection_backend(bootstrap.STATE_DIR) == "rocm_win"


@pytest.mark.parametrize("content", [None, "{not json", "[1, 2]", '{"backend": 3}', '{"device": "cuda"}'])
def test_detection_backend_absent_or_unreadable_is_empty(tmp_path, content):
    if content is not None:
        (tmp_path / "detection.json").write_text(content, encoding="utf-8")
    assert install_state.detection_backend(tmp_path) == ""


# -------------------------------------------------------------- models folder
@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: folder))
    return folder


def test_models_dir_problem_refuses_root_home_wrapper_and_ancestor(tmp_path, home):
    wrapper = tmp_path / "install" / "echokrautts"
    wrapper.mkdir(parents=True)
    root = Path(os.path.abspath(os.sep))
    assert install_state.models_dir_problem(root, wrapper) == f"models folder {root} is a filesystem root"
    assert install_state.models_dir_problem(home, wrapper) == f"models folder {home} is the home folder"
    assert install_state.models_dir_problem(wrapper, wrapper) == f"models folder {wrapper} is the wrapper folder"
    ancestor = tmp_path / "install"
    assert install_state.models_dir_problem(ancestor, wrapper) == (
        f"models folder {ancestor} contains the wrapper folder"
    )


def test_models_dir_problem_accepts_normal_folders(tmp_path, home):
    wrapper = tmp_path / "install" / "echokrautts"
    wrapper.mkdir(parents=True)
    assert install_state.models_dir_problem(wrapper / "models", wrapper) is None
    assert install_state.models_dir_problem(tmp_path / "install" / "echokrautts-models", wrapper) is None
    assert install_state.models_dir_problem(home / "models", wrapper) is None


def test_models_dir_problem_resolves_links(tmp_path, home):
    wrapper = tmp_path / "echokrautts"
    wrapper.mkdir()
    link = tmp_path / "models-link"
    try:
        link.symlink_to(wrapper, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need a privilege here")
    assert install_state.models_dir_problem(link, wrapper) == f"models folder {link} is the wrapper folder"


# --------------------------------------------------------------------- trash
def _dirs(wrapper: Path, models: Path, cache: Path, samples: Path | None = None) -> Config:
    return Config(models_dir=str(models), response_cache_dir=str(cache),
                  samples_dir=str(samples or wrapper / "samples"))


def test_trash_roots_take_models_dir_and_cache_root_only_when_safe(tmp_path, home):
    wrapper = tmp_path / "echokrautts"
    wrapper.mkdir()
    models, cache = wrapper / "models", wrapper / "cache" / "tts"
    assert install_state.trash_roots(_dirs(wrapper, models, cache), wrapper) == [wrapper, models, cache]
    assert install_state.trash_roots(_dirs(wrapper, home, cache), wrapper) == [wrapper, cache]
    assert install_state.trash_roots(_dirs(wrapper, wrapper, cache), wrapper) == [wrapper, cache]
    assert install_state.trash_roots(_dirs(wrapper, models, home), wrapper) == [wrapper, models]
    assert install_state.trash_roots(_dirs(wrapper, models, models), wrapper) == [wrapper, models]


def test_cache_dir_problem_names_each_unsafe_root(tmp_path, home):
    wrapper = tmp_path / "install" / "echokrautts"
    models, samples = wrapper / "models", wrapper / "samples"
    models.mkdir(parents=True)
    samples.mkdir()
    root = Path(os.path.abspath(os.sep))

    def problem(cache: Path, models_path: Path = models):
        return install_state.cache_dir_problem(cache, models_path, samples, wrapper)

    assert problem(root) == f"response cache folder {root} is a filesystem root"
    assert problem(home) == f"response cache folder {home} is the home folder"
    assert problem(wrapper) == f"response cache folder {wrapper} is the wrapper folder"
    assert problem(tmp_path / "install") == f"response cache folder {tmp_path / 'install'} contains the wrapper folder"
    assert problem(models) == f"response cache folder {models} is the models folder"
    assert problem(samples) == f"response cache folder {samples} is the samples folder"
    elsewhere = tmp_path / "data"
    assert problem(elsewhere, elsewhere / "models") == f"response cache folder {elsewhere} contains the models folder"


def test_cache_dir_problem_accepts_normal_folders(tmp_path, home):
    wrapper = tmp_path / "echokrautts"
    models, samples = wrapper / "models", wrapper / "samples"
    assert install_state.cache_dir_problem(wrapper / "cache" / "tts", models, samples, wrapper) is None
    assert install_state.cache_dir_problem(models / "cache", models, samples, wrapper) is None
    assert install_state.cache_dir_problem(home / "echokrautts-cache", models, samples, wrapper) is None
    assert install_state.cache_dir_problem(tmp_path / "other-drive" / "tts", models, samples, wrapper) is None


def test_trash_dir_is_created_with_its_marker(tmp_path):
    trash = install_state.trash_dir(tmp_path)
    assert trash == tmp_path / ".echokrautts-trash"
    assert (trash / ".echokrautts-trash.marker").is_file()
    assert install_state.trash_dir(tmp_path) == trash
    assert sorted(p.name for p in trash.iterdir()) == [".echokrautts-trash.marker"]


def test_purge_trash_removes_everything_and_the_folder(tmp_path):
    trash = install_state.trash_dir(tmp_path)
    _touch(trash / "venv-1" / "Lib" / "torch.py", 10)
    _touch(trash / "weights.bin", 5)
    assert install_state.purge_trash(tmp_path) == []
    assert not trash.exists()


def test_purge_trash_reports_what_stayed(tmp_path):
    trash = install_state.trash_dir(tmp_path)
    locked = _touch(trash / "locked" / "model.safetensors", 3)
    _touch(trash / "free" / "model.safetensors", 3)

    def remove(path: Path) -> None:
        if path.name == "locked":
            raise PermissionError(13, "in use", str(path))
        install_state.remove_path(path)

    assert install_state.purge_trash(tmp_path, remove) == [trash / "locked"]
    assert locked.read_bytes() == b"xxx"
    assert not (trash / "free").exists()
    assert (trash / ".echokrautts-trash.marker").is_file()


def test_purge_trash_counts_a_silent_noop_as_stayed(tmp_path):
    trash = install_state.trash_dir(tmp_path)
    _touch(trash / "a.bin", 1)
    assert install_state.purge_trash(tmp_path, lambda path: None) == [trash / "a.bin"]


def test_trash_without_marker_is_never_purged(tmp_path):
    foreign = _touch(tmp_path / ".echokrautts-trash" / "data.bin", 4)
    assert install_state.purge_trash(tmp_path) == []
    assert foreign.read_bytes() == b"xxxx"


def test_purge_trash_without_trash_folder(tmp_path):
    assert install_state.purge_trash(tmp_path) == []
    assert list(tmp_path.iterdir()) == []


def test_remove_path_removes_a_link_as_link(tmp_path):
    target = _touch(tmp_path / "keep" / "big.bin", 7)
    folder = tmp_path / "weights"
    folder.mkdir()
    try:
        (folder / "link").symlink_to(target.parent, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need a privilege here")
    install_state.remove_path(folder / "link")
    assert not os.path.lexists(folder / "link")
    assert target.read_bytes() == b"x" * 7
    install_state.remove_path(folder)
    assert not folder.exists()
    assert target.read_bytes() == b"x" * 7


def test_remove_path_handles_read_only_files(tmp_path):
    folder = tmp_path / "venv"
    read_only = _touch(folder / "Lib" / "ro.pyd", 2)
    os.chmod(read_only, 0o444)
    single = _touch(tmp_path / "single.bin", 1)
    os.chmod(single, 0o444)
    install_state.remove_path(folder)
    install_state.remove_path(single)
    assert sorted(p.name for p in tmp_path.iterdir()) == []


# ------------------------------------------------------------------ bootstrap
def test_bootstrap_purges_wrapper_and_models_trash(bootstrap, tmp_path, home):
    models = tmp_path / "models"
    _touch(install_state.trash_dir(tmp_path) / "venv-qwen-1" / "python.exe", 4)
    _touch(install_state.trash_dir(models) / "qwen-1" / "model.bin", 4)
    bootstrap._purge_trash(Config(models_dir=str(models)))
    assert not (tmp_path / ".echokrautts-trash").exists()
    assert not (models / ".echokrautts-trash").exists()
    assert bootstrap._logs == []


def test_bootstrap_purges_a_marked_cache_trash_and_keeps_an_unmarked_one(bootstrap, tmp_path, home):
    cache = tmp_path / "other-drive" / "tts"
    _touch(install_state.trash_dir(cache) / "xtts-1" / "v1-0123" / "ab" / "abcd.pcm", 4)
    config = Config(models_dir=str(tmp_path / "models"), response_cache_dir=str(cache))
    bootstrap._purge_trash(config)
    assert not (cache / ".echokrautts-trash").exists()

    unmarked = _touch(cache / ".echokrautts-trash" / "precious.pcm", 3)
    bootstrap._purge_trash(config)
    assert unmarked.read_bytes() == b"xxx"
    assert bootstrap._logs == []


def test_bootstrap_skips_the_trash_of_an_unsafe_cache_root(bootstrap, tmp_path, home):
    left = _touch(install_state.trash_dir(home) / "xtts-1" / "file.pcm", 2)
    bootstrap._purge_trash(Config(models_dir=str(tmp_path / "models"), response_cache_dir=str(home)))
    assert left.read_bytes() == b"xx"


def test_bootstrap_skips_the_trash_of_an_unsafe_models_dir(bootstrap, tmp_path, home):
    left = _touch(install_state.trash_dir(home) / "something" / "file.bin", 2)
    bootstrap._purge_trash(Config(models_dir=str(home)))
    assert left.read_bytes() == b"xx"


def test_bootstrap_logs_one_line_when_something_stays(bootstrap, tmp_path, home, monkeypatch):
    stuck = _touch(install_state.trash_dir(tmp_path) / "stuck", 1)
    real = install_state.purge_trash
    monkeypatch.setattr(bootstrap.install_state, "purge_trash",
                        lambda root: real(root, lambda path: (_ for _ in ()).throw(PermissionError("busy"))))
    bootstrap._purge_trash(Config(models_dir=str(tmp_path / "models")))
    assert stuck.exists()
    assert bootstrap._logs == [("warning", f"trash purge: 1 entries stayed ({stuck})")]


def test_bootstrap_purge_never_raises(bootstrap, monkeypatch, home, tmp_path):
    def boom(root, remove=None):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(bootstrap.install_state, "purge_trash", boom)
    bootstrap._purge_trash(Config(models_dir=str(tmp_path / "models")))
    assert bootstrap._logs == [("warning", "trash purge failed: disk gone")]


def test_bootstrap_main_purges_after_claiming_the_folder(bootstrap, monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(bootstrap.ndjson, "starting", lambda: None)
    monkeypatch.setattr(bootstrap, "_install_kill_on_close_job", lambda: None)
    monkeypatch.setattr(bootstrap, "load_config", lambda argv: Config())
    monkeypatch.setattr(bootstrap, "_claim_install_folder", lambda: order.append("claim"))
    monkeypatch.setattr(bootstrap, "_purge_trash", lambda config: order.append("purge"))
    monkeypatch.setattr(bootstrap, "step_uv", lambda: order.append("uv"))
    monkeypatch.setattr(bootstrap, "step_python", lambda v: order.append("python"))
    monkeypatch.setattr(bootstrap, "_migrate_legacy_markers", lambda c: None)
    monkeypatch.setattr(bootstrap, "step_deps", lambda c, d: None)
    monkeypatch.setattr(bootstrap, "step_model", lambda c, b: None)
    monkeypatch.setattr(bootstrap, "step_serve", lambda c, b: 0)
    monkeypatch.setattr(bootstrap, "step_detect",
                        lambda c: order.append("detect") or type("D", (), {"backend": "cpu"})())
    assert bootstrap.main([]) == 0
    assert order == ["claim", "purge", "uv", "python", "detect"]


# ---------------------------------------------------------------- packaging
def test_dockerignore_excludes_trash_folders():
    lines = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "**/.echokrautts-trash" in lines


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git on PATH")
def test_trash_never_lands_in_the_release_zip(tmp_path):
    builder = _load_script(REPO_ROOT / "build-release-zip.py", "build_release_zip_install_state")
    wrapper = tmp_path / "wrapper"
    _touch(wrapper / "src" / "keep.py", 1)
    trash = install_state.trash_dir(wrapper)
    _touch(trash / "venv-qwen-1" / "python.exe", 1)
    shutil.copyfile(WRAPPER_ROOT / ".gitignore", wrapper / ".gitignore")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    files = builder.collect_files(wrapper)
    assert "src/keep.py" in files
    assert [f for f in files if ".echokrautts-trash" in f] == []
