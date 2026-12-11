"""Inventory and uninstall of one engine (plan 2026-12-07-engine-uninstall, T3).

Every test builds a fake install tree in tmp (markers, venvs and weight folders
with files of known size) and checks what is gone, what stayed and the byte
counts reported. Locks are simulated with injected rename/remove functions.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import install_state, uninstall
from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent

XTTS_LEGACY = "tts/tts_models--multilingual--multi-dataset--xtts_v2"
XTTS_HUB = "models--tts-hub--XTTS-v2"
F5_DE = "models--hvoss-techfak--F5-TTS-German"
WHISPER = "models--openai--whisper-large-v3-turbo"
QWEN_06 = "qwen/Qwen3-TTS-12Hz-0.6B-Base"
QWEN_17 = "qwen/Qwen3-TTS-12Hz-1.7B-Base"


class Tree:
    def __init__(self, base: Path):
        self.root = base / "echokrautts"
        self.state = self.root / ".state"
        self.models = self.root / "models"
        self.samples = self.root / "samples"
        self.cache = self.root / "cache" / "tts"
        self.state.mkdir(parents=True)
        self.models.mkdir()
        self.samples.mkdir()

    def config(self, **kw) -> Config:
        kw.setdefault("tts_backend", "f5")
        kw.setdefault("response_cache_dir", str(self.cache))
        return Config(models_dir=str(self.models), samples_dir=str(self.samples), **kw)

    def file(self, rel: str, size: int, base: Path | None = None) -> Path:
        path = (base or self.models) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
        return path

    def venv(self, name: str, size: int) -> Path:
        return self.file(f"{name}/Lib/site-packages/pkg.py", size, base=self.root)

    def mark(self, *names: str) -> None:
        for name in names:
            (self.state / f"{name}.done").write_text("", encoding="utf-8")

    def markers(self) -> list[str]:
        return sorted(p.stem for p in self.state.glob("*.done"))

    def detect(self, backend: str) -> None:
        (self.state / "detection.json").write_text(json.dumps({"backend": backend}), encoding="utf-8")

    def run(self, engine_id: str, active: str = "f5", config: Config | None = None, **kw) -> dict:
        kw.setdefault("disk_usage", _Disk())
        return uninstall.uninstall(config or self.config(tts_backend=active), self.root, self.state,
                                   engine_id, active, **kw)

    def inventory(self, active: str = "f5", config: Config | None = None) -> dict:
        return uninstall.inventory(config or self.config(tts_backend=active), self.root, self.state, active)

    def no_trash(self) -> bool:
        return not any((base / ".echokrautts-trash").exists() for base in (self.root, self.models, self.cache))


Usage = namedtuple("Usage", "total used free")


class _Disk:
    def __init__(self, values=None):
        self.values = list(values or [])
        self.calls: list[Path] = []

    def __call__(self, path):
        self.calls.append(Path(path))
        return Usage(0, 0, self.values.pop(0) if self.values else 0)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    logs: list[tuple[str, str]] = []
    monkeypatch.setattr(uninstall.ndjson, "log", lambda message, level="info": logs.append((level, message)))
    return logs


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: folder))
    return folder


@pytest.fixture
def tree(tmp_path, home) -> Tree:
    return Tree(tmp_path)


def _rows(inv: dict) -> dict:
    return {row["id"]: row for row in inv["engines"]}


def _paths(entries: list[dict]) -> list[tuple[str, str]]:
    return sorted((e["root"], e["path"]) for e in entries)


# ----------------------------------------------------------------- inventory
def test_inventory_reports_concrete_values_for_a_fake_install(tree):
    tree.detect("cuda")
    tree.mark("deps-classic", "engine-f5", "engine-xtts", "model-f5-de", "model-xtts")
    tree.venv(".venv", 100)
    tree.venv(".venv-omnivoice", 50)
    tree.file(f"{F5_DE}/blobs/a", 30)
    tree.file(f"{XTTS_LEGACY}/model.pth", 40)
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    tree.file(f"{WHISPER}/blobs/w", 1000)
    tree.file(f"{QWEN_06}/model.safetensors", 70)

    inv = tree.inventory()

    assert inv["managed"] is True
    assert inv["active"] == "f5"
    assert inv["trash_bytes"] == 0
    assert [r["id"] for r in inv["engines"]] == list(uninstall.engines.KNOWN_BACKENDS)
    rows = _rows(inv)
    summary = {
        k: (r["group"], r["installed"], r["active"], r["model_bytes"], r["venv_bytes"], r["removable"])
        for k, r in rows.items()
    }
    assert summary == {
        "f5": ("classic", True, True, 30, 0, False),
        "xtts": ("classic", True, False, 100, 0, True),
        "moss": ("classic", False, False, 0, 0, False),
        "pocket": ("classic", False, False, 0, 0, False),
        "qwen-0.6b": ("qwen", False, False, 70, 0, True),
        "qwen-1.7b": ("qwen", False, False, 70, 0, True),
        "omnivoice": ("omnivoice", False, False, 0, 50, True),
    }
    assert rows["xtts"]["name"] == "XTTS"
    assert all(r["blocked_by"] == [] and r["problem"] is None for r in rows.values())


def test_inventory_of_an_unmanaged_install_offers_nothing(tree):
    (tree.state).rmdir()
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    inv = tree.inventory()
    assert inv["managed"] is False
    assert _rows(inv)["xtts"]["model_bytes"] == 60
    assert not any(r["removable"] for r in inv["engines"])


def test_inventory_with_an_unsafe_models_dir_walks_nothing(tree, home):
    (home / "big.bin").write_bytes(b"x" * 9)
    inv = tree.inventory(config=Config(models_dir=str(home), samples_dir=str(tree.samples)))
    assert {r["problem"] for r in inv["engines"]} == {"unsafe_models_dir"}
    assert sum(r["model_bytes"] for r in inv["engines"]) == 0
    assert not any(r["removable"] for r in inv["engines"])


def test_inventory_marks_an_invalid_config_entry(tree):
    config = tree.config(qwen_models={"qwen-0.6b": "x/..", "qwen-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"})
    rows = _rows(tree.inventory(config=config))
    assert rows["qwen-0.6b"]["problem"] == "invalid_config"
    assert rows["qwen-0.6b"]["removable"] is False
    assert rows["qwen-1.7b"]["problem"] is None


# ------------------------------------------------------------- venv groups
def test_uninstall_xtts_keeps_classic_venv_and_every_f5_file(tree):
    tree.detect("cuda")
    tree.mark("deps-classic", "engine-f5", "engine-xtts", "model-f5-de", "model-xtts")
    venv_file = tree.venv(".venv", 100)
    f5 = tree.file(f"{F5_DE}/blobs/a", 30)
    f5_lock = tree.file(f".locks/{F5_DE}/a.lock", 1)
    tree.file(f"{XTTS_LEGACY}/model.pth", 40)
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    tree.file(f".locks/{XTTS_HUB}/b.lock", 5)

    result = tree.run("xtts")

    assert result["status"] == "ok"
    assert result["freed_bytes"] == 105
    assert _paths(result["removed"]) == [
        ("models", f".locks/{XTTS_HUB}"), ("models", XTTS_HUB), ("models", XTTS_LEGACY),
    ]
    assert {e["path"]: e["bytes"] for e in result["removed"]} == {
        XTTS_LEGACY: 40, XTTS_HUB: 60, f".locks/{XTTS_HUB}": 5,
    }
    assert result["left"] == []
    assert tree.markers() == ["deps-classic", "engine-f5", "model-f5-de"]
    assert sorted(result["markers"]) == ["engine-xtts.done", "model-xtts.done"]
    assert venv_file.read_bytes() == b"x" * 100
    assert f5.read_bytes() == b"x" * 30 and f5_lock.exists()
    assert not (tree.models / XTTS_LEGACY).exists()
    assert (tree.models / "tts").is_dir()
    assert (tree.models / ".locks").is_dir()
    assert tree.no_trash()


def test_uninstall_last_engine_of_a_group_removes_its_venv_and_deps_marker(tree):
    tree.detect("cuda")
    tree.mark("deps-classic", "engine-f5", "deps-omnivoice", "engine-omnivoice", "model-omnivoice")
    tree.venv(".venv", 10)
    tree.venv(".venv-omnivoice", 50)
    tree.file("omnivoice/OmniVoice/model.safetensors", 80)

    result = tree.run("omnivoice")

    assert result["freed_bytes"] == 130
    assert _paths(result["removed"]) == [("models", "omnivoice"), ("wrapper", ".venv-omnivoice")]
    assert not (tree.root / ".venv-omnivoice").exists()
    assert not (tree.models / "omnivoice").exists()
    assert (tree.root / ".venv").is_dir()
    assert tree.markers() == ["deps-classic", "engine-f5"]


def test_group_venv_without_any_engine_marker_goes_with_any_engine_of_the_group(tree):
    tree.mark("engine-f5", "deps-qwen")
    tree.venv(".venv-qwen", 25)

    result = tree.run("qwen-1.7b")

    assert result["freed_bytes"] == 25
    assert _paths(result["removed"]) == [("wrapper", ".venv-qwen")]
    assert tree.markers() == ["engine-f5"]


@pytest.mark.parametrize("backend, gone, kept", [
    ("rocm_win", ".venv-cpu", ".venv"),
    ("cuda", None, ".venv-cpu"),
])
def test_pocket_venv_depends_on_the_detection_backend(tree, backend, gone, kept):
    tree.detect(backend)
    tree.mark("deps-classic", "engine-f5", "engine-pocket", "model-pocket-de-24-f78b470a26e7", "model-pocket-en-6-aaaa")
    if backend == "rocm_win":
        tree.mark("deps-cpu")
    tree.venv(".venv", 10)
    tree.venv(".venv-cpu", 12)
    tree.file("pocket/f78b470a26e7/languages/german_24l/model.safetensors", 20)
    tree.file("pocket/0123456789ab/languages/german/model.safetensors", 7)

    result = tree.run("pocket")

    assert not (tree.models / "pocket").exists()
    assert (tree.root / kept / "Lib/site-packages/pkg.py").is_file()
    assert (tree.root / ".venv/Lib/site-packages/pkg.py").is_file()
    if gone:
        assert not (tree.root / gone).exists()
        assert result["freed_bytes"] == 27 + 12
        assert tree.markers() == ["deps-classic", "engine-f5"]
    else:
        assert result["freed_bytes"] == 27
        assert tree.markers() == ["deps-classic", "engine-f5"]
    assert ("models", "pocket") in _paths(result["removed"])


# ------------------------------------------------------------ refusals
def test_active_engine_is_refused_and_nothing_is_touched(tree):
    tree.mark("deps-classic", "engine-f5", "model-f5-de")
    weights = tree.file(f"{F5_DE}/blobs/a", 30)
    with pytest.raises(uninstall.UninstallError) as err:
        tree.run("f5", active="f5")
    assert err.value.reason == "active_engine"
    assert weights.read_bytes() == b"x" * 30
    assert tree.markers() == ["deps-classic", "engine-f5", "model-f5-de"]


def test_active_engine_without_marker_still_keeps_its_venv(tree):
    tree.mark("deps-classic", "engine-xtts")
    venv_file = tree.venv(".venv", 100)
    tree.file(f"{XTTS_HUB}/blobs/b", 60)

    result = tree.run("xtts", active="f5")

    assert result["freed_bytes"] == 60
    assert venv_file.is_file()
    assert tree.markers() == ["deps-classic"]


def test_target_holding_the_running_interpreter_is_refused(tree, monkeypatch):
    tree.mark("engine-f5", "deps-omnivoice")
    venv_file = tree.venv(".venv-omnivoice", 50)
    monkeypatch.setattr(sys, "prefix", str(tree.root / ".venv-omnivoice"))
    with pytest.raises(uninstall.UninstallError) as err:
        tree.run("omnivoice")
    assert err.value.reason == "active_engine"
    assert venv_file.is_file()
    assert tree.markers() == ["deps-omnivoice", "engine-f5"]


def test_unknown_engine_and_unmanaged_install(tree):
    with pytest.raises(uninstall.UninstallError) as err:
        tree.run("nope")
    assert err.value.reason == "unknown_engine"
    tree.state.rmdir()
    with pytest.raises(uninstall.UninstallError) as err:
        tree.run("xtts")
    assert err.value.reason == "not_managed"


@pytest.mark.parametrize("which", ["root", "home", "wrapper", "ancestor"])
def test_unsafe_models_dir_is_refused_and_its_trash_never_purged(tree, home, which):
    models = {
        "root": Path(os.path.abspath(os.sep)),
        "home": home,
        "wrapper": tree.root,
        "ancestor": tree.root.parent,
    }[which]
    tree.mark("engine-f5", "engine-xtts")
    config = Config(models_dir=str(models), samples_dir=str(tree.samples), tts_backend="f5")
    if which != "root":
        stuck = tree.file("left.bin", 3, base=install_state.trash_dir(models))
    with pytest.raises(uninstall.UninstallError) as err:
        tree.run("xtts", config=config)
    assert err.value.reason == "unsafe_models_dir"
    if which != "root":
        assert stuck.read_bytes() == b"xxx"
    assert tree.markers() == ["engine-f5", "engine-xtts"]


@pytest.mark.parametrize("repo", ["x/..", "Qwen//x", "../models", "x/."])
def test_bad_qwen_repo_id_is_refused_before_anything_is_touched(tree, repo):
    tree.mark("engine-f5", "engine-qwen-0.6b", "deps-qwen")
    venv_file = tree.venv(".venv-qwen", 5)
    weights = tree.file(f"{QWEN_06}/model.safetensors", 9)
    other = tree.file(f"{XTTS_HUB}/blobs/b", 4)
    config = tree.config(qwen_models={"qwen-0.6b": repo, "qwen-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"})
    with pytest.raises(uninstall.UninstallError) as err:
        tree.run("qwen-0.6b", config=config)
    assert err.value.reason == "invalid_config"
    assert venv_file.is_file() and weights.is_file() and other.is_file()
    assert tree.markers() == ["deps-qwen", "engine-f5", "engine-qwen-0.6b"]


# --------------------------------------------------------------- shared paths
SHARED = [
    f"{WHISPER}/blobs/w",
    f".locks/{WHISPER}/w.lock",
    "xet/chunk",
    "token",
    "stored_tokens",
    "echokraut_custom/config.json",
    "echokraut_custom/audio_tokenizer/config.json",
    "modules/transformers_modules/other_model/code.py",
]


@pytest.mark.parametrize("engine_id", ["xtts", "moss", "pocket", "qwen-0.6b", "qwen-1.7b", "omnivoice"])
def test_shared_entries_survive_every_uninstall(tree, engine_id):
    tree.mark("deps-classic", "engine-f5", f"engine-{engine_id}")
    shared = [tree.file(rel, 3) for rel in SHARED]
    sample = tree.file("anna.wav", 4, base=tree.samples)
    tree.file(f"{XTTS_LEGACY}/model.pth", 1)
    tree.file("moss_tts_nano/config.json", 1)
    tree.file("pocket/f78b470a26e7/x", 1)
    tree.file(f"{QWEN_06}/x", 1)
    tree.file("omnivoice/OmniVoice/x", 1)

    result = tree.run(engine_id)

    assert result["status"] == "ok"
    assert all(p.read_bytes() == b"xxx" for p in shared)
    assert sample.read_bytes() == b"xxxx"
    for folder in (".locks", "modules", "modules/transformers_modules", "tts"):
        assert (tree.models / folder).is_dir()


def test_moss_removes_its_remote_code_entries_but_not_the_modules_root(tree):
    tree.mark("engine-f5", "engine-moss", "model-moss")
    tree.file("moss_tts_nano/model.safetensors", 11)
    tree.file("moss_audio_tokenizer_nano/model.safetensors", 12)
    tree.file("moss_onnx/tts/graph.onnx", 13)
    tree.file("moss-scratch/clip.wav", 2)
    tree.file("modules/transformers_modules/moss_tts_nano/modeling.py", 3)
    tree.file("modules/transformers_modules/moss_audio_tokenizer_nano/modeling.py", 4)
    keep = tree.file("modules/transformers_modules/other/modeling.py", 5)

    result = tree.run("moss")

    assert result["freed_bytes"] == 45
    assert _paths(result["removed"]) == [
        ("models", "modules/transformers_modules/moss_audio_tokenizer_nano"),
        ("models", "modules/transformers_modules/moss_tts_nano"),
        ("models", "moss-scratch"),
        ("models", "moss_audio_tokenizer_nano"),
        ("models", "moss_onnx"),
        ("models", "moss_tts_nano"),
    ]
    assert keep.is_file()
    assert sorted(p.name for p in (tree.models / "modules/transformers_modules").iterdir()) == ["other"]


def test_path_listed_by_another_installed_engine_survives(tree):
    tree.mark("engine-f5", "deps-qwen", "engine-qwen-0.6b", "engine-qwen-1.7b")
    tree.venv(".venv-qwen", 5)
    same = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    config = tree.config(qwen_models={"qwen-0.6b": same, "qwen-1.7b": same})
    weights = tree.file(f"{QWEN_17}/model.safetensors", 9)

    result = tree.run("qwen-0.6b", config=config)

    assert result == {**result, "status": "ok", "freed_bytes": 0, "removed": [], "left": []}
    assert weights.is_file()
    assert (tree.root / ".venv-qwen").is_dir()
    assert tree.markers() == ["deps-qwen", "engine-f5", "engine-qwen-1.7b"]


def test_qwen_size_takes_every_qwen_folder_only_when_no_other_size_is_installed(tree):
    tree.mark("engine-f5", "deps-qwen", "engine-qwen-0.6b", "engine-qwen-1.7b")
    tree.file(f"{QWEN_06}/model.safetensors", 9)
    big = tree.file(f"{QWEN_17}/model.safetensors", 17)
    tree.file("qwen/Qwen3-TTS-12Hz-0.6B-Old/model.safetensors", 4)

    first = tree.run("qwen-0.6b")
    assert _paths(first["removed"]) == [("models", QWEN_06)]
    assert big.is_file()
    assert (tree.models / "qwen/Qwen3-TTS-12Hz-0.6B-Old").is_dir()

    second = tree.run("qwen-1.7b")
    assert _paths(second["removed"]) == [("models", "qwen")]
    assert second["freed_bytes"] == 21
    assert not (tree.models / "qwen").exists()


# ------------------------------------------------------------------ the guard
def _guard(tmp_path: Path, target: Path, **kw):
    models = tmp_path / "models"
    return uninstall.guard_target(
        target,
        models,
        kw.get("venvs", [tmp_path / ".venv", tmp_path / ".venv-qwen"]),
        kw.get("shared", [models / "xet", tmp_path / "samples", models / "models--openai--whisper"]),
        kw.get("roots", [models, models / ".locks", models / "modules"]),
    )


def test_guard_target_rules(tmp_path):
    (tmp_path / "models").mkdir()
    models = tmp_path / "models"
    assert _guard(tmp_path, models / "qwen" / "x") is None
    assert _guard(tmp_path, models / ".locks" / "models--a--b") is None
    assert _guard(tmp_path, models / "modules" / "m") is None
    assert _guard(tmp_path, tmp_path / ".venv-qwen") is None
    assert _guard(tmp_path, models) == "outside_models_dir"
    assert _guard(tmp_path, tmp_path / ".venv-other") == "outside_models_dir"
    assert _guard(tmp_path, tmp_path / "models-other" / "x") == "outside_models_dir"
    assert _guard(tmp_path, models / "qwen" / ".." / ".." / "x") == "outside_models_dir"
    assert _guard(tmp_path, models / "xet") == "shared"
    assert _guard(tmp_path, models / "xet" / "chunk") == "shared"
    assert _guard(tmp_path, models / ".locks") == "shared_root"
    assert _guard(tmp_path, models / "modules") == "shared_root"
    assert _guard(tmp_path, models / "sub", shared=[models / "sub" / "samples"]) == "contains_shared"
    assert _guard(tmp_path, models / "sub", roots=[models, models / "sub" / "modules"]) == "contains_shared"


@pytest.mark.skipif(sys.platform != "win32", reason="case-insensitive paths only on Windows")
def test_guard_target_ignores_case_on_windows(tmp_path):
    (tmp_path / "models").mkdir()
    assert _guard(tmp_path, tmp_path / "MODELS" / "XET") == "shared"


def _symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need a privilege here")


def test_guard_judges_a_link_by_its_parent(tmp_path):
    models = tmp_path / "models"
    elsewhere = tmp_path / "other-drive"
    elsewhere.mkdir()
    _symlink(models / "pocket", elsewhere)
    assert _guard(tmp_path, models / "pocket") is None
    assert _guard(tmp_path, models / "pocket" / "rev") == "outside_models_dir"


def test_link_inside_a_weight_folder_is_removed_as_link(tree, tmp_path):
    tree.mark("engine-f5", "engine-pocket")
    outside = tree.file("keep/voice.safetensors", 33, base=tmp_path)
    tree.file("pocket/f78b470a26e7/model.safetensors", 8)
    _symlink(tree.models / "pocket/f78b470a26e7/languages", outside.parent)

    assert _rows(tree.inventory())["pocket"]["model_bytes"] == 8
    result = tree.run("pocket")

    assert result["freed_bytes"] == 8
    assert not os.path.lexists(tree.models / "pocket")
    assert outside.read_bytes() == b"x" * 33
    assert tree.no_trash()


def test_target_reached_through_a_junction_is_blocked(tree, tmp_path):
    tree.mark("engine-f5", "deps-qwen", "engine-qwen-0.6b", "engine-qwen-1.7b")
    elsewhere = tmp_path / "other-drive" / "qwen"
    victim = tree.file("Qwen3-TTS-12Hz-0.6B-Base/model.safetensors", 9, base=elsewhere)
    _symlink(tree.models / "qwen", elsewhere)

    row = _rows(tree.inventory())["qwen-0.6b"]
    assert row["blocked_by"] == [QWEN_06]
    assert row["removable"] is False

    result = tree.run("qwen-0.6b")
    assert result["status"] == "partial"
    assert result["left"] == [{"path": QWEN_06, "root": "models", "reason": "outside_models_dir", "bytes": 0}]
    assert victim.read_bytes() == b"x" * 9


# ----------------------------------------------------------- interruptions
def _load_bootstrap(state: Path, root: Path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "bootstrap_uninstall_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "STATE_DIR", state)
    monkeypatch.setattr(mod, "WRAPPER_ROOT", root)
    monkeypatch.setattr(mod, "VENV_DIR", root / ".venv")
    monkeypatch.setattr(mod, "_run_uv", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_verify_group", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_uv_path", lambda: Path("uv"))
    monkeypatch.setattr(mod.procutil, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(mod, "_venv_python", lambda *_a: root / ".venv" / "python")
    monkeypatch.setattr(mod, "_foundation_problem", lambda *a: None)
    monkeypatch.setattr(mod, "_engine_problem", lambda *a: None)
    monkeypatch.setattr(mod, "_stop_stale_processes", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_popen_forward", lambda cmd, env: 0)
    monkeypatch.setattr(mod, "_server_env", lambda config: {})
    monkeypatch.setattr(mod.ndjson, "progress", lambda *a, **k: None)
    monkeypatch.setattr(mod.ndjson, "log", lambda *a, **k: None)
    return mod


def _bootstrap_installs_xtts_again(tree: Tree, monkeypatch) -> None:
    boot = _load_bootstrap(tree.state, tree.root, monkeypatch)
    config = tree.config(tts_backend="xtts")
    det = boot.gpu_detect.Detection(backend="cpu", device="cpu", torch_index_url="https://x.invalid", detail="t")
    boot.step_deps(config, det)
    boot.step_model(config, det.backend)
    assert {"engine-xtts", "model-xtts"} <= set(tree.markers())


def test_failed_rename_leaves_the_target_intact_and_markers_gone(tree, monkeypatch):
    tree.mark("deps-classic", "engine-f5", "engine-xtts", "model-xtts")
    tree.venv(".venv", 10)
    locked = tree.file(f"{XTTS_LEGACY}/model.pth", 40)
    tree.file(f"{XTTS_HUB}/blobs/b", 60)

    def rename(src: Path, dst: Path) -> None:
        if src.name == "tts_models--multilingual--multi-dataset--xtts_v2":
            raise PermissionError(13, "in use", str(src))
        os.rename(src, dst)

    result = tree.run("xtts", rename=rename)

    assert result["status"] == "partial"
    assert result["freed_bytes"] == 60
    assert _paths(result["removed"]) == [("models", XTTS_HUB)]
    assert [(e["path"], e["reason"], e["bytes"]) for e in result["left"]] == [(XTTS_LEGACY, "rename_failed", 40)]
    assert locked.read_bytes() == b"x" * 40
    assert tree.markers() == ["deps-classic", "engine-f5"]
    _bootstrap_installs_xtts_again(tree, monkeypatch)


def test_failed_trash_delete_is_reported_and_purged_by_the_next_uninstall(tree, monkeypatch):
    tree.mark("deps-classic", "engine-f5", "engine-xtts", "model-xtts")
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    tree.file(f"{XTTS_LEGACY}/model.pth", 40)

    def stuck(path: Path) -> None:
        if path.name.startswith("models--tts-hub--XTTS-v2-"):
            raise PermissionError(13, "in use", str(path))
        install_state.remove_path(path)

    result = tree.run("xtts", remove=stuck)

    assert result["status"] == "partial"
    assert result["freed_bytes"] == 100
    assert [(e["path"], e["reason"], e["bytes"]) for e in result["left"]] == [(XTTS_HUB, "trash_pending", 60)]
    assert not (tree.models / XTTS_HUB).exists()
    assert tree.inventory()["trash_bytes"] == 60
    _bootstrap_installs_xtts_again(tree, monkeypatch)

    again = tree.run("xtts")
    assert again["status"] == "ok"
    assert again["freed_bytes"] == 0
    assert tree.no_trash()
    assert tree.inventory()["trash_bytes"] == 0


def test_failed_trash_delete_is_purged_by_the_next_bootstrap_start(tree, monkeypatch):
    tree.mark("engine-f5", "engine-omnivoice", "deps-omnivoice")
    tree.venv(".venv-omnivoice", 50)

    def stuck(path: Path) -> None:
        raise PermissionError(13, "in use", str(path))

    result = tree.run("omnivoice", remove=stuck)
    assert [e["reason"] for e in result["left"]] == ["trash_pending"]
    assert (tree.root / ".echokrautts-trash").is_dir()

    boot = _load_bootstrap(tree.state, tree.root, monkeypatch)
    boot._purge_trash(tree.config())
    assert tree.no_trash()


def test_foreign_trash_folder_is_never_adopted_nor_purged(tree):
    tree.mark("engine-f5", "engine-xtts")
    foreign = tree.file(".echokrautts-trash/precious.bin", 6)
    weights = tree.file(f"{XTTS_HUB}/blobs/b", 60)

    result = tree.run("xtts")

    assert [(e["path"], e["reason"]) for e in result["left"]] == [(XTTS_HUB, "foreign_trash")]
    assert foreign.read_bytes() == b"x" * 6
    assert weights.is_file()
    assert not (tree.models / ".echokrautts-trash" / install_state.TRASH_MARKER).exists()


def _omnivoice_install(tree: Tree) -> tuple[Path, Path]:
    tree.mark("deps-classic", "engine-f5", "deps-omnivoice", "engine-omnivoice")
    venv_file = tree.venv(".venv-omnivoice", 50)
    weights = tree.file("omnivoice/OmniVoice/model.safetensors", 80)
    return venv_file, weights


def test_marker_that_cannot_be_removed_keeps_every_target(tree):
    venv_file, weights = _omnivoice_install(tree)
    # unlink refuses a directory on every OS and also as root, unlike a chmod lock.
    stuck = tree.state / "model-omnivoice.done"
    stuck.mkdir()
    (stuck / "keep").write_text("x", encoding="utf-8")

    result = tree.run("omnivoice")

    assert result["status"] == "partial"
    assert result["freed_bytes"] == 0
    assert result["removed"] == []
    assert [(e["root"], e["path"], e["reason"], e["bytes"]) for e in result["left"]] == [
        ("state", "model-omnivoice.done", "marker_failed", 0),
        ("models", "omnivoice", "marker_failed", 0),
        ("wrapper", ".venv-omnivoice", "marker_failed", 0),
    ]
    assert sorted(result["markers"]) == ["deps-omnivoice.done", "engine-omnivoice.done"]
    assert venv_file.read_bytes() == b"x" * 50
    assert weights.read_bytes() == b"x" * 80
    assert tree.no_trash()


def test_trash_that_cannot_be_created_is_reported_per_target(tree, monkeypatch):
    venv_file, weights = _omnivoice_install(tree)
    real = install_state.trash_dir

    def read_only_models(root: Path) -> Path:
        if Path(root) == tree.models:
            raise PermissionError(13, "read-only", str(root))
        return real(root)

    monkeypatch.setattr(install_state, "trash_dir", read_only_models)

    result = tree.run("omnivoice")

    assert result["status"] == "partial"
    assert result["freed_bytes"] == 50
    assert _paths(result["removed"]) == [("wrapper", ".venv-omnivoice")]
    assert [(e["root"], e["path"], e["reason"], e["bytes"]) for e in result["left"]] == [
        ("models", "omnivoice", "trash_failed", 80),
    ]
    assert "read-only" in result["left"][0]["error"]
    assert weights.read_bytes() == b"x" * 80
    assert not venv_file.exists()
    assert tree.markers() == ["deps-classic", "engine-f5"]


def test_failing_disk_usage_still_answers_the_result(tree):
    _, weights = _omnivoice_install(tree)

    def unavailable(path):
        raise OSError(5, "I/O error", str(path))

    result = tree.run("omnivoice", disk_usage=unavailable, device=lambda p: 1)

    assert result["status"] == "ok"
    assert result["freed_bytes"] == 130
    assert result["disk"] == [{"path": str(tree.root), "free_before": None, "free_after": None}]
    assert not weights.exists()


def test_failing_device_lookup_reports_each_root_on_its_own(tree):
    _omnivoice_install(tree)

    def unavailable(path):
        raise OSError(5, "I/O error", str(path))

    result = tree.run("omnivoice", disk_usage=_Disk([1, 2, 3, 4, 5, 6]), device=unavailable)

    assert result["status"] == "ok"
    assert result["disk"] == [
        {"path": str(tree.root), "free_before": 1, "free_after": 4},
        {"path": str(tree.models), "free_before": 2, "free_after": 5},
        {"path": str(tree.cache), "free_before": 3, "free_after": 6},
    ]


# ------------------------------------------------------- idempotent, orphans
def test_repeated_uninstall_reports_nothing_freed(tree):
    tree.mark("engine-f5", "engine-xtts")
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    assert tree.run("xtts")["freed_bytes"] == 60
    again = tree.run("xtts")
    assert (again["status"], again["freed_bytes"], again["removed"], again["left"], again["markers"]) == (
        "ok", 0, [], [], []
    )


def test_orphaned_weights_are_listed_and_removed(tree):
    tree.mark("engine-f5")
    tree.file("moss_tts_nano/model.safetensors", 21)
    row = _rows(tree.inventory())["moss"]
    assert (row["installed"], row["model_bytes"], row["removable"]) == (False, 21, True)
    result = tree.run("moss")
    assert result["freed_bytes"] == 21
    assert not (tree.models / "moss_tts_nano").exists()


# ------------------------------------------------------------------- sizes
def test_tree_bytes_counts_single_link_files_only(tmp_path):
    folder = tmp_path / "venv"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.bin").write_bytes(b"x" * 10)
    (folder / "sub" / "b.bin").write_bytes(b"x" * 7)
    cache = tmp_path / "uv-cache.bin"
    cache.write_bytes(b"x" * 1000)
    os.link(cache, folder / "linked.bin")
    assert os.lstat(folder / "linked.bin").st_nlink == 2
    assert uninstall.tree_bytes(folder) == 17
    assert uninstall.tree_bytes(folder / "a.bin") == 10
    assert uninstall.tree_bytes(folder / "linked.bin") == 0
    assert uninstall.tree_bytes(tmp_path / "missing") == 0


def test_unknown_link_count_counts_the_file():
    assert uninstall._file_bytes(SimpleNamespace(st_size=7, st_nlink=0)) == 7
    assert uninstall._file_bytes(SimpleNamespace(st_size=7, st_nlink=3)) == 0


def test_tree_bytes_does_not_follow_links(tmp_path):
    big = tmp_path / "big"
    big.mkdir()
    (big / "f").write_bytes(b"x" * 50)
    folder = tmp_path / "w"
    folder.mkdir()
    (folder / "own").write_bytes(b"x" * 3)
    _symlink(folder / "link", big)
    assert uninstall.tree_bytes(folder) == 3
    assert uninstall.tree_bytes(folder / "link") == 0


def test_disk_one_entry_per_volume_from_the_injected_function(tree):
    tree.mark("engine-f5", "engine-xtts")
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    disk = _Disk([1000, 500, 1060, 560])
    result = tree.run("xtts", disk_usage=disk,
                      device=lambda p: 1 if Path(p) == tree.root else 2)
    assert result["disk"] == [
        {"path": str(tree.root), "free_before": 1000, "free_after": 1060},
        {"path": str(tree.models), "free_before": 500, "free_after": 560},
    ]

    same = tree.run("xtts", disk_usage=_Disk([7, 9]), device=lambda p: 1)
    assert same["disk"] == [{"path": str(tree.root), "free_before": 7, "free_after": 9}]


def test_uninstall_logs_one_start_and_one_result_line(tree, _quiet):
    tree.mark("engine-f5", "engine-xtts")
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    tree.run("xtts")
    assert _quiet == [
        ("info", "engine uninstall start: xtts"),
        ("info", "engine uninstall done: xtts status=ok freed_bytes=60 removed=1 left=0"),
    ]


# ---------------------------------------------------------- response cache
def _cache_file(root: Path, engine_id: str, size: int, name: str = "ab/abcd.pcm") -> Path:
    path = root / engine_id / "v1-0123456789abcdef" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_uninstall_removes_the_engine_cache_folder_and_keeps_the_rest(tree):
    tree.mark("engine-f5", "engine-xtts")
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    _cache_file(tree.cache, "xtts", 10)
    _cache_file(tree.cache, "xtts", 4, name="cd/cdef.pcm")
    (tree.cache / "xtts" / "v1-fedcba9876543210").mkdir()
    f5 = _cache_file(tree.cache, "f5", 5)
    qwen = _cache_file(tree.cache, "qwen-1.7b", 6)
    foreign = tree.file("notes.txt", 2, base=tree.cache)
    foreign_dir = tree.file("xtts-backup/keep.pcm", 3, base=tree.cache)

    result = tree.run("xtts")

    assert result["status"] == "ok"
    assert result["freed_bytes"] == 74
    assert sorted((e["root"], e["path"], e["bytes"]) for e in result["removed"]) == [
        ("cache", "xtts", 14), ("models", XTTS_HUB, 60),
    ]
    assert not os.path.lexists(tree.cache / "xtts")
    assert f5.read_bytes() == b"x" * 5
    assert qwen.read_bytes() == b"x" * 6
    assert foreign.read_bytes() == b"x" * 2
    assert foreign_dir.read_bytes() == b"x" * 3
    assert tree.no_trash()


def test_only_the_engine_cache_folder_of_exactly_that_id_goes(tree):
    tree.mark("engine-f5", "engine-qwen-0.6b", "engine-qwen-1.7b", "deps-qwen")
    _cache_file(tree.cache, "qwen-0.6b", 7)
    other = _cache_file(tree.cache, "qwen-1.7b", 8)

    result = tree.run("qwen-0.6b")

    assert [(e["root"], e["path"], e["bytes"]) for e in result["removed"]] == [("cache", "qwen-0.6b", 7)]
    assert other.read_bytes() == b"x" * 8


def test_cache_root_on_another_drive_uses_its_own_trash(tree, tmp_path):
    cache = tmp_path / "other-drive" / "tts"
    tree.mark("engine-f5", "engine-moss")
    tree.file("moss_tts_nano/model.safetensors", 21)
    _cache_file(cache, "moss", 9)
    moves: list[tuple[Path, Path]] = []

    def rename(src: Path, dst: Path) -> None:
        moves.append((src, dst))
        os.rename(src, dst)

    def device(path: Path) -> int:
        return 2 if "other-drive" in Path(path).parts else 1

    result = tree.run("moss", config=tree.config(response_cache_dir=str(cache)), rename=rename,
                      device=device, disk_usage=_Disk([10, 20, 30, 40]))

    assert result["status"] == "ok"
    assert result["freed_bytes"] == 30
    trash_of = {src.name: dst.parent for src, dst in moves}
    assert trash_of == {"moss": cache / ".echokrautts-trash", "moss_tts_nano": tree.models / ".echokrautts-trash"}
    assert result["disk"] == [
        {"path": str(tree.root), "free_before": 10, "free_after": 30},
        {"path": str(cache), "free_before": 20, "free_after": 40},
    ]
    assert not (cache / "moss").exists()
    assert not (cache / ".echokrautts-trash").exists()


def test_missing_cache_folder_is_no_error(tree):
    tree.mark("engine-f5", "engine-xtts")
    tree.file(f"{XTTS_HUB}/blobs/b", 60)

    result = tree.run("xtts")

    assert (result["status"], result["left"]) == ("ok", [])
    assert _paths(result["removed"]) == [("models", XTTS_HUB)]
    assert not tree.cache.exists()


def test_cache_folder_that_cannot_be_moved_is_left_intact(tree):
    tree.mark("engine-f5", "engine-xtts")
    kept = _cache_file(tree.cache, "xtts", 10)

    def rename(src: Path, dst: Path) -> None:
        raise PermissionError(13, "in use", str(src))

    result = tree.run("xtts", rename=rename)

    assert result["status"] == "partial"
    assert [(e["root"], e["path"], e["reason"], e["bytes"]) for e in result["left"]] == [
        ("cache", "xtts", "rename_failed", 10),
    ]
    assert kept.read_bytes() == b"x" * 10


def test_leftover_cache_trash_is_purged_by_the_next_uninstall(tree):
    tree.mark("engine-f5", "engine-xtts")
    _cache_file(tree.cache, "xtts", 10)

    def stuck(path: Path) -> None:
        if path.name.startswith("xtts-"):
            raise PermissionError(13, "in use", str(path))
        install_state.remove_path(path)

    first = tree.run("xtts", remove=stuck)
    assert [(e["root"], e["path"], e["reason"], e["bytes"]) for e in first["left"]] == [
        ("cache", "xtts", "trash_pending", 10),
    ]
    assert tree.inventory()["trash_bytes"] == 10

    again = tree.run("xtts")
    assert again["status"] == "ok"
    assert tree.no_trash()


@pytest.mark.parametrize("which", ["root", "home", "wrapper", "ancestor", "models", "holds_models", "samples"])
def test_unsafe_cache_dir_is_refused_with_nothing_touched(tree, home, which):
    cache = {
        "root": Path(os.path.abspath(os.sep)),
        "home": home,
        "wrapper": tree.root,
        "ancestor": tree.root.parent,
        "models": tree.models,
        "holds_models": tree.root,
        "samples": tree.samples,
    }[which]
    if which == "holds_models":
        models = tree.root / "data" / "models"
        models.mkdir(parents=True)
        cache = tree.root / "data"
        config = Config(models_dir=str(models), samples_dir=str(tree.samples), response_cache_dir=str(cache))
    else:
        config = tree.config(response_cache_dir=str(cache))
    tree.mark("engine-f5", "engine-xtts")
    weights = tree.file(f"{XTTS_HUB}/blobs/b", 60)
    victim = None if which == "root" else _cache_file(cache, "xtts", 4)
    stuck = None if which == "root" else tree.file("left.bin", 3, base=install_state.trash_dir(cache))

    with pytest.raises(uninstall.UninstallError) as err:
        tree.run("xtts", config=config)

    assert err.value.reason == "unsafe_cache_dir"
    assert weights.read_bytes() == b"x" * 60
    if victim is not None:
        assert victim.read_bytes() == b"x" * 4
        assert stuck.read_bytes() == b"x" * 3
    assert tree.markers() == ["engine-f5", "engine-xtts"]
    rows = _rows(tree.inventory(config=config))
    assert {r["problem"] for r in rows.values()} == {"unsafe_cache_dir"}
    assert sum(r["cache_bytes"] for r in rows.values()) == 0
    assert not any(r["removable"] for r in rows.values())


def test_inventory_reports_cache_bytes_without_changing_removable(tree):
    tree.mark("engine-f5", "engine-xtts")
    tree.file(f"{XTTS_HUB}/blobs/b", 60)
    _cache_file(tree.cache, "xtts", 10)
    _cache_file(tree.cache, "f5", 5)
    _cache_file(tree.cache, "moss", 3)
    tree.file("notes.txt", 2, base=tree.cache)

    rows = _rows(tree.inventory())

    summary = {k: (r["model_bytes"], r["cache_bytes"], r["removable"]) for k, r in rows.items()}
    assert summary["xtts"] == (60, 10, True)
    assert summary["f5"] == (0, 5, False)
    assert summary["moss"] == (0, 3, False)
    assert summary["pocket"] == (0, 0, False)


def test_guard_target_accepts_only_entries_below_the_cache_root(tmp_path):
    (tmp_path / "models").mkdir()
    cache = tmp_path / "cache" / "tts"
    cache.mkdir(parents=True)

    def guard(target: Path, shared=()):
        return uninstall.guard_target(target, tmp_path / "models", [], list(shared), [cache], cache)

    assert guard(cache / "xtts") is None
    assert guard(cache) == "outside_models_dir"
    assert guard(cache / ".." / "xtts") == "outside_models_dir"
    assert guard(tmp_path / "cache" / "xtts") == "outside_models_dir"
    assert guard(cache / "f5", shared=[cache / "f5"]) == "shared"
    assert uninstall.guard_target(cache / "xtts", tmp_path / "models", [], [], []) == "outside_models_dir"
