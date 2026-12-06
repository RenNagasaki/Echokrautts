"""Pocket on native-Windows ROCm: its own venv with the standard CPU torch (plan 2026-12-06-rocm-win-speed-defaults).

AMD's torch wheel has no MKL (31 vs ~400 GFLOP/s CPU matmul), so Pocket, a CPU
engine, installs into ``.venv-cpu`` there. Every other backend keeps it in the
classic ``.venv``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
AMD_WHEEL = "https://amd.invalid/rocm_sdk_core-7.2.1.whl"
AMD_TORCH = "https://amd.invalid/torch-2.9.1+rocm7.2.1.whl"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
AOTRITON = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location(
        "bootstrap_cpu_group_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Proc:
    returncode, stdout, stderr = 0, "", ""


@pytest.fixture
def bootstrap(monkeypatch, tmp_path):
    mod = _load_bootstrap()
    calls: list[list[str]] = []
    verified: list[tuple] = []
    monkeypatch.setattr(mod, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(mod, "VENV_DIR", tmp_path / ".venv")
    monkeypatch.setattr(mod, "WRAPPER_ROOT", tmp_path)
    monkeypatch.setattr(mod, "_run_uv", lambda args, *_: calls.append([str(a) for a in args]))
    monkeypatch.setattr(
        mod, "_verify_group",
        lambda py, config, torch_version, ids, group=None: verified.append((torch_version, list(ids), group)),
    )
    monkeypatch.setattr(mod.procutil, "run", lambda *a, **k: _Proc())
    monkeypatch.setattr(mod, "_uv_path", lambda: Path("uv"))
    monkeypatch.setattr(mod, "_platform_key", lambda: "linux")
    monkeypatch.setattr(mod, "_stop_stale_processes", lambda *a, **k: None)
    monkeypatch.setattr(mod.ndjson, "progress", lambda *a, **k: None)
    monkeypatch.setattr(mod.ndjson, "log", lambda *a, **k: None)
    mod._calls, mod._verified, mod._root = calls, verified, tmp_path
    return mod


def _rocm_win(mod, index_url=CPU_INDEX):
    return mod.gpu_detect.Detection(
        backend="rocm_win", device="cuda", torch_index_url=index_url,
        wheel_urls=[AMD_WHEEL], torch_wheel_urls=[AMD_TORCH],
        python_version="3.12", torch_version="2.9.1", detail="t",
    )


def _cuda(mod):
    return mod.gpu_detect.Detection(backend="cuda", device="cuda", torch_index_url="https://cu128.invalid", detail="t")


def _markers(mod) -> list[str]:
    state = mod.STATE_DIR
    return sorted(p.stem for p in state.glob("*.done")) if state.exists() else []


def _venv_targets(mod) -> list[str]:
    return [Path(c[1]).name for c in mod._calls if c[0] == "venv"]


def _flat(mod) -> str:
    return " ".join(" ".join(c) for c in mod._calls)


def _make_python(mod, group):
    py = mod._venv_python(group)
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("")


def test_pocket_on_rocm_win_gets_a_cpu_venv_with_the_standard_cpu_torch(bootstrap):
    config = Config(tts_backend="pocket", language="de")
    bootstrap.step_deps(config, _rocm_win(bootstrap))

    assert _venv_targets(bootstrap) == [".venv-cpu"]
    venv_call = next(c for c in bootstrap._calls if c[0] == "venv")
    assert venv_call[venv_call.index("--python") + 1] == config.python_version == "3.11"
    assert f"torch=={config.torch_version}" in _flat(bootstrap)
    assert AMD_WHEEL not in _flat(bootstrap) and AMD_TORCH not in _flat(bootstrap)
    assert all(str(bootstrap._root / ".venv-cpu") in c[c.index("--python") + 1]
               for c in bootstrap._calls if c[0] == "pip")
    assert bootstrap._verified == [("2.7.0", ["pocket"], "cpu")]
    assert _markers(bootstrap) == ["deps-cpu", "engine-pocket"]


def test_the_cpu_venv_ignores_a_torch_index_override(bootstrap):
    bootstrap.step_deps(Config(tts_backend="pocket", language="de"), _rocm_win(bootstrap, "https://override.invalid"))

    torch_call = next(c for c in bootstrap._calls if "torch==2.7.0" in c)
    assert torch_call[torch_call.index("--index-url") + 1] == CPU_INDEX
    assert "override.invalid" not in _flat(bootstrap)


def test_pocket_on_cuda_stays_in_the_classic_venv(bootstrap):
    bootstrap.step_deps(Config(tts_backend="pocket", language="de"), _cuda(bootstrap))

    assert _venv_targets(bootstrap) == [".venv"]
    assert _markers(bootstrap) == ["deps-classic", "engine-pocket"]


def test_an_old_classic_pocket_install_moves_to_the_cpu_venv(bootstrap):
    _make_python(bootstrap, "classic")
    for name in ("deps-classic", "engine-pocket", "model-pocket-de-24-abc"):
        bootstrap._mark_done(name)

    bootstrap.step_deps(Config(tts_backend="pocket", language="de"), _rocm_win(bootstrap))

    assert _venv_targets(bootstrap) == [".venv-cpu"]
    assert _markers(bootstrap) == ["deps-classic", "deps-cpu", "engine-pocket"]


def test_xtts_on_rocm_win_never_installs_pocket_into_the_amd_venv(bootstrap, monkeypatch):
    _make_python(bootstrap, "classic")
    for name in ("deps-classic", "engine-xtts", "engine-pocket"):
        bootstrap._mark_done(name)
    monkeypatch.setattr(bootstrap, "_foundation_problem", lambda *a: None)
    checked: list[str] = []
    monkeypatch.setattr(bootstrap, "_engine_problem", lambda engine_id, *a: checked.append(engine_id))

    bootstrap.step_deps(Config(tts_backend="xtts"), _rocm_win(bootstrap))

    assert checked == ["xtts"]
    assert bootstrap._calls == []


def test_a_venv_without_its_marker_but_with_working_engines_is_marked_not_crashed(bootstrap, monkeypatch):
    _make_python(bootstrap, "cpu")
    bootstrap._mark_done("engine-pocket")
    monkeypatch.setattr(bootstrap, "_foundation_problem", lambda *a: None)
    monkeypatch.setattr(bootstrap, "_engine_problem", lambda *a: None)

    bootstrap.step_deps(Config(tts_backend="pocket", language="de"), _rocm_win(bootstrap))

    assert bootstrap._calls == []
    assert bootstrap._verified == [("2.7.0", ["pocket"], "cpu")]
    assert "deps-cpu" in _markers(bootstrap)


@pytest.mark.parametrize("backend, venv", [("rocm_win", ".venv-cpu"), ("cuda", ".venv")])
def test_model_and_serve_run_pocket_from_its_group_venv(bootstrap, monkeypatch, backend, venv):
    seen: list[list[str]] = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env: seen.append(cmd) or 0)
    monkeypatch.setattr(bootstrap, "_server_env", lambda config: {})
    config = Config(tts_backend="pocket", language="de")

    bootstrap.step_model(config, backend)
    bootstrap.step_serve(config, backend)

    assert [Path(cmd[0]).parts[-3] for cmd in seen] == [venv, venv]


@pytest.mark.parametrize("preset, backend, expected", [
    (None, "rocm_win", "1"),
    ("0", "rocm_win", "0"),
    (None, "cuda", None),
    (None, "cpu", None),
])
def test_serve_env_carries_the_aotriton_default_on_rocm_win_only(bootstrap, monkeypatch, preset, backend, expected):
    envs: list[dict] = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env: envs.append(env) or 0)
    monkeypatch.setattr(bootstrap, "_server_env", lambda config: {} if preset is None else {AOTRITON: preset})

    bootstrap.step_serve(Config(tts_backend="f5"), backend)

    assert envs[0].get(AOTRITON) == expected


def test_model_env_carries_the_aotriton_default_on_rocm_win(bootstrap, monkeypatch):
    envs: list[dict] = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env: envs.append(env) or 0)
    monkeypatch.setattr(bootstrap, "_server_env", lambda config: {})

    bootstrap.step_model(Config(tts_backend="f5", language="de"), "rocm_win")

    assert envs and all(env.get(AOTRITON) == "1" for env in envs)
