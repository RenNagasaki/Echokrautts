"""Bootstrap handling of the OmniVoice venv group (plan 2026-12-03-omnivoice-engine)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from src import i18n
from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent

VERIFY_STATEMENT = 'import os; os.environ["USE_HUB_KERNELS"]="0"; from omnivoice import OmniVoice'


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location(
        "bootstrap_omnivoice_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Proc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


@pytest.fixture
def bootstrap(monkeypatch, tmp_path):
    mod = _load_bootstrap()
    calls: list[list[str]] = []
    monkeypatch.setattr(mod, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(mod, "_run_uv", lambda args, *_: calls.append([str(a) for a in args]))
    monkeypatch.setattr(mod, "_verify_group", lambda *a, **k: None)
    monkeypatch.setattr(mod.procutil, "run", lambda *a, **k: _Proc())
    monkeypatch.setattr(mod, "_uv_path", lambda: Path("uv"))
    monkeypatch.setattr(mod, "_platform_key", lambda: "linux")
    monkeypatch.setattr(mod, "_stop_stale_processes", lambda *a, **k: None)
    monkeypatch.setattr(mod.ndjson, "progress", lambda *a, **k: None)
    monkeypatch.setattr(mod.ndjson, "log", lambda *a, **k: None)
    mod._calls = calls
    return mod


def _detection(mod, backend="cuda"):
    return mod.gpu_detect.Detection(
        backend=backend, device=backend, torch_index_url="https://x.invalid", detail="t"
    )


def _markers(state_dir: Path) -> list[str]:
    return sorted(p.stem for p in state_dir.glob("*.done")) if state_dir.exists() else []


def test_omnivoice_installs_into_its_own_venv_with_both_pins_in_one_call(bootstrap):
    config = Config(tts_backend="omnivoice")
    bootstrap.step_deps(config, _detection(bootstrap))

    venv_cmd = next(c for c in bootstrap._calls if c[0] == "venv")
    assert Path(venv_cmd[1]).name == ".venv-omnivoice"
    engine_calls = [c for c in bootstrap._calls if "omnivoice==0.2.1" in c]
    assert len(engine_calls) == 1
    assert engine_calls[0][:3] == ["pip", "install", "--python"]
    assert ".venv-omnivoice" in engine_calls[0][3]
    assert engine_calls[0][4:] == ["omnivoice==0.2.1", "transformers==5.25.1"]
    flat = [a for c in bootstrap._calls for a in c]
    assert config.transformers_constraint not in flat
    assert "transformers==5.15.1" not in flat
    assert "faster-qwen3-tts==0.5.4" not in flat


def test_omnivoice_install_is_followed_by_the_torch_re_pin_and_torchcodec_removal(bootstrap):
    bootstrap.step_deps(Config(tts_backend="omnivoice"), _detection(bootstrap))

    engine_at = next(i for i, c in enumerate(bootstrap._calls) if "omnivoice==0.2.1" in c)
    after = bootstrap._calls[engine_at + 1:]
    assert any("torch==2.7.0" in c and "torchaudio==2.7.0" in c for c in after)


def test_omnivoice_foundation_rejects_another_transformers_and_accepts_the_pin(bootstrap, monkeypatch):
    monkeypatch.setattr(bootstrap, "_verify_torch", lambda *a, **k: None)
    monkeypatch.setattr(bootstrap, "_verify_transformers", lambda *a: pytest.fail("classic canary in omnivoice venv"))
    monkeypatch.setattr(bootstrap.procutil, "run", lambda *a, **k: _Proc(stdout="5.15.1\n"))
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap._verify_foundation("py", Config(), "2.7.0", "omnivoice")
    assert "expected 5.25.1, found 5.15.1" in str(err.value)

    monkeypatch.setattr(bootstrap.procutil, "run", lambda *a, **k: _Proc(stdout="5.25.1\n"))
    bootstrap._verify_foundation("py", Config(), "2.7.0", "omnivoice")


def test_classic_foundation_still_uses_the_xtts_canary(bootstrap, monkeypatch):
    seen = []
    monkeypatch.setattr(bootstrap, "_verify_torch", lambda *a, **k: None)
    monkeypatch.setattr(bootstrap, "_verify_transformers", lambda py: seen.append(py))
    monkeypatch.setattr(bootstrap, "_verify_transformers_version", lambda *a: pytest.fail("exact pin in classic venv"))
    bootstrap._verify_foundation("py", Config(), "2.7.0", "classic")
    assert seen == ["py"]


def test_group_transformers_per_group(bootstrap):
    config = Config()
    assert bootstrap._group_transformers(config, "omnivoice") == "transformers==5.25.1"
    assert bootstrap._group_transformers(config, "qwen") == "transformers==5.15.1"
    assert bootstrap._group_transformers(config, "classic") == config.transformers_constraint


def test_a_restart_with_other_steps_skips_deps_and_model(bootstrap, monkeypatch, tmp_path):
    state = tmp_path / ".state"
    downloads: list[list[str]] = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env: downloads.append(list(cmd)) or 0)
    monkeypatch.setattr(bootstrap, "_server_env", lambda config: {})
    first = Config(tts_backend="omnivoice", omnivoice_steps=16, models_dir=str(tmp_path / "models"))
    bootstrap.step_deps(first, _detection(bootstrap))
    bootstrap.step_model(first)
    assert _markers(state) == ["deps-omnivoice", "engine-omnivoice", "model-omnivoice"]
    assert [c[c.index("-m") + 1] for c in downloads] == ["src.omnivoice_backend"]

    bootstrap._calls.clear()
    downloads.clear()
    skipped: list[str] = []
    monkeypatch.setattr(
        bootstrap.ndjson, "progress",
        lambda index, total, step, message, **k: skipped.append(step) if k.get("skipped") else None,
    )
    monkeypatch.setattr(bootstrap, "_foundation_problem", lambda *a: None)
    monkeypatch.setattr(bootstrap, "_engine_problem", lambda *a: None)
    restart = Config(tts_backend="omnivoice", omnivoice_steps=8, models_dir=str(tmp_path / "models"))
    bootstrap.step_deps(restart, _detection(bootstrap))
    bootstrap.step_model(restart)

    assert skipped == ["deps", "model"]
    assert bootstrap._calls == []
    assert downloads == []
    assert _markers(state) == ["deps-omnivoice", "engine-omnivoice", "model-omnivoice"]


@pytest.mark.parametrize("steps", [3, 65, "abc"])
def test_invalid_steps_are_refused_before_any_install(bootstrap, steps):
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.step_deps(Config(tts_backend="omnivoice", omnivoice_steps=steps), _detection(bootstrap))
    assert bootstrap._calls == []
    assert err.value.message.key == "config.omnivoice_steps_invalid"
    assert f"'{steps}'" in str(err.value)


def test_steps_are_only_checked_for_omnivoice(bootstrap):
    bootstrap.step_deps(Config(tts_backend="qwen-0.6b", omnivoice_steps=3), _detection(bootstrap))
    assert any("faster-qwen3-tts==0.5.4" in c for c in bootstrap._calls)


def test_omnivoice_is_refused_before_any_download_without_a_gpu(bootstrap):
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.step_deps(Config(tts_backend="omnivoice"), _detection(bootstrap, "cpu"))
    assert bootstrap._calls == []
    assert err.value.message.key == "boot.unsupported_device"


def test_server_env_turns_hub_kernels_off_and_carries_the_steps(bootstrap, monkeypatch, tmp_path):
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    env = bootstrap._server_env(Config(tts_backend="omnivoice", omnivoice_steps=8, models_dir=str(tmp_path)))
    assert env["USE_HUB_KERNELS"] == "0"
    assert env["F5W_OMNIVOICE_STEPS"] == "8"


@pytest.mark.parametrize("backend", ["qwen-0.6b", "xtts"])
def test_server_env_leaves_hub_kernels_alone_for_other_engines(bootstrap, monkeypatch, tmp_path, backend):
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    env = bootstrap._server_env(Config(tts_backend=backend, models_dir=str(tmp_path)))
    assert "USE_HUB_KERNELS" not in env


def test_omnivoice_verifier_imports_with_hub_kernels_off(bootstrap, monkeypatch):
    seen = []
    monkeypatch.setattr(bootstrap.procutil, "run", lambda cmd, **k: seen.append(cmd) or _Proc())
    bootstrap.ENGINE_VERIFIERS["omnivoice"]("py", Config())
    assert seen == [["py", "-c", VERIFY_STATEMENT]]


def test_omnivoice_verifier_failure_names_the_engine(bootstrap, monkeypatch):
    before = i18n.active()
    i18n.set_language("en")
    try:
        _assert_omnivoice_failure_names_the_engine(bootstrap, monkeypatch)
    finally:
        i18n.set_language(before)


def _assert_omnivoice_failure_names_the_engine(bootstrap, monkeypatch):
    monkeypatch.setattr(
        bootstrap.procutil, "run",
        lambda *a, **k: _Proc(returncode=1, stderr="ModuleNotFoundError: No module named 'omnivoice'"),
    )
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.ENGINE_VERIFIERS["omnivoice"]("py", Config())
    assert str(err.value).startswith(
        "OmniVoice is installed but does not load on this system: ModuleNotFoundError"
    )


def test_the_omnivoice_server_runs_from_its_venv(bootstrap, monkeypatch):
    seen = []
    monkeypatch.setattr(bootstrap, "_popen_forward", lambda cmd, env: seen.append(cmd) or 0)
    monkeypatch.setattr(bootstrap, "_server_env", lambda config: {})
    bootstrap.step_serve(Config(tts_backend="omnivoice"))
    assert ".venv-omnivoice" in Path(seen[0][0]).parts


def test_an_unknown_rocm_conv_is_refused_on_rocm_win_before_any_install(bootstrap):
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.step_deps(Config(tts_backend="qwen-0.6b", rocm_conv="fast"), _detection(bootstrap, "rocm_win"))
    assert bootstrap._calls == []
    assert err.value.message.key == "config.rocm_conv_invalid"


def test_rocm_conv_is_not_checked_off_rocm_win(bootstrap):
    bootstrap.step_deps(Config(tts_backend="qwen-0.6b", rocm_conv="fast"), _detection(bootstrap))
    assert any("faster-qwen3-tts==0.5.4" in c for c in bootstrap._calls)
