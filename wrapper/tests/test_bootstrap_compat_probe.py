"""The engine verification probes: run torch_compat from THIS wrapper, and fail honestly.

F5 and XTTS only import on AMD's native-Windows torch after ``torch_compat``
adapted it, so their probes must load it. The probe runs in the venv with no
cwd: without the explicit path, ``src`` would resolve to whatever copy the venv
holds, and an older one without ``torch_compat`` would fail a working install.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src import i18n
from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ("delete .venv", "reinstalled on the next start", "and rerun")


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location(
        "bootstrap_compat_probe_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bootstrap():
    return _load_bootstrap()


@pytest.fixture(autouse=True)
def _english():
    before = i18n.active()
    i18n.set_language("en")
    yield
    i18n.set_language(before)


@pytest.fixture
def decoy_src(tmp_path, monkeypatch):
    """A stale ``src`` package without torch_compat first on the probe's path, cwd elsewhere."""
    decoy = tmp_path / "decoy"
    (decoy / "src").mkdir(parents=True)
    (decoy / "src" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(decoy))
    monkeypatch.chdir(tmp_path)
    return decoy


class _Proc:
    def __init__(self, returncode=1, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_the_decoy_would_win_without_the_prefix(bootstrap, decoy_src):
    with pytest.raises(bootstrap.FatalError, match="cannot import name 'torch_compat'"):
        bootstrap._verify_import(sys.executable, "probe", "from src import torch_compat")


@pytest.mark.parametrize("coqui", [False, True])
def test_the_probe_loads_torch_compat_from_this_wrapper(bootstrap, decoy_src, coqui):
    expected = str(WRAPPER_ROOT / "src" / "torch_compat.py")
    statement = bootstrap._compat_statement(
        f"assert torch_compat.__file__ == {expected!r}, torch_compat.__file__", coqui=coqui
    )
    bootstrap._verify_import(sys.executable, "probe", statement)


def test_a_failed_engine_import_goes_out_with_its_key(bootstrap, monkeypatch, capsys):
    def fail(_argv):
        bootstrap._verify_f5(sys.executable)

    monkeypatch.setattr(bootstrap, "load_config", fail)
    assert bootstrap.main([]) == 1
    error = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert error["key"] == "boot.engine_unloadable"
    assert error["fatal"] is True
    assert error["message"].startswith("F5-TTS is installed but does not load on this system: ")
    assert "No module named 'f5_tts'" in error["message"]


def test_moss_keeps_its_install_hint(bootstrap, monkeypatch):
    monkeypatch.setattr(
        bootstrap.procutil, "run", lambda *a, **k: _Proc(stderr="ModuleNotFoundError: x")
    )
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.ENGINE_VERIFIERS["moss"]("py", Config())
    assert "ModuleNotFoundError: x. Check config.moss_install" in str(err.value)


@pytest.mark.parametrize("engine_id", ["f5", "xtts", "moss", "pocket", "qwen-0.6b", "omnivoice"])
def test_engine_failures_promise_no_cure(bootstrap, monkeypatch, engine_id):
    monkeypatch.setattr(bootstrap.procutil, "run", lambda *a, **k: _Proc(stderr="ImportError: boom"))
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.ENGINE_VERIFIERS[engine_id]("py", Config())
    text = str(err.value).lower()
    assert "importerror: boom" in text
    assert not any(phrase in text for phrase in FORBIDDEN)


def test_foundation_failures_promise_no_manual_delete(bootstrap, monkeypatch):
    wrong_torch = _Proc(returncode=0, stdout=json.dumps({"v": "2.4.1", "codec": False}))
    monkeypatch.setattr(bootstrap.procutil, "run", lambda *a, **k: wrong_torch)
    messages = []
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap._verify_torch("py", Config())
    messages.append(str(err.value))

    monkeypatch.setattr(bootstrap.procutil, "run", lambda *a, **k: _Proc(stderr="ImportError"))
    for check in (
        lambda: bootstrap._verify_transformers("py"),
        lambda: bootstrap._verify_transformers_version("py", "transformers==5.15.1"),
    ):
        with pytest.raises(bootstrap.FatalError) as err:
            check()
        messages.append(str(err.value))

    for message in messages:
        assert not any(phrase in message.lower() for phrase in FORBIDDEN), message
