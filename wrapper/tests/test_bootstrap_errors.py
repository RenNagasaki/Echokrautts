"""How the bootstrap refuses: a fatal text keeps its catalog key on the wire, and
a request it cannot serve is refused before anything is installed."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src import engines, i18n
from src.config import Config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location(
        "bootstrap_errors_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bootstrap():
    return _load_bootstrap()


@pytest.fixture(autouse=True)
def _restore_language():
    before = i18n.active()
    yield
    i18n.set_language(before)


def _cpu_detection(bootstrap):
    return bootstrap.gpu_detect.Detection(
        backend="cpu", device="cpu", torch_index_url="https://example.invalid/cpu", detail="test",
    )


def _no_install(bootstrap, monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("installed something before refusing")

    monkeypatch.setattr(bootstrap, "_run_uv", refuse)
    monkeypatch.setattr(bootstrap, "_venv_python", refuse)
    monkeypatch.setattr(bootstrap.procutil, "run", refuse)


def _events(out: str) -> list[dict]:
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def test_a_fatal_text_goes_out_with_its_key(bootstrap, monkeypatch, capsys):
    i18n.set_language("de")
    reason = i18n.t("boot.unsupported_device", name="Qwen 0.6B", backend="cpu")

    def fail(_argv):
        raise bootstrap.FatalError(reason)

    monkeypatch.setattr(bootstrap, "load_config", fail)
    assert bootstrap.main([]) == 1
    error = _events(capsys.readouterr().out)[-1]
    assert error == {
        "event": "error", "message": str(reason), "fatal": True,
        "key": "boot.unsupported_device", "ts": error["ts"],
    }


def test_a_plain_fatal_text_goes_out_without_a_key(bootstrap, monkeypatch, capsys):
    def fail(_argv):
        raise bootstrap.FatalError("uv venv failed: boom")

    monkeypatch.setattr(bootstrap, "load_config", fail)
    assert bootstrap.main([]) == 1
    error = _events(capsys.readouterr().out)[-1]
    assert error["message"] == "uv venv failed: boom" and error["fatal"] is True
    assert "key" not in error


def test_pocket_refuses_an_unknown_language_before_any_install(bootstrap, monkeypatch):
    i18n.set_language("ja")
    _no_install(bootstrap, monkeypatch)
    with pytest.raises(bootstrap.FatalError) as err:
        bootstrap.step_deps(Config(tts_backend="pocket", language="ja"), _cpu_detection(bootstrap))
    reason = err.value.args[0]
    assert reason.key == "boot.unsupported_language"
    assert reason == i18n.t("boot.unsupported_language", name="Pocket TTS", code="'ja'", available="de, en, es, fr, it, pt")


@pytest.mark.parametrize("backend, language, layers", [
    ("pocket", "de", 24),
    ("pocket", "fr", 6),  # only 24 layers exist for fr: a fallback, not a refusal
    ("pocket", "IT", 24),
    ("xtts", "ja", 24),
    ("f5", "ja", 24),
])
def test_supported_combinations_pass_the_language_check(backend, language, layers):
    config = Config(tts_backend=backend, language=language, pocket_layers=layers)
    assert engines.unsupported_language_reason(engines.spec_for(backend), config) is None


def test_pocket_without_a_language_is_refused():
    reason = engines.unsupported_language_reason(engines.spec_for("pocket"), Config(language=""))
    assert reason.key == "boot.unsupported_language"
