"""``bootstrap.py --install-only`` and ``--verify-only``: the two switches the
Docker build runs (install the image's engine; re-check the copied venv)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import Config, load_config

WRAPPER_ROOT = Path(__file__).resolve().parent.parent


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location(
        "bootstrap_install_only_under_test", WRAPPER_ROOT / "bootstrap" / "bootstrap.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bootstrap(monkeypatch):
    mod = _load_bootstrap()
    monkeypatch.setattr(mod.ndjson, "starting", lambda: None)
    monkeypatch.setattr(mod, "_install_kill_on_close_job", lambda: None)
    for name in [k for k in os.environ if k.startswith("F5W_")]:
        monkeypatch.delenv(name)
    return mod


def _events(out: str) -> list[dict]:
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def _record_chain(bootstrap, monkeypatch) -> tuple[list[str], dict]:
    order: list[str] = []
    seen: dict = {}

    def load(argv):
        seen["argv"] = list(argv)
        seen["config"] = load_config(argv, config_path=Path("/nonexistent/config.json"), env={})
        return seen["config"]

    monkeypatch.setattr(bootstrap, "load_config", load)
    monkeypatch.setattr(bootstrap, "_claim_install_folder", lambda: order.append("claim"))
    monkeypatch.setattr(bootstrap, "_purge_trash", lambda c: order.append("purge"))
    monkeypatch.setattr(bootstrap, "step_uv", lambda: order.append("uv"))
    monkeypatch.setattr(bootstrap, "step_python", lambda v: order.append("python"))
    monkeypatch.setattr(bootstrap, "step_detect",
                        lambda c: order.append("detect") or SimpleNamespace(backend="cuda"))
    monkeypatch.setattr(bootstrap, "_migrate_legacy_markers", lambda c: order.append("migrate"))
    monkeypatch.setattr(bootstrap, "step_deps", lambda c, d: order.append(f"deps:{c.tts_backend}"))
    monkeypatch.setattr(bootstrap, "step_model", lambda c, b: order.append("model"))
    monkeypatch.setattr(bootstrap, "step_serve", lambda c, b: order.append("serve") or 0)
    return order, seen


INSTALL_CHAIN = ["claim", "purge", "uv", "python", "detect", "migrate"]


def test_install_only_stops_after_deps(bootstrap, monkeypatch, capsys):
    order, _ = _record_chain(bootstrap, monkeypatch)
    assert bootstrap.main(["--install-only"]) == 0
    assert order == [*INSTALL_CHAIN, "deps:f5"]
    last = _events(capsys.readouterr().out)[-1]
    assert last["event"] == "log"
    assert last["message"] == "install-only: f5 installed on cuda, model and server skipped"


def test_install_only_applies_the_requested_engine(bootstrap, monkeypatch):
    order, seen = _record_chain(bootstrap, monkeypatch)
    assert bootstrap.main(["--tts-backend", "qwen-0.6b", "--install-only"]) == 0
    assert order == [*INSTALL_CHAIN, "deps:qwen-0.6b"]
    assert seen["argv"] == ["--tts-backend", "qwen-0.6b"]


def test_install_only_reports_a_fatal_deps_error(bootstrap, monkeypatch, capsys):
    order, _ = _record_chain(bootstrap, monkeypatch)

    def fail(config, det):
        raise bootstrap.FatalError("uv pip failed: boom")

    monkeypatch.setattr(bootstrap, "step_deps", fail)
    assert bootstrap.main(["--install-only"]) == 1
    assert order == INSTALL_CHAIN
    error = _events(capsys.readouterr().out)[-1]
    assert (error["event"], error["message"], error["fatal"]) == ("error", "uv pip failed: boom", True)


def test_without_switches_the_full_chain_runs(bootstrap, monkeypatch):
    order, seen = _record_chain(bootstrap, monkeypatch)
    assert bootstrap.main(["--tts-backend", "xtts"]) == 0
    assert order == [*INSTALL_CHAIN, "deps:xtts", "model", "serve"]
    assert seen["argv"] == ["--tts-backend", "xtts"]


@pytest.mark.parametrize("switch", ["--install-only", "--verify-only"])
def test_switches_never_reach_the_config(bootstrap, monkeypatch, switch):
    _, seen = _record_chain(bootstrap, monkeypatch)
    monkeypatch.setattr(bootstrap, "verify_installed", lambda c: None)
    assert bootstrap.main([switch, "--language", "en"]) == 0
    assert seen["argv"] == ["--language", "en"]
    names = {f.name for f in dataclasses.fields(Config)}
    assert not names & {"install_only", "verify_only"}
    assert not {k for k in bootstrap._config_env(seen["config"]) if "ONLY" in k}


def test_both_switches_together_are_refused(bootstrap, monkeypatch, capsys):
    order, _ = _record_chain(bootstrap, monkeypatch)
    assert bootstrap.main(["--install-only", "--verify-only"]) == 1
    assert order == []
    error = _events(capsys.readouterr().out)[-1]
    assert error["message"] == "--install-only and --verify-only exclude each other"


# ------------------------------------------------------------------ verify-only
QWEN_TRANSFORMERS = Config().qwen_install["transformers"].split("==")[1]
QWEN_PROBE = "from faster_qwen3_tts import FasterQwen3TTS"


def _proc(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def installed_qwen(bootstrap, monkeypatch, tmp_path):
    """A wrapper folder holding only a qwen venv, probed through a fake ``procutil.run``."""
    monkeypatch.setattr(bootstrap, "WRAPPER_ROOT", tmp_path)
    monkeypatch.setattr(bootstrap, "STATE_DIR", tmp_path / ".state")
    monkeypatch.setattr(bootstrap, "_platform_key", lambda: "linux")
    py = tmp_path / ".venv-qwen" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    monkeypatch.setattr(bootstrap.gpu_detect, "detect_backend", lambda config: bootstrap.gpu_detect.Detection(
        backend="cuda", device="cuda", torch_index_url="https://example.invalid/cu128", detail="forced",
    ))

    def refuse(*_a, **_k):
        raise AssertionError("verify-only must not install or claim anything")

    for name in ("_run_uv", "_create_venv", "_install_engines", "_claim_install_folder", "_purge_trash",
                 "step_uv", "step_python", "step_detect", "step_deps", "step_model", "step_serve"):
        monkeypatch.setattr(bootstrap, name, refuse)
    probes: list[list[str]] = []
    answers = {QWEN_PROBE: _proc()}

    def run(cmd, **_k):
        probes.append(cmd)
        statement = cmd[-1]
        if "torch.__version__" in statement:
            return _proc(stdout=json.dumps({"v": "2.7.0+cu128", "codec": False}) + "\n")
        if "transformers.__version__" in statement:
            return _proc(stdout=QWEN_TRANSFORMERS + "\n")
        return answers.get(statement, _proc(returncode=1, stderr="unexpected probe"))

    monkeypatch.setattr(bootstrap.procutil, "run", run)
    return SimpleNamespace(py=str(py), probes=probes, answers=answers, root=tmp_path)


def test_verify_only_checks_the_active_engine_in_its_group_venv(bootstrap, installed_qwen, capsys):
    assert bootstrap.main(["--verify-only", "--tts-backend", "qwen-1.7b"]) == 0
    assert {cmd[0] for cmd in installed_qwen.probes} == {installed_qwen.py}
    assert installed_qwen.probes[-1] == [installed_qwen.py, "-c", QWEN_PROBE]
    assert sorted(p.name for p in installed_qwen.root.iterdir()) == [".venv-qwen"]
    last = _events(capsys.readouterr().out)[-1]
    assert last["message"] == f"verify-only: Qwen 1.7B in {installed_qwen.root / '.venv-qwen'} verified on cuda"


def test_verify_only_fails_on_a_broken_engine(bootstrap, installed_qwen, capsys):
    installed_qwen.answers[QWEN_PROBE] = _proc(returncode=1, stderr="ModuleNotFoundError: faster_qwen3_tts")
    assert bootstrap.main(["--verify-only", "--tts-backend", "qwen-1.7b"]) == 1
    error = _events(capsys.readouterr().out)[-1]
    assert error["event"] == "error" and error["fatal"] is True
    assert error["key"] == "boot.engine_unloadable"
    assert "ModuleNotFoundError: faster_qwen3_tts" in error["message"]


def test_verify_only_fails_without_the_venv(bootstrap, installed_qwen, capsys):
    assert bootstrap.main(["--verify-only", "--tts-backend", "omnivoice"]) == 1
    assert installed_qwen.probes == []
    error = _events(capsys.readouterr().out)[-1]
    assert error["message"] == f"verify-only: no venv for OmniVoice at {installed_qwen.root / '.venv-omnivoice'}"
