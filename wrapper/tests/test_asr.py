"""`src/asr.py`: Whisper for /asr-check, with or without f5-tts installed."""

import sys
import types

import numpy as np
import pytest

from src import asr


class _FakeTimer:
    def __init__(self, interval, fn, args=()):
        self.interval, self.fn, self.args = interval, fn, args
        self.started = self.cancelled = False
        self.daemon = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        return self.fn(*self.args)


@pytest.fixture(autouse=True)
def _fresh_pipeline(monkeypatch):
    monkeypatch.setattr(asr, "_own_pipeline", None)
    monkeypatch.setattr(asr, "_release_timer", None)
    monkeypatch.setattr(asr, "_release_generation", 0)
    timers = []
    monkeypatch.setattr(asr, "_timer_factory", lambda *a, **k: timers.append(_FakeTimer(*a, **k)) or timers[-1])
    freed = []
    monkeypatch.setattr(asr, "_release_device_memory", lambda: freed.append(1))
    return types.SimpleNamespace(timers=timers, freed=freed)


@pytest.fixture
def own_whisper(monkeypatch):
    built = []
    monkeypatch.setattr(asr, "_f5_transcribe", lambda: None)
    monkeypatch.setattr(asr, "_build_pipeline", lambda: built.append(1) or (lambda p, **k: {"text": "x"}))
    return built


def test_own_whisper_is_released_after_the_idle_time(_fresh_pipeline, own_whisper):
    asr.whisper_transcribe(np.zeros(8), 16000, "de")
    (timer,) = _fresh_pipeline.timers
    assert timer.started and timer.daemon and timer.interval == asr.IDLE_RELEASE_SECONDS
    assert timer.fire() is True
    assert asr._own_pipeline is None and _fresh_pipeline.freed == [1]
    asr.whisper_transcribe(np.zeros(8), 16000, "de")
    assert own_whisper == [1, 1], "the next call builds it again"


def test_a_call_restarts_the_idle_time(_fresh_pipeline, own_whisper):
    asr.whisper_transcribe(np.zeros(8), 16000, "de")
    asr.whisper_transcribe(np.zeros(8), 16000, "de")
    first, second = _fresh_pipeline.timers
    assert first.cancelled and not second.cancelled
    assert first.fire() is False, "a timer that already fired while a later call waited is stale"
    assert asr._own_pipeline is not None and _fresh_pipeline.freed == []
    assert second.fire() is True
    assert own_whisper == [1]


def test_a_failing_call_still_arms_the_release(_fresh_pipeline, monkeypatch):
    monkeypatch.setattr(asr, "_f5_transcribe", lambda: None)

    def broken(p, **k):
        raise RuntimeError("cuda oom")

    monkeypatch.setattr(asr, "_build_pipeline", lambda: broken)
    with pytest.raises(RuntimeError):
        asr.whisper_transcribe(np.zeros(8), 16000, "de")
    (timer,) = _fresh_pipeline.timers
    assert timer.fire() is True and asr._own_pipeline is None


def test_a_failed_build_arms_nothing(_fresh_pipeline, monkeypatch):
    monkeypatch.setattr(asr, "_f5_transcribe", lambda: None)
    monkeypatch.setattr(asr, "_build_pipeline", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        asr.whisper_transcribe(np.zeros(8), 16000, "de")
    assert _fresh_pipeline.timers == []


def test_f5s_pipeline_is_never_released(_fresh_pipeline, monkeypatch):
    monkeypatch.setattr(asr, "_f5_transcribe", lambda: lambda p, language: "hallo")
    asr.whisper_transcribe(np.zeros(8), 16000, "de")
    assert _fresh_pipeline.timers == []
    assert asr.release_own_pipeline() is False and _fresh_pipeline.freed == []


def test_uses_f5s_pipeline_when_f5_is_installed(monkeypatch):
    """One Whisper in VRAM: F5 also uses its pipeline for the ref-text fallback."""
    calls = []
    monkeypatch.setattr(asr, "_f5_transcribe", lambda: lambda p, language: calls.append((p, language)) or " hallo ")
    monkeypatch.setattr(asr, "_build_pipeline", lambda: pytest.fail("must not build a second Whisper"))
    assert asr.whisper_transcribe(np.zeros(16, dtype=np.float32), 24000, "de") == "hallo"
    payload, language = calls[0]
    assert payload["sampling_rate"] == 24000 and language == "de"


def test_builds_its_own_pipeline_without_f5_and_reuses_it(monkeypatch):
    """Lazy install: under XTTS/MOSS/Qwen there is no f5-tts in the venv."""
    built, seen = [], []

    def fake_pipe(payload, **kwargs):
        seen.append((payload, kwargs))
        return {"text": " guten Tag "}

    monkeypatch.setattr(asr, "_f5_transcribe", lambda: None)
    monkeypatch.setattr(asr, "_build_pipeline", lambda: built.append(1) or fake_pipe)

    assert asr.whisper_transcribe(np.zeros(8), 16000, "de") == "guten Tag"
    assert asr.whisper_transcribe(np.zeros(8), 16000, None) == "guten Tag"
    assert built == [1], "the pipeline is built once per process"
    (p1, k1), (_, k2) = seen
    assert p1["raw"].dtype == np.float32 and p1["sampling_rate"] == 16000
    assert k1["generate_kwargs"] == {"task": "transcribe", "language": "de"}
    assert k2["generate_kwargs"] == {"task": "transcribe"}, "no language → Whisper detects it"
    assert k1["return_timestamps"] is False


@pytest.mark.parametrize("cuda, device", [(True, "cuda:0"), (False, "cpu")])
def test_pipeline_device_and_dtype(cuda, device):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda), float16="f16", float32="f32"
    )
    captured = {}

    def factory(task, **kwargs):
        captured.update(kwargs, task=task)
        return "pipe"

    assert asr._build_pipeline(factory=factory, torch_module=fake_torch) == "pipe"
    assert captured["task"] == "automatic-speech-recognition"
    assert captured["model"] == asr.WHISPER_MODEL
    assert captured["device"] == device
    assert captured["torch_dtype"] == ("f16" if cuda else "f32")


def test_missing_f5_is_detected_as_none(monkeypatch):
    # sys.modules[name] = None makes `import` raise ImportError, like an absent package.
    monkeypatch.setitem(sys.modules, "f5_tts", None)
    assert asr._f5_transcribe() is None


def _fake_logging_module():
    state = {"v": 30}  # WARNING
    return types.SimpleNamespace(
        get_verbosity=lambda: state["v"],
        set_verbosity=lambda v: state.__setitem__("v", v),
        set_verbosity_error=lambda: state.__setitem__("v", 40),
        state=state,
    )


def test_library_warnings_are_errors_only_while_whisper_runs(monkeypatch):
    """transformers/huggingface_hub chatter on every call ("chunk_length_s is very
    experimental", HF_TOKEN …) — noise in a user's log. Their level comes back after."""
    fake = _fake_logging_module()
    monkeypatch.setitem(sys.modules, "fake_noisy_logging", fake)
    monkeypatch.setattr(asr, "_NOISY_LOGGING", ("fake_noisy_logging", "not_installed_logging"))
    during = []
    monkeypatch.setattr(asr, "_f5_transcribe", lambda: None)
    monkeypatch.setattr(asr, "_build_pipeline", lambda: lambda p, **k: during.append(fake.state["v"]) or {"text": "x"})

    assert asr.whisper_transcribe(np.zeros(8), 16000) == "x"
    assert during == [40], "errors only while Whisper runs"
    assert fake.state["v"] == 30, "previous verbosity restored"


def test_library_verbosity_restored_when_whisper_fails(monkeypatch):
    fake = _fake_logging_module()
    monkeypatch.setitem(sys.modules, "fake_noisy_logging", fake)
    monkeypatch.setattr(asr, "_NOISY_LOGGING", ("fake_noisy_logging",))
    monkeypatch.setattr(asr, "_f5_transcribe", lambda: lambda p, language: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        asr.whisper_transcribe(np.zeros(8), 16000)
    assert fake.state["v"] == 30
