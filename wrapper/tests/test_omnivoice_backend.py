"""OmniVoice backend (`src/omnivoice_backend.py`) without torch: a fake model
stands in for the library, the tests check the contract around it."""

from __future__ import annotations

import importlib
import os
import sys
import types

import numpy as np
import pytest

from src import ndjson, omnivoice_backend
from src.config import Config
from src.inline_ref import InlineReference
from src.omnivoice_backend import OMNIVOICE_LANGUAGES, OmniVoiceWorker, _model_dir


class _FakeModel:
    def __init__(self, source, dtype, sampling_rate=24000, output=None):
        self.source = source
        self.dtype = dtype
        self.sampling_rate = sampling_rate
        self.encodes = []
        self.encodes_with_grad = []
        self.calls = []
        self._output = output if output is not None else np.ones((1, 6), dtype=np.float64)

    def create_voice_clone_prompt(self, ref_audio, ref_text):
        audio, sr = ref_audio
        self.encodes.append({"shape": tuple(audio.shape), "dtype": audio.dtype, "sr": sr, "text": ref_text})
        self.encodes_with_grad.append(_GRAD["enabled"])
        return f"prompt-{len(self.encodes)}"

    def generate(self, **kw):
        self.calls.append(kw)
        return [self._output]


_GRAD = {"enabled": True}


class _NoGrad:
    def __enter__(self):
        self._saved, _GRAD["enabled"] = _GRAD["enabled"], False

    def __exit__(self, *exc):
        _GRAD["enabled"] = self._saved


def _worker(config=None, keep_priming=False, **model_kw):
    config = config or Config(tts_backend="omnivoice")
    holder = {}

    def factory(source, dtype):
        holder["model"] = _FakeModel(source, dtype, **model_kw)
        return holder["model"]

    worker = OmniVoiceWorker(config, "cuda", model_factory=factory)
    model = holder["model"]
    if not keep_priming:
        model.calls.clear()
        model.encodes.clear()
        worker._prompts = type(worker._prompts)(64)
    return worker, model


@pytest.fixture(autouse=True)
def _fresh_log_once():
    ndjson.reset_log_once()


@pytest.fixture(autouse=True)
def _fake_torch(monkeypatch):
    resampled = []

    def resample(arr, src, dst):
        resampled.append((src, dst))
        return types.SimpleNamespace(numpy=lambda: np.zeros(len(arr) * dst // src, dtype=np.float32))

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(from_numpy=lambda a: a, no_grad=_NoGrad))
    monkeypatch.setitem(
        sys.modules, "torchaudio", types.SimpleNamespace(functional=types.SimpleNamespace(resample=resample))
    )
    return resampled


@pytest.fixture(autouse=True)
def _soundfile_stub(monkeypatch):
    import wave

    def read(path, dtype="float32", always_2d=False):
        with wave.open(str(path), "rb") as w:
            frames = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            return frames.astype(np.float32) / 32768.0, w.getframerate()

    monkeypatch.setitem(sys.modules, "soundfile", types.SimpleNamespace(read=read))


@pytest.fixture
def sample(tmp_path):
    import wave

    path = tmp_path / "voice.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x01" * 2205)
    return path


# ------------------------------------------------------------------ worker

@pytest.mark.parametrize("steps", [8, 16, 32])
def test_the_start_option_reaches_generate_as_num_step(sample, steps):
    worker, model = _worker(Config(tts_backend="omnivoice", omnivoice_steps=steps))
    worker.infer(str(sample), "Hallo Welt.", "Guten Tag.", 32, 1.0, "de")
    assert model.calls[0]["num_step"] == steps


def test_default_steps_are_16(sample):
    worker, model = _worker()
    worker.infer(str(sample), "Hallo Welt.", "Guten Tag.", 32, 1.0, "de")
    assert model.calls[0]["num_step"] == 16


@pytest.mark.parametrize("steps", [3, 65, "abc"])
def test_invalid_steps_are_refused_before_the_model_loads(steps):
    loaded = []
    with pytest.raises(ValueError) as err:
        OmniVoiceWorker(
            Config(tts_backend="omnivoice", omnivoice_steps=steps), "cuda",
            model_factory=lambda *a: loaded.append(a),
        )
    assert err.value.args[0].key == "config.omnivoice_steps_invalid"
    assert loaded == []


def test_one_infer_is_one_generate_call_with_the_text_unchanged(sample):
    worker, model = _worker()
    text = "Ein langer Satz, mit Komma; und Semikolon. Und noch einer!"
    worker.infer(str(sample), "Hallo Welt.", text, 32, 1.2, "de")
    assert len(model.calls) == 1
    call = model.calls[0]
    assert call["text"] == text
    assert call["speed"] == 1.2
    assert call["language"] == "de"
    assert call["voice_clone_prompt"] == "prompt-1"


@pytest.mark.parametrize("ref_text", ["", "   ", None])
def test_an_empty_transcript_never_reaches_the_library(sample, ref_text):
    worker, model = _worker()
    with pytest.raises(ValueError) as err:
        worker.infer(str(sample), ref_text, "Satz.", 32, 1.0, "de")
    assert err.value.args[0].key == "omnivoice.no_ref_text"
    assert model.encodes == [] and model.calls == []


def test_an_inline_reference_without_text_is_refused_too():
    worker, model = _worker()
    ref = InlineReference(voice_id="abc", audio=np.zeros(1200, dtype=np.float32), text="")
    with pytest.raises(ValueError):
        worker.infer(ref, "Request text is not the clip's text.", "Satz.", 32, 1.0, "de")
    assert model.encodes == [] and model.calls == []


def test_the_prompt_is_computed_once_per_voice(sample):
    worker, model = _worker()
    for _ in range(3):
        worker.infer(str(sample), "Hallo Welt.", "Satz.", 32, 1.0, "de")
    assert len(model.encodes) == 1
    assert [c["voice_clone_prompt"] for c in model.calls] == ["prompt-1"] * 3


def test_a_corrected_transcript_is_a_new_prompt(sample):
    worker, model = _worker()
    worker.infer(str(sample), "Hallo Welt.", "Satz.", 32, 1.0, "de")
    worker.infer(str(sample), "Hallo, Welt!", "Satz.", 32, 1.0, "de")
    assert [e["text"] for e in model.encodes] == ["Hallo Welt.", "Hallo, Welt!"]


def test_the_prompt_gets_a_1xn_float32_tensor_at_the_file_rate(sample):
    worker, model = _worker()
    worker.infer(str(sample), "  Hallo Welt. ", "Satz.", 32, 1.0, "de")
    assert model.encodes == [{"shape": (1, 2205), "dtype": np.float32, "sr": 22050, "text": "Hallo Welt."}]


def test_a_voice_prompt_is_encoded_without_autograd(sample):
    # The library encodes with autograd on: the acoustic encoder then kept ~2.7 GB
    # of activations per new voice (RTX 5090, 2026-12-05).
    worker, model = _worker(keep_priming=True)
    worker.infer(str(sample), "Hallo Welt.", "Satz.", 32, 1.0, "de")
    inline = InlineReference(voice_id="abc", audio=np.zeros(1200, dtype=np.float32), text="Spieltext.")
    worker.infer(inline, "", "Satz.", 32, 1.0, "de")
    assert model.encodes_with_grad == [False, False, False]
    assert _GRAD["enabled"] is True


def test_an_inline_reference_uses_its_text_and_voice_id():
    worker, model = _worker()
    ref = InlineReference(voice_id="abc", audio=np.zeros(1200, dtype=np.float32), text="Spieltext.")
    worker.infer(ref, "", "Satz.", 32, 1.0, "de")
    worker.infer(ref, "anderer Text", "Noch ein Satz.", 32, 1.0, "de")
    other = InlineReference(voice_id="xyz", audio=np.zeros(1200, dtype=np.float32), text="Spieltext.")
    worker.infer(other, "", "Satz.", 32, 1.0, "de")
    assert [e["text"] for e in model.encodes] == ["Spieltext.", "Spieltext."]
    assert model.encodes[0]["shape"] == (1, 1200) and model.encodes[0]["sr"] == ref.sample_rate
    assert [c["voice_clone_prompt"] for c in model.calls] == ["prompt-1", "prompt-1", "prompt-2"]


def test_output_is_flat_float32_at_24khz(sample, _fake_torch):
    worker, _ = _worker()
    out = worker.infer(str(sample), "Hallo.", "Satz.", 32, 1.0, "de")
    assert out.dtype == np.float32 and out.shape == (6,)
    assert worker.sample_rate == 24000
    assert _fake_torch == []


def test_a_foreign_model_rate_is_resampled_to_24khz(sample, _fake_torch):
    worker, _ = _worker(sampling_rate=48000, output=np.ones(480, dtype=np.float32))
    out = worker.infer(str(sample), "Hallo.", "Satz.", 32, 1.0, "de")
    assert _fake_torch == [(48000, 24000)]
    assert worker.sample_rate == 24000
    assert out.shape == (240,) and out.dtype == np.float32


@pytest.mark.parametrize("requested, sent", [("de", "de"), ("JA", "ja"), (None, "fr"), ("xx", None)])
def test_language_codes(sample, requested, sent):
    worker, model = _worker(Config(tts_backend="omnivoice", language="fr"))
    worker.infer(str(sample), "Hallo.", "Satz.", 32, 1.0, requested)
    assert model.calls[0]["language"] == sent


def test_language_set_from_the_spike():
    assert OMNIVOICE_LANGUAGES == {"en", "de", "fr", "ja", "zh", "ko", "es", "it", "pt", "ru"}


def test_no_cuda_no_worker():
    with pytest.raises(RuntimeError):
        OmniVoiceWorker(Config(tts_backend="omnivoice"), "cpu", model_factory=_FakeModel)


def test_use_hub_kernels_is_off_after_import(monkeypatch):
    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    importlib.reload(omnivoice_backend)
    assert os.environ["USE_HUB_KERNELS"] == "0"


def test_warm_up_speaks_once_from_noise_with_8_steps():
    worker, model = _worker(keep_priming=True)
    assert len(model.encodes) == 1
    prime = model.encodes[0]
    assert prime["text"] == "Hallo." and prime["shape"] == (1, 24000) and prime["sr"] == 24000
    assert len(model.calls) == 1
    assert model.calls[0]["num_step"] == 8 and model.calls[0]["voice_clone_prompt"] == "prompt-1"


def test_a_failed_warm_up_does_not_stop_the_worker(sample, monkeypatch):
    logged = []
    monkeypatch.setattr(ndjson, "log", lambda msg, level="info": logged.append((level, msg)))
    calls = {"n": 0}

    def generate(self, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("cold")
        return [np.ones(3)]

    monkeypatch.setattr(_FakeModel, "generate", generate)
    worker, _ = _worker()
    assert worker.infer(str(sample), "Hallo.", "Satz.", 32, 1.0, "de").shape == (3,)
    assert [(lvl, getattr(msg, "key", None)) for lvl, msg in logged] == [("warning", "engine.warmup_failed")]


def test_self_test_reports_the_device(monkeypatch):
    worker, _ = _worker()
    assert worker.self_test() is True

    def boom(self, **kw):
        raise RuntimeError("no kernel")

    monkeypatch.setattr(_FakeModel, "generate", boom)
    assert worker.self_test() is False


def test_a_downloaded_snapshot_is_preferred_over_the_repo_id(tmp_path):
    config = Config(tts_backend="omnivoice", models_dir=str(tmp_path), omnivoice_dtype="bfloat16")
    _, model = _worker(config)
    assert model.source == "k2-fsa/OmniVoice"
    assert model.dtype == "bfloat16"

    target = _model_dir(config)
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    _, model = _worker(config)
    assert model.source == str(tmp_path / "omnivoice" / "OmniVoice")


def test_the_worker_declares_its_shape():
    assert OmniVoiceWorker.supports_streaming is False
    assert OmniVoiceWorker.supports_inline_reference is True
    assert OmniVoiceWorker.requires_ref_text is True
    assert OmniVoiceWorker.max_chars_per_chunk == 1000
    assert not hasattr(OmniVoiceWorker, "max_inline_ref_seconds")


# ------------------------------------------------------------- on-disk paths


def test_model_paths_own_the_omnivoice_folder_and_both_hub_repos(tmp_path):
    cfg = Config(models_dir=str(tmp_path))
    assert omnivoice_backend.model_paths(cfg, "omnivoice") == [
        tmp_path / "omnivoice",
        tmp_path / "models--k2-fsa--OmniVoice",
        tmp_path / ".locks" / "models--k2-fsa--OmniVoice",
        tmp_path / "models--eustlb--higgs-audio-v2-tokenizer",
        tmp_path / ".locks" / "models--eustlb--higgs-audio-v2-tokenizer",
    ]
    assert _model_dir(cfg) == tmp_path / "omnivoice" / "OmniVoice"


@pytest.mark.parametrize("repo", ["x/..", "..", "", "k2-fsa/"])
def test_a_repo_id_leaving_models_is_refused(tmp_path, repo):
    cfg = Config(models_dir=str(tmp_path), omnivoice_model=repo)
    with pytest.raises(ValueError):
        omnivoice_backend.model_paths(cfg, "omnivoice")
    with pytest.raises(ValueError):
        _model_dir(cfg)
