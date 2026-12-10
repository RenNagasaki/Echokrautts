"""Tests for the XTTS-v2 backend that don't need torch / coqui-tts installed.

The heavy imports (torch, TTS) live inside XTTSWorker.__init__ and the resolver,
so the module imports and its plumbing is testable with fakes.
"""

import os
import sys
import types

import numpy as np
import pytest

from src import xtts_backend
from torch_fakes import fresh_modules  # noqa: F401
from src.config import Config


@pytest.fixture(autouse=True)
def _restore_hf_cache_env(monkeypatch):
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_MODULES_CACHE"):
        monkeypatch.setenv(name, "unset")


def test_module_imports_without_heavy_deps():
    assert xtts_backend.XTTS_MODEL.endswith("xtts_v2")
    assert xtts_backend.DEFAULT_SAMPLE_RATE == 24000


def test_should_use_fp16_only_on_cuda_when_enabled():
    on = Config(xtts_fp16=True)
    off = Config(xtts_fp16=False)
    # Enabled + CUDA → yes.
    assert xtts_backend._should_use_fp16(on, "cuda") is True
    # Enabled but non-CUDA (cpu/dml/xpu resolve to cpu) → no.
    assert xtts_backend._should_use_fp16(on, "cpu") is False
    assert xtts_backend._should_use_fp16(on, "xpu") is False
    # Disabled → never, even on CUDA.
    assert xtts_backend._should_use_fp16(off, "cuda") is False


class _FakeModule:
    """Stands in for an nn.Module: records half()/float() calls."""

    def __init__(self):
        self.calls: list[str] = []

    def half(self):
        self.calls.append("half")
        return self

    def float(self):
        self.calls.append("float")
        return self


class _FakeXtts(_FakeModule):
    def __init__(self, perceiver=True, wpe="callable"):
        super().__init__()
        self.hifigan_decoder = types.SimpleNamespace(speaker_encoder=_FakeModule())
        gpt = types.SimpleNamespace(conditioning_encoder=_FakeModule())
        if perceiver:
            gpt.conditioning_perceiver = _FakeModule()
        # gpt.gpt is the GPT2 transformer; its position embedding is either a
        # plain callable (coqui's null_position_embeddings partial) or a Module.
        inner = types.SimpleNamespace()
        if wpe == "callable":
            inner.wpe = lambda *a, **kw: _FakeLatent()
        elif wpe == "module":
            module = _FakeModule()
            module.parameters = lambda: iter(())
            inner.wpe = module
        gpt.gpt = inner
        self.gpt = gpt


def test_apply_fp16_keeps_reference_audio_frontend_in_float32():
    # Regression: a blanket model.half() crashed get_conditioning_latents with
    # "Input type (torch.cuda.FloatTensor) and weight type (torch.cuda.HalfTensor)"
    # because the library feeds those modules float32 audio/mel it never casts.
    model = _FakeXtts()

    kept = xtts_backend._apply_fp16(model)

    assert model.calls == ["half"]  # the model as a whole goes half
    assert kept == [
        "hifigan_decoder.speaker_encoder",
        "gpt.conditioning_encoder",
        "gpt.conditioning_perceiver",
    ]
    assert model.hifigan_decoder.speaker_encoder.calls == ["float"]
    assert model.gpt.conditioning_encoder.calls == ["float"]
    assert model.gpt.conditioning_perceiver.calls == ["float"]


def test_apply_fp16_casts_the_plain_callable_position_embedding():
    # Regression: coqui replaces gpt.gpt.wpe with a partial returning
    # torch.zeros(...) — no dtype, so always float32, and invisible to
    # model.half() because it is not an nn.Module. Adding it to the half
    # embeddings promoted the hidden state back to float32 and every LayerNorm
    # died with "expected scalar type Float but found Half".
    model = _FakeXtts()

    xtts_backend._apply_fp16(model)

    assert isinstance(model.gpt.gpt.wpe, xtts_backend._HalfOutput)
    assert model.gpt.gpt.wpe().dtype == "float16"


def test_patch_callable_embeddings_leaves_real_modules_alone():
    # An nn.Module position embedding is already covered by model.half(), and
    # replacing it would unregister it from the module tree.
    model = _FakeXtts(wpe="module")
    original = model.gpt.gpt.wpe

    patched = xtts_backend._patch_callable_embeddings(model)

    assert patched == []
    assert model.gpt.gpt.wpe is original


def test_patch_callable_embeddings_skips_missing_attribute():
    model = _FakeXtts(wpe=None)

    assert xtts_backend._patch_callable_embeddings(model) == []


def test_apply_fp16_skips_missing_submodules():
    # A coqui-tts version without the perceiver resampler must not blow up at load.
    model = _FakeXtts(perceiver=False)

    kept = xtts_backend._apply_fp16(model)

    assert "gpt.conditioning_perceiver" not in kept
    assert model.calls == ["half"]


class _FakeLatent:
    def __init__(self, dtype="float32"):
        self.dtype = dtype

    def half(self):
        return _FakeLatent("float16")


def _worker_stub(model, fp16):
    worker = object.__new__(xtts_backend.XTTSWorker)
    worker._model = model
    worker._fp16 = fp16
    worker._cond_cache = {}
    return worker


def test_conditioning_casts_latents_to_half_under_fp16():
    # The float32 front-end produces float32 latents; they must reach the half
    # GPT / vocoder as half, or inference crashes with the same dtype error.
    model = types.SimpleNamespace(
        get_conditioning_latents=lambda audio_path: (_FakeLatent(), _FakeLatent())
    )
    worker = _worker_stub(model, fp16=True)

    gpt_latent, speaker_emb = worker._conditioning("voice.wav")

    assert gpt_latent.dtype == "float16"
    assert speaker_emb.dtype == "float16"
    # Cached in the cast form (the cast must not run twice / be lost).
    assert worker._cond_cache["voice.wav"] == (gpt_latent, speaker_emb)
    assert worker._conditioning("voice.wav") == (gpt_latent, speaker_emb)


def test_conditioning_leaves_latents_untouched_without_fp16():
    model = types.SimpleNamespace(
        get_conditioning_latents=lambda audio_path: (_FakeLatent(), _FakeLatent())
    )
    worker = _worker_stub(model, fp16=False)

    gpt_latent, speaker_emb = worker._conditioning("voice.wav")

    assert gpt_latent.dtype == "float32"
    assert speaker_emb.dtype == "float32"


def test_download_model_uses_resolver(tmp_path, monkeypatch):
    cfg = Config(models_dir=str(tmp_path / "models"))
    seen = []
    monkeypatch.setattr(
        xtts_backend, "_resolve_model_dir", lambda c: seen.append(c) or "dir"
    )
    xtts_backend.download_model(cfg)
    assert seen == [cfg]
    assert cfg.models_path.exists()  # download_model ensures the dir exists


def test_custom_xtts_model_dir_wins(tmp_path):
    # A full XTTS model dir (config.json + a weight file) short-circuits the
    # base-model download entirely.
    cfg = Config(models_dir=str(tmp_path / "models"))
    custom = cfg.custom_model_path
    custom.mkdir(parents=True)
    (custom / "config.json").write_text("{}", encoding="utf-8")
    (custom / "model.pth").write_bytes(b"weights")

    assert xtts_backend._resolve_model_dir(cfg) == str(custom)


def test_custom_xtts_ignored_without_config(tmp_path):
    # A bare checkpoint (F5-style, no config.json) is NOT an XTTS model dir.
    cfg = Config(models_dir=str(tmp_path / "models"))
    custom = cfg.custom_model_path
    custom.mkdir(parents=True)
    (custom / "model.safetensors").write_bytes(b"weights")

    assert xtts_backend._resolve_custom_model_dir(cfg) is None


def test_resolve_model_dir_downloads_and_accepts_license(tmp_path, monkeypatch):
    cfg = Config(models_dir=str(tmp_path / "models"))

    captured = {}

    class FakeManager:
        def __init__(self, output_prefix=None):
            captured["output_prefix"] = output_prefix

        def download_model(self, model_id):
            captured["model_id"] = model_id
            return ("/models/xtts", "/models/xtts/config.json", {})

    _install_fake_manager(monkeypatch, FakeManager)
    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)

    path = xtts_backend._resolve_model_dir(cfg)

    assert path == "/models/xtts"
    assert captured["model_id"] == xtts_backend.XTTS_MODEL
    assert captured["output_prefix"] == str(cfg.models_path)
    # The CPML must be accepted non-interactively so the download never blocks.
    assert os.environ["COQUI_TOS_AGREED"] == "1"


def test_resolve_model_dir_accepts_checkpoint_file_path(tmp_path, monkeypatch):
    # Newer coqui-tts (HF-hub download) returns .../snapshots/<rev>/model.pth
    # instead of the directory; the resolver must hand back the directory, or
    # the worker dies opening "model.pth/config.json" at startup.
    cfg = Config(models_dir=str(tmp_path / "models"))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.pth").write_bytes(b"weights")
    (snapshot / "config.json").write_text("{}", encoding="utf-8")

    class FakeManager:
        def __init__(self, output_prefix=None):
            pass

        def download_model(self, model_id):
            return (
                str(snapshot / "model.pth"),
                str(snapshot / "config.json"),
                {},
            )

    _install_fake_manager(monkeypatch, FakeManager)

    assert xtts_backend._resolve_model_dir(cfg) == str(snapshot)


def _install_fake_manager(monkeypatch, manager_cls):
    fake_manage = types.ModuleType("TTS.utils.manage")
    fake_manage.ModelManager = manager_cls
    monkeypatch.setitem(sys.modules, "TTS", types.ModuleType("TTS"))
    monkeypatch.setitem(sys.modules, "TTS.utils", types.ModuleType("TTS.utils"))
    monkeypatch.setitem(sys.modules, "TTS.utils.manage", fake_manage)


def test_download_lands_in_models_dir_despite_machine_wide_hf_cache(tmp_path, monkeypatch):
    # coqui fetches tts-hub/XTTS-v2 by snapshot_download without cache_dir, so
    # the hub cache env decides where 1.8 GB land: in Docker outside the volume.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "home-cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
    cfg = Config(models_dir=str(tmp_path / "models"))
    seen = {}

    class FakeManager:
        def __init__(self, output_prefix=None):
            pass

        def download_model(self, model_id):
            seen["HF_HUB_CACHE"] = os.environ["HF_HUB_CACHE"]
            seen["HF_HOME"] = os.environ["HF_HOME"]
            return ("/models/xtts", "/models/xtts/config.json", {})

    _install_fake_manager(monkeypatch, FakeManager)

    xtts_backend._resolve_model_dir(cfg)

    assert seen == {"HF_HUB_CACHE": str(cfg.models_path), "HF_HOME": str(cfg.models_path)}


def test_worker_points_hf_cache_at_models_before_importing_coqui(tmp_path, monkeypatch):
    # huggingface_hub fixes its cache path when it is first imported, and the
    # worker imports coqui (which imports huggingface_hub) before resolving.
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "home-cache"))
    cfg = Config(models_dir=str(tmp_path / "models"))
    seen = []

    class Stop(Exception):
        pass

    def fake_import_coqui():
        seen.append(os.environ["HF_HUB_CACHE"])
        raise Stop

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setattr(xtts_backend.torch_compat, "import_coqui", fake_import_coqui)

    with pytest.raises(Stop):
        xtts_backend.XTTSWorker(cfg, "cpu")

    assert seen == [str(cfg.models_path)]


# ---------------------------------------------------------------------------
# One computation per model: coqui keeps the request's text prefix on the model,
# so a second call at the same time would corrupt the first (CUDA Indexing.cu
# assert). The worker refuses it with an ordinary error instead.


def _guarded_stub(model):
    import threading

    worker = _worker_stub(model, fp16=False)
    worker._busy = threading.Lock()
    worker._lang = "de"
    worker._stream_chunk_size = 20
    worker._cond_cache["voice.wav"] = ("latent", "speaker")
    return worker


def test_second_call_while_computing_raises_busy():
    import threading

    entered, release = threading.Event(), threading.Event()

    def slow_inference(*args, **kwargs):
        entered.set()
        release.wait(5)
        return {"wav": [0.0]}

    worker = _guarded_stub(types.SimpleNamespace(inference=slow_inference))
    t = threading.Thread(target=worker.infer, args=("voice.wav", "", "Hallo.", 32, 1.0))
    t.start()
    assert entered.wait(5)
    try:
        with pytest.raises(xtts_backend.WorkerBusyError):
            worker.infer("voice.wav", "", "Zweiter.", 32, 1.0)
        with pytest.raises(xtts_backend.WorkerBusyError):
            next(worker.infer_stream("voice.wav", "", "Dritter.", 1.0))
    finally:
        release.set()
        t.join(5)
    # Released afterwards: the next call goes through.
    assert len(worker.infer("voice.wav", "", "Wieder frei.", 32, 1.0)) == 1


def test_stream_holds_the_model_only_inside_a_step():
    # Between two parts (suspended at yield) the model is free; while a step
    # runs, it is not.
    holder = {}

    def inference_stream(*args, **kwargs):
        for _ in range(2):
            holder["locked_in_step"] = worker._busy.locked()
            yield np.zeros(4, dtype=np.float32)

    worker = _guarded_stub(types.SimpleNamespace(inference_stream=inference_stream))
    gen = worker.infer_stream("voice.wav", "", "Hallo.", 1.0)
    next(gen)
    assert holder["locked_in_step"] is True
    assert worker._busy.locked() is False
    assert len(list(gen)) == 1
    assert worker._busy.locked() is False


def test_download_passes_coquis_torchcodec_guard_on_torch_2_9(tmp_path, monkeypatch, fresh_modules):
    """coqui refuses `import TTS` on torch >= 2.9 without torchcodec, which the wrapper never installs."""
    from torch_fakes import install_torch, write_coqui

    install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    write_coqui(fresh_modules, manage=True)
    monkeypatch.setattr(xtts_backend.hfcache, "serialize_symlink_probe", lambda: None)
    cfg = Config(models_dir=str(tmp_path / "models"))

    model_dir = xtts_backend._resolve_model_dir(cfg)
    xtts_backend.download_model(cfg)

    assert model_dir == str(cfg.models_path / xtts_backend.XTTS_MODEL)
    assert "torchcodec" not in sys.modules


def test_main_adapts_torch_before_downloading(monkeypatch):
    from torch_fakes import install_torch

    torch = install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    seen = []
    monkeypatch.setattr(xtts_backend, "load_config", lambda: Config())
    monkeypatch.setattr(
        xtts_backend, "download_model", lambda cfg: seen.append(hasattr(torch.distributed, "ReduceOp"))
    )

    assert xtts_backend.main() == 0
    assert seen == [True]


def test_main_reports_a_failed_download(monkeypatch, capsys):
    monkeypatch.setattr(xtts_backend, "load_config", lambda: Config())

    def boom(cfg):
        raise RuntimeError("hub unreachable")

    monkeypatch.setattr(xtts_backend, "download_model", boom)

    assert xtts_backend.main() == 1
    out = capsys.readouterr().out
    assert '"key": "model.download_failed"' in out
    assert "hub unreachable" in out


# ------------------------------------------------------------- on-disk paths


def test_model_paths_cover_both_coqui_layouts_but_not_the_custom_model(tmp_path):
    cfg = Config(models_dir=str(tmp_path))
    assert xtts_backend.model_paths(cfg, "xtts") == [
        tmp_path / "tts" / "tts_models--multilingual--multi-dataset--xtts_v2",
        tmp_path / "models--tts-hub--XTTS-v2",
        tmp_path / ".locks" / "models--tts-hub--XTTS-v2",
    ]
    assert cfg.custom_model_path not in xtts_backend.model_paths(cfg, "xtts")
