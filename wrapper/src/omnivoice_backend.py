"""OmniVoice backend (k2-fsa) - engine ``omnivoice``.

Plan ``docs/plans/2026-12-03-omnivoice-engine.md``. One-shot like F5: one game
line is one ``generate`` call (the library chunks above ~30 s itself), the
number of diffusion steps is a start option (``omnivoice_steps``), never a
per-request field.

Voice cloning needs the reference audio AND its transcript. Without one the
library loads its own Whisper and, with a partial text, produces garbage, so an
empty transcript never reaches it. The prompt built from audio and text is
cached per voice (bounded LRU, RAM only); the transcript is part of the key.

Runs in its own venv group (``.venv-omnivoice``, transformers 5.25); this
module must never import anything from the classic engines.
"""

from __future__ import annotations

import os

# transformers 5 otherwise loads the liger hub kernels, which need triton (absent on Windows).
os.environ["USE_HUB_KERNELS"] = "0"

import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from . import hfcache, i18n, ndjson, progress
from .config import Config, load_config, omnivoice_steps_reason
from .inline_ref import ConditioningCache, InlineReference

DEFAULT_SAMPLE_RATE = 24000
OMNIVOICE_LANGUAGES = frozenset({"en", "de", "fr", "ja", "zh", "ko", "es", "it", "pt", "ru"})

WARMUP_TEXT = "Hallo."
WARMUP_STEPS = 8


OMNIVOICE_TOKENIZER_FALLBACK = "eustlb/higgs-audio-v2-tokenizer"
"""Repo omnivoice (0.2.1) fetches its audio tokenizer from when the model folder
has no ``audio_tokenizer/`` subfolder; lands in the hub cache under models/."""


def _models_root(config: Config) -> Path:
    return config.models_path / "omnivoice"


def _repo(config: Config) -> str:
    return hfcache.safe_relative(str(config.omnivoice_model))


def _model_dir(config: Config) -> Path:
    """Local snapshot (``models/omnivoice/<repo name>``): ``local_dir``, no HF
    cache symlinks, a folder a user can find and delete by hand."""
    return _models_root(config) / _repo(config).split("/")[-1]


def model_paths(config: Config, engine_id: str = "omnivoice") -> list[Path]:
    """Every path under ``models/`` OmniVoice's weights occupy: the whole
    ``models/omnivoice`` folder, plus the hub-cache folders of the configured
    repo (the worker loads the repo id when the snapshot is missing) and of
    :data:`OMNIVOICE_TOKENIZER_FALLBACK`."""
    return [
        _models_root(config),
        *hfcache.repo_cache_paths(config.models_path, _repo(config)),
        *hfcache.repo_cache_paths(config.models_path, OMNIVOICE_TOKENIZER_FALLBACK),
    ]


def _load_model(source: str, dtype: str):
    import torch  # lazy: torch/transformers 5 live only in .venv-omnivoice

    with warnings.catch_warnings():
        # pydub prints four "invalid escape sequence" lines at import time.
        warnings.simplefilter("ignore", SyntaxWarning)
        from omnivoice import OmniVoice

    return OmniVoice.from_pretrained(source, dtype=getattr(torch, dtype), device_map="cuda")


class OmniVoiceWorker:
    """One OmniVoice model bound to one CUDA device."""

    supports_streaming = False
    supports_inline_reference = True
    requires_ref_text = True
    # One game line = one sampling run, like Qwen: split chunks drift apart in voice.
    max_chars_per_chunk = 1000

    def __init__(self, config: Config, device: str, model_factory=None):
        if device != "cuda":
            raise RuntimeError(f"OmniVoice needs a CUDA device, got {device!r}")
        reason = omnivoice_steps_reason(config)
        if reason is not None:
            raise ValueError(reason)
        self.device = device
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self._model_rate = DEFAULT_SAMPLE_RATE
        self._lang = config.language
        self._steps = int(config.omnivoice_steps)
        self._prompts: ConditioningCache = ConditioningCache(
            max(int(config.inline_ref_cache_size), 64)
        )
        if model_factory is None:
            hfcache.use_models_dir(config)  # before transformers is imported
            model_factory = _load_model
        local = _model_dir(config)
        source = str(local) if (local / "config.json").is_file() else _repo(config)
        self._model = model_factory(source, str(config.omnivoice_dtype))
        sr = getattr(self._model, "sampling_rate", None)
        if isinstance(sr, int) and not isinstance(sr, bool) and sr > 0:
            self._model_rate = sr
        self._prime()

    def _speak_noise(self) -> None:
        # Silence would fail: the library strips it and refuses an empty reference.
        noise = (np.random.default_rng(0).standard_normal(self._model_rate) * 0.01).astype(np.float32)
        prompt = self._encode(noise, self._model_rate, WARMUP_TEXT)
        self._model.generate(
            text=WARMUP_TEXT, language="de", voice_clone_prompt=prompt, num_step=WARMUP_STEPS, speed=1.0
        )

    def _prime(self) -> None:
        """Pay the two cold first calls (prompt and generate, ~16 s each,
        measured 2026-12-03) at start instead of on the first game line.
        Never fatal: a failed warm-up only means the first line is slow."""
        try:
            self._speak_noise()
        except Exception as exc:  # noqa: BLE001 - see docstring
            ndjson.log_once(i18n.t("engine.warmup_failed", name="OmniVoice", error=exc), level="warning")

    # ------------------------------------------------------------ prompt
    def _prompt(self, ref: "str | InlineReference", ref_text: str):
        if isinstance(ref, InlineReference):
            key = f"inline:{ref.voice_id}:{hash(ref_text)}"
            load = lambda: (ref.audio, ref.sample_rate)  # noqa: E731
        else:
            path = Path(ref)
            mtime = path.stat().st_mtime_ns if path.exists() else 0
            key = f"file:{path}:{mtime}:{hash(ref_text)}"
            load = lambda: _read_mono(path)  # noqa: E731
        return self._prompts.get_or_compute(key, lambda: self._encode(*load(), ref_text))

    def _encode(self, audio: np.ndarray, sr: int, ref_text: str):
        import torch  # lazy

        audio = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(1, -1))
        # The library encodes with autograd on: the acoustic encoder then held ~2.7 GB
        # of activations per new voice and the allocator kept them (6.8 GB process).
        with torch.no_grad():
            return self._model.create_voice_clone_prompt(ref_audio=(torch.from_numpy(audio), int(sr)), ref_text=ref_text)

    # ---------------------------------------------------------- protocol
    def infer(
        self,
        ref_file: "str | InlineReference",
        ref_text: str,
        gen_text: str,
        nfe_step: int,
        speed: float,
        language: Optional[str] = None,
    ) -> np.ndarray:
        # nfe_step is the per-request F5 field; here the start option decides.
        if isinstance(ref_file, InlineReference):
            ref_text = ref_file.text
        ref_text = (ref_text or "").strip()
        if not ref_text:
            raise ValueError(i18n.t("omnivoice.no_ref_text"))
        prompt = self._prompt(ref_file, ref_text)
        code = (language or self._lang or "").lower()
        audio = self._model.generate(
            text=gen_text,
            language=code if code in OMNIVOICE_LANGUAGES else None,
            voice_clone_prompt=prompt,
            num_step=self._steps,
            speed=speed,
        )
        return _to_contract(audio[0], self._model_rate, self.sample_rate)

    def transcribe(self, audio_path: Path) -> str:
        """ASR fallback for a sample without sidecar, used by the sample service."""
        from .asr import whisper_transcribe

        audio, sr = _read_mono(Path(audio_path))
        return whisper_transcribe(audio, sr, self._lang)

    def self_test(self) -> bool:
        """Noise instead of ``selftest.run``: its silent reference is refused by the library."""
        try:
            self._speak_noise()
            return True
        except Exception:  # noqa: BLE001 - any failure means "this device cannot serve it"
            return False


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf  # lazy

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, int(sr)


def _to_contract(chunk, sr: int, target_sr: int) -> np.ndarray:
    """Flat float32 at the contract rate; another rate passed through would play
    at the wrong speed instead of failing."""
    arr = chunk.detach().to("cpu").float().numpy() if hasattr(chunk, "detach") else np.asarray(chunk)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if sr and sr != target_sr:
        import torch  # lazy
        import torchaudio  # lazy

        arr = torchaudio.functional.resample(torch.from_numpy(arr), sr, target_sr).numpy()
    return arr


def download_model(config: Config) -> None:
    """Fetch OmniVoice into ``models/omnivoice/<name>``. Idempotent."""
    config.models_path.mkdir(parents=True, exist_ok=True)
    hfcache.use_models_dir(config)
    repo = _repo(config)
    mp = progress.ModelProgress()
    mp.stage(f"{repo.split('/')[-1]}: ")
    ndjson.log(i18n.t("model.loading", name=repo))
    with mp.patch():
        from huggingface_hub import snapshot_download  # lazy: imported inside the patch

        snapshot_download(repo_id=repo, local_dir=str(_model_dir(config)))
    ndjson.log(i18n.t("model.ready", name=repo))


if __name__ == "__main__":
    import sys
    import traceback

    try:
        download_model(load_config())
    except Exception as exc:  # noqa: BLE001 - surface as a fatal NDJSON error
        traceback.print_exc(file=sys.stderr)
        ndjson.error(i18n.t("model.download_failed", name="OmniVoice", error=exc), fatal=True)
        raise SystemExit(1)
