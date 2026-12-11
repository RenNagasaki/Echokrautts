"""Pytest configuration and shared fixtures.

Ensures the wrapper root is importable (so ``import src...`` works) and provides
fake workers / engine builders so the suite runs without torch or f5-tts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WRAPPER_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(WRAPPER_ROOT))

from src.config import Config  # noqa: E402
from src.engine import Engine  # noqa: E402
from src.gpu_detect import Detection  # noqa: E402
from src.jobs import JobRegistry  # noqa: E402


class FakeWorker:
    """A stand-in for F5TTSWorker that yields a fixed silent clip."""

    supports_streaming = False

    def __init__(
        self,
        sample_rate: int = 24000,
        fail: bool = False,
        inline: bool = True,
        fail_message: str = "simulated CUDA OOM",
    ):
        self.sample_rate = sample_rate
        self.device = "cpu"
        self._fail = fail
        self._fail_message = fail_message
        self.supports_inline_reference = inline
        self.infer_calls = 0
        self.languages: list = []  # every language passed to infer/infer_stream
        self.refs: list = []  # every (ref_file, ref_text) passed to infer/infer_stream

    def infer(self, ref_file, ref_text, gen_text, nfe_step, speed, language=None):
        self.infer_calls += 1
        self.languages.append(language)
        self.refs.append((ref_file, ref_text))
        if self._fail:
            raise RuntimeError(self._fail_message)
        # 50 ms of silence, length proportional to text so output varies.
        n = max(1, int(0.05 * self.sample_rate))
        return np.zeros(n, dtype=np.float32)

    def transcribe(self, audio_path):
        return "fake reference transcript"

    def self_test(self):
        return True


class FakeStreamWorker(FakeWorker):
    """A stand-in for XTTSWorker: streams a fixed number of tiny PCM parts."""

    supports_streaming = True
    PARTS_PER_CHUNK = 3

    def infer_stream(self, ref_file, ref_text, gen_text, speed, language=None):
        self.infer_calls += 1
        self.languages.append(language)
        self.refs.append((ref_file, ref_text))
        if self._fail:
            raise RuntimeError(self._fail_message)
        n = max(1, int(0.02 * self.sample_rate))
        for _ in range(self.PARTS_PER_CHUNK):
            yield np.zeros(n, dtype=np.float32)


def cpu_detection(max_workers_hint: int = 1) -> Detection:
    return Detection(
        backend="cpu",
        device="cpu",
        torch_index_url="https://download.pytorch.org/whl/cpu",
        max_workers_hint=max_workers_hint,
    )


@pytest.fixture
def samples_dir(tmp_path: Path) -> Path:
    d = tmp_path / "samples"
    d.mkdir()
    (d / "anna_de.wav").write_bytes(b"RIFFfake")
    return d


@pytest.fixture(autouse=True)
def _response_cache_in_tmp(monkeypatch, tmp_path: Path) -> None:
    """No test writes into the repo's ``wrapper/cache``: a relative
    ``response_cache_dir`` (the default too) resolves below ``tmp_path``."""
    sandbox = tmp_path / "response-cache-root"

    def path(self) -> Path:
        p = Path(self.response_cache_dir)
        return p if p.is_absolute() else sandbox / p

    monkeypatch.setattr(Config, "response_cache_path", property(path))


@pytest.fixture
def response_cache_root(tmp_path_factory) -> Path:
    # Beside tmp_path, not in it: several tests assert that nothing at all is
    # written under tmp_path, and the cache folder is created at startup.
    return tmp_path_factory.mktemp("response-cache") / "tts"


@pytest.fixture
def config(tmp_path: Path, samples_dir: Path, response_cache_root: Path) -> Config:
    return Config(
        samples_dir=str(samples_dir),
        models_dir=str(tmp_path / "models"),
        response_cache_dir=str(response_cache_root),
        max_workers=1,
        max_queue=8,
    )


def _with_speaker(worker, speaker):
    """``speaker`` = (encoder name, fn(audio, sr) -> vector): gives the fake a
    speaker encoder. Without it the fake has none, like F5/MOSS/Pocket."""
    if speaker is not None:
        worker.speaker_encoder, worker.speaker_embedding = speaker
    return worker


def make_engine(
    config: Config,
    *,
    fail: bool = False,
    workers: int = 1,
    streaming: bool = False,
    inline: bool = True,
    asr=None,
    fail_message: str = "simulated CUDA OOM",
    on_fatal=None,
    speaker=None,
) -> Engine:
    jobs = JobRegistry()
    det = cpu_detection(max_workers_hint=workers)
    worker_cls = FakeStreamWorker if streaming else FakeWorker
    return Engine(
        config,
        det,
        jobs,
        worker_factory=lambda i, d: _with_speaker(
            worker_cls(fail=fail, inline=inline, fail_message=fail_message), speaker
        ),
        # Never the real Whisper in tests: a fake unless a test passes one.
        asr=asr or (lambda audio, sr, lang: "fake asr"),
        on_fatal=on_fatal or (lambda: None),
    )
