import asyncio
import re

import numpy as np
import pytest

from conftest import FakeWorker, cpu_detection, make_engine
from src.config import Config
from src.engine import (
    KNOWN_BACKENDS,
    Engine,
    InferenceError,
    MissingRefText,
    QueueFull,
    TtsParams,
    _default_factory,
    float_to_pcm16,
)
from src.gpu_detect import Detection
from src.jobs import CANCELLED, DONE, ERROR, JobRegistry


def _engine_on(config: Config, device: str) -> Engine:
    det = Detection(backend=device, device=device, torch_index_url="x", max_workers_hint=1)
    return Engine(config, det, JobRegistry(), worker_factory=lambda i, d: FakeWorker())


def test_health_reports_effective_xtts_fp16():
    # Enabled + xtts + CUDA → effective.
    on = _engine_on(Config(tts_backend="xtts", xtts_fp16=True), "cuda")
    assert on.health()["xtts_fp16"] is True
    # Same flag but CPU device → not effective.
    cpu = _engine_on(Config(tts_backend="xtts", xtts_fp16=True), "cpu")
    assert cpu.health()["xtts_fp16"] is False
    # f5 backend ignores the flag entirely, even on CUDA.
    f5 = _engine_on(Config(tts_backend="f5", xtts_fp16=True), "cuda")
    assert f5.health()["xtts_fp16"] is False


def test_default_factory_defaults_to_f5():
    # The default backend must remain F5; we only assert selection here (calling
    # the closure would need f5-tts installed).
    cfg = Config()
    assert cfg.tts_backend == "f5"
    assert callable(_default_factory(cfg))


def test_default_factory_selects_xtts(monkeypatch):
    from src import xtts_backend

    made = {}

    class FakeXTTS:
        def __init__(self, config, device):
            made["config"] = config
            made["device"] = device

    monkeypatch.setattr(xtts_backend, "XTTSWorker", FakeXTTS)
    factory = _default_factory(Config(tts_backend="xtts"))
    worker = factory(0, "cpu")
    assert isinstance(worker, FakeXTTS)
    assert made["device"] == "cpu"


def test_moss_uses_the_onnx_runtime_when_it_is_available(monkeypatch):
    """ONNX is the default: same weights, ~2.5x faster on the CPU."""
    from src import moss_onnx_backend

    class FakeOnnx:
        def __init__(self, config, device):
            self.device = device

    monkeypatch.setattr(moss_onnx_backend, "is_available", lambda cfg: (True, ""))
    monkeypatch.setattr(moss_onnx_backend, "MossOnnxWorker", FakeOnnx)
    worker = _default_factory(Config(tts_backend="moss", moss_runtime="onnx"))(0, "cpu")
    assert isinstance(worker, FakeOnnx)


def test_moss_falls_back_to_pytorch_and_says_so(monkeypatch):
    """A missing ONNX install must not cost the user the engine.

    Unlike an unknown BACKEND — which is silently the WRONG voice and therefore
    fails hard — this substitution is the same model at a different speed, so it
    degrades. It is logged as a warning because a user who wonders why MOSS got
    slow deserves to find the answer in the log rather than guess.
    """
    from src import moss_backend, moss_onnx_backend, ndjson

    said = []
    monkeypatch.setattr(ndjson, "log_once", lambda msg, level="info": said.append((level, msg)))
    monkeypatch.setattr(moss_onnx_backend, "is_available",
                        lambda cfg: (False, "onnxruntime ist nicht installiert"))

    class FakeMoss:
        def __init__(self, config, device):
            self.device = device

    monkeypatch.setattr(moss_backend, "MossWorker", FakeMoss)
    worker = _default_factory(Config(tts_backend="moss", moss_runtime="onnx"))(0, "cpu")
    assert isinstance(worker, FakeMoss)
    assert any(level == "warning" and "onnxruntime" in msg for level, msg in said)


def test_moss_runtime_pytorch_never_touches_onnx(monkeypatch):
    """Choosing the old runtime must not import or probe the new one."""
    from src import moss_backend, moss_onnx_backend

    def explode(cfg):
        raise AssertionError("is_available must not be called for moss_runtime=pytorch")

    monkeypatch.setattr(moss_onnx_backend, "is_available", explode)

    class FakeMoss:
        def __init__(self, config, device):
            self.device = device

    monkeypatch.setattr(moss_backend, "MossWorker", FakeMoss)
    worker = _default_factory(Config(tts_backend="moss", moss_runtime="pytorch"))(0, "cpu")
    assert isinstance(worker, FakeMoss)


def test_float_to_pcm16_known_values():
    wav = np.array([0.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float32)
    pcm = float_to_pcm16(wav)
    samples = np.frombuffer(pcm, dtype="<i2")
    # 2.0/-2.0 clipped to 1.0/-1.0 → 32767 / -32767.
    assert list(samples) == [0, 32767, -32767, 32767, -32767]


@pytest.mark.asyncio
async def test_stream_produces_pcm_and_completes(config):
    engine = make_engine(config)
    await engine.start()
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="Eins. Zwei. Drei.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    chunks = [c async for c in engine.stream(job, params, path)]
    assert len(chunks) >= 1
    assert all(isinstance(c, (bytes, bytearray)) for c in chunks)
    assert sum(len(c) for c in chunks) > 0
    assert job.state == DONE
    assert job.sentences_done == job.sentences_total


@pytest.mark.asyncio
async def test_stream_emits_request_timing_logs(config, monkeypatch):
    # A completed request logs a start line and a done line with generation
    # time, audio length, and the real-time factor (efficiency).
    from src import engine as engine_mod

    logs: list[str] = []
    monkeypatch.setattr(engine_mod.ndjson, "log", lambda msg, level="info": logs.append(msg))

    config.max_chars_per_chunk = 5  # force "Eins." / "Zwei." into 2 chunks
    engine = make_engine(config)
    await engine.start()
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="Eins. Zwei.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    _ = [c async for c in engine.stream(job, params, path)]

    start = next(m for m in logs if m.startswith("tts request start:"))
    done = next(m for m in logs if m.startswith("tts request done:"))
    assert f"job={job.job_id}" in start and "sample=anna_de.wav" in start
    assert "generated=" in done and "audio=" in done and "rtf=" in done
    # Two sentences × 50 ms of fake silence → ~0.10 s of audio reported.
    assert "audio=0.10s" in done
    # One-shot path: one PCM part per sentence, and the first-audio timestamp is
    # present (it is a wall-clock measurement, so only its shape is asserted).
    assert "parts=2" in done
    assert re.search(r"first=\d+\.\d\ds", done)


@pytest.mark.asyncio
async def test_timing_log_reports_first_audio_and_parts_when_streaming(config, monkeypatch):
    # The streaming metric: a token-streaming worker delivers many parts, so
    # `parts` >> chunks. Together with `first` this makes it observable that
    # audio left the engine before the request finished — i.e. a consumer that
    # only starts playing at the end is buffering on its own side.
    from src import engine as engine_mod

    logs: list[str] = []
    monkeypatch.setattr(engine_mod.ndjson, "log", lambda msg, level="info": logs.append(msg))

    config.max_chars_per_chunk = 5  # force "Eins." / "Zwei." into 2 chunks
    engine = make_engine(config, streaming=True)
    await engine.start()
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="Eins. Zwei.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    _ = [c async for c in engine.stream(job, params, path)]

    done = next(m for m in logs if m.startswith("tts request done:"))
    # 2 chunks × FakeStreamWorker.PARTS_PER_CHUNK parts.
    assert "parts=6" in done
    assert re.search(r"first=\d+\.\d\ds", done)


@pytest.mark.asyncio
async def test_timing_log_reports_no_first_audio_for_empty_text(config, monkeypatch):
    # Empty text chunks to nothing → no PCM ever yielded. `first` must say so
    # rather than claiming a bogus 0.00s.
    from src import engine as engine_mod

    logs: list[str] = []
    monkeypatch.setattr(engine_mod.ndjson, "log", lambda msg, level="info": logs.append(msg))

    engine = make_engine(config)
    await engine.start()
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="   ")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    _ = [c async for c in engine.stream(job, params, path)]

    done = next(m for m in logs if m.startswith("tts request done:"))
    assert "first=n/a" in done and "parts=0" in done


@pytest.mark.asyncio
async def test_cancel_before_first_chunk(config):
    engine = make_engine(config)
    await engine.start()
    job = engine._jobs.create()
    job.cancel_event.set()
    params = TtsParams(sample="anna_de.wav", text="Eins. Zwei.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    chunks = [c async for c in engine.stream(job, params, path)]
    assert chunks == []
    assert job.state == CANCELLED


@pytest.mark.asyncio
async def test_queue_full(config):
    config.max_queue = 0
    engine = make_engine(config, workers=1)
    await engine.start()
    engine.admit()  # fills the only slot
    with pytest.raises(QueueFull):
        engine.admit()


@pytest.mark.asyncio
async def test_token_streaming_yields_parts_per_sentence(config):
    # A streaming worker (XTTS-like) emits several PCM parts per sentence,
    # finer-grained than the one-shot path — but job progress still advances
    # per sentence.
    config.max_chars_per_chunk = 5  # force "Eins." / "Zwei." into 2 chunks
    engine = make_engine(config, streaming=True)
    await engine.start()
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="Eins. Zwei.")  # 2 chunks
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    chunks = [c async for c in engine.stream(job, params, path)]
    # 2 chunks × 3 parts each — streaming granularity is finer than chunks.
    assert len(chunks) == 2 * 3
    assert all(isinstance(c, (bytes, bytearray)) and len(c) > 0 for c in chunks)
    assert job.state == DONE
    assert job.sentences_done == job.sentences_total == 2


@pytest.mark.asyncio
async def test_language_forwarded_to_worker(config):
    # The per-request language reaches the worker on both the one-shot and the
    # streaming path (XTTS uses it to pick the target language, no reload).
    for streaming in (False, True):
        engine = make_engine(config, streaming=streaming)
        await engine.start()
        job = engine._jobs.create()
        params = TtsParams(sample="anna_de.wav", text="Hallo.", language="fr")
        path = engine.samples.resolve_path("anna_de.wav")
        engine.admit()

        _ = [c async for c in engine.stream(job, params, path)]
        assert engine._workers[0].languages == ["fr"]


@pytest.mark.asyncio
async def test_streaming_cancel_between_parts(config):
    engine = make_engine(config, streaming=True)
    await engine.start()
    job = engine._jobs.create()
    job.cancel_event.set()  # cancelled before the first part
    params = TtsParams(sample="anna_de.wav", text="Eins. Zwei.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    chunks = [c async for c in engine.stream(job, params, path)]
    assert chunks == []
    assert job.state == CANCELLED


@pytest.mark.asyncio
async def test_streaming_inference_error_rebuilds_worker(config):
    engine = make_engine(config, fail=True, streaming=True)
    await engine.start()
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="Hallo.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    with pytest.raises(InferenceError):
        async for _ in engine.stream(job, params, path):
            pass
    assert job.state == ERROR
    assert engine.queue_depth == 0
    assert engine._free.qsize() == 1


@pytest.mark.asyncio
async def test_inference_error_rebuilds_worker(config):
    engine = make_engine(config, fail=True)
    await engine.start()
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="Hallo.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    with pytest.raises(InferenceError):
        async for _ in engine.stream(job, params, path):
            pass
    assert job.state == ERROR
    # A healthy worker is back in the pool and pending was released.
    assert engine.queue_depth == 0
    assert engine._free.qsize() == 1


def test_default_factory_selects_moss(monkeypatch):
    from src import moss_backend

    class FakeMoss:
        supports_streaming = True

        def __init__(self, config, device):
            self.config, self.device = config, device

    monkeypatch.setattr(moss_backend, "MossWorker", FakeMoss)
    factory = _default_factory(Config(tts_backend="moss"))
    assert isinstance(factory(0, "cpu"), FakeMoss)


def test_health_reports_the_device_the_workers_really_use(config):
    """A backend may override the engine's choice (MOSS pins itself to the CPU).

    Until the engine read this back, `ready` and `/health` announced "cuda"
    while the model ran on the CPU — reported live from a real server log.
    """
    class CpuPinnedWorker:
        supports_streaming = False
        sample_rate = 24000
        device = "cpu"          # resolved elsewhere than requested

        def __init__(self, worker_id, device):
            pass

        def self_test(self):
            return True

    config.tts_backend = "moss"
    detection = Detection(backend="cuda", device="cuda", torch_index_url="x", detail="test")
    engine = Engine(
        config,
        detection,
        JobRegistry(),
        worker_factory=lambda i, d: CpuPinnedWorker(i, d),
    )
    asyncio.run(engine.start())

    assert engine.health()["device"] == "cpu", "must report where the model runs"
    assert engine.health()["backend"] == "cuda", "the machine still has that GPU"


@pytest.mark.parametrize("backend", ["chatterbox", "xttts", "", "Moss", "xtts-v2"])
def test_unknown_backend_fails_loudly(backend):
    """F5 is the default AND the last branch, so anything unrecognised used to
    become F5 in silence — wrong voice, no error, and `/health` still reporting
    the name that was asked for. The realistic source is a typo in the
    documented `F5W_TTS_BACKEND`, or an id a plugin stored before a rename.
    """
    with pytest.raises(ValueError) as err:
        _default_factory(Config(tts_backend=backend))
    message = str(err.value)
    assert backend or "''" in message, "the offending value must appear"
    for known in KNOWN_BACKENDS:
        assert known in message, "the message must list what IS valid"


@pytest.mark.parametrize("backend", ["f5", "xtts", "moss"])
def test_every_known_backend_still_resolves(backend):
    """The guard must not lock out a backend that genuinely exists — and this
    list is what engines.json publishes to the plugin."""
    assert _default_factory(Config(tts_backend=backend)) is not None


def test_engines_json_matches_the_backends_this_build_knows():
    """`engines.json` (repo root) is what the Echokraut plugin puts in its
    dropdown, and `KNOWN_BACKENDS` is what this wrapper will actually start.

    Drift either way is a user-visible bug with no other alarm: an id only in
    the file is selectable and then refused at startup, and an id only in the
    code is invisible to everyone using the plugin. The file is published, not
    imported, so nothing else would ever catch this.
    """
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent.parent
    engines_file = repo_root / "engines.json"
    if not engines_file.is_file():
        pytest.skip("engines.json is only present in a full checkout")

    listed = {e["id"] for e in json.loads(engines_file.read_text(encoding="utf-8"))["engines"]}
    assert listed == set(KNOWN_BACKENDS), (
        f"engines.json lists {sorted(listed)}, the engine knows {sorted(KNOWN_BACKENDS)}"
    )


@pytest.mark.asyncio
async def test_backend_declared_chunk_limit_overrides_the_config(config, monkeypatch):
    # Qwen declares its own limit: a long line stays ONE chunk (one sampling run),
    # otherwise its halves come out in different voices.
    from src import engine as engine_mod

    logs: list[str] = []
    monkeypatch.setattr(engine_mod.ndjson, "log", lambda msg, level="info": logs.append(msg))

    config.max_chars_per_chunk = 5  # would split "Eins." / "Zwei."
    engine = make_engine(config, streaming=True)
    await engine.start()
    engine._workers[0].max_chars_per_chunk = 1000
    job = engine._jobs.create()
    params = TtsParams(sample="anna_de.wav", text="Eins. Zwei.")
    path = engine.samples.resolve_path("anna_de.wav")
    engine.admit()

    _ = [c async for c in engine.stream(job, params, path)]

    start = next(m for m in logs if m.startswith("tts request start:"))
    assert "chunks=1" in start


# ---------------------------------------------------------------------------
# A cancel must not hand the worker back while its executor call still runs.
# Up to 0.0.1.8 a client disconnect cancelled the stream inside
# run_in_executor; the worker went back to the pool, the next request ran on
# the SAME model at the same time and coqui's shared prefix state made CUDA
# die with "Indexing.cu: srcIndex < srcSelectDimSize".


class _OverlapProbe:
    """Counts how many calls run on one worker at the same time."""

    def __init__(self):
        import threading

        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def step(self, seconds: float = 0.3):
        import time

        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(seconds)
        with self.lock:
            self.active -= 1


def _probe_engine(config, probe, streaming):
    class ProbeWorker(FakeWorker):
        supports_streaming = streaming

        def infer(self, *args, **kwargs):
            probe.step()
            return np.zeros(480, dtype=np.float32)

        def infer_stream(self, *args, **kwargs):
            for _ in range(3):
                probe.step()
                yield np.zeros(480, dtype=np.float32)

    det = Detection(backend="cpu", device="cpu", torch_index_url="", max_workers_hint=1)
    return Engine(
        config, det, JobRegistry(),
        worker_factory=lambda i, d: ProbeWorker(),
        asr=lambda a, s, l: "x", on_fatal=lambda: None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_cancel_mid_inference_never_overlaps_the_next_request(config, streaming):
    probe = _OverlapProbe()
    engine = _probe_engine(config, probe, streaming)
    await engine.start()
    path = engine.samples.resolve_path("anna_de.wav")

    async def consume(text):
        job = engine._jobs.create()
        engine.admit()
        async for _ in engine.stream(job, TtsParams(sample="anna_de.wav", text=text), path):
            pass

    first = asyncio.create_task(consume("Ein langer Satz."))
    await asyncio.sleep(0.1)  # inside the executor call
    first.cancel()  # client disconnect
    with pytest.raises(asyncio.CancelledError):
        await first
    # The cancel only returned once the call had ended: nothing runs any more.
    assert probe.active == 0
    await consume("Kurz.")  # the only worker again

    assert probe.max_active == 1
    assert engine._free.qsize() == 1  # worker back in the pool exactly once


@pytest.mark.asyncio
async def test_run_to_completion_returns_result_and_raises_errors():
    from src.engine import _run_to_completion

    loop = asyncio.get_running_loop()
    assert await _run_to_completion(loop, lambda a, b: a + b, 2, 3) == 5

    def boom():
        raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        await _run_to_completion(loop, boom)


@pytest.mark.asyncio
async def test_run_to_completion_survives_repeated_cancels():
    import threading

    from src.engine import _run_to_completion

    loop = asyncio.get_running_loop()
    release = threading.Event()
    finished = threading.Event()

    def blocking():
        release.wait(5)
        finished.set()

    task = asyncio.create_task(_run_to_completion(loop, blocking))
    await asyncio.sleep(0.05)
    task.cancel()
    await asyncio.sleep(0.05)
    task.cancel()  # a second cancel must not cut the wait short either
    await asyncio.sleep(0.05)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


# ---------------------------------------------------------------------------
# OmniVoice: factory, health field, one chunk per line, transcript pre-check.


def test_default_factory_builds_the_omnivoice_worker(monkeypatch):
    import sys
    import types

    made = {}

    class FakeOmniVoice:
        def __init__(self, config, device):
            made["steps"] = config.omnivoice_steps
            made["device"] = device

    fake = types.ModuleType("src.omnivoice_backend")
    fake.OmniVoiceWorker = FakeOmniVoice
    monkeypatch.setitem(sys.modules, "src.omnivoice_backend", fake)
    worker = _default_factory(Config(tts_backend="omnivoice", omnivoice_steps=8))(0, "cuda")
    assert isinstance(worker, FakeOmniVoice)
    assert made == {"steps": 8, "device": "cuda"}


def test_health_reports_omnivoice_steps_for_omnivoice_only():
    assert _engine_on(Config(tts_backend="omnivoice", omnivoice_steps=8), "cuda").health()["omnivoice_steps"] == 8
    assert _engine_on(Config(tts_backend="omnivoice"), "cuda").health()["omnivoice_steps"] == 16
    for backend in ("qwen-1.7b", "f5", "xtts"):
        assert "omnivoice_steps" not in _engine_on(Config(tts_backend=backend), "cuda").health()


class _TextRecordingWorker(FakeWorker):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.texts: list[str] = []

    def infer(self, ref_file, ref_text, gen_text, nfe_step, speed, language=None):
        self.texts.append(gen_text)
        return super().infer(ref_file, ref_text, gen_text, nfe_step, speed, language)


class _OmniLikeWorker(_TextRecordingWorker):
    requires_ref_text = True
    max_chars_per_chunk = 1000


def _counting_engine(config, worker_cls, transcript="fake reference transcript"):
    built = []

    class Worker(worker_cls):
        def transcribe(self, audio_path):
            return transcript

    def factory(i, d):
        worker = Worker()
        built.append(worker)
        return worker

    engine = Engine(
        config, cpu_detection(), JobRegistry(),
        worker_factory=factory, asr=lambda a, s, l: "x", on_fatal=lambda: None,
    )
    return engine, built


async def _run(engine, params):
    job = engine._jobs.create()
    engine.admit()
    _ = [c async for c in engine.stream(job, params, engine.samples.resolve_path("anna_de.wav"))]
    return job


LONG_SENTENCE = "Das ist ein ganz gewöhnlicher Satz aus einer langen Quest-Zeile. "


@pytest.mark.asyncio
async def test_a_900_character_line_is_one_chunk_under_a_1000_character_limit(config):
    text = (LONG_SENTENCE * 14)[:899].rstrip() + "."
    assert len(text) == 900
    engine, built = _counting_engine(config, _OmniLikeWorker)
    await engine.start()

    job = await _run(engine, TtsParams(sample="anna_de.wav", text=text, ref_text="Hallo."))

    assert built[0].texts == [text]
    assert job.sentences_total == 1
    assert job.state == DONE


@pytest.mark.asyncio
async def test_without_a_declared_limit_the_same_line_is_split(config):
    text = (LONG_SENTENCE * 14).strip()
    engine, built = _counting_engine(config, _TextRecordingWorker)
    await engine.start()

    await _run(engine, TtsParams(sample="anna_de.wav", text=text))

    assert len(built[0].texts) > 1
    assert all(len(t) <= config.max_chars_per_chunk for t in built[0].texts)


@pytest.mark.asyncio
@pytest.mark.parametrize("asr_on, transcript", [(False, "unused"), (True, "   ")])
async def test_missing_transcript_is_refused_before_a_worker_is_taken(config, asr_on, transcript):
    config.asr_for_missing_ref_text = asr_on
    engine, built = _counting_engine(config, _OmniLikeWorker, transcript=transcript)
    await engine.start()
    job = engine._jobs.create()
    engine.admit()

    with pytest.raises(MissingRefText) as err:
        async for _ in engine.stream(job, TtsParams(sample="anna_de.wav", text="Hallo."), engine.samples.resolve_path("anna_de.wav")):
            pass

    assert err.value.args[0].key == "omnivoice.no_ref_text"
    assert len(built) == 1, "no worker rebuild for a missing transcript"
    assert built[0].infer_calls == 0
    assert job.state == ERROR
    assert engine._pending == 0
    assert engine._free.qsize() == 1


@pytest.mark.asyncio
async def test_a_resolved_transcript_reaches_the_worker(config):
    config.asr_for_missing_ref_text = True
    engine, built = _counting_engine(config, _OmniLikeWorker, transcript="Das ist meine Stimme.")
    await engine.start()

    job = await _run(engine, TtsParams(sample="anna_de.wav", text="Hallo."))

    assert built[0].refs[0][1] == "Das ist meine Stimme."
    assert job.state == DONE


@pytest.mark.asyncio
async def test_workers_without_the_flag_still_run_without_a_transcript(config):
    config.asr_for_missing_ref_text = False
    engine, built = _counting_engine(config, _TextRecordingWorker)
    await engine.start()

    job = await _run(engine, TtsParams(sample="anna_de.wav", text="Hallo."))

    assert built[0].refs == [(str(engine.samples.resolve_path("anna_de.wav")), "")]
    assert job.state == DONE


async def test_start_adapts_torch_before_the_first_worker_is_built(monkeypatch):
    """AMD's Windows torch has no torch.distributed; F5's import chain needs ReduceOp."""
    from torch_fakes import install_torch

    torch = install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    seen = []

    def factory(index, device):
        seen.append(hasattr(torch.distributed, "ReduceOp"))
        return FakeWorker()

    engine = Engine(Config(), cpu_detection(), JobRegistry(), worker_factory=factory)
    await engine.start()

    assert seen == [True]


def _rocm_win_detection() -> Detection:
    return Detection(backend="rocm_win", device="cuda", torch_index_url="x", max_workers_hint=1)


async def test_start_on_rocm_win_applies_rocm_conv_before_the_first_worker(monkeypatch):
    from torch_fakes import add_cudnn, install_torch

    torch = install_torch(monkeypatch, "2.9.1+rocm7.2.1", distributed=False)
    add_cudnn(torch)
    seen = []

    def factory(index, device):
        seen.append(torch.backends.cudnn.enabled)
        return FakeWorker()

    engine = Engine(Config(rocm_conv="native"), _rocm_win_detection(), JobRegistry(), worker_factory=factory)
    await engine.start()

    assert seen == [False]
    assert engine.health()["rocm_conv"] == "native"


def test_health_on_rocm_win_reports_the_aotriton_setting(monkeypatch):
    monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    engine = Engine(Config(), _rocm_win_detection(), JobRegistry(), worker_factory=lambda i, d: FakeWorker())
    assert engine.health()["rocm_aotriton"] == "1"
    monkeypatch.delenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL")
    assert engine.health()["rocm_aotriton"] == ""


def test_health_off_rocm_win_has_no_rocm_fields(monkeypatch):
    monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    health = _engine_on(Config(), "cuda").health()
    assert "rocm_aotriton" not in health and "rocm_conv" not in health


async def test_start_on_rocm_win_refuses_an_unknown_rocm_conv():
    built = []
    engine = Engine(Config(rocm_conv="fast"), _rocm_win_detection(), JobRegistry(),
                    worker_factory=lambda i, d: built.append(i) or FakeWorker())
    with pytest.raises(RuntimeError, match="'fast'"):
        await engine.start()
    assert built == []


async def test_start_elsewhere_leaves_convolutions_alone(monkeypatch):
    from torch_fakes import add_cudnn, install_torch

    torch = install_torch(monkeypatch, "2.7.0", distributed=True)
    add_cudnn(torch)
    engine = _engine_on(Config(rocm_conv="native"), "cuda")
    await engine.start()

    assert torch.backends.cudnn.enabled is True
    assert "rocm_conv" not in engine.health()
