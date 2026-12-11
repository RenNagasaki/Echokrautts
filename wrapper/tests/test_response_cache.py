"""Response cache: disk entries, expiry, sweep, sharing a running generation,
refcounted cancel, the restart-proof key and the HTTP contract."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import threading
from dataclasses import fields
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_engine
from src import i18n, ndjson
from src import response_cache as rc
from src.config import Config, resolve_response_cache_dir, response_cache_reason
from src.jobs import CANCELLED, DONE, ERROR, JobRegistry
from src.response_cache import BYPASS, HIT, MISS, OFF, SHARED, ResponseCache
from src.server import create_app

T0 = 1_800_000_000.0
DAY = 86400.0
MINUTE = 60.0


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> float:
        return self.now


class FakeRun:
    """Engine-like source: yields what the test feeds, honours the job's cancel
    token between parts exactly like ``Engine.stream`` does."""

    def __init__(self, jobs: JobRegistry, job) -> None:
        self.jobs, self.job = jobs, job
        self.queue: asyncio.Queue = asyncio.Queue()
        self.started = 0

    async def stream(self):
        self.started += 1
        while True:
            item = await self.queue.get()
            if self.job.cancelled:
                self.jobs.finish(self.job, CANCELLED)
                return
            if item is None:
                self.jobs.finish(self.job, DONE)
                return
            if isinstance(item, Exception):
                self.jobs.finish(self.job, ERROR, str(item))
                raise item
            yield item

    def feed(self, *items) -> None:
        for item in items:
            self.queue.put_nowait(item)


async def _settle() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


async def _flush(cache: ResponseCache) -> None:
    """Wait until every disk job queued so far has run and reported back."""
    await asyncio.wrap_future(cache._executor().submit(lambda: None))
    await _settle()


def _gate(cache: ResponseCache) -> threading.Event:
    """Hold the disk thread until the returned event is set."""
    gate = threading.Event()
    cache._executor().submit(gate.wait)
    return gate


def _new(cache, jobs, key="k", no_cache=False):
    job = jobs.create()
    run = FakeRun(jobs, job)
    gen, how = cache.start(key, job, run.stream(), no_cache=no_cache)
    return gen, how, run


async def _drain(cache, gen, client, out: list) -> None:
    async for pcm in cache.subscribe(gen, client):
        out.append(pcm)


def _client(cache, jobs, gen):
    job = jobs.create()
    cache.attach(gen)
    return job


async def _finish(cache, jobs, pcm: bytes, key="k", no_cache=False):
    gen, how, run = _new(cache, jobs, key, no_cache)
    run.feed(pcm, None)
    await _drain(cache, gen, _client(cache, jobs, gen), [])
    return gen, how


def _pcm_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.pcm")) if root.exists() else []


def _set_mtime(path: Path, when: float) -> None:
    ns = int(when * 1e9)
    os.utime(path, ns=(ns, ns))


def _events(capsys) -> list[dict]:
    out = []
    for line in capsys.readouterr().out.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _cache_warnings(events: list[dict]) -> list[str]:
    return [
        e["message"] for e in events
        if e.get("event") == "log" and e.get("level") == "warning" and "response cache" in e["message"]
    ]


@pytest.fixture(autouse=True)
def _fresh_log_once():
    ndjson.reset_log_once()
    yield
    ndjson.reset_log_once()


@pytest.fixture
def jobs():
    return JobRegistry()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "root" / "f5" / "1-0123456789abcdef"


@pytest.fixture
async def make_cache(jobs, clock, folder):
    made = []

    def make(minutes=5, stale_days=0.0):
        cache = ResponseCache(minutes, folder, jobs, clock=clock, stale_days=stale_days)
        made.append(cache)
        return cache

    yield make
    for cache in made:
        await cache.aclose()


@pytest.fixture
def cache(make_cache):
    return make_cache()


# ------------------------------------------------------- finished entries
async def test_finished_run_is_a_hit_from_disk_with_the_same_pcm(cache, jobs, folder):
    assert await cache.lookup("k") == (None, MISS)
    gen, how, run = _new(cache, jobs)
    assert how == MISS
    first = []
    task = asyncio.create_task(_drain(cache, gen, _client(cache, jobs, gen), first))
    run.feed(b"ab", b"cd", None)
    await task
    await _flush(cache)
    assert cache._pending == {}
    [path] = _pcm_files(folder)
    assert path.read_bytes() == b"abcd"
    assert path.parent.name == path.stem[:2]
    again, how = await cache.lookup("k")
    assert how == HIT and again is not gen
    second = []
    client = _client(cache, jobs, again)
    await _drain(cache, again, client, second)
    assert b"".join(second) == b"abcd"
    assert client.state == DONE
    assert run.started == 1


async def test_entry_mtime_comes_from_the_clock(cache, jobs, folder):
    await _finish(cache, jobs, b"xx")
    await _flush(cache)
    [path] = _pcm_files(folder)
    assert path.stat().st_mtime == pytest.approx(T0)


async def test_four_minutes_is_served_five_minutes_one_second_is_not(cache, jobs, clock, folder):
    await _finish(cache, jobs, b"xx")
    await _flush(cache)
    clock.now = T0 + 4 * MINUTE
    assert (await cache.lookup("k"))[1] == HIT
    clock.now = T0 + 5 * MINUTE + 1
    assert await cache.lookup("k") == (None, MISS)
    assert _pcm_files(folder) == []
    assert cache.snapshot()["entries"] == 0


async def test_sweep_deletes_an_expired_entry_and_keeps_a_fresh_one(cache, jobs, clock, folder):
    await _finish(cache, jobs, b"old!", key="old")
    await _flush(cache)
    clock.now = T0 + 2 * MINUTE
    await _finish(cache, jobs, b"new!", key="new")
    await _flush(cache)
    assert cache.snapshot()["entries"] == 2
    clock.now = T0 + 5 * MINUTE + 1
    await cache.sweep()
    assert [p.read_bytes() for p in _pcm_files(folder)] == [b"new!"]
    assert cache.snapshot()["entries"] == 1
    assert cache.snapshot()["mb"] == round(4 / 1024 / 1024, 2)


async def test_forever_keeps_a_ten_year_old_entry(make_cache, jobs, clock):
    cache = make_cache(minutes=-1)
    await _finish(cache, jobs, b"abcd")
    await _flush(cache)
    clock.now = T0 + 3650 * DAY
    await cache.sweep()
    gen, how = await cache.lookup("k")
    assert how == HIT and b"".join(gen.parts) == b"abcd"


async def test_odd_sized_file_is_a_miss_and_removed(cache, folder):
    h = rc.entry_hash("k")
    path = folder / h[:2] / f"{h}.pcm"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"abc")
    _set_mtime(path, T0)
    assert await cache.lookup("k") == (None, MISS)
    assert not path.exists()


async def test_large_hit_is_split_into_parts(cache, jobs):
    data = b"\x01\x02" * rc.HIT_PART_BYTES
    await _finish(cache, jobs, data)
    await _flush(cache)
    gen, how = await cache.lookup("k")
    assert how == HIT
    assert [len(p) for p in gen.parts] == [rc.HIT_PART_BYTES, rc.HIT_PART_BYTES]
    assert b"".join(gen.parts) == data


async def test_startup_sweep_counts_what_is_already_on_disk(make_cache, jobs):
    first = make_cache()
    await _finish(first, jobs, b"aaaa", key="a")
    await _finish(first, jobs, b"bb", key="b")
    await _flush(first)
    second = make_cache()
    assert second.snapshot()["entries"] == 0
    await second.sweep(startup=True)
    assert second.snapshot()["entries"] == 2
    assert second.snapshot()["mb"] == round(6 / 1024 / 1024, 2)


async def test_write_during_the_startup_count_is_not_counted_twice(make_cache, jobs):
    first = make_cache()
    await _finish(first, jobs, b"aaaa", key="a")
    await _flush(first)
    second = make_cache()
    gate = _gate(second)
    sweep = asyncio.create_task(second.sweep(startup=True))
    await _settle()
    await _finish(second, jobs, b"cccc", key="a")
    gate.set()
    await sweep
    await _flush(second)
    assert second.snapshot()["entries"] == 1


# -------------------------------------------------------------- the sweep
async def test_sweep_removes_old_part_files_and_leaves_foreign_files(cache, jobs, folder):
    await _finish(cache, jobs, b"xx")
    await _flush(cache)
    [entry] = _pcm_files(folder)
    shard = entry.parent
    old_part, new_part = shard / "tmp1.part", shard / "tmp2.part"
    notes, stray = shard / "notes.txt", folder / "stray.bin"
    other = folder.parent / "not-a-cache-folder"
    other.mkdir()
    for path in (old_part, new_part, notes, stray, other / "x.pcm"):
        path.write_bytes(b"..")
        _set_mtime(path, T0 - 2 * 3600)
    _set_mtime(new_part, T0 - 30 * MINUTE)
    await cache.sweep()
    assert not old_part.exists()
    assert new_part.exists() and notes.exists() and stray.exists() and (other / "x.pcm").exists()
    assert entry.exists()


async def test_sweep_touches_the_marker_of_the_current_folder(cache, clock, folder):
    clock.now = T0 + 7 * DAY
    await cache.sweep()
    assert (folder / rc.MARKER).stat().st_mtime == pytest.approx(T0 + 7 * DAY)


def _old_folder(engine_dir: Path, name: str, age: float) -> Path:
    old = engine_dir / name
    (old / "ab").mkdir(parents=True)
    entry = old / "ab" / ("ab" + "0" * 62 + ".pcm")
    entry.write_bytes(b"xx")
    _set_mtime(entry, T0 - age)
    (old / rc.MARKER).touch()
    _set_mtime(old / rc.MARKER, T0 - age)
    return old


async def test_forever_deletes_an_old_settings_folder_unused_longer_than_stale_days(make_cache, folder):
    cache = make_cache(minutes=-1, stale_days=30)
    gone = _old_folder(folder.parent, "1-aaaaaaaaaaaaaaaa", 30 * DAY + 1)
    kept = _old_folder(folder.parent, "1-bbbbbbbbbbbbbbbb", 29 * DAY)
    await cache.sweep()
    assert not gone.exists()
    assert _pcm_files(kept) and (kept / rc.MARKER).exists()


async def test_forever_without_stale_days_keeps_every_old_folder(make_cache, folder):
    cache = make_cache(minutes=-1, stale_days=0)
    old = _old_folder(folder.parent, "1-aaaaaaaaaaaaaaaa", 400 * DAY)
    await cache.sweep()
    assert _pcm_files(old)


async def test_stale_days_override_applies(make_cache, folder):
    cache = make_cache(minutes=-1, stale_days=5)
    gone = _old_folder(folder.parent, "2-aaaaaaaaaaaaaaaa", 5 * DAY + 1)
    kept = _old_folder(folder.parent, "1-bbbbbbbbbbbbbbbb", 4 * DAY)
    await cache.sweep()
    assert not gone.exists() and kept.exists()


async def test_old_folder_without_marker_ages_by_its_newest_file(make_cache, folder):
    cache = make_cache(minutes=-1, stale_days=30)
    old = _old_folder(folder.parent, "1-aaaaaaaaaaaaaaaa", 31 * DAY)
    (old / rc.MARKER).unlink()
    fresh = old / "ab" / ("ab" + "1" * 62 + ".pcm")
    fresh.write_bytes(b"yy")
    _set_mtime(fresh, T0 - DAY)
    await cache.sweep()
    assert len(_pcm_files(old)) == 2


async def test_old_folder_keeps_files_outside_the_layout(make_cache, folder):
    cache = make_cache(minutes=-1, stale_days=30)
    old = _old_folder(folder.parent, "1-aaaaaaaaaaaaaaaa", 40 * DAY)
    (old / "readme.txt").write_text("mine")
    await cache.sweep()
    assert _pcm_files(old) == [] and (old / "readme.txt").read_text() == "mine"


async def test_with_a_window_old_folders_expire_file_by_file(cache, folder):
    old = _old_folder(folder.parent, "1-aaaaaaaaaaaaaaaa", 6 * MINUTE)
    young = _old_folder(folder.parent, "1-bbbbbbbbbbbbbbbb", 1 * MINUTE)
    await cache.sweep()
    assert not old.exists()
    assert _pcm_files(young)


def test_stale_days_auto_depends_on_the_parent_pid():
    assert rc.stale_days(Config(parent_pid=4242)) == 30
    assert rc.stale_days(Config(parent_pid=None)) == 0
    assert rc.stale_days(Config(parent_pid=4242, response_cache_stale_days=5)) == 5
    assert rc.stale_days(Config(parent_pid=4242, response_cache_stale_days=0)) == 0


# ---------------------------------------------------- sharing and cancel
async def test_late_client_gets_the_buffer_then_live(cache, jobs):
    gen, _, run = _new(cache, jobs)
    early = []
    t1 = asyncio.create_task(_drain(cache, gen, _client(cache, jobs, gen), early))
    run.feed(b"1", b"2")
    await _settle()
    joined, how = await cache.lookup("k")
    assert how == SHARED and joined is gen
    late = []
    t2 = asyncio.create_task(_drain(cache, gen, _client(cache, jobs, gen), late))
    await _settle()
    assert late == [b"1", b"2"]  # the buffer, before anything new arrived
    run.feed(b"3", None)
    await asyncio.gather(t1, t2)
    assert early == late == [b"1", b"2", b"3"]
    assert run.started == 1


async def test_cancel_one_of_two_keeps_the_generation(cache, jobs):
    gen, _, run = _new(cache, jobs)
    a, b = _client(cache, jobs, gen), _client(cache, jobs, gen)
    out_a, out_b = [], []
    ta = asyncio.create_task(_drain(cache, gen, a, out_a))
    tb = asyncio.create_task(_drain(cache, gen, b, out_b))
    run.feed(b"12")
    await _settle()
    jobs.cancel(a.job_id)
    await ta
    assert a.state == CANCELLED
    assert not gen.job.cancelled  # B still listens
    run.feed(b"34", None)
    await tb
    assert out_b == [b"12", b"34"] and b.state == DONE
    assert (await cache.lookup("k"))[1] == HIT  # complete clip, stored


async def test_cancel_of_all_clients_stops_and_stores_nothing(cache, jobs, folder):
    gen, _, run = _new(cache, jobs)
    a, b = _client(cache, jobs, gen), _client(cache, jobs, gen)
    ta = asyncio.create_task(_drain(cache, gen, a, []))
    tb = asyncio.create_task(_drain(cache, gen, b, []))
    run.feed(b"12")
    await _settle()
    jobs.cancel(a.job_id)
    jobs.cancel(b.job_id)
    await asyncio.gather(ta, tb)
    assert gen.job.cancelled
    run.feed(b"34")  # the engine reaches its next cancel check
    await gen.task
    await _flush(cache)
    assert gen.job.state == CANCELLED
    assert await cache.lookup("k") == (None, MISS)
    assert _pcm_files(folder) == []
    assert cache.snapshot()["running"] == 0


async def test_disconnect_detaches_like_a_cancel(cache, jobs):
    gen, _, run = _new(cache, jobs)
    client = _client(cache, jobs, gen)
    stream = cache.subscribe(gen, client)
    run.feed(b"12")
    assert await stream.__anext__() == b"12"
    await stream.aclose()  # what StreamingResponse does on a dropped connection
    assert gen.subscribers == 0 and gen.job.cancelled


async def test_no_joining_a_run_that_is_being_cancelled(cache, jobs):
    gen, _, _ = _new(cache, jobs)
    client = _client(cache, jobs, gen)
    cache.detach(gen)  # last client gone, engine not at its check yet
    assert gen.job.cancelled and client
    assert await cache.lookup("k") == (None, MISS)


async def test_failed_run_reaches_every_client_and_is_not_stored(cache, jobs, folder):
    gen, _, run = _new(cache, jobs)
    a = _client(cache, jobs, gen)
    run.feed(b"12", RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await _drain(cache, gen, a, [])
    await _flush(cache)
    assert a.state == ERROR
    assert await cache.lookup("k") == (None, MISS)
    assert _pcm_files(folder) == []


async def test_no_cache_replaces_the_entry(cache, jobs, folder):
    await _finish(cache, jobs, b"old!")
    await _flush(cache)
    new, how, run2 = _new(cache, jobs, no_cache=True)
    assert how == BYPASS
    assert (await cache.lookup("k"))[1] == SHARED  # the running new one, not the old entry
    run2.feed(b"new!", None)
    await _drain(cache, new, _client(cache, jobs, new), [])
    await _flush(cache)
    hit, how = await cache.lookup("k")
    assert how == HIT and b"".join(hit.parts) == b"new!"
    assert [p.read_bytes() for p in _pcm_files(folder)] == [b"new!"]


async def test_superseded_run_finishes_but_is_not_stored(cache, jobs, folder):
    old, _, run = _new(cache, jobs)
    out = []
    t = asyncio.create_task(_drain(cache, old, _client(cache, jobs, old), out))
    new, _, run2 = _new(cache, jobs, no_cache=True)
    run.feed(b"old!", None)
    await t
    assert out == [b"old!"]  # its client still got the whole clip
    run2.feed(b"new!", None)
    await _drain(cache, new, _client(cache, jobs, new), [])
    await _flush(cache)
    assert [p.read_bytes() for p in _pcm_files(folder)] == [b"new!"]


async def test_bypass_while_the_older_write_is_held_ends_with_the_bypass_bytes(cache, jobs, folder):
    gate = _gate(cache)
    await _finish(cache, jobs, b"old!")
    assert (await cache.lookup("k"))[1] == HIT  # pending, the disk is held
    new, _, run2 = _new(cache, jobs, no_cache=True)
    assert (await cache.lookup("k"))[1] == SHARED
    run2.feed(b"new!", None)
    await _drain(cache, new, _client(cache, jobs, new), [])
    pending, how = await cache.lookup("k")
    assert how == HIT and pending is new
    gate.set()
    await _flush(cache)
    assert [p.read_bytes() for p in _pcm_files(folder)] == [b"new!"]
    assert cache._pending == {} and cache._seq == {}


async def test_failed_write_of_the_older_run_keeps_the_newer_pending(cache, jobs, monkeypatch):
    def refuse(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(rc.os, "replace", refuse)
    first_gate = _gate(cache)
    await _finish(cache, jobs, b"old!")
    reached = threading.Event()
    second_gate = threading.Event()
    cache._executor().submit(lambda: (reached.set(), second_gate.wait()))
    new, _ = await _finish(cache, jobs, b"new!", no_cache=True)
    first_gate.set()
    await asyncio.to_thread(reached.wait)
    await _settle()
    assert cache._pending[rc.entry_hash("k")] is new
    hit, how = await cache.lookup("k")
    assert how == HIT and hit is new
    second_gate.set()
    await _flush(cache)
    assert cache._pending == {}


async def test_sequence_map_is_empty_after_miss_hit_and_bypass(cache, jobs):
    await _finish(cache, jobs, b"aa")
    await _flush(cache)
    assert (await cache.lookup("k"))[1] == HIT
    await _finish(cache, jobs, b"bb", no_cache=True)
    await _flush(cache)
    assert cache._seq == {} and cache._pending == {} and cache._running == {}


async def test_zero_minutes_disables_sharing_and_storing(make_cache, jobs, folder):
    cache = make_cache(minutes=0)
    assert await cache.lookup("k") == (None, OFF)
    gen, how, run = _new(cache, jobs)
    assert how == OFF
    assert await cache.lookup("k") == (None, OFF)
    run.feed(b"12", None)
    await _drain(cache, gen, _client(cache, jobs, gen), [])
    assert cache.snapshot()["enabled"] is False
    assert cache.snapshot()["entries"] == 0
    assert cache._pool is None
    assert not folder.parent.parent.exists()


async def test_vanished_file_between_stat_and_read_is_a_miss(cache, jobs, folder, monkeypatch):
    await _finish(cache, jobs, b"abcd")
    await _flush(cache)
    [path] = _pcm_files(folder)

    def vanish(self):
        path.unlink()
        raise FileNotFoundError(str(self))

    monkeypatch.setattr(rc.Path, "read_bytes", vanish)
    assert await cache.lookup("k") == (None, MISS)
    assert cache.snapshot()["entries"] == 0


# ----------------------------------------------------- fingerprint folder
def test_cache_folder_layout(config):
    folder = rc.cache_folder(config)
    assert folder.parent == config.response_cache_path / config.tts_backend
    assert rc.FOLDER_RE.match(folder.name) and folder.name.startswith(f"{rc.CACHE_FORMAT}-")


# Fields reviewed as shaping the sound. A new Config field must land here or
# in OPERATIONAL_FIELDS; otherwise the guard below fails.
FINGERPRINTED_REVIEWED = (
    "python_version", "torch_version", "torchaudio_version", "transformers_constraint",
    "datasets_constraint", "moss_model", "moss_audio_tokenizer", "moss_device",
    "moss_max_new_frames", "moss_stream", "moss_runtime", "moss_onnx_threads",
    "moss_onnx_install", "moss_install", "tts_backend", "languages", "gpu_backend",
    "rocm_windows", "rocm_conv", "max_chars_per_chunk", "stream_chunk_size", "xtts_fp16",
    "asr_for_missing_ref_text", "qwen_models", "qwen_non_streaming_mode", "qwen_temperature",
    "qwen_chunk_size", "pocket_repo", "pocket_revision", "pocket_layers", "pocket_languages",
    "pocket_decode_steps", "pocket_threads", "pocket_install", "qwen_install",
    "omnivoice_model", "omnivoice_steps", "omnivoice_dtype", "omnivoice_install",
)


def test_every_config_field_is_reviewed_for_the_fingerprint():
    names = {f.name for f in fields(Config)}
    unreviewed = names - rc.OPERATIONAL_FIELDS - set(FINGERPRINTED_REVIEWED)
    assert unreviewed == set(), f"classify in OPERATIONAL_FIELDS or FINGERPRINTED_REVIEWED: {unreviewed}"
    assert rc.OPERATIONAL_FIELDS <= names
    assert not rc.OPERATIONAL_FIELDS & set(FINGERPRINTED_REVIEWED)


@pytest.mark.parametrize("name, value", [("omnivoice_steps", 32), ("qwen_temperature", 0.7)])
def test_fingerprint_changes_with_sound_settings(config, name, value):
    before = rc.cache_folder(config)
    setattr(config, name, value)
    assert rc.cache_folder(config) != before


@pytest.mark.parametrize(
    "name, value", [("port", 9999), ("max_workers", 4), ("rate_limit_per_hour", 10), ("parent_pid", 77)]
)
def test_fingerprint_ignores_operational_settings(config, name, value):
    before = rc.cache_folder(config)
    setattr(config, name, value)
    assert rc.cache_folder(config) == before


def test_fingerprint_changes_with_a_custom_model_file(config):
    before = rc.cache_folder(config)
    config.custom_model_path.mkdir(parents=True)
    (config.custom_model_path / "model.pth").write_bytes(b"weights")
    assert rc.cache_folder(config) != before


# ------------------------------------------------------------- over HTTP
class Runs:
    """Replaces ``Engine.stream``: one distinct clip per generation, optionally
    held until ``gate`` opens."""

    def __init__(self) -> None:
        self.calls = 0
        self.gate: asyncio.Event | None = None

    @staticmethod
    def clip(n: int) -> bytes:
        return bytes([n % 256, 7]) * 600

    def install(self, engine):
        async def stream(job, params, reference):
            try:
                self.calls += 1
                n = self.calls
                if self.gate is not None:
                    await self.gate.wait()
                yield self.clip(n)
                job.state = DONE
            finally:
                engine._pending -= 1

        engine.stream = stream
        return engine


BODY = {"sample": "anna_de.wav", "text": "Hallo."}


def _app(config, runs=None, **engine_kw):
    engine = make_engine(config, **engine_kw)
    if runs is not None:
        runs.install(engine)
    return create_app(config=config, engine=engine), engine


def test_restart_serves_the_identical_request_from_disk(config):
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        first = c.post("/tts", json=BODY)
    assert first.headers["x-cache"] == MISS
    [path] = _pcm_files(config.response_cache_path)
    assert path.parent.parent == rc.cache_folder(config)
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        again = c.post("/tts", json=BODY)
        health = c.get("/health").json()["response_cache"]
    assert again.headers["x-cache"] == HIT
    assert again.content == first.content == runs.clip(1)
    assert runs.calls == 1
    assert health["entries"] == 1


def test_pcm_and_wav_share_one_entry(config):
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        r1 = c.post("/tts", json=BODY)
        r2 = c.post("/tts", json={**BODY, "format": "wav"})
        assert r1.headers["x-job-id"] != r2.headers["x-job-id"]
        assert c.get(f"/jobs/{r2.headers['x-job-id']}").json()["state"] == "done"
    assert (r1.headers["x-cache"], r2.headers["x-cache"]) == (MISS, HIT)
    assert r2.content.endswith(r1.content)
    assert runs.calls == 1


def test_miss_hit_bypass_hit_with_the_bypass_bytes_and_health(config):
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        r1 = c.post("/tts", json=BODY)
        r2 = c.post("/tts", json=BODY)
        r3 = c.post("/tts", json={**BODY, "no_cache": True})
        r4 = c.post("/tts", json=BODY)
        health = c.get("/health").json()["response_cache"]
    assert [r.headers["x-cache"] for r in (r1, r2, r3, r4)] == [MISS, HIT, BYPASS, HIT]
    assert r1.content == r2.content == runs.clip(1)
    assert r3.content == r4.content == runs.clip(2)
    assert runs.calls == 2
    assert health == {
        "enabled": True,
        "forever": False,
        "minutes": 5.0,
        "stale_days": 0,
        "dir": config.response_cache_dir,
        "entries": 1,
        "mb": round(len(runs.clip(2)) / 1024 / 1024, 2),
        "running": 0,
        "hits": 2,
        "shared": 0,
        "misses": 1,
        "bypassed": 1,
    }


def test_health_dir_is_the_configured_string(config):
    config.response_cache_dir = "cache/tts"
    app, _ = _app(config)
    with TestClient(app) as c:
        assert c.get("/health").json()["response_cache"]["dir"] == "cache/tts"


def test_different_options_are_different_entries(config):
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        c.post("/tts", json=BODY)
        assert c.post("/tts", json={**BODY, "speed": 1.2}).headers["x-cache"] == MISS
        assert c.post("/tts", json={**BODY, "text": "Tschüss."}).headers["x-cache"] == MISS
        assert c.post("/tts", json={**BODY, "ref_text": "anders"}).headers["x-cache"] == MISS
        assert c.post("/tts", json={**BODY, "sample": "anna_de"}).headers["x-cache"] == HIT
    assert runs.calls == 4


def test_cache_off_stores_nothing_and_leaves_the_folder_untouched(config):
    config.response_cache_minutes = 0
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        assert c.post("/tts", json=BODY).headers["x-cache"] == OFF
        assert c.post("/tts", json=BODY).headers["x-cache"] == OFF
        health = c.get("/health").json()["response_cache"]
    assert health["enabled"] is False and health["entries"] == 0
    assert runs.calls == 2
    assert not config.response_cache_path.exists()


@pytest.mark.parametrize(
    "name, value, key",
    [
        ("response_cache_minutes", -2, "config.response_cache_minutes_invalid"),
        ("response_cache_minutes", math.nan, "config.response_cache_minutes_invalid"),
        ("response_cache_sweep_minutes", 0, "config.response_cache_sweep_invalid"),
        ("response_cache_stale_days", -1, "config.response_cache_stale_days_invalid"),
    ],
)
def test_invalid_settings_abort_the_startup(config, capsys, name, value, key):
    setattr(config, name, value)
    app, _ = _app(config)
    with pytest.raises(RuntimeError, match="invalid response cache settings"):
        with TestClient(app):
            pass
    events = _events(capsys)
    errors = [e for e in events if e.get("event") == "error"]
    assert [(e["key"], e["fatal"]) for e in errors] == [(key, True)]
    assert not any(e.get("event") == "ready" for e in events)
    assert not config.response_cache_path.exists()


def test_forever_names_the_stale_days_at_startup(config, capsys):
    before = i18n.active()
    i18n.set_language("en")
    try:
        config.response_cache_minutes = -1
        config.parent_pid = os.getpid()
        app, _ = _app(config)
        with TestClient(app) as c:
            health = c.get("/health").json()["response_cache"]
    finally:
        i18n.set_language(before)
    [line] = [e for e in _events(capsys) if e.get("key") == "server.cache_forever"]
    assert "30 days" in line["message"] and config.response_cache_dir in line["message"]
    assert health["forever"] is True and health["minutes"] == -1 and health["stale_days"] == 30


def test_forever_without_parent_says_old_settings_are_kept(config, capsys):
    config.response_cache_minutes = -1
    app, _ = _app(config)
    with TestClient(app) as c:
        assert c.get("/health").json()["response_cache"]["stale_days"] == 0
    keys = [e.get("key") for e in _events(capsys)]
    assert "server.cache_forever_keep" in keys and "server.cache_forever" not in keys


def test_unusable_cache_root_serves_the_full_pcm_and_warns_once(config, tmp_path, capsys):
    root = tmp_path / "root-is-a-file"
    root.write_bytes(b"not a folder")
    config.response_cache_dir = str(root)
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        r1 = c.post("/tts", json=BODY)
        r2 = c.post("/tts", json=BODY)
    assert (r1.status_code, r2.status_code) == (200, 200)
    assert r1.content == runs.clip(1) and r2.content == runs.clip(2)
    assert r2.headers["x-cache"] == MISS
    assert list(tmp_path.rglob("*.pcm")) == []
    assert len(_cache_warnings(_events(capsys))) == 1


def test_failing_replace_serves_the_full_pcm_and_warns_once(config, capsys, monkeypatch):
    def refuse(src, dst):
        raise OSError("simulated disk full")

    monkeypatch.setattr(rc.os, "replace", refuse)
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        r1 = c.post("/tts", json=BODY)
        r2 = c.post("/tts", json=BODY)
    assert r1.content == runs.clip(1) and r2.content == runs.clip(2)
    assert r2.headers["x-cache"] == MISS
    assert _pcm_files(config.response_cache_path) == []
    assert list(config.response_cache_path.rglob("*.part")) == []
    assert len(_cache_warnings(_events(capsys))) == 1


def test_vanished_file_over_http_is_a_fresh_run_not_a_500(config, monkeypatch):
    runs = Runs()
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        c.post("/tts", json=BODY)
    [path] = _pcm_files(config.response_cache_path)

    def vanish(self):
        path.unlink(missing_ok=True)
        raise FileNotFoundError(str(self))

    monkeypatch.setattr(rc.Path, "read_bytes", vanish)
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        r = c.post("/tts", json=BODY)
    assert r.status_code == 200 and r.headers["x-cache"] == MISS
    assert r.content == runs.clip(2)


async def test_concurrent_identical_requests_share_one_engine_run(config):
    runs = Runs()
    runs.gate = asyncio.Event()
    app, _ = _app(config, runs)
    cache = app.state.response_cache
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            both = asyncio.ensure_future(
                asyncio.gather(client.post("/tts", json=BODY), client.post("/tts", json=BODY))
            )

            async def shared_seen():
                while cache.stats[SHARED] < 1:
                    await asyncio.sleep(0)

            await asyncio.wait_for(shared_seen(), 5)
            runs.gate.set()
            r1, r2 = await both
    assert sorted([r1.headers["x-cache"], r2.headers["x-cache"]]) == [MISS, SHARED]
    assert r1.content == r2.content == runs.clip(1)
    assert runs.calls == 1


async def test_pending_write_at_lifespan_exit_lands_on_disk(config):
    runs = Runs()
    runs.gate = asyncio.Event()
    app, _ = _app(config, runs)
    cache = app.state.response_cache
    lifespan = app.router.lifespan_context(app)
    await lifespan.__aenter__()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        request = asyncio.ensure_future(client.post("/tts", json=BODY))

        async def generating():
            while runs.calls < 1:
                await asyncio.sleep(0)

        await asyncio.wait_for(generating(), 5)
        gate = _gate(cache)
        runs.gate.set()
        r = await request
    assert r.headers["x-cache"] == MISS
    assert _pcm_files(config.response_cache_path) == []
    closing = asyncio.create_task(lifespan.__aexit__(None, None, None))
    await _settle()
    gate.set()
    await closing
    assert [p.read_bytes() for p in _pcm_files(config.response_cache_path)] == [runs.clip(1)]


# ------------------------------------------------------------ the key
def _restart_request(config, runs, body=BODY) -> str:
    app, _ = _app(config, runs)
    with TestClient(app) as c:
        return c.post("/tts", json=body).headers["x-cache"]


@pytest.mark.parametrize("name, value", [("omnivoice_steps", 32), ("qwen_temperature", 0.7)])
def test_sound_setting_change_is_a_miss(config, name, value):
    runs = Runs()
    assert _restart_request(config, runs) == MISS
    setattr(config, name, value)
    assert _restart_request(config, runs) == MISS
    assert runs.calls == 2


@pytest.mark.parametrize("name, value", [("port", 9999), ("max_workers", 2), ("rate_limit_per_hour", 50)])
def test_operational_setting_change_is_still_a_hit(config, name, value):
    runs = Runs()
    assert _restart_request(config, runs) == MISS
    setattr(config, name, value)
    assert _restart_request(config, runs) == HIT
    assert runs.calls == 1


def test_custom_model_file_is_a_miss(config):
    runs = Runs()
    assert _restart_request(config, runs) == MISS
    config.custom_model_path.mkdir(parents=True)
    (config.custom_model_path / "model.pth").write_bytes(b"weights")
    assert _restart_request(config, runs) == MISS


@pytest.fixture
def voice_folder(samples_dir):
    folder = samples_dir / "berta"
    folder.mkdir()
    (folder / "a.wav").write_bytes(b"RIFFa")
    return folder


def test_new_clip_in_the_voice_folder_is_a_miss(config, voice_folder):
    runs = Runs()
    app, _ = _app(config, runs)
    body = {"sample": "berta", "text": "Hallo."}
    with TestClient(app) as c:
        assert c.post("/tts", json=body).headers["x-cache"] == MISS
        assert c.post("/tts", json=body).headers["x-cache"] == HIT
        (voice_folder / "b.wav").write_bytes(b"RIFFb")
        assert c.post("/tts", json=body).headers["x-cache"] == MISS


def test_touched_clip_is_a_miss(config, voice_folder):
    runs = Runs()
    app, _ = _app(config, runs)
    body = {"sample": "berta", "text": "Hallo."}
    with TestClient(app) as c:
        assert c.post("/tts", json=body).headers["x-cache"] == MISS
        _set_mtime(voice_folder / "a.wav", T0)
        assert c.post("/tts", json=body).headers["x-cache"] == MISS


def test_sidecar_written_by_asr_is_still_a_hit(config, samples_dir):
    config.asr_for_missing_ref_text = True
    app, engine = _app(config)
    with TestClient(app) as c:
        r1 = c.post("/tts", json=BODY)
        assert (samples_dir / "anna_de.txt").read_text(encoding="utf-8") == "fake reference transcript"
        r2 = c.post("/tts", json=BODY)
    assert (r1.headers["x-cache"], r2.headers["x-cache"]) == (MISS, HIT)
    assert engine._workers[0].infer_calls == 1


def _inline(seconds: float, value: int) -> str:
    pcm = np.full(int(24000 * seconds), value, dtype="<i2").tobytes()
    return base64.b64encode(pcm).decode("ascii")


def test_other_inline_audio_with_the_same_voice_id_is_a_miss(config):
    runs = Runs()
    app, _ = _app(config, runs)
    body = {"text": "Guten Tag.", "ref_text": "Ein Spieltext", "ref_ids": ["c1"]}
    with TestClient(app) as c:
        a = c.post("/tts", json={**body, "ref_audio": _inline(2, 100)})
        same = c.post("/tts", json={**body, "ref_audio": _inline(2, 100)})
        other = c.post("/tts", json={**body, "ref_audio": _inline(2, 200)})
    assert [r.headers["x-cache"] for r in (a, same, other)] == [MISS, HIT, MISS]


def test_inline_entry_holds_only_the_generated_pcm(config):
    runs = Runs()
    app, _ = _app(config, runs)
    body = {"text": "Guten Tag.", "ref_text": "Ein Spieltext", "ref_audio": _inline(2, 100)}
    with TestClient(app) as c:
        c.post("/tts", json=body)
    files = [p for p in config.response_cache_path.rglob("*") if p.is_file() and p.name != rc.MARKER]
    assert [p.read_bytes() for p in files] == [runs.clip(1)]


# ----------------------------------------------------------- test sandbox
def test_tests_never_resolve_into_the_repo_cache(tmp_path):
    assert Config().response_cache_path == tmp_path / "response-cache-root" / "cache" / "tts"
    wrapper_root = Path(rc.__file__).resolve().parent.parent
    assert resolve_response_cache_dir(Config()) == wrapper_root / "cache" / "tts"


async def test_request_waiting_for_its_transcript_joins_the_run_started_meanwhile(config, monkeypatch):
    from src.engine import Engine

    runs = Runs()
    runs.gate = asyncio.Event()
    app, engine = _app(config, runs)
    monkeypatch.setattr(Engine, "requires_ref_text", property(lambda self: True))
    transcript = asyncio.Event()
    waiting = []

    async def resolve_ref_text(params, reference):
        waiting.append(params.text)
        await transcript.wait()
        return "Hallo."

    engine.resolve_ref_text = resolve_ref_text
    cache = app.state.response_cache
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            both = asyncio.ensure_future(
                asyncio.gather(client.post("/tts", json=BODY), client.post("/tts", json=BODY))
            )

            async def until(check):
                while not check():
                    await asyncio.sleep(0)

            await asyncio.wait_for(until(lambda: len(waiting) == 2), 5)
            transcript.set()
            await asyncio.wait_for(until(lambda: cache.stats[SHARED] == 1), 5)
            runs.gate.set()
            r1, r2 = await both
    assert sorted([r1.headers["x-cache"], r2.headers["x-cache"]]) == [MISS, SHARED]
    assert runs.calls == 1


def test_entry_hash_accepts_a_lone_surrogate_in_the_text():
    assert rc.entry_hash(["f5", "de", "a\ud800b"]) != rc.entry_hash(["f5", "de", "ab"])


def test_auto_written_in_config_json_means_auto(config):
    config.response_cache_stale_days = "auto"
    config.parent_pid = None
    assert rc.stale_days(config) == 0.0
    assert response_cache_reason(config) is None
    config.parent_pid = 99
    assert rc.stale_days(config) == rc.STALE_DAYS_AUTO


def test_unreadable_stale_days_is_left_to_the_localized_check(config):
    config.response_cache_stale_days = "abc"
    assert rc.stale_days(config) == 0.0
    assert response_cache_reason(config) is not None
