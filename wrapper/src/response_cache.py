"""Response cache: one generation per identical ``/tts`` request, shared, kept on disk.

Two things in one place, because they are the same mechanism:

* **Sharing a running generation.** A second client asking for the same line a
  few milliseconds after the first (the plugin does that, e.g. a dialogue line
  and its replay) does not occupy a second worker. It joins the first run: it
  first gets everything buffered so far, then the rest live. Running
  generations live in memory only.
* **Keeping a finished one.** A complete clip is written as a raw s16 PCM file
  ``<fingerprint folder>/<hash[:2]>/<hash>.pcm`` and served again for
  ``response_cache_minutes`` (``-1`` = forever), also after a restart. Until the
  write has landed, the finished generation stays in ``_pending`` and is served
  from memory.

The fingerprint folder (``<cache root>/<engine>/<CACHE_FORMAT>-<fp[:16]>``)
covers every config field outside :data:`OPERATIONAL_FIELDS` plus the custom
model folder, so a changed setting starts a fresh folder instead of serving
audio of the old one. The entry name covers the request (text, language, voice
stamp, speed, nfe_step).

Every client keeps its OWN job (``X-Job-Id``), so ``/cancel/{id}`` and a dropped
connection detach only that client. The generation itself is cancelled only
when the LAST attached client has gone (refcount). A run that ended cancelled
or failed is never stored: a cache entry is always a complete clip.

All cache-file I/O runs on ONE thread (FIFO), so a read, a replace and a delete
of the same file never overlap. A disk error never fails a request: the
response is served, it is just not stored.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import time
import uuid
from dataclasses import fields
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

from . import ndjson
from .jobs import CANCELLED, DONE, ERROR, Job, JobRegistry

# How often a waiting client re-checks its own cancel token. A cancel arrives
# through the job registry (a threading.Event), which cannot wake an asyncio
# waiter, so the wait is sliced. 50 ms is far below anything audible.
CANCEL_POLL_S = 0.05

HIT = "hit"          # finished entry (pending write or on disk)
SHARED = "shared"    # joined a generation that is still running
MISS = "miss"        # new generation, will be stored when it completes
BYPASS = "bypass"    # no_cache: new generation, replaces the entry
OFF = "off"          # cache disabled: new generation, never stored

CACHE_FORMAT = 1
MARKER = ".last-used"
PART_MAX_AGE_S = 3600.0
STALE_DAYS_AUTO = 30.0
HIT_PART_BYTES = 64 * 1024
DRAIN_TIMEOUT_S = 5.0

FOLDER_RE = re.compile(r"^\d+-[0-9a-f]{16}$")
SHARD_RE = re.compile(r"^[0-9a-f]{2}$")
ENTRY_RE = re.compile(r"^[0-9a-f]{64}\.pcm$")

# Config fields that do not change the sound. Every other field is part of the
# fingerprint, so a field added later invalidates the cache until reviewed here.
OPERATIONAL_FIELDS = frozenset({
    "host",
    "port",
    "parent_pid",
    "api_key",
    "max_workers",
    "vram_reserve_gb",
    "per_job_gb",
    "max_queue",
    "rate_limit_per_hour",
    "rate_limit_per_ip_per_hour",
    "trust_forwarded_for",
    "inline_ref_max_seconds",
    "inline_ref_cache_size",
    "response_cache_minutes",
    "response_cache_dir",
    "response_cache_sweep_minutes",
    "response_cache_stale_days",
    "log_level",
    "ui_language",
    "language",
    "samples_dir",
    "models_dir",
    "voicepack_auto_download",
    "voicepack_repo",
    "voicepack_tag_prefix",
    "hf_endpoint",
    "torch_index_override",
    "allowed_sample_ext",
})


def _tree_stamp(root: Path) -> list:
    if not root.is_dir():
        return []
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            with contextlib.suppress(OSError):
                st = path.stat()
                out.append((path.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns))
    return out


def fingerprint(config: Any) -> str:
    """sha256 over everything that shapes the sound apart from the request."""
    data = {f.name: getattr(config, f.name) for f in fields(config) if f.name not in OPERATIONAL_FIELDS}
    data["__custom_model__"] = _tree_stamp(Path(config.custom_model_path))
    data["__cache_format__"] = CACHE_FORMAT
    blob = json.dumps(data, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_folder(config: Any) -> Path:
    """The fingerprint folder of ``config``."""
    return (
        Path(config.response_cache_path)
        / config.tts_backend
        / f"{CACHE_FORMAT}-{fingerprint(config)[:16]}"
    )


def stale_days(config: Any) -> float:
    """Days an old-settings folder survives with ``-1``; 0 = never deleted.

    Auto (None) means 30 days for an instance the local plugin started
    (``parent_pid`` set) and never for Docker, standalone or remote ones.
    """
    from .config import response_cache_stale_days_setting

    value = response_cache_stale_days_setting(config.response_cache_stale_days)
    if value is None:
        return STALE_DAYS_AUTO if config.parent_pid else 0.0
    # An unreadable value is reported, localized, by response_cache_reason.
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def entry_hash(key: Any) -> str:
    # ASCII escapes keep a lone surrogate in the request text encodable.
    blob = json.dumps(key, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


class SharedGeneration:
    """One generation, its PCM buffer and the clients attached to it."""

    def __init__(self, key: str, job: Job, storable: bool) -> None:
        self.key = key
        self.job = job  # the generation's own job, never handed to a client
        self.parts: list[bytes] = []
        self.size = 0
        self.done = False
        self.error: Optional[BaseException] = None
        self.subscribers = 0
        self.storable = storable
        self.task: Optional[asyncio.Task] = None
        self._changed = asyncio.Event()

    @property
    def complete(self) -> bool:
        """Finished normally, i.e. a full clip (what may be cached)."""
        return self.done and self.error is None and self.job.state == DONE

    def _notify(self) -> None:
        # Swap the event so every waiter that grabbed the old one wakes once.
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    def append(self, pcm: bytes) -> None:
        self.parts.append(pcm)
        self.size += len(pcm)
        self._notify()

    def finish(self, error: Optional[BaseException] = None) -> None:
        self.error = error
        self.done = True
        self._notify()

    async def wait_changed(self, timeout: float) -> None:
        changed = self._changed
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(changed.wait(), timeout)

    @classmethod
    def from_disk(cls, key: str, data: bytes) -> "SharedGeneration":
        job = Job(job_id=str(uuid.uuid4()), state=DONE, sentences_total=1, sentences_done=1)
        gen = cls(key, job, storable=False)
        gen.parts = [data[i:i + HIT_PART_BYTES] for i in range(0, len(data), HIT_PART_BYTES)]
        gen.size = len(data)
        gen.done = True
        return gen


class ResponseCache:
    def __init__(
        self,
        minutes: float,
        folder: Optional[Path],
        jobs: JobRegistry,
        clock: Callable[[], float] = time.time,
        sweep_minutes: float = 10.0,
        stale_days: float = 0.0,
    ) -> None:
        self.minutes = float(minutes)
        self.folder = Path(folder) if folder is not None else None
        self.sweep_s = float(sweep_minutes) * 60.0
        self.stale_s = float(stale_days) * 86400.0
        self._jobs = jobs
        self._clock = clock
        self._running: dict[str, SharedGeneration] = {}
        self._pending: dict[str, SharedGeneration] = {}
        self._seq: dict[str, int] = {}
        self._next_seq = 0
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._closed = False
        self._sweeper: Optional[asyncio.Task] = None
        # Shards the startup count has not reached yet; touched on the disk thread only.
        self._unscanned: set[str] = set()
        self._entries = 0
        self._bytes = 0
        self.stats = {HIT: 0, SHARED: 0, MISS: 0, BYPASS: 0}

    @property
    def enabled(self) -> bool:
        return self.minutes != 0 and self.folder is not None

    @property
    def forever(self) -> bool:
        return self.enabled and self.minutes < 0

    @property
    def ttl_s(self) -> float:
        return self.minutes * 60.0 if self.minutes > 0 else 0.0

    # ------------------------------------------------------------ lifecycle
    def open(self) -> None:
        """Start the disk thread and the sweep (first run at once, in the background)."""
        if not self.enabled or self._sweeper is not None:
            return
        listing = self._submit(self._list_job, True)
        self._sweeper = asyncio.create_task(self._sweep_loop(listing))

    async def aclose(self) -> None:
        """Stop the sweep and let queued writes land (bounded), then stop the thread."""
        if self._sweeper is not None:
            self._sweeper.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._sweeper
            self._sweeper = None
        pool, self._pool = self._pool, None
        self._closed = True
        if pool is None:
            return
        sentinel = pool.submit(lambda: None)
        try:
            await asyncio.wait_for(asyncio.wrap_future(sentinel), DRAIN_TIMEOUT_S)
        except asyncio.TimeoutError:
            ndjson.log("response cache: pending writes did not finish in time", level="warning")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _executor(self) -> Optional[concurrent.futures.ThreadPoolExecutor]:
        if self._closed or not self.enabled:
            return None
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="response-cache"
            )
        return self._pool

    def _submit(self, fn: Callable, *args) -> Optional[concurrent.futures.Future]:
        pool = self._executor()
        if pool is None:
            return None
        try:
            return pool.submit(fn, *args)
        except RuntimeError:
            return None

    async def _run(self, fn: Callable, *args) -> Any:
        future = self._submit(fn, *args)
        if future is None:
            return None
        result, dn, db = await asyncio.wrap_future(future)
        self._count(dn, db)
        return result

    def _count(self, dn: int, db: int) -> None:
        self._entries = max(0, self._entries + dn)
        self._bytes = max(0, self._bytes + db)

    # --------------------------------------------------------------- lookup
    def join_existing(self, key: Any) -> Optional[tuple[SharedGeneration, str]]:
        """A running (SHARED) or just finished (HIT) generation for ``key``."""
        if not self.enabled:
            return None
        h = entry_hash(key)
        gen = self._running.get(h)
        # A run whose last client already left is being cancelled: joining it
        # would hand the newcomer a truncated clip.
        if gen is not None and not gen.job.cancelled:
            self.stats[SHARED] += 1
            return gen, SHARED
        gen = self._pending.get(h)
        if gen is not None:
            self.stats[HIT] += 1
            return gen, HIT
        return None

    async def lookup(self, key: Any) -> tuple[Optional[SharedGeneration], str]:
        """A generation to join for ``key`` (and how it was found), or None."""
        if not self.enabled:
            return None, OFF
        found = self.join_existing(key)
        if found is not None:
            return found
        h = entry_hash(key)
        data = await self._run(self._read_job, h)
        found = self.join_existing(key)
        if found is not None:
            return found
        if data:
            self.stats[HIT] += 1
            return SharedGeneration.from_disk(h, data), HIT
        return None, MISS

    def start(
        self,
        key: Any,
        job: Job,
        source: AsyncIterator[bytes],
        no_cache: bool = False,
    ) -> tuple[SharedGeneration, str]:
        """Run ``source`` (the engine stream of ``job``) as a shared generation.

        Call only after ``lookup`` found nothing (or for ``no_cache``) and after
        the engine admitted the request; ``source`` must be iterated exactly once.
        """
        storable = self.enabled
        h = entry_hash(key)
        gen = SharedGeneration(h, job, storable)
        if storable:
            previous = self._running.get(h)
            if previous is not None:
                previous.storable = False  # superseded by this newer run
            self._running[h] = gen
            if no_cache:
                self._pending.pop(h, None)
                seq = self._bump(h)
                if not self._schedule(self._delete_job, h, gen=None, h=h, seq=seq):
                    self._seq.pop(h, None)
            self.stats[BYPASS if no_cache else MISS] += 1
            how = BYPASS if no_cache else MISS
        else:
            how = OFF
        gen.task = asyncio.create_task(self._produce(gen, source))
        return gen, how

    async def _produce(self, gen: SharedGeneration, source: AsyncIterator[bytes]) -> None:
        error: Optional[BaseException] = None
        try:
            async for pcm in source:
                gen.append(pcm)
        except asyncio.CancelledError as exc:
            error = exc
            raise
        except Exception as exc:  # noqa: BLE001 - handed to every attached client
            error = exc
        finally:
            with contextlib.suppress(Exception):
                await source.aclose()  # type: ignore[attr-defined]
            gen.finish(error)
            self._finished(gen)

    def _finished(self, gen: SharedGeneration) -> None:
        h = gen.key
        if self._running.get(h) is gen:
            del self._running[h]
        if not (gen.storable and gen.complete) or gen.size == 0 or gen.size % 2:
            return
        seq = self._bump(h)
        if self._schedule(self._write_job, h, b"".join(gen.parts), seq, gen=gen, h=h, seq=seq):
            self._pending[h] = gen
        elif self._seq.get(h) == seq:
            del self._seq[h]

    def _bump(self, h: str) -> int:
        self._next_seq += 1
        self._seq[h] = self._next_seq
        return self._next_seq

    def _schedule(self, fn: Callable, *args, gen: Optional[SharedGeneration], h: str, seq: int) -> bool:
        future = self._submit(fn, *args)
        if future is None:
            return False
        wrapped = asyncio.wrap_future(future)
        wrapped.add_done_callback(lambda f: self._job_done(f, gen, h, seq))
        return True

    def _job_done(self, future: asyncio.Future, gen: Optional[SharedGeneration], h: str, seq: int) -> None:
        if not future.cancelled():
            exc = future.exception()
            if exc is not None:
                ndjson.log(f"response cache: disk job failed: {type(exc).__name__}: {exc}", level="warning")
            else:
                _, dn, db = future.result()
                self._count(dn, db)
        if gen is not None and self._pending.get(h) is gen:
            del self._pending[h]
        if self._seq.get(h) == seq:
            del self._seq[h]

    # --------------------------------------------------- disk (one thread)
    def _path(self, h: str) -> Path:
        assert self.folder is not None
        return self.folder / h[:2] / f"{h}.pcm"

    def _warn(self, exc: OSError) -> None:
        # strerror leaves the file name out, so one kind of failure logs once.
        detail = exc.strerror or str(exc) or type(exc).__name__
        ndjson.log_once(
            f"response cache: disk error {type(exc).__name__} ({detail}); "
            f"responses are served but not stored",
            level="warning",
        )

    def _counted(self, shard: str, dn: int, db: int) -> tuple[int, int]:
        if shard in self._unscanned:
            return 0, 0
        return dn, db

    def _expired(self, mtime: float, now: float) -> bool:
        return self.ttl_s > 0 and now - mtime >= self.ttl_s

    def _read_job(self, h: str) -> tuple[Optional[bytes], int, int]:
        path = self._path(h)
        try:
            st = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            return None, 0, 0
        except OSError as exc:
            self._warn(exc)
            return None, 0, 0
        invalid = not stat.S_ISREG(st.st_mode) or st.st_size == 0 or st.st_size % 2
        if invalid or self._expired(st.st_mtime, self._clock()):
            return (None, *self._unlink_counted(path, h[:2], st.st_size))
        try:
            data = path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            return (None, *self._counted(h[:2], -1, -st.st_size))
        except OSError as exc:
            self._warn(exc)
            return None, 0, 0
        if not data or len(data) % 2:
            return None, 0, 0
        return data, 0, 0

    def _unlink_counted(self, path: Path, shard: str, size: int) -> tuple[int, int]:
        try:
            path.unlink()
        except FileNotFoundError:
            return 0, 0
        except OSError as exc:
            self._warn(exc)
            return 0, 0
        return self._counted(shard, -1, -size)

    def _write_job(self, h: str, data: bytes, seq: int) -> tuple[bool, int, int]:
        if self._seq.get(h) != seq:
            return False, 0, 0
        path = self._path(h)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                try:
                    old: Optional[int] = path.stat().st_size
                except FileNotFoundError:
                    old = None
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            now = self._clock()
            os.utime(path, (now, now))
        except OSError as exc:
            self._warn(exc)
            return False, 0, 0
        if old is None:
            return (True, *self._counted(h[:2], 1, len(data)))
        return (True, *self._counted(h[:2], 0, len(data) - old))

    def _delete_job(self, h: str) -> tuple[None, int, int]:
        path = self._path(h)
        try:
            size = path.stat().st_size
        except (FileNotFoundError, NotADirectoryError):
            return None, 0, 0
        except OSError as exc:
            self._warn(exc)
            return None, 0, 0
        return (None, *self._unlink_counted(path, h[:2], size))

    def _touch_marker(self, now: float) -> None:
        assert self.folder is not None
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            marker = self.folder / MARKER
            marker.touch()
            os.utime(marker, (now, now))
        except OSError as exc:
            self._warn(exc)

    def _list_job(self, startup: bool) -> tuple[tuple[list[str], list[Path]], int, int]:
        assert self.folder is not None
        self._touch_marker(self._clock())
        shards: list[str] = []
        foreign: list[Path] = []
        with contextlib.suppress(OSError):
            if self.folder.is_dir():
                shards = sorted(
                    p.name for p in self.folder.iterdir() if SHARD_RE.match(p.name) and p.is_dir()
                )
        with contextlib.suppress(OSError):
            engine_dir = self.folder.parent
            if engine_dir.is_dir():
                foreign = sorted(
                    p for p in engine_dir.iterdir()
                    if p.name != self.folder.name and FOLDER_RE.match(p.name) and p.is_dir()
                )
        if startup:
            self._unscanned = set(shards)
        return (shards, foreign), 0, 0

    def _clean_shard(self, shard_dir: Path, now: float, expire: bool) -> tuple[int, int, int, int]:
        """Delete expired or broken entries and stale ``.part`` files of one shard.

        Returns (kept entries, kept bytes, removed entries, removed bytes).
        """
        kept_n = kept_b = rem_n = rem_b = 0
        try:
            children = list(shard_dir.iterdir())
        except OSError:
            return 0, 0, 0, 0
        for path in children:
            try:
                st = path.lstat()
                if not stat.S_ISREG(st.st_mode):
                    continue
                if ENTRY_RE.match(path.name):
                    broken = st.st_size == 0 or st.st_size % 2
                    if broken or (expire and self._expired(st.st_mtime, now)):
                        path.unlink()
                        rem_n, rem_b = rem_n + 1, rem_b + st.st_size
                    else:
                        kept_n, kept_b = kept_n + 1, kept_b + st.st_size
                elif path.name.endswith(".part") and now - st.st_mtime > PART_MAX_AGE_S:
                    path.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                self._warn(exc)
        return kept_n, kept_b, rem_n, rem_b

    def _sweep_shard_job(self, shard: str, startup: bool) -> tuple[None, int, int]:
        assert self.folder is not None
        kept_n, kept_b, rem_n, rem_b = self._clean_shard(self.folder / shard, self._clock(), True)
        if startup:
            self._unscanned.discard(shard)
            return None, kept_n, kept_b
        return (None, *self._counted(shard, -rem_n, -rem_b))

    def _sweep_foreign_job(self, folder: Path) -> tuple[None, int, int]:
        now = self._clock()
        try:
            shards = [p for p in folder.iterdir() if SHARD_RE.match(p.name) and p.is_dir()]
        except OSError:
            return None, 0, 0
        drop_all = (
            self.forever and self.stale_s > 0 and now - self._last_used(folder, shards) > self.stale_s
        )
        for shard_dir in shards:
            if drop_all:
                self._remove_layout_files(shard_dir)
            else:
                self._clean_shard(shard_dir, now, not self.forever)
            with contextlib.suppress(OSError):
                shard_dir.rmdir()
        if drop_all or not self.forever:
            self._remove_if_only_marker(folder)
        return None, 0, 0

    def _last_used(self, folder: Path, shards: list[Path]) -> float:
        with contextlib.suppress(OSError):
            return (folder / MARKER).stat().st_mtime
        newest: Optional[float] = None
        for shard_dir in shards:
            with contextlib.suppress(OSError):
                for path in shard_dir.iterdir():
                    if ENTRY_RE.match(path.name) or path.name.endswith(".part"):
                        mtime = path.stat().st_mtime
                        newest = mtime if newest is None else max(newest, mtime)
        if newest is not None:
            return newest
        try:
            return folder.stat().st_mtime
        except OSError:
            return math.inf

    def _remove_layout_files(self, shard_dir: Path) -> None:
        with contextlib.suppress(OSError):
            for path in list(shard_dir.iterdir()):
                if ENTRY_RE.match(path.name) or path.name.endswith(".part"):
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        self._warn(exc)

    def _remove_if_only_marker(self, folder: Path) -> None:
        try:
            names = {p.name for p in folder.iterdir()}
        except OSError:
            return
        if names - {MARKER}:
            return
        with contextlib.suppress(OSError):
            (folder / MARKER).unlink(missing_ok=True)
            folder.rmdir()

    # ---------------------------------------------------------------- sweep
    async def sweep(self, startup: bool = False) -> None:
        """One sweep round. Each shard and each old folder is its own disk job,
        so lookups interleave with a long sweep."""
        await self._sweep_from(self._submit(self._list_job, startup), startup)

    async def _sweep_from(self, listing: Optional[concurrent.futures.Future], startup: bool) -> None:
        if listing is None:
            return
        (shards, foreign), _, _ = await asyncio.wrap_future(listing)
        for shard in shards:
            await self._run(self._sweep_shard_job, shard, startup)
        for folder in foreign:
            await self._run(self._sweep_foreign_job, folder)

    async def _sweep_loop(self, listing: Optional[concurrent.futures.Future]) -> None:
        startup = True
        while True:
            try:
                if startup:
                    await self._sweep_from(listing, True)
                else:
                    await self.sweep()
            except Exception as exc:  # noqa: BLE001 - a sweep must never stop the server
                ndjson.log(f"response cache: sweep failed: {type(exc).__name__}: {exc}", level="warning")
            startup = False
            await asyncio.sleep(self.sweep_s)

    # -------------------------------------------------------------- clients
    def attach(self, gen: SharedGeneration) -> None:
        """Count a client in. Synchronous on purpose: between the lookup and
        the first read nothing may see the generation without this client."""
        gen.subscribers += 1

    async def subscribe(self, gen: SharedGeneration, client: Job) -> AsyncIterator[bytes]:
        """PCM of ``gen`` for one client: the buffer first, then live.

        Must follow :meth:`attach`. Leaving (normally, by ``/cancel`` of the
        client's job or by the connection closing) detaches; the last client
        to leave cancels a generation that is still running.
        """
        jobs = self._jobs
        index = 0
        try:
            jobs.mark_running(client, gen.job.worker_id or 0)
            while True:
                if client.cancelled:
                    jobs.finish(client, CANCELLED)
                    return
                if index < len(gen.parts):
                    pcm = gen.parts[index]
                    index += 1
                    self._mirror(gen, client)
                    yield pcm
                    continue
                if gen.done:
                    self._mirror(gen, client)
                    if gen.error is not None:
                        jobs.finish(client, ERROR, str(gen.error))
                        raise gen.error
                    jobs.finish(client, DONE if gen.complete else CANCELLED)
                    return
                await gen.wait_changed(CANCEL_POLL_S)
        finally:
            self.detach(gen)

    def detach(self, gen: SharedGeneration) -> None:
        gen.subscribers -= 1
        if gen.subscribers <= 0 and not gen.done:
            # Nobody listens any more: stop the engine at its next check.
            gen.job.cancel_event.set()

    @staticmethod
    def _mirror(gen: SharedGeneration, client: Job) -> None:
        # /jobs/{client id} reports the generation's progress.
        client.sentences_total = gen.job.sentences_total
        client.sentences_done = gen.job.sentences_done

    # --------------------------------------------------------------- health
    def snapshot(self) -> dict:
        return {
            "enabled": self.enabled,
            "forever": self.forever,
            "minutes": self.minutes,
            "stale_days": round(self.stale_s / 86400.0, 3),
            "entries": self._entries,
            "mb": round(self._bytes / 1024 / 1024, 2),
            "running": len(self._running),
            "hits": self.stats[HIT],
            "shared": self.stats[SHARED],
            "misses": self.stats[MISS],
            "bypassed": self.stats[BYPASS],
        }
