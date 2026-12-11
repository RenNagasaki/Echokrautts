# Response cache on disk, -1 keeps forever

Implementation plan: [2026-12-10-response-cache-disk](../plans/2026-12-10-response-cache-disk.md)

## Goal

Finished `/tts` responses are kept as files on disk instead of in process memory, so the cache
no longer costs RAM, survives a wrapper restart, and can keep lines forever. `response_cache_minutes`
gains the value `-1` = keep forever. There is no size cap any more: a periodic sweep deletes entries
older than the cache time.

## Starting point

`wrapper/src/response_cache.py` (`ResponseCache`, since 2026-11-13) keeps running generations
(shared between clients) and finished ones in memory: TTL `response_cache_minutes` (default 5,
`0` = off including sharing), LRU cap `response_cache_max_mb` (128). The key (`server._cache_key`)
leaves out process options because the cache dies with the process. The Echokraut plugin/installer
sends `--response-cache-minutes 0` when its checkbox "Reuse identical lines for a few minutes" is off
and nothing when it is on; its E2E self-test reads `/health response_cache` fields
`enabled, entries, running, hits, shared, misses, bypassed` and the `X-Cache` header
(miss/hit/bypass/hit-after-bypass/shared sequence with per-run unique texts).

## Scope

Terms: **retention window** = `response_cache_minutes`; **cache root** = `response_cache_path`;
**engine cache folder** = `<cache root>/<engine id>`; **fingerprint folder** =
`<engine cache folder>/<CACHE_FORMAT>-<fingerprint[:16]>`.

- `response_cache_minutes`: `0` = off (unchanged, incl. no sharing, the cache folder is not touched),
  `> 0` = retention window in minutes, `-1` = keep forever. Any other negative or non-finite value,
  and `response_cache_sweep_minutes <= 0` or non-finite, is rejected at startup with a localized
  fatal NDJSON error (like a busy port).
- Finished entries are raw s16 PCM files `<fingerprint folder>/<hash[:2]>/<hash>.pcm`, written
  atomically (unique `.part` from `tempfile.mkstemp` + `os.replace`). Running generations stay
  shared in memory as today. `pcm` and `wav` requests share one entry.
- New config fields `response_cache_dir` (default `cache/tts`, resolved like `models_dir`) and
  `response_cache_sweep_minutes` (default 10). `response_cache_max_mb` is removed (an old
  config.json key is ignored as today).
- Age = file mtime against the wall clock (survives restarts; a clock jump is accepted). A lookup
  never serves an entry older than the window (it deletes it). A background sweep at startup and
  every `response_cache_sweep_minutes` deletes expired entries, `.part` files older than 1 hour, and
  handles fingerprint folders other than the current one (folders of old settings): with a window
  `> 0` their files expire by age like any entry; with `-1` a whole folder is deleted once it has
  been unused for `response_cache_stale_days` (new field, default "auto": 30 days when the local
  Echokraut plugin started the wrapper, i.e. `parent_pid` is set; never for Docker, standalone or
  remote instances; an explicit number overrides, `0` = never). "Unused" = the folder was not the
  current one for that long (a `.last-used` marker in the current folder is refreshed at startup
  and at every sweep). The 30 days are told to the user: a localized startup line when the cache is
  forever, `/health` field `stale_days`, README. Files outside the layout are never touched.
- The key: request fields as today (backend, resolved language, text, ref_text, speed, nfe_step),
  the voice stamp (sample voice: relative name, size, mtime_ns of every AUDIO clip of the voice,
  sidecars excluded because ASR writes them during the first generation; inline reference: voice_id,
  ref text hash and sha256 of the base64 `ref_audio`). The fingerprint folder covers the config
  (every field except an explicit operational list, so a new field invalidates), a stamp of the
  custom model folder, and `CACHE_FORMAT`.
- Responses from inline references are stored like sample responses (user decision 2026-12-10;
  only generated output, never the reference audio).
- Disk errors (unusable cache root, disk full, file vanished or locked) never fail a request: the
  response is served, it is just not stored / counts as a miss, one warning per kind.
- `/health response_cache`: `enabled, forever, minutes, dir, entries, mb, running, hits, shared,
  misses, bypassed`; `max_mb` dropped; `dir` is the configured string, never the absolute path.
- Engine uninstall (bootstrap installs only; Docker refuses uninstall as `not_managed`) removes the
  engine cache folder through a trash on the cache root's own drive; result `root` label `cache`,
  `GET /engines` rows gain `cache_bytes`; `removable` stays based on model and venv bytes.
- Docker: `F5W_RESPONSE_CACHE_DIR=/data/cache/tts`, `/data/cache` created and declared as `VOLUME`,
  `./cache:/data/cache` in all three compose files and the README `docker run` example. `cache/`
  ignored by git (`wrapper/.gitignore`, root `/cache/`) and docker (`wrapper/cache`); never in the
  release zip. A wrapper update through the installer keeps `cache/` (it only overwrites zip files).
- Docs: README, root `CLAUDE.md` (three volumes), `docs/claude/http-api.md`,
  `docs/claude/engine-uninstall.md`, `docker/CLAUDE.md`, `wrapper/src/CLAUDE.md` pointer,
  `docs/RELEASE_NOTES.md` Unreleased.

## Out of scope

- Plugin/installer changes (e.g. offering "forever" in the plugin UI, which can only send 0 or
  nothing today). The checkbox text stays valid because the default stays 5 minutes.
- Refreshing an entry's age on a hit (age counts from when it was generated, as today).
- A size cap or LRU eviction (user decision 2026-12-10).
- Invalidation on engine package or weight changes beyond what the fingerprint sees (the
  `*_install` pins and versions in the config are part of it; upstream weight changes are not).
- A `DELETE /cache` endpoint; deleting the engine cache folder by hand is always safe.
- Several wrapper processes writing the same engine cache folder (one writer per engine folder).

## Acceptance criteria

- [x] After a new `create_app` (= restart) on the same cache root the identical request is
  `X-Cache: hit` with byte-identical PCM; the file lies under the fingerprint folder.
- [x] `-1` serves an entry of any age and the sweep keeps it; with a window of 5 min an entry at
  4 min is served, at 5 min + 1 s it is not served and is swept; `0` stores and shares nothing
  (`X-Cache: off`) and leaves the cache folder untouched; `-2`, `nan` and sweep minutes `0` are
  rejected at startup.
- [x] With `-1` and `parent_pid` set, a foreign fingerprint folder whose `.last-used` is 30 days + 1 s
  old is deleted and one of 29 days is kept; without `parent_pid` (Docker/standalone) both are kept;
  `response_cache_stale_days = 5` overrides; the localized startup line names the days.
- [x] Changing `omnivoice_steps` or `qwen_temperature`, adding/touching an audio clip of the voice
  folder, adding a custom model file, or sending other inline audio with the same voice_id gives
  `miss`; changing `port`, `max_workers` or `rate_limit_per_hour`, or ASR writing a sidecar, still
  gives `hit`. A test fails when `Config` gains a field that is in neither list.
- [x] Over HTTP: miss, hit (same bytes), bypass, hit with the bypass run's bytes; two concurrent
  identical requests give miss + shared with ONE engine run; bypass while an older write is still
  pending ends with the bypass bytes on disk; `/health` counters move as before.
- [x] A file where the cache root should be, or `os.replace` raising `OSError`: 200 with the full
  PCM, nothing stored, exactly one warning.
- [x] A pending write at lifespan exit is on disk afterwards.
- [x] Uninstalling an engine removes its engine cache folder (own trash on the cache root, also
  when the cache root is a separate tree), leaves other engines' folders and foreign files, and
  bootstrap purges a leftover cache trash.
- [x] With `wrapper/cache/tts/f5/x.pcm` and a `.part` present, `python build-release-zip.py --list`
  shows no cache path; Dockerfile and compose files put the cache in `/data/cache`.
- [x] The test suite never writes into the repo's `wrapper/cache` (conftest points it to tmp_path).
- [x] `grep -n /data/cache Dockerfile docker-compose*.yml` finds the env, VOLUME and all three mounts.
- [x] `response_cache_max_mb` is gone from code and docs (outside plan documents and the release note); README, root CLAUDE.md, http-api.md,
  engine-uninstall.md, docker/CLAUDE.md and RELEASE_NOTES Unreleased describe the new behaviour.
- [x] `VERIFY_LEVEL=quick node .claude/verify.js` green.

## Post-merge checks

- Live check on the docker-host (one engine image built from main, Docker only there): request,
  `docker compose up -d --force-recreate`, same request -> miss then hit, file under `./cache/tts/<engine>/`.

## Open questions

None.
