# Uninstall one engine over the wrapper HTTP API to free disk space

Implementation plan: [2026-12-07-engine-uninstall](../plans/2026-12-07-engine-uninstall.md)

## Goal

A user can remove ONE engine that is not the active one, on purpose, to get its disk space back,
without a restart and without breaking the next start. The running wrapper exposes this over its
HTTP API, so the Echokraut plugin (Backend tab, separate follow-up plan in the plugin repo) can show
what each engine costs on disk and offer a "remove" button. The wrapper reports disk space before
and after.

This revises the decision of 2026-11-12 ("cleanup of unused weights only by hand",
`wrapper/bootstrap/CLAUDE.md` > Multi-backend): since lazy install, every engine switch adds weights
and possibly a venv group (`.venv-qwen`, `.venv-omnivoice`, `.venv-cpu`) that nothing ever removes.

## Starting point

- No uninstall path exists anywhere (checked 2026-12-07): the bootstrap only installs and repairs
  (`step_deps`, `step_model`), the HTTP API (`/tts`, `/asr-check`, `/speaker-embedding`, `/languages`,
  `/samples`, `/cancel`, `/jobs`, `/health`, `/shutdown`) has nothing, the installer modes
  (`start`, `install`, `echokrautts`, `updateechokrautts`, `installcustomdata(ek)`) have nothing,
  the plugin Backend tab (`NativeEchokrauTtsBuilder.cs`) has nothing.
- Install state (`wrapper/.state/`, owned by `bootstrap.py`): `deps-<group>.done` (venv + foundation),
  `engine-<id>.done` (package importable), `model-<id>[-<lang>][-<variant>].done` (weights present),
  `detection.json` (cached hardware detection). `_migrate_legacy_markers` turns the pre-2026-11-12
  `deps.done`/`model.done` into the per-engine markers.
- venv groups (`src/engines.py`): `classic` = `.venv` (f5, xtts, moss, pocket), `qwen` = `.venv-qwen`
  (qwen-0.6b, qwen-1.7b), `omnivoice` = `.venv-omnivoice`, `cpu` = `.venv-cpu` (pocket on `rocm_win`
  only, `engines.group_for`). The server runs in the venv of the active engine (`step_serve`).
- Weights under `config.models_path`:
  - F5: HuggingFace cache layout (`hf_hub_download(cache_dir=models)`): finetunes per language from
    `config.languages[*].hf_repo`, the `en` base via `F5TTS(hf_cache_dir=models)`, plus its vocoder.
  - XTTS: Coqui `ModelManager(output_prefix=models)`; newer coqui-tts fetches `tts-hub/XTTS-v2` through
    the HF hub. `models/echokraut_custom/` is the user's custom model (installcustomdata), not XTTS's
    base weights.
  - MOSS: `models/moss_tts_nano`, `models/moss_audio_tokenizer_nano`, `models/moss_onnx`.
  - Pocket: `models/pocket/<revision[:12]>`.
  - Qwen: `models/qwen/<repo name>`, one folder per size.
  - OmniVoice: `models/omnivoice/<repo name>`.
  - Whisper (`/asr-check`, `openai/whisper-large-v3-turbo`) sits in the same HF cache and serves every
    engine.
- Docker: one baked `/opt/venv`, no `.state`, weights on the `/data/models` volume.

## Scope

- Shared install-state module in `wrapper/src/` (marker names, venv dir per group, detection backend
  from `detection.json`, trash folders, the `models_dir` safety check); `bootstrap.py` uses it instead
  of its own copies, and purges left-over trash best effort after `_claim_install_folder()` (the one
  intended bootstrap behaviour change).
- Per engine one source of truth for its on-disk weights: a `model_paths(config, engine_id)` next to
  each engine's download code (`spec.model_module` and `spec.optional_model_modules`), covering
  load-time leftovers too (remote-code modules, scratch folders, the legacy coqui folder, old
  revisions/repos of the same engine), plus an `hfcache` helper for HF-cache repo folders (incl.
  `.locks`).
- `src/uninstall.py`: inventory and uninstall of one engine:
  - check order: API key 401 -> not loopback / any `Origin` header (also `null`) / non-local `Host` 403
    -> `Content-Type` not `application/json` 415 -> body missing/mismatched 403 -> unknown id 404 ->
    not managed (no `.state`), unsafe `models_dir` or invalid config entry 409 -> active engine 409 ->
    busy 409; all targets are computed and checked BEFORE any marker is touched;
  - the active engine counts as installed whatever its markers say, and no target may contain the
    running interpreter's `sys.prefix`;
  - removes markers FIRST (model markers of exactly this engine id, engine marker, `deps-<group>` when
    the venv goes), then MOVES every target into a trash folder on the same volume (`<wrapper>/.echokrautts-trash`,
    `<models_path>/.echokrautts-trash`, each with a marker file proving it is ours; a purge runs only on
    a folder with that marker and only after the `models_dir` safety check) with one rename each, then
    deletes the trash. A rename either happens
    completely or not at all, so an interrupted or locked deletion never leaves a venv with a sound
    foundation and a missing engine package (which `step_deps` would "repair" in place with a no-op);
    a target whose rename fails stays intact and is reported in `left`;
  - removes the venv group directory only when no other installed engine lives in that group (group
    via `group_for` and the cached detection backend, so Pocket on `rocm_win` frees `.venv-cpu`); a
    group venv without any installed engine is freed by uninstalling any engine of that group;
  - never removes shared entries: Whisper's cache, `models/xet`, `models/.locks` root, `modules` root,
    `echokraut_custom`, `samples`, any path listed by another installed engine;
  - path guard: a target must resolve STRICTLY below `models_path` (or be one of the wrapper's own
    `.venv-*` dirs), must not equal, contain or sit inside a shared path; comparison case-insensitive on
    Windows, after resolving junctions/symlinks; `models_path` itself must not be a filesystem root, the
    user's home, the wrapper root or an ancestor of it (else 409 `unsafe_models_dir`);
  - sizes count only bytes that deleting would free: files with `os.lstat().st_nlink == 1` (uv
    hardlinks venv files from its global cache on Windows/Linux; `DirEntry.stat()` reports 0 links on
    Windows, so it is not used for this), no symlink following; `freed_bytes` = bytes of the targets
    that left their place (renamed into trash or deleted), trash left over is reported as
    `trash_bytes` in `GET /engines` and as reason `trash_pending` in `left`;
  - a target the guard refuses for good (e.g. a junction to another drive) makes the engine
    `removable: false` with `blocked_by` in the inventory, instead of offering a button that fails;
  - idempotent: a second call, or a call for an engine without marker but with orphaned weights,
    removes what is still there and reports it;
  - Windows: read-only bit cleared and retried once, long paths, `left` lists what stayed;
  - reports `freed_bytes`, the free space before/after per distinct volume (`disk`), removed and
    left-over paths (relative to the wrapper root / models dir), and logs one developer NDJSON line.
- HTTP: `GET /engines` (inventory, computed off the event loop, tolerant of vanishing entries, cached
  until the next uninstall or 60 s) and `POST /engines/{id}/uninstall` with a JSON body
  `{"confirm": "<id>"}` and a mandatory `Content-Type: application/json` (a cross-site page can send
  that only after a CORS preflight, which the server never grants; any `Origin`, `null` included, is
  refused). The handler reads the body itself (no Pydantic model, which would answer 422 before the
  planned order). Both behind the API key
  dependency and both loopback-only. Machine-readable `reason` codes so the plugin localizes its own
  texts. `/health` gains `features: ["engines"]` so the plugin can tell an old wrapper (404 without
  `reason`) from `unknown_engine`.
- Docs: HTTP API reference, README API section, bootstrap CLAUDE.md (revised 2026-11-12 decision),
  `wrapper/src/CLAUDE.md`, `docs/claude/hfcache.md`, `docs/claude/engines.md`.

## Out of scope

- The plugin Backend tab UI and its localized texts (follow-up plan in the echokraut repo, next prompt
  with `--project echokraut`), the installer (no new mode: the HTTP path needs none).
- A bootstrap/CLI uninstall mode (decided 2026-12-07: HTTP only).
- `uv pip uninstall` of engine packages inside a shared venv (decided 2026-12-07: weights + marker only).
- Removing the active engine, the shared Whisper model, the custom XTTS model, samples, `.uv`, `.state`.
- Docker installs (reported as not managed).
- The 0.0.3.2 release follow-up, the CI standardisation (`ci-verify` marker).

## Acceptance criteria

- [x] `GET /engines` lists every engine of `engines.KNOWN_BACKENDS` with `installed`, `active`, `group`,
      `model_bytes`, `venv_bytes` (freed with the venv, 0 when the group stays) and `removable`
      (`managed and not active and (installed or model_bytes + venv_bytes > 0)`); a test with a fake
      install tree checks the concrete values.
- [x] Refusals, each with nothing deleted and covered by a test: 401 wrong/missing key when one is
      configured; 403 `not_local` (non-loopback client, `request.client` missing), 403 `cross_origin`
      (any `Origin` header, `null` included; a `Host` that is not localhost/127.0.0.1/[::1]), 415 without
      `Content-Type: application/json`, 403 `confirm_mismatch` (body missing or not the same id); 404
      `unknown_engine`; 409 `not_managed`; 409 `unsafe_models_dir`; 409 `invalid_config` (e.g. a repo id
      `x/..`); 409 `active_engine`; 409 `busy` while another uninstall runs; IPv4-mapped loopback
      (`::ffff:127.0.0.1`) is accepted.
- [x] Uninstalling xtts while f5 is installed and active removes the XTTS weights (incl. the legacy coqui
      folder) and `engine-xtts`, keeps `.venv`, `deps-classic` and every F5 file; uninstalling the last
      installed engine of a group (omnivoice) also removes `.venv-omnivoice` and `deps-omnivoice` (tests).
- [x] Pocket on detection backend `rocm_win` frees `.venv-cpu`; on `cuda` it keeps `.venv`; every
      Pocket revision folder goes (tests).
- [x] Whisper's cache folder, `models/xet`, `models/echokraut_custom`, `samples/`, and a path still
      listed by another installed engine survive every uninstall; an active engine WITHOUT marker still
      keeps its venv, and a target containing `sys.prefix` is refused (tests).
- [x] Path guard (tests): a `qwen_models` repo id like `x/..` or an empty segment never deletes
      `models/` or anything outside the engine's own folder; a `models_dir` set to a filesystem root, the
      home or the wrapper root answers 409 `unsafe_models_dir`; a symlink/junction inside a weight folder
      is removed as a link, its target survives.
- [x] Interruption (tests with an injected rename/remove function, not chmod, so they hold as root in
      CI): a failed rename leaves the target intact and listed in `left`, `status: partial`, markers
      already gone; after a rename succeeded but the trash delete failed, `GET /engines` reports
      `trash_bytes`, and the trash is purged by the next uninstall or bootstrap start; a `.echokrautts-trash`
      without our marker file, or under an unsafe `models_dir`, is never purged; in both cases the bootstrap's `step_deps`/`step_model` (existing test
      fakes) install the engine again.
- [x] A repeated uninstall returns `status: ok` with `freed_bytes: 0`; an engine without marker but with
      weights on disk is listed with its `model_bytes` and can be removed (tests).
- [x] Sizes: a hardlinked file (`os.lstat().st_nlink == 2`) counts 0 bytes, a normal file its size; `disk` lists
      one entry per distinct volume with values from an injected disk-usage function (tests).
- [x] The uninstall code runs on Python 3.11 (no `onexc`, no `Path.walk`): the new and changed test
      files pass under `uv run --no-project --python 3.11 --with pytest,pytest-asyncio,httpx,fastapi,numpy
      python -m pytest` in `wrapper/`.
- [x] `.echokrautts-trash` is ignored by `wrapper/.gitignore` and `.dockerignore`, so it never reaches
      the release zip or the image (test in `test_build_release_zip.py` or a check of the file list).
- [x] `bootstrap.py` uses the shared install-state module; all existing bootstrap tests stay green with
      unchanged expectations.
- [x] Live check on the Windows test machine (NVIDIA), commands run ON the PC over SSH against
      `127.0.0.1` in the separate test install (never the plugin's install on port 8765), with the
      developer present; the f5 server is started as a scheduled task in the test folder so it keeps
      running and avoids os error 448 (elevated SSH session), or by the developer at the PC: f5 active, xtts and qwen-0.6b installed; uninstall qwen-0.6b -> `.venv-qwen`
      and `models/qwen/<0.6b>` gone, reported `freed_bytes` within 5 % of the measured change in free
      disk space; then a start with `--tts-backend qwen-0.6b` re-installs and `/tts` answers 200.
- [x] `VERIFY_LEVEL=quick node .claude/verify.js` green on the final tree.
- [x] Docs updated: `docs/claude/http-api.md` (incl. "loopback check is meaningless behind a local
      reverse proxy"), README HTTP API section, `wrapper/bootstrap/CLAUDE.md`, `wrapper/src/CLAUDE.md`,
      `docs/claude/hfcache.md`, `docs/claude/engines.md`; the `qwen_backend._model_dir` docstring no
      longer calls manual deletion "the only clean-up there is".

## Post-merge checks

- The next prompt for the plugin follow-up plan is stored with `session-cli next --project echokraut`
  and names the API contract (`GET /engines`, `POST /engines/{id}/uninstall` with `confirm` body,
  reason codes, `/health.features`) and that the plugin release test plan
  (`docs/pre-release-ingame-checklist.md`) needs uninstall items before a release.

## Open questions

- Exact on-disk layout of XTTS-v2 with the pinned coqui-tts (Coqui folder `tts/tts_models--...` vs. HF
  cache `models--tts-hub--XTTS-v2`) and of F5's base model + vocoder: T2 determines it from the
  installed package source on the Windows test machine (read-only) and lists both layouts where an
  older install may still hold the other one.
