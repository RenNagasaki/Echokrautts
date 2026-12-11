# Docker-Image + GitHub-Actions
Aus der Root-`CLAUDE.md` verschoben (2026-11-13). Liegt hier, weil `docker/entrypoint.sh`, `images.json` und `matrix.py` hier wohnen;
gilt für `Dockerfile`, `docker-compose*.yml` und `.github/workflows/` im Repo-Root.

## Docker images + GitHub Actions (`Dockerfile`, `docker/`, `.github/workflows/docker-*.yml`)
- **One engine per image (2026-12-10, plan `docker-image-per-engine`).** User decision: as lean as
  possible, one venv + one torch per image. Matrix (12 images) only in `docker/images.json`:
  f5/xtts/qwen-0.6b/qwen-1.7b/omnivoice as `cuda` + `rocm` (no cpu: unusably slow), moss/pocket
  only `cpu` (a GPU torch would be dead weight). Tags `<version>-<engine>-<variant>` +
  `latest-<engine>-<variant>`; aliases `latest` = omnivoice-cuda, `latest-rocm` = omnivoice-rocm,
  `latest-cpu` = pocket-cpu (+ `<version>[-rocm|-cpu]`). Pre-releases: only the full version tag.
  `docker/matrix.py` (stdlib) turns the JSON into the workflow matrix and the tag lists
  (`matrix`, `tags`, `manual-tags`); `tests/test_docker_images.py` holds the JSON against
  `engines.ENGINES` (every engine has an image, GPU-only engines no cpu image, no `auto` as build
  backend, aliases once) and pins concrete tag lists. **A new engine = an entry here**, or it never
  ships as an image (test fails).
- **`gpu_backend` vs `runtime_gpu_backend`.** The build FORCES `cuda|rocm|cpu` (no GPU in the
  builder: `auto` would detect cpu and install CPU torch, Qwen/OmniVoice would be refused). The
  runtime ENV is `auto` on cuda images (nvidia-smi is injected, degrades without `--gpus`), `rocm`
  on rocm (no rocminfo in a slim image), `cpu` on cpu (closes the `--gpus`-on-a-cpu-image trap).
- **The build runs the native bootstrap** (`bootstrap.py --install-only`, env `F5W_TTS_BACKEND`,
  `F5W_GPU_BACKEND`, `F5W_TORCH_VERSION`/`F5W_TORCHAUDIO_VERSION`, `F5W_TORCH_INDEX_OVERRIDE`), so
  install order, pins and verifiers exist ONCE. Before: a hand-kept pip mirror of `step_deps` in the
  Dockerfile. uv comes from the pinned image `ghcr.io/astral-sh/uv:<UV_VERSION>` (`step_uv` takes it
  from PATH); `UV_PYTHON_INSTALL_DIR=/opt/uv-python` because the venv links to the uv-managed
  interpreter (uv prefers managed over the base image's python), copied unchanged to the runtime
  stage. Builder keeps `build-essential` (sdists); uv cache is a BuildKit cache mount.
- **Runtime stage**: copies only the engine venv (`python -m src.container venv` -> exported under
  its `.venv*` name), `/opt/uv-python`, `src`, `bootstrap`, `config.json`, `images.json`;
  `/opt/venv` links to the venv and is first on PATH (passthrough `python` = venv python). Last step
  `bootstrap.py --verify-only` with the build torch versions (rocm: 2.8.0, else checked against the
  2.7.0 default) and `test ! -e /app/wrapper/.state`: a shipped `.state` would make
  `install_state.is_managed()` true and the uninstall endpoint act inside the image. Never `.uv`.
- **Measured on a Docker host (2026-12-10):** pocket-cpu 1.77 GB; omnivoice-cuda, qwen-0.6b-cuda,
  xtts-cuda 12.1 GB each (old all-in-one `latest` 13.3 GB: torch cu128 + nvidia libs dominate, the
  per-engine gain is small); omnivoice-rocm 18.6 GB. Builder layers of one GPU image ~28 GB
  (install + export copy). All built without a GPU; `--verify-only` passed in each.
- **First GitHub run (2026-12-10, manual `docker-build.yml`, all/all, tag `main`, snapshot of
  3b3b2cb):** all 12 green, cpu smoke tests included, `fail-fast` never hit. The stock runner had
  145 GB with 110-113 GB free after `Free disk space`; after the build: cpu 38-41 GB used, cuda
  65-69 GB, rocm 93-95 GB (50-52 GB left), so rocm has room. Job times: moss-cpu 4m27, pocket-cpu
  4m52, omnivoice-cuda 11m51, xtts-cuda 14m51, qwen-0.6b/1.7b-cuda 17m42/18m19, f5-cuda 21m15,
  omnivoice-rocm 16m31, qwen-1.7b/0.6b-rocm 19m06/20m36, xtts-rocm 19m40, f5-rocm 29m44 (cold
  GHA cache; the 12 jobs ran in parallel, whole run ~30 min).
- **GPU check of that run (2026-12-10, RTX 3060 12 GB, Kubernetes with the nvidia runtime, German
  sample voices):** `main-xtts-cuda` (fp16) `/health` ok, `/tts` 5.7 s audio, first audio 1.9 s;
  `main-omnivoice-cuda` (16 steps) `/health` ok, `/tts` 1.7 s for a 4.4 s line; the first call on a
  voice without `<voice>.txt` took 50 s (Whisper download + transcription). OmniVoice weights and
  Whisper land in `/data/models` as intended.
- **XTTS weights outside the volume (fixed 2026-12-10, images up to 0.0.3.x affected):** coqui 0.28
  fetches `tts-hub/XTTS-v2` into the default hub cache, and `xtts_backend` never called
  `hfcache.use_models_dir`, so 1.8 GB went to `/root/.cache/huggingface` on every start. Now they land in
  `/data/models/models--tts-hub--XTTS-v2`; existing volumes download XTTS once more (`docs/RELEASE_NOTES.md`).
  **Live-checked 2026-12-10** (xtts-cuda from bb4f09b, Docker host without GPU, empty volume): first
  start 1.8 GB into the volume, ready after 66 s; restart AND a freshly created container on the same
  volume: no download (weights check 0.5 s, blobs untouched), ready after 16 s. `/engines`
  `model_bytes` 1,876,060,822; `uninstall.uninstall` (managed state, other engine active) freed exactly
  that, `left` empty. Only hf_xet logs (~260 KB, self-pruning) still go to `/root/.cache/huggingface/xet/logs`.
- **ROCm** images: torch 2.8.0 from `rocm6.4` (rocm6.4 has no 2.7.x; 6.3 predates RDNA4; 2.8 is the
  last torchaudio whose `load` decodes without torchcodec/FFmpeg). Compose passes `/dev/kfd` +
  `/dev/dri` + `group_add: video,render`. **Untested on AMD hardware** for every engine (user:
  assumed to work). Native Windows AMD (rocm_win) is the bootstrap's job, not an image.
- Weights are **never baked in** (non-commercial licenses); they land in `/data/models` on first
  start, `HEALTHCHECK --start-period=45m` because of that. Volumes `/data/samples` + `/data/models` +
  `/data/cache` (response cache, `F5W_RESPONSE_CACHE_DIR=/data/cache/tts`, since 2026-12-11),
  live-checked 2026-12-11 (pocket-cpu built from a3ac715, `-1`, named volumes): miss, container
  recreated, same request hit with identical bytes and no generation; startup line says never deleted,
  `TTS_HOME=/data/models`. One models volume can serve several engine images.
- **Workflows**: `docker-release.yml` (`release: published` + `workflow_dispatch` version/latest)
  builds all 12; `docker-build.yml` (manual: engine, variant, tag) pushes
  `<tag>-<engine>-<variant>` + `sha-<commit>-<engine>-<variant>`, never latest. Both: `prepare` job
  checks out and calls `python3 docker/matrix.py`; workflow inputs reach `run:` via `env:` (no
  inline `${{ }}` in shell); GHCR auth `GITHUB_TOKEN`; owner lower-cased; `Free disk space` + `df -h`
  after the build; cache `type=gha,scope=<engine>-<variant>,mode=min` (12 scopes with `mode=max`
  would blow the 10 GB repo cache). Smoke test for every cpu image: passthrough import + create_app,
  and a mismatching `F5W_TTS_BACKEND` must exit 2 naming `:latest-<other>-`.
- Compose files pick the image as `${ECHOKRAUTTS_TAG:-latest}-${ECHOKRAUTTS_ENGINE:-<default>}-<variant>`
  (cuda/rocm default omnivoice, cpu default pocket); `ECHOKRAUTTS_TAG` keeps its meaning (version).

## Entrypoint + `src/container.py`
- `docker/entrypoint.sh` modes: `serve` (default) = `check` -> `eval` of `env` exports -> download
  (unless `ECHOKRAUTTS_SKIP_DOWNLOAD=1`) + voice pack -> `exec /opt/venv/bin/python -m uvicorn`;
  `download` = same without the server; anything else = passthrough without check (debuggable).
- **Order is load-bearing:** `check` BEFORE the exports, otherwise `env` sets `F5W_TTS_BACKEND` to the
  image engine and a user's mismatch is never seen. `exports="$(...)"; eval "$exports"` instead of
  `eval "$(...)"`, so `set -e` catches a failing `env` (else `USE_HUB_KERNELS=0` silently missing).
- `src/container.py` runs with the SYSTEM python (`/usr/local/bin/python3`, stdlib only; imports
  `engines`, `install_state`, `gpu_detect`, `config`, no torch). `check` exits 2 on: other engine in
  `F5W_TTS_BACKEND` (message names the full tag, e.g. `ghcr.io/rennagasaki/echokrautts:latest-xtts-cuda`),
  unknown id, no image published for the engine, and `engines.install_refusal` after runtime GPU
  detection (OmniVoice/Qwen without `--gpus` gets a hint; Pocket + `ja`; OmniVoice steps). Reasons
  rendered in English. `download` runs `EngineSpec.model_module` (per-language with
  `--active-language`) + `optional_model_modules` (non-fatal) with the venv python and
  `F5W_TTS_BACKEND` + `runtime_env` in the child env. `venv` prints the engine venv dir.

## Voice-Pack beim Container-Start (`wrapper/src/voicepack.py`)
- `src/voicepack.py` — first-start voice download. `ensure_voicepack(config, opener=None)` is a no-op
  when `samples` already holds **audio** (sidecar `.txt` files alone do NOT count — that folder is
  still unusable) or when `voicepack_auto_download` is false; otherwise it fetches the newest pack
  and unpacks it into `samples_path`. **`pick_release` filters by TAG PREFIX
  (`EK-VoicePack-`), never GitHub's `/releases/latest`** — that repo also publishes plugin releases,
  and the newest release overall is usually one (verified live 2026-08-07: newest = `0.19.3.0`,
  picked = `EK-VoicePack-1.1.0`). `version_key` compares numerically per segment so `1.10.0` beats
  `1.9.0`. Drafts/prereleases skipped. The asset is **streamed to a `.part` file next to the samples
  folder** (>100 MB — not held in memory; a partial file must never look like content, and it is
  removed in a `finally`), progress every ~5%. `_safe_members` is a **zip-slip guard**: absolute
  paths, `..` and anything resolving outside the target are skipped, not trusted. **Never raises** —
  no voices is recoverable by dropping in a wav, a wrapper that refuses to start is not.
  ⚠ **NUR aus `docker/entrypoint.sh` aufgerufen — der native Bootstrap holt seit 2026-09-10 KEINE
  Stimmen mehr** (User-Entscheidung: „Docker sollte voicepack selber laden, standalone nicht“). Die
  Stimmen gehören dem Echokraut-Plugin, das sie selbst installiert, und eine native Installation wird
  immer von diesem Plugin gefahren — der Wrapper wäre dort ein zweiter Schreiber im selben Ordner.
  Im Container gibt es kein Plugin und ein leeres Volume macht jedes `/tts` zu einem 404, deshalb
  bleibt der Weg dort. Ein Test in `test_bootstrap_repair.py` prüft die abgesetzten BEFEHLE, nicht die
  Existenz des Moduls — das Modul bleibt ja, also würde nur der Aufruf einen Rückfall verraten.
  Entry point `python -m src.voicepack`. **Live-verified
  2026-08-07:** 523 files (260 wav + 262 txt sidecars + 1 csv, flat, no top-level folder) in ~5 s,
  `SampleService` then lists 260 voices; rerun skips; no `.part` left behind.
