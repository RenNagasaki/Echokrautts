# Docker image per engine and hardware variant

Implementation plan: [2026-12-10-docker-image-per-engine](../plans/2026-12-10-docker-image-per-engine.md)

## Goal

Every engine the wrapper knows (`engines.KNOWN_BACKENDS`: f5, xtts, moss, pocket, qwen-0.6b, qwen-1.7b,
omnivoice) can be run from a published Docker image. Each image carries exactly ONE engine on ONE
hardware variant, so an image holds one venv with one torch and nothing else (as lean as possible).
The Docker build installs through the same bootstrap sequence as the native install, so there is
one install path and one set of verifications instead of a second copy in the Dockerfile.

## Starting point

- `Dockerfile` builds ONE `/opt/venv` with f5-tts + coqui-tts + MOSS through its own pip sequence
  (a hand-kept mirror of `bootstrap._install_engines`). Three variants via build args:
  cuda (`latest`, `<version>`), cpu (`latest-cpu`), rocm (`latest-rocm`, torch 2.8.0 + rocm6.4).
- Pocket, Qwen 0.6B/1.7B and OmniVoice are not in any image. Qwen and OmniVoice need their own venv
  groups (transformers==5.15.1 / ==5.25.1), Pocket lives in the classic group.
- `docker/entrypoint.sh` maps `F5W_TTS_BACKEND` to a download module by a hand-written `case`;
  any unknown value (e.g. `qwen-0.6b`) falls through to the F5 download, then the server fails late.
- `engines.ENGINES` already holds per engine: venv group, `model_module`, `optional_model_modules`,
  `gpu_backends`. `gpu_detect` accepts a forced `gpu_backend` (cuda/cpu/rocm) and
  `torch_index_override`; `config` takes `torch_version`/`torchaudio_version`.
- `.github/workflows/docker-release.yml` and `docker-build.yml` each hard-code a 3-entry matrix.
- `README.md` line ~39 says the launchers pick only via `--tts-backend f5` / `xtts` / `moss`.

## Scope

- Image matrix (decided by the developer 2026-12-10):

  | Engine | Variants | Tag per variant |
  |---|---|---|
  | f5, xtts, qwen-0.6b, qwen-1.7b, omnivoice | cuda, rocm (no cpu) | `<engine>-cuda`, `<engine>-rocm` |
  | moss, pocket | cpu only | `<engine>-cpu` |

  12 images. Versioned tags `<version>-<engine>-<variant>`, moving tags `latest-<engine>-<variant>`.
  Aliases: `latest` = omnivoice-cuda, `latest-rocm` = omnivoice-rocm, `latest-cpu` = pocket-cpu
  (and `<version>`, `<version>-rocm`, `<version>-cpu` the same for that version). The developer
  accepts that `latest` changes engine (was XTTS, becomes OmniVoice: GPU only, needs an exact
  transcript per voice) and `latest-cpu` becomes Pocket (no Japanese).
  ROCm is assumed to work for every GPU engine (developer decision; untested on hardware).
- Terms: "engine" = TTS id (`--tts-backend`), "variant" = tag part cuda|rocm|cpu, "gpu_backend" = the
  backend FORCED at build time (cuda|rocm|cpu, never auto), "runtime_gpu_backend" = the image's
  runtime `F5W_GPU_BACKEND` (cuda images: `auto`, see `docker/CLAUDE.md` why; rocm: `rocm`; cpu: `cpu`).
- `docker/images.json` is the single source of the matrix (engine, variant, gpu_backend,
  runtime_gpu_backend, torch index/version, aliases). `docker/matrix.py` (stdlib) turns it into the
  workflow matrix and the tag lists; both workflows call it. Unit tests hold the file against
  `engines.ENGINES` and check concrete tag lists.
- One shared refusal function `install_refusal(spec, backend, config)` (stdlib), used by `bootstrap.step_deps` and `container.py check`, so the rules exist once.
- `EngineSpec.runtime_env` (new field): environment the engine's server needs (omnivoice:
  `USE_HUB_KERNELS=0`). `bootstrap._server_env` and the container read it from there instead of a
  group check.
- Bootstrap: `--install-only` (steps uv, python, detect, deps for the active engine, exit 0; no model
  download, no serve) and `--verify-only` (foundation + active engine verifiers against the existing
  group venv, no install; exit 0/1). Neither is a `Config` field.
- Dockerfile: builder takes uv from a pinned `ghcr.io/astral-sh/uv` image, sets
  `UV_PYTHON_INSTALL_DIR=/opt/uv-python`, runs `bootstrap.py --install-only` with the build-forced
  gpu_backend and torch index/version, keeps `build-essential`. The runtime stage copies only the
  engine's venv (keeping its `.venv*` name under `/app/wrapper`), `/opt/uv-python`, `src`,
  `bootstrap`, `config.json`, `docker/images.json`; never `.state`, `.uv` or the uv cache (a `RUN test`
  guards `.state`, otherwise the uninstall endpoint would act inside the image). `/opt/venv` links to
  the engine venv and is first on `PATH` (passthrough `python` stays the venv python, as today).
  `ENV F5W_TTS_BACKEND=<engine>`, `ECHOKRAUTTS_ENGINE`, `ECHOKRAUTTS_VARIANT`, runtime gpu backend.
  A final `RUN bootstrap.py --verify-only` in the runtime stage fails the build if the copy is broken.
  The old pip sequence and its hand-kept verify block go away.
- New module `wrapper/src/container.py` (stdlib only, run by the entrypoint with the base image's
  SYSTEM python), called by `docker/entrypoint.sh`:
  - `check`: refuses, BEFORE any download, a `F5W_TTS_BACKEND` that differs from the image engine
    (message names the full tag of an image with the requested engine), an unknown engine id, and
    what the native bootstrap refuses before installing: `unsupported_device_reason` (after GPU
    detection at runtime, e.g. OmniVoice without `--gpus`), `unsupported_language_reason` (Pocket +
    `ja`), `omnivoice_steps_reason`. Runs also when `ECHOKRAUTTS_SKIP_DOWNLOAD=1`.
  - `env`: prints `export` lines for `F5W_TTS_BACKEND` and `EngineSpec.runtime_env`.
  - `download`: the image engine's `model_module` (+ `optional_model_modules`, non-fatal), per-language
    engines with the configured language, run with the venv python and `F5W_TTS_BACKEND` set.
  - `venv`: prints the engine's venv dir (used by the Dockerfile for the export and the link).
  The hand-written `case` in the entrypoint goes away.
- Compose files select the engine by tag:
  `ghcr.io/rennagasaki/echokrautts:${ECHOKRAUTTS_TAG:-latest}-${ECHOKRAUTTS_ENGINE:-<default>}-<variant>`
  (cuda default omnivoice, rocm default omnivoice, cpu default pocket). `ECHOKRAUTTS_TAG` keeps its
  documented meaning (version). No `F5W_TTS_BACKEND` default any more. The rocm file's
  "`F5W_GPU_BACKEND=cpu` fallback" comment is limited to f5/xtts.
- Workflows: GHA cache `mode=min` per scope `<engine>-<variant>` (12 scopes with `mode=max` would
  exceed the 10 GB cache). Smoke test for every cpu image, including a mismatch `check` expecting exit 2.
- Docs: README Docker section (tag table, compose usage, migration table old tag -> new tag with the
  transcript/GPU caveats, `F5W_TTS_BACKEND` row, F5 download size per language, release workflow text),
  README line ~39 (all seven `--tts-backend` values), Dockerfile header, `docker/CLAUDE.md`,
  `wrapper/bootstrap/CLAUDE.md`, `wrapper/src/CLAUDE.md`, root `CLAUDE.md` where it describes the
  image. LABEL licence corrected to AGPL-3.0.

## Out of scope

- README intro and `.github/about.json`.
- Plugin changes (Echokraut), `engines.json`.
- Publishing a release or tagging; running the GitHub workflows (needs a push, the developer pushes).
- Deleting old tags from GHCR.
- Native install behaviour other than the two new switches and `_server_env` reading `runtime_env`.
- GPU runtime tests (no GPU on the Docker host).

## Acceptance criteria

- [x] `docker/images.json` lists exactly the 12 images of the matrix with the three aliases;
      `test_docker_images.py` fails when an engine of `engines.ENGINES` has no image, when an engine
      with non-empty `gpu_backends` gets a cpu image, when a gpu_backend is `auto`, or when an alias is
      missing or duplicated; `docker/matrix.py` tag lists are tested with concrete values (release,
      prerelease, alias, manual tag).
- [x] `bootstrap.py --install-only` installs and verifies the active engine's group and exits 0
      without `step_model`/`step_serve`; `--verify-only` installs nothing and exits 1 on a failing
      verifier; a fatal error still exits 1 with the NDJSON error. Covered by tests.
- [x] `EngineSpec.runtime_env` exists, omnivoice carries `USE_HUB_KERNELS=0`, `_server_env` takes it
      from there (no group check left for it in the bootstrap). Covered by tests.
- [x] `src/container.py`: mismatch, unknown id, GPU-only engine on detected cpu, unsupported language
      and invalid OmniVoice steps each exit 2 with their message and run no download; the mismatch
      message contains the full tag (e.g. `ghcr.io/rennagasaki/echokrautts:latest-xtts-cuda`); download
      commands come from `EngineSpec`; optional download failure is not fatal; `venv` per group is
      correct. Covered by tests.
- [x] `docker/entrypoint.sh` has no per-engine `case`; modes `serve`, `download` and passthrough
      behave as before; `check` runs before the engine exports and also with
      `ECHOKRAUTTS_SKIP_DOWNLOAD=1`.
- [x] The Dockerfile contains no engine-specific pip install; both workflows build their matrix and
      tags through `docker/matrix.py`.
- [x] On the Docker host (context `docker-host`): `pocket-cpu` builds, starts with an empty named
      volume, reaches `/health` ready and answers one `/tts` with audio; started with
      `F5W_TTS_BACKEND=xtts` it stops with the mismatch message; with `F5W_LANGUAGE=ja` it stops with
      the language message; with `ECHOKRAUTTS_SKIP_DOWNLOAD=1` + mismatch it still stops; passthrough
      `python -c "import torch, pocket_tts"` works. Size recorded.
- [x] On the Docker host: `omnivoice-cuda`, `qwen-0.6b-cuda`, `xtts-cuda` and `omnivoice-rocm` build
      (no GPU run); `omnivoice-cuda` started without a GPU stops with the device message before any
      download. Sizes recorded; each cuda image is below the uncompressed size of the last published
      `ghcr.io/rennagasaki/echokrautts:latest` pulled on the Docker host.
- [x] README: Docker tag table matches `docker/images.json`, line ~39 names all seven engines, the
      migration table for the old `latest`/`latest-cpu`/`latest-rocm` is there.
- [x] `VERIFY_LEVEL=quick node .claude/verify.js` green on the final tree.

## Results (Docker host, 2026-12-10)

- pocket-cpu: 1.77 GB; empty named volumes -> voice pack EK-VoicePack-1.1.0 fetched, `/health` ok
  (tts_backend pocket, cpu) after ~40 s, `/tts` 200 with 80640 bytes PCM (~1.7 s).
  `F5W_TTS_BACKEND=xtts` -> exit 2 "... use ghcr.io/rennagasaki/echokrautts:latest-xtts-cuda ...";
  `F5W_LANGUAGE=ja` -> exit 2 "Pocket TTS has no model for language 'ja' ..."; same mismatch with
  `ECHOKRAUTTS_SKIP_DOWNLOAD=1` -> exit 2; passthrough `python -c "import torch, pocket_tts"` ->
  `/opt/venv/bin/python 2.7.0+cpu`.
- Baseline `ghcr.io/rennagasaki/echokrautts:latest` (pulled): 13.3 GB.
- omnivoice-cuda 12.1 GB, qwen-0.6b-cuda 12.1 GB, xtts-cuda 12.1 GB, omnivoice-rocm 18.6 GB; every
  build passed `--verify-only`.
- omnivoice-cuda without GPU: refused before any download ("OmniVoice needs an NVIDIA graphics
  card ... start it with --gpus all"); its exit code was not captured by the run script (zsh
  PIPESTATUS), the same check path returned 2 in the pocket runs.

## Post-merge checks

- After the developer's push: manual "Docker build" workflow on GitHub for `pocket-cpu`,
  `omnivoice-cuda` and `omnivoice-rocm` runs green; runner `df -h` after the rocm build recorded.
- GPU runtime of the cuda images (`--gpus all`) on a real NVIDIA host: `/health` ready + one `/tts`.

## Open questions

None.
