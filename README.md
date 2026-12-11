# Echokrautts

A lightweight, plug-and-play Python wrapper around seven **voice-cloning TTS** engines —
[OmniVoice](https://github.com/k2-fsa/OmniVoice),
[Qwen3-TTS 1.7B and 0.6B](https://github.com/andimarafioti/faster-qwen3-tts),
[XTTS-v2](https://huggingface.co/coqui/XTTS-v2), [F5-TTS](https://github.com/SWivid/F5-TTS),
[Pocket TTS](https://github.com/kyutai-labs/pocket-tts) and the CPU-friendly
[MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) —
that a host application (e.g. a C#/Dalamud plugin) starts as a **separate process** and drives
over stdout (NDJSON events) and HTTP (streaming PCM). It provides zero-shot voice cloning with
sentence-level streaming, a VRAM-aware worker pool, and self-contained installation via
[`uv`](https://github.com/astral-sh/uv) — no system Python or git required.

The wrapper lives in [`wrapper/`](wrapper/), and the licenses of everything it installs are in
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Quick start

The simplest entry point is the one-click launcher in the repo root — it fetches `uv`, installs
everything on first run, then serves. There is one launcher pair per TTS backend:

```bash
start-f5tts.bat        # Windows, F5-TTS backend (visible window, pauses at the end)
./start-f5tts.sh       # Linux/macOS, F5-TTS backend
start-xtts.bat         # Windows, XTTS-v2 backend
./start-xtts.sh        # Linux/macOS, XTTS-v2 backend
start-moss.bat         # Windows, MOSS-TTS-Nano backend
./start-moss.sh        # Linux/macOS, MOSS-TTS-Nano backend
start-pocket.bat       # Windows, Pocket TTS (Kyutai, CPU; one model per language)
./start-pocket.sh      # Linux, Pocket TTS
start-qwen-0.6b.bat    # Windows, Qwen3-TTS 0.6B (NVIDIA; AMD/ROCm experimental)
./start-qwen-0.6b.sh   # Linux, Qwen3-TTS 0.6B
start-qwen-1.7b.bat    # Windows, Qwen3-TTS 1.7B (more VRAM, sounds better)
./start-qwen-1.7b.sh   # Linux, Qwen3-TTS 1.7B
start-omnivoice.bat    # Windows, OmniVoice (NVIDIA; AMD/ROCm experimental)
./start-omnivoice.sh   # Linux, OmniVoice
```

The launcher picks (via `--tts-backend f5` / `xtts` / `moss` / `pocket` / `qwen-0.6b` / `qwen-1.7b` /
`omnivoice`) which engine is installed and loaded. Only the **selected engine** (and, for F5, the selected language) is installed and downloaded. Switching engine or language is a restart; the bootstrap notices what is missing and installs or downloads just that (a few hundred MB to a few GB, with the usual progress events). Weights of engines you no longer use stay on disk until you delete them yourself (`wrapper/models/`). All launchers forward extra arguments, e.g. `start-xtts.bat --language en` or `start-omnivoice.bat --omnivoice-steps 8`.

Under the hood these call `wrapper/bootstrap/install_win.ps1` / `install_linux.sh` (which fetch `uv`)
with `--start --tts-backend <…>`. A host process that already has a Python can run the bootstrap directly:

```bash
python wrapper/bootstrap/bootstrap.py --start --parent-pid <host_pid>
```

The bootstrap runs a fixed 6-step sequence (obtain `uv` → pin Python → detect GPU → install deps →
preload models → serve) and reports each step as an NDJSON `progress` event on stdout. When the
server is listening it emits a `ready` event with host/port/backend. Human-readable `message` texts of
`progress`/`log`/`error` events follow the client language (`--ui-language`, default: `--language`;
en/de/fr/ja, else English); localized events also carry a stable `key` — match on that, never on the text. **Only the active engine and
its weights are installed** (see [TTS backends](#tts-backends)); a switch installs the next one on
the following start.

### Why torch is pinned to 2.7.x

`torch`/`torchaudio` are pinned (configurable via `torch_version`/`torchaudio_version`). Newer
torchaudio routes `torchaudio.load` through **torchcodec**, which requires system **FFmpeg** shared
libraries — an external, non-self-contained dependency. On 2.7.x, `torchaudio.load` still uses the
bundled-libsndfile **soundfile** backend, so the wrapper installs and runs with **no external
binaries**. The TTS engines declare `torchcodec` as a dependency but never import it (they only call
`torchaudio.load`), so the bootstrap re-pins torch after the deps install and drops the unused
torchcodec. Bump the pins deliberately and re-verify the soundfile path if you change them. The
container images are installed by the same bootstrap, so the same pin and re-pin apply there.

## Docker

The container is the same wrapper, installed at **build** time by the same bootstrap as a native
machine (`bootstrap.py --install-only`). What is left at runtime is downloading the model weights
into the volume and serving. **Every image carries exactly one engine on one hardware variant** —
one venv, one torch, nothing else — so a switch of engine is a switch of image, not an environment
variable.

### Images

All images live at `ghcr.io/rennagasaki/echokrautts`. The tag is `<version>-<engine>-<variant>`,
moving with each release as `latest-<engine>-<variant>`:

| Engine | NVIDIA (CUDA cu128) | AMD (ROCm 6.4, experimental) | CPU |
| --- | --- | --- | --- |
| OmniVoice | `latest-omnivoice-cuda` · alias **`latest`** | `latest-omnivoice-rocm` · alias **`latest-rocm`** | — |
| Qwen3-TTS 1.7B | `latest-qwen-1.7b-cuda` | `latest-qwen-1.7b-rocm` | — |
| Qwen3-TTS 0.6B | `latest-qwen-0.6b-cuda` | `latest-qwen-0.6b-rocm` | — |
| XTTS-v2 | `latest-xtts-cuda` | `latest-xtts-rocm` | — |
| F5-TTS | `latest-f5-cuda` | `latest-f5-rocm` | — |
| Pocket TTS | — | — | `latest-pocket-cpu` · alias **`latest-cpu`** |
| MOSS-TTS-Nano | — | — | `latest-moss-cpu` |

Aliases also exist per version (`<version>`, `<version>-rocm`, `<version>-cpu`). Pre-releases only
get the full `<version>-<engine>-<variant>` tag. The GPU engines have no CPU image (they are
unusably slow there), the CPU engines no GPU image (a GPU torch would only add gigabytes).

| Variant | Requires on the host |
| --- | --- |
| `-cuda` | NVIDIA driver + [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), `--gpus all` |
| `-rocm` | amdgpu kernel driver, `/dev/kfd` + `/dev/dri`; on Windows: WSL2 + Docker Desktop. Untested on real AMD hardware. |
| `-cpu` | nothing |

There is no `nvidia/cuda` base image: the cu128 torch wheels bring their own CUDA runtime, exactly
like the bare-metal install, and the driver is injected by the container toolkit. The same holds for
ROCm — the rocm wheels carry the ROCm userspace, the host only provides the kernel driver.

**GPU coverage.** The CUDA images need no per-card tag: `torch 2.7.0+cu128` is compiled for
`sm_50 … sm_120`, i.e. Maxwell (GTX 900) through Blackwell (RTX 50xx). The limiting factor is the
host driver, not the card — CUDA 12.x wants ≥ 525 (Linux) / the R525 branch (Windows), and newer
cards need a newer driver anyway. The ROCm images target RDNA3/RDNA4 (RX 7900 XTX/XT, RX 9070/XT and
the matching Pro/Instinct parts); older AMD cards and every AMD GPU under native Windows still land
on CPU (see [AMD GPUs](#amd-gpus)).

**Coming from the old all-in-one images.** Up to now one image held XTTS, F5 and MOSS and
`F5W_TTS_BACKEND` chose between them. The moving tags now point at single-engine images:

| You used | Now you get | To keep your engine |
| --- | --- | --- |
| `latest` (XTTS by default) | OmniVoice — GPU only, needs a transcript (`<name>.txt`) next to every voice that matches the clip exactly | `latest-xtts-cuda` (or `latest-f5-cuda`) |
| `latest-cpu` (XTTS on the CPU) | Pocket TTS — no Japanese | `latest-moss-cpu` for all languages; XTTS and F5 have no CPU image any more |
| `latest-rocm` (XTTS) | OmniVoice on ROCm | `latest-xtts-rocm` |
| `F5W_TTS_BACKEND=…` in your compose file | the container stops and names the image to use | delete the variable, pick the engine via the tag (`ECHOKRAUTTS_ENGINE`, see below) |

### Getting it running

```bash
curl -O https://raw.githubusercontent.com/RenNagasaki/Echokrautts/main/docker-compose.yml
mkdir -p samples models                      # bind-mount targets, see below
docker compose up -d                         # OmniVoice on NVIDIA
ECHOKRAUTTS_ENGINE=xtts docker compose up -d # another engine = another image
docker compose logs -f                       # first start downloads the weights
curl localhost:8765/health
```

CPU host: `docker-compose.cpu.yml` (Pocket by default, `ECHOKRAUTTS_ENGINE=moss` for MOSS); AMD:
`docker-compose.rocm.yml`. Pin a version with `ECHOKRAUTTS_TAG=0.0.4.0`; the compose files build the
tag as `${ECHOKRAUTTS_TAG:-latest}-${ECHOKRAUTTS_ENGINE}-<variant>`.

### What you have to set

**Volumes — three, and all of them matter.** Everything else in the image is read-only.

| Container path | What belongs there | If you skip it |
| --- | --- | --- |
| `/data/samples` | Your voice samples. Either `<name>.wav` (also `.flac`/`.mp3`) or a folder `<name>/` holding several clips of the same voice — one is picked at random per request. The request only uses the **stem**, so `X`, `X.wav` and `X.mp3` all resolve to the same voice. OmniVoice and F5 also need `<name>.txt` with the transcript. Empty on first start → the container fetches the [Echokraut voice pack](#voice-samples) into it. | The voice pack is re-downloaded on every `docker run` and lost with the container. |
| `/data/models` | Model weights plus the HuggingFace and Coqui caches. Deliberately **not** baked into the image: the weights are non-commercially licensed (F5 finetunes CC-BY-NC-4.0, XTTS-v2 CPML, …), so the container fetches its engine's weights on first start: F5 one language finetune (about 1.3 GB, `F5W_LANGUAGE`), XTTS about 2 GB, MOSS about 1 GB (model, codec and its ONNX export), OmniVoice about 3.3 GB, Qwen 0.6B about 2.3 GB, Qwen 1.7B about 4.5 GB, Pocket one small model per language. One folder can be shared by several engine images; each fetches only its own weights. | Works, but every `docker run` re-downloads up to several GB into the container's throwaway layer. |
| `/data/cache` | Generated speech of the [response cache](#response-cache) (`/data/cache/tts/<engine>/`). Holds audio cloned from your voices, including voices sent inline. Safe to delete at any time. | Works, but every recreated container (`docker compose pull && docker compose up -d`) generates every line again. |

**Port.** The server listens on `8765` inside the container (`EXPOSE 8765`); publish it with
`-p 8765:8765` or the compose `ports:` entry. Change the *inside* port with `F5W_PORT` only if you
have a reason to — publishing a different host port is the usual way.

**Environment.** Every `F5W_*` variable is a field of `wrapper/config.json`, upper-cased — there is
no separate Docker configuration schema. The ones that actually matter in a container:

| Variable | Image default | Meaning |
| --- | --- | --- |
| `F5W_TTS_BACKEND` | the image's engine | Set by the image (`ECHOKRAUTTS_ENGINE`), leave it unset. A different value stops the container before any download, with the tag of an image that carries the engine you asked for. |
| `F5W_LANGUAGE` | `de` | F5 and Pocket: which model is loaded (and downloaded) at startup. Others: the fallback when a request omits `language`. An engine without that language (Pocket + `ja`) stops the container before any download. |
| `F5W_UI_LANGUAGE` | unset (= `F5W_LANGUAGE`) | Language of the NDJSON log/progress/error texts (`en`/`de`/`fr`/`ja`, anything else → English). |
| `F5W_OMNIVOICE_STEPS` | `16` | OmniVoice only: diffusion steps per line (`--omnivoice-steps`, config `omnivoice_steps`). Any integer 4–64 is accepted, other values stop the start with an error; `8` is fastest, `16` the default, `32` the slowest. See [OmniVoice specifics](#omnivoice-specifics). |
| `F5W_XTTS_FP16` | unset (`false`) | XTTS images: half precision, ~1.4× faster on the GPU. Other engines ignore it. |
| `F5W_API_KEY` | unset | Requires `Authorization: Bearer <key>` on every endpoint. **Set it if the port is reachable from anywhere but the host** — the server binds `0.0.0.0`. |
| `F5W_MAX_WORKERS` | `1` | Worker-pool ceiling. Each worker is a full model copy on the device, and one request is served by exactly one worker — more workers buy **concurrency, not speed**. Raise it only if several requests really arrive at once; free VRAM (`(free − reserve) ÷ per_job`) may still cap the count lower. `null` = derive it from VRAM, at most 4. |
| `F5W_VOICEPACK_AUTO_DOWNLOAD` | `true` | Fetch the Echokraut voice pack when the samples volume is empty. Set `false` if you only ever use your own voices. |
| `F5W_RESPONSE_CACHE_MINUTES` | `5` | Identical `/tts` requests within the window get the same PCM again from disk, also after a restart, and join a run that is still going (see [Response cache](#response-cache)). `0` = off, `-1` = keep forever. |
| `F5W_RESPONSE_CACHE_DIR` · `F5W_RESPONSE_CACHE_SWEEP_MINUTES` · `F5W_RESPONSE_CACHE_STALE_DAYS` | `/data/cache/tts` · `10` · auto | Where cached lines live, how often expired ones are deleted, and after how many unused days the lines of old settings are deleted with `-1` (auto = never in Docker). |
| `F5W_RATE_LIMIT_PER_HOUR` · `F5W_RATE_LIMIT_PER_IP_PER_HOUR` | `0` (off) | Sliding-window request limits on `/tts` → 429 + `Retry-After`. Worth setting whenever the port is reachable beyond the host; see [Rate limits](#rate-limits). |
| `F5W_TRUST_FORWARDED_FOR` | `false` | Take the caller address from `X-Forwarded-For`. Only behind a proxy you control — a container behind one otherwise counts every caller as the proxy. |
| `F5W_GPU_BACKEND` | `auto` (cuda images) · `rocm` · `cpu` | Forces the hardware backend instead of probing. Each image ships the right value; `cpu` as a deliberate fallback works only for the f5 and xtts images, OmniVoice and Qwen refuse the CPU. |
| `F5W_SAMPLES_DIR` / `F5W_MODELS_DIR` | `/data/samples` · `/data/models` | Only change these if you mount somewhere else — the defaults match the volumes above. |
| `F5W_PORT` / `F5W_HOST` | `8765` · `0.0.0.0` | Bind address inside the container. |
| `F5W_STREAM_CHUNK_SIZE` | `20` | XTTS token-streaming granularity; lower = earlier first audio, slightly more overhead. F5 ignores it. |
| `F5W_MAX_CHARS_PER_CHUNK` | `250` | Sentence-chunking limit for long texts. |

Two container-only variables exist next to those: `ECHOKRAUTTS_SKIP_DOWNLOAD=1` skips the weight
download at start (the engine checks still run), and `UVICORN_LOG_LEVEL` (default `warning`) sets uvicorn's own verbosity — the
wrapper's NDJSON log on stdout is unaffected by either.

Type coercion follows the config schema: bools accept `true/false/1/0/yes/no/on/off`, `F5W_API_KEY=""`
means unset, `F5W_ALLOWED_SAMPLE_EXT` is comma-separated, `F5W_LANGUAGES` is JSON.
`F5W_PARENT_PID` is for the desktop host's watchdog and must stay unset in a container — otherwise
the server shuts itself down as soon as that PID is not alive.

**Each image forces its own backend**, so detection cannot pick something the installed torch build
cannot serve. That closes two traps that would otherwise be silent: `--gpus all` on a CPU image
(the injected `nvidia-smi` would make the wrapper choose a CUDA device it has no wheel for), and the
ROCm images (a slim container has no `rocminfo`, so probing would answer "CPU" and the GPU would sit
idle). If you override `F5W_GPU_BACKEND=auto` yourself, both traps come back. A cuda image of a
GPU-only engine (OmniVoice, Qwen) started without `--gpus` stops at once and says so.

**`/health` is the source of truth**: it reports the engine, backend, language and effective fp16
the process actually came up with, not what you *meant* to set.

```bash
F5W_LANGUAGE=fr ECHOKRAUTTS_ENGINE=f5 docker compose up -d   # F5, French
curl -s localhost:8765/health
```

### Without compose

```bash
# --gpus all belongs to the -cuda images only; drop it for the -cpu images.
docker run -d --name echokrautts \
  --gpus all \
  -p 8765:8765 \
  -v "$PWD/samples:/data/samples" \
  -v "$PWD/models:/data/models" \
  -v "$PWD/cache:/data/cache" \
  -e F5W_LANGUAGE=de \
  -e F5W_XTTS_FP16=true \
  ghcr.io/rennagasaki/echokrautts:latest-xtts-cuda
```

Then synthesize (raw PCM, s16 mono 24 kHz — bytes ÷ 2 ÷ 24000 = seconds):

```bash
curl -X POST localhost:8765/tts -H 'Content-Type: application/json' \
  -d '{"sample":"my_voice","text":"Hallo Welt."}' --output out.pcm
```

### Operating it

```bash
docker compose run --rm echokrautts download   # pre-fill the model volume, don't serve
docker compose run --rm echokrautts bash       # shell in the image, no checks, no download
docker compose pull && docker compose up -d    # update — the volumes survive
```

Before anything is downloaded, the entrypoint refuses what the image cannot serve: another engine
in `F5W_TTS_BACKEND`, a language the engine has no model for, an OmniVoice step count outside 4–64,
or a GPU-only engine without a GPU. The message says what to change; the container exits with code 2.
Then it downloads the engine's weights (MOSS also the ONNX graphs of its faster runtime; a failed
ONNX download only costs speed, MOSS then runs on PyTorch). Nothing is re-downloaded twice.
`ECHOKRAUTTS_SKIP_DOWNLOAD=1` suppresses the download, e.g. when the volume was filled by hand.

A **custom model** works the same as on bare metal: drop it into `models/echokraut_custom/` on the
host (an F5 checkpoint, or an XTTS directory with `config.json` + `model.pth`) and it overrides the
configured model of the image's engine — auto-detected, no variable to set.

The `HEALTHCHECK` has a 45-minute start period because of that first download; a container reported
as `starting` for a long time is normal on first run and `docker compose logs -f` shows the progress.

### Building the image yourself

The matrix lives in `docker/images.json`; `docker/matrix.py` turns it into the build matrix and the
tags. Two GitHub workflows, both publishing to GHCR:

- **Docker build (manual)** — Actions → Run workflow. Pick a branch, an `engine` (or `all`), a
  `variant` (cuda/rocm/cpu/all) and a `tag` (default `main`). Pushes `<tag>-<engine>-<variant>` and
  `sha-<commit>-<engine>-<variant>`; never touches `latest`.
- **Docker release** — runs when a GitHub release is published and builds all 12 images with their
  version and `latest` tags. Pre-releases get only the version tags.

Locally, one image is a handful of build args (values per image in `docker/images.json`):

```bash
docker build -t echokrautts:dev-xtts-cuda --build-arg ENGINE=xtts --build-arg VARIANT=cuda \
  --build-arg GPU_BACKEND=cuda --build-arg RUNTIME_GPU_BACKEND=auto \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 .
docker build -t echokrautts:dev-pocket-cpu --build-arg ENGINE=pocket --build-arg VARIANT=cpu \
  --build-arg GPU_BACKEND=cpu --build-arg RUNTIME_GPU_BACKEND=cpu \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
docker build -t echokrautts:dev-omnivoice-rocm --build-arg ENGINE=omnivoice --build-arg VARIANT=rocm \
  --build-arg GPU_BACKEND=rocm --build-arg RUNTIME_GPU_BACKEND=rocm \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm6.4 \
  --build-arg TORCH_VERSION=2.8.0 --build-arg TORCHAUDIO_VERSION=2.8.0 .
```

## Hardware / GPU acceleration

The bootstrap **detects your hardware** (the "detect GPU" step) and installs the matching torch wheel
+ device automatically — no configuration needed. What you actually get:

| Hardware | Windows | Linux |
|----------|---------|-------|
| **NVIDIA** | ✅ CUDA (cu128 for Blackwell/sm≥12, else cu126) | ✅ CUDA |
| **AMD** | ✅ ROCm for Radeon 9000 / select 7000 (AMD's cp312 wheels, installed automatically); other cards ⚠️ DirectML → **CPU**. See [AMD GPUs](#amd-gpus) | ✅ ROCm (reported as a CUDA device) |
| **Intel dGPU** | ⚠️ XPU detected, but XTTS maps it to CPU and F5 self-tests → typically **CPU** | ⚠️ same |
| **No GPU / other** | 🐢 CPU | 🐢 CPU |

- **Every backend runs on any of these** — the question is only *how fast*. On CPU (incl. AMD-on-Windows
  and Intel) expect real-time factor **> 1** (slower than real time): fine for testing, too slow for
  live in-game TTS.
- For fragile devices (dml/xpu) the engine runs a tiny **self-test** at startup and rebuilds the worker
  pool on CPU if it fails, so you always get working audio, just not always on the GPU.
- The **`xtts_fp16`** speedup applies only where the device is CUDA (NVIDIA or ROCm); see
  [TTS backends](#tts-backends).
- **Workers are concurrency, not speed.** A worker is one model instance loaded on the device, and a
  request occupies exactly one for its whole duration — so a second worker never makes a single line
  faster, it lets a *second* line be synthesised at the same time. Each one costs a full copy of the
  weights in VRAM, which is why the default is **`max_workers: 1`**: raise it when several requests
  genuinely arrive at once, and free VRAM still caps the real count below your number
  (`(free − vram_reserve_gb) ÷ per_job_gb`; `null` = derive it automatically, at most 4). When every
  worker is busy the request queues, and only past `max_queue` does it become a 503.
- Detection can be overruled with **`gpu_backend`** (`auto` · `cuda` · `rocm` · `rocm_win` · `dml` ·
  `xpu` · `cpu`).
  Use it where probing cannot see the truth — inside containers, or to force CPU deliberately. An
  unknown value is a hard error, never a silent CPU fallback.

### AMD GPUs

**Linux, and Windows via WSL2/Docker:** use the **`-rocm` image**. It ships `torch 2.8.0+rocm6.4` and
forces `gpu_backend=rocm`, and it covers RDNA3/RDNA4 — RX 7900 XTX/XT, RX 9070/XT and the matching
Pro/Instinct parts. On a Linux host it needs only the amdgpu kernel driver; on Windows it runs inside
WSL2 with Docker Desktop, which AMD supports for exactly these cards with a recent Adrenalin driver.

```bash
docker compose -f docker-compose.rocm.yml up -d
```

The container is handed `/dev/kfd` and `/dev/dri` instead of `--gpus` — that is how AMD GPUs reach a
container. Cards whose gfx version ROCm does not accept can often be spoofed to the nearest supported
one with `HSA_OVERRIDE_GFX_VERSION` (commented out in the compose file).

**Native Windows, no container:** supported through AMD's own ROCm build, automatically. The
bootstrap reads the display-adapter name and, if it matches AMD's supported hardware (Radeon 9000
series and select 7000 — the pattern lives in `rocm_windows.gpu_pattern`), installs the ROCm stack
instead of the DirectML fallback. Nothing to configure; `/health` reports what was chosen.
`rocm_conv` (`F5W_ROCM_CONV`) chooses who runs convolutions there: `native` (default; MIOpen off,
torch's own GEMM path), `miopen` or `miopen-benchmark`. On an RX 9060 XT MIOpen spent seconds on every
new tensor shape, so `native` made XTTS, Qwen and OmniVoice several times faster. The bootstrap also
enables AMD's flash attention there (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, which F5 and OmniVoice
need for real-time speed; set the variable to `0` to turn it off). Neither has any effect outside
native Windows ROCm.

Three things about that path are unlike every other backend, all of them AMD's doing:

- **Python 3.12.** The wheels are cp312-only, so this one venv is built on 3.12 while the rest of the
  wrapper runs on the configured 3.11. `uv` fetches the interpreter itself.
- **Wheels by URL, not an index.** AMD publishes no pip index for Windows, so the ROCm runtime
  (`rocm_sdk_*`) and torch/torchaudio/torchvision are installed from individual URLs, listed under
  `rocm_windows` in `config.json`. **Bumping to a newer ROCm release is an edit there, not a code
  change.**
- **torch 2.9.1**, whose torchaudio turns `load` into a torchcodec alias that would need system
  FFmpeg. The wrapper patches `torchaudio.load` back to its bundled soundfile decoder at startup
  (`src/audio_compat.py`), so the install stays free of external binaries like every other backend.

Because the card is matched **by name**, the engine treats this backend as fragile: if the worker
fails to build or fails its self-test, it rebuilds on CPU and says so in the log rather than
refusing to start. Force the decision yourself with `gpu_backend` (`rocm_win` or `cpu`).

Not chosen, for the record: **DirectML**. Microsoft has it in maintenance mode — security fixes
only, Windows ML is the successor — and `torch-directml` has not been released since September 2024.
It remains the fallback for AMD cards outside AMD's ROCm list, where it self-tests and lands on CPU.

## Web UI

Open **`http://localhost:8765/`** in a browser: pick a voice, pick a language, type text, hit
Generate, listen. It is a single self-contained HTML file the wrapper serves itself — no build step,
no CDN, works offline and inside the container.

- **Voices** come from `/samples`; if the folder is empty the page says so instead of failing.
- **Language** is driven by `/languages`, which applies the backend rule: with **XTTS** you can pick
  any supported language per request, with **F5** the selector is pre-filled with the loaded model's
  language and **disabled** — that backend serves one language per process.
- **Audio**: the page asks `/tts` for `format: "wav"`, because browsers cannot play the raw PCM the
  plugin streams. It also prints how much audio was produced and the real-time factor.
- **API key**: if `api_key` is set, the page itself still loads (you have to be able to type the key
  somewhere) and everything it calls stays protected. The key is remembered in `localStorage`.

## HTTP API

| Method & path        | Purpose                                                            |
|----------------------|--------------------------------------------------------------------|
| `POST /tts`          | Streaming synthesis. Body = raw PCM (`pcm_s16le`, mono). Metadata in `X-Job-Id` / `X-Sample-Rate` / `X-Channels` / `X-Sample-Format` headers. Add `"format": "wav"` to get a buffered `audio/wav` file instead (what the web UI uses; gives up streaming). |
| `GET /samples`       | Usable voice names (`?details=true` adds `has_ref_text`/`bytes`/`count`). |
| `GET /languages`     | What may go in a request's `language`: `{active, options, locked, reason}`. `locked` is true on F5 (one model per process). |
| `GET /`              | The built-in [web UI](#web-ui). The only endpoint never behind the API key. |
| `POST /cancel/{id}`  | Cancel a running job.                                              |
| `GET /jobs/{id}`     | Live progress (`sentences_done`/`sentences_total`/`percent`).      |
| `POST /asr-check`    | `{"audio": <base64 PCM s16le 24 kHz mono>, "language"?}` → `{"text", "seconds"}`. Whisper on the request buffer, nothing stored. At most 30 s, one at a time (503 beyond `max_queue` waiting). |
| `POST /speaker-embedding` | `{"audio": <base64 PCM s16le 24 kHz mono>}` → `{"embedding": [...], "encoder", "dim", "seconds"}`. L2-normalised speaker vector from the active engine's own encoder (Qwen x-vector, XTTS speaker encoder), nothing stored. 1–30 s, one at a time; `501` for engines without an encoder (F5, MOSS, Pocket). Vectors of different `encoder` names are not comparable. `/health` reports `speaker_embedding` + `speaker_encoder`. |
| `GET /health`        | Backend/device/worker/queue status, `rate_limit` usage, `inline_reference` (inline `ref_audio` supported) and `asr_check`. |
| `POST /shutdown`     | Graceful shutdown.                                                 |
| `GET /engines`       | Every known engine with the disk space each one would free (`model_bytes`, `venv_bytes`, `removable`). Loopback only. |
| `POST /engines/{id}/uninstall` | Removes one engine that is NOT the active one (its weights; its venv only when no other installed engine shares it). Loopback only, `Content-Type: application/json`, body `{"confirm": "<id>"}`, any `Origin` header is refused. Returns `freed_bytes` and the free space before/after. Not available in Docker (`409 not_managed`). |

**Request body:** `text` and **exactly one** reference — `sample` (voice name) or an inline
reference (below) — plus optional `language`, `ref_text`, `speed` (0 < s ≤ 3) and `nfe_step`
(4 … 128, default 32). Both numeric fields are bounded because
they reach the engine unchanged: a `speed` of 0 is undefined rather than slow, and a huge `nfe_step`
holds a worker for minutes — the pool hands out exactly one per request.

**Inline reference** (`ref_audio`, for the Echokraut plugin's opt-in game-voice reference): send
`ref_audio` (base64 PCM s16le, **24 kHz mono**, 1 … `inline_ref_max_seconds` = 15 s) plus `ref_text`
(**required**, the clip's transcript — no ASR fills it in) and optionally `ref_ids` (ids of the
clips it was cut from; their hash keys the conditioning cache, otherwise audio + text are hashed).
The audio is held **in RAM only** — never written to `samples/`, never a temp file — and the
per-voice conditioning (XTTS latents, MOSS prompt codes, F5 reference tensor) is cached per worker,
least recently used out (`inline_ref_cache_size`, default 16). F5, XTTS and MOSS on ONNX support it;
**MOSS on the PyTorch runtime does not** (its vendor API takes only a path) and answers `501`, with
`/health` reporting `inline_reference: false`.

**`nfe_step` is the cheapest speed lever, and it is F5-only.** It is the number of flow-matching
passes over the whole clip, so halving it roughly halves the GPU work: on an RTX 5090 the same
German sentence measured **rtf 0.32 at 32 steps and 0.17 at 16**. Quality at 16 is a judgement call
you have to make by ear — the web UI exposes the field next to `speed` for exactly that comparison.
XTTS clones from the audio and ignores the value, so the control is disabled when it is the active
backend. This matters most on a modest GPU that is also running a game, where the wall clock is
compute-bound rather than the mostly-idle case a high-end card measures.

Configuration lives in `wrapper/config.json` (overridable by `F5W_*` env vars and `--kebab-case` CLI
flags; precedence JSON < ENV < CLI). The server **binds `0.0.0.0` by default** so the host reaches it
with no config edit; this also exposes it on your LAN, so set an `api_key` (then all requests need
`Authorization: Bearer <key>`) — or narrow `host` back to `127.0.0.1` — if that isn't what you want.

### Response cache

An identical `/tts` request (same text, language, voice, `ref_text`, `speed` and `nfe_step`) is **not
generated again**: it gets the same PCM. Finished lines are kept as files on disk, under
`response_cache_dir` (default `cache/tts` next to `bootstrap/`, in Docker `/data/cache/tts`), so the
cache costs no memory and survives a restart and a wrapper update. A second client asking while the
first run is still going joins it: it receives everything buffered so far, then the rest live, and
costs no worker. The response header `X-Cache` says which case it was: `miss` (new run, stored when
complete), `shared` (joined a running one), `hit` (stored copy), `bypass` (`"no_cache": true`) or `off`.

* **How long:** `response_cache_minutes` (default `5`). `0` = off (no storing, no sharing, the cache
  folder is left alone), `-1` = keep forever. Every `response_cache_sweep_minutes` (default 10) and at
  startup, lines older than the window are deleted; there is no size limit.
* **What counts as identical** also covers everything that would change the sound after a restart:
  the engine and its settings (steps, temperature, package pins, ...), your custom model, the audio
  clips of the voice (adding or replacing a clip starts fresh; a transcript `.txt` does not), and the
  audio of an inline reference. Lines of different settings live in separate folders.
* **Old settings with `-1`:** when the wrapper was started by the Echokraut plugin on this PC, the
  lines of settings you no longer use are deleted after **30 days** without use; switching back and
  forth within that time loses nothing. Docker, standalone and remote instances keep them forever.
  `response_cache_stale_days` overrides that (`0` = never). The wrapper says which applies at startup.
* Every client has its own `X-Job-Id`. `/cancel/{id}` or a dropped connection detaches only that
  client; the generation stops when the **last** attached client has gone, and a cancelled or failed
  run is never stored.
* `"no_cache": true` generates anew and replaces the stored copy (the plugin sends it when you
  regenerate a clip; the web UI always does).
* Deleting the cache folder (or one engine's folder in it) is always safe. One wrapper per engine
  folder: two processes writing the same `<cache>/<engine>/` would clean up each other's lines.
  Uninstalling an engine also deletes its cache folder.
* `/health` → `response_cache` shows the counts, `forever`, `stale_days` and the configured `dir`.
* MOSS is not deterministic, so a hit is "the same take again", intended.

### Rate limits

Off by default — a wrapper serving one game client has no reason to ration itself. Turn them on when
the port is reachable by more than you:

| Setting | Meaning |
| --- | --- |
| `rate_limit_per_hour` | Ceiling across **all** callers. |
| `rate_limit_per_ip_per_hour` | Ceiling **per caller address**. Both may be set; the stricter one answers first. |
| `trust_forwarded_for` | Read `X-Forwarded-For` instead of the socket address. **Only enable behind a proxy you control** — otherwise a caller invents an address per request and the per-IP limit means nothing. |

Both use a **sliding** window, not hourly buckets: with buckets you could spend a full quota at 10:59
and another at 11:01. Only requests that were actually accepted count, so a client that keeps
retrying is not extending its own lockout. Exceeding a limit gives **429** with a `Retry-After`
header pointing at the moment the next slot frees up.

This is not back-pressure. `max_queue` already answers **503** when the engine is saturated
("busy right now"); a 429 says "you have had your share this hour". Both stay in place, and the rate
limit is checked first so a rejected caller never occupies queue space. Only `/tts` is limited —
`/samples`, `/languages`, `/health` and the web UI keep working, or the page would lock itself out.
`GET /health` reports the current usage.

## Voice samples

**The voices are not this project's.** They belong to the Echokraut plugin, which installs them
itself, so a native install fetches nothing — point `samples` at the folder the plugin filled, or
drop your own files in.

**The container is the exception.** There is no plugin in a container, and a fresh volume starts
empty, which would make every `/tts` a 404. So on first start with an empty `/data/samples` the
**container** downloads the current Echokraut voice pack and unpacks it there (~107 MB, 260 voices
with reference transcripts). It is skipped as soon as the folder holds any audio, and it never
blocks startup: no network just means no voices yet, which you fix by dropping in a file. Turn it
off with `voicepack_auto_download: false` (`F5W_VOICEPACK_AUTO_DOWNLOAD=false`).

The pack is found by **release tag prefix** (`voicepack_tag_prefix`, default `EK-VoicePack-`) in
`voicepack_repo`, not by GitHub's "latest release" — that repository also publishes plugin releases,
and its newest release is usually one of those. Versions are compared numerically per segment, so
`1.10.0` correctly outranks `1.9.0`.

Drop `*.wav`/`*.flac`/`*.mp3` files into `wrapper/samples/` to add your own. A voice can be either:

* a **single audio file** — `samples/Alphinaud.wav`, or
* a **voice folder** — `samples/Alphinaud/` holding several clips of the *same* voice. One clip is
  picked **at random per request** so repeated lines vary naturally. Folders are **one level only**
  (sub-directories are ignored) and a folder **shadows** a same-named single file
  (`samples/Alphinaud/` wins over `samples/Alphinaud.wav`).

Requests reference a voice by **basename only** (path traversal is rejected); the extension is
**ignored** — `Alphinaud`, `Alphinaud.wav` and `Alphinaud.mp3` all resolve to the same voice. For the
`f5` backend a reference transcript is taken, for the *chosen* clip, from a sidecar `<clip>.txt`
(optional, same name as the audio), else the request's `ref_text`, else auto-transcribed via F5-TTS's
built-in ASR and cached. The `xtts` backend needs no transcript (it clones from the audio alone).

## TTS backends

The wrapper ships six interchangeable engines (Qwen in two sizes). A process loads **one** at
startup, selected by `tts_backend` (config) or `--tts-backend <f5|xtts|moss|pocket|qwen-0.6b|qwen-1.7b|omnivoice>`
(default `f5`). An unrecognised value is
rejected at startup with the list of valid names, rather than quietly running F5. `GET /health` reports
the active backend. Switching is a restart that installs the newly selected engine if it is missing.

| Backend | Model | Reference transcript | Notes |
|---------|-------|----------------------|-------|
| `f5`   | F5-TTS finetunes (per language) | needed — from a sidecar `.txt`, the request's `ref_text`, or auto-transcribed via F5's built-in ASR | code MIT, weights CC-BY-NC |
| `xtts` | Coqui XTTS-v2 (one multilingual model) | **not needed** — clones from the audio alone | code MPL-2.0, weights CPML (non-commercial) |
| `moss` | MOSS-TTS-Nano 0.1B (one multilingual model, 19 languages) | **not needed** — clones from the audio alone | code **and weights Apache-2.0** |
| `pocket` | [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai, CPU, one model per language (24 layers: de/fr/it/es/pt, 6 layers: de/it/es/pt/en; **no Japanese**) | **not needed** — clones from the audio alone | code MIT, weights **CC-BY-4.0**, fetched from a mirror pinned to one commit (the official repo is gated) |
| `qwen-0.6b` / `qwen-1.7b` | Qwen3-TTS Base via [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) (CUDA graphs; 10 languages) | **needed** for in-context cloning (sidecar `.txt`, request, or Whisper); without one it falls back to speaker-embedding only | weights **Apache-2.0**; **GPU only** (NVIDIA; AMD/ROCm experimental), own venv `.venv-qwen` (transformers 5) |
| `omnivoice` | [OmniVoice](https://github.com/k2-fsa/OmniVoice) by k2-fsa (diffusion; one multilingual model) | **needed, and it must match the reference clip exactly** (sidecar `.txt`, request, or Whisper); a request without one is refused with `422` | code Apache-2.0, weights **CC-BY-NC** (non-commercial), audio tokenizer under the Boson Higgs Audio 2 Community License; **GPU only** (NVIDIA; AMD/ROCm experimental, untested), own venv `.venv-omnivoice` |

**Which one should you pick?** `xtts` for the best voices on a machine that can spare the GPU,
`f5` when you want the lowest total generation time and only need one language per process, and
`moss` when the graphics card is busy with something else — a game, most likely. MOSS is a 0.1B
model and sounds like one: noticeably rougher than the other two. It earns its place by being
usable at all on hardware where the others compete with the game for the card. `qwen-0.6b` came
closest to the reference voices in our German tests (rtf ~0.3, first audio ~0.3 s, ~4 GB VRAM
while speaking) — but it keeps the GPU busy (≈93 % utilisation while generating vs. ≈26 % for
XTTS), which matters next to a game. `qwen-1.7b` sounds better still and needs ~5 GB.
`omnivoice` rates highest in the Echokraut engine list, but does not stream: the line is heard only
once it is fully generated (see [OmniVoice specifics](#omnivoice-specifics)).

### Pocket TTS specifics

- Runs on the CPU (the GPU stays with the game) and sounded clearly better than MOSS in our German
  tests. `pocket_layers` (default `24`): `6` is about 2.4× faster (rtf ~0.3 vs ~0.7 on 4 threads)
  and sounds a little worse; the mirror has no 24-layer English and no 6-layer French model, so
  those fall back to the other size. `pocket_decode_steps` (default `4`): `1` is ~15 % faster but
  occasionally adds reverb (and with 6 layers is raised to `4`), `8` is slower without audible gain.
  `pocket_threads` (default `0` = automatic, at most 4).
- On native Windows ROCm Pocket installs into its own `.venv-cpu` with the standard CPU torch: AMD's
  torch build lacks MKL and ran Pocket about 20× slower. The first Pocket start after updating downloads
  that venv once.
- The voice-cloning weights come from `pocket_repo` @ `pocket_revision` (CC-BY-4.0, © Kyutai).
  Kyutai's usage policy applies: no voice cloning without explicit and lawful consent, no deception,
  no unlawful content.

### Qwen3-TTS specifics

- **Options** (config / `F5W_*` / `--kebab`): `qwen_non_streaming_mode` (default `true`: the whole
  text is fed up front — audio still streams), `qwen_temperature` (default `0.9`; `0.7` is calmer),
  `qwen_chunk_size` (codec frames per streamed part, default `12`).
- A voice without a transcript (no `.txt` sidecar, none in the request, ASR off) falls back to the
  speaker embedding alone for that request: audible, but less like the reference.
- The voice prompt is encoded once per voice and cached (LRU, RAM only); the first request for a
  voice is therefore not slower than the rest. Inline references (`ref_audio` + `ref_text`) work.
- No CPU path: on a machine without a supported GPU the bootstrap refuses before downloading, and a
  GPU worker that fails to start stops the server instead of falling back to the CPU.

### OmniVoice specifics

- **Steps** (`omnivoice_steps`, `--omnivoice-steps <n>`, `F5W_OMNIVOICE_STEPS`; default `16`): the
  number of diffusion steps per line. Fewer steps are faster, more steps cost proportionally more
  time. Measured with a game running on a high-end NVIDIA card, first audio arrived after about
  **1 s at 8 steps, 2 s at 16 and 4 s at 32**. The wrapper accepts any integer from 4 to 64 and
  refuses anything else at start; the Echokraut plugin offers 8 / 16 / 32. Changing it is a restart
  with another value, never a reinstall or a download. `GET /health` reports the running value as
  `omnivoice_steps` (the field is present only for this engine).
- **No streaming:** the whole line is generated before the first audio is sent, so the time to the
  first sound grows with the line length and the step count.
- **The reference transcript must match the reference clip exactly** — a partial or wrong
  transcript produces garbled speech. File samples get it from a sidecar `<clip>.txt`, the
  request's `ref_text`, or Whisper (`asr_for_missing_ref_text`); inline references always carry
  their `ref_text`. A request without any transcript is refused with `422`.
- **GPU only** (NVIDIA; AMD/ROCm experimental and untested). About **4 GB VRAM** while speaking; the
  venv `.venv-omnivoice` takes about 6 GB and the model about 3.3 GB on disk.
- The weights are **CC-BY-NC** (non-commercial), and the bundled audio tokenizer is under the
  Boson Higgs Audio 2 Community License — see [Licensing](#licensing).

### MOSS-TTS-Nano specifics

**It does not need the GPU, and by default it does not take it.** Measured on an RTX 5090, CPU and
GPU produce the same real-time factor (1.25 vs 1.22), so `moss_device` defaults to **`cpu`** — start
it and the graphics card stays with your game, no flag required. Set `moss_device` to `cuda` to use
the GPU anyway (a weak CPU with a strong GPU is the case that wants it), or `auto` to follow the
engine's own detection. All three work as a config entry, a `--moss-device` flag or `F5W_MOSS_DEVICE`.

**Fast to first sound.** It streams for real: 32–80 audio chunks per sentence, with the first one
arriving after **0.12 s on GPU / 0.45 s on CPU** — against ~2.4 s for XTTS. Time-to-first-sound is
what makes speech feel immediate in a game, far more than the total.

**It is also the one engine here that generates SLOWER than real time** (measured rtf 1.25–1.44
against F5's 0.32 and XTTS's 0.44), and that has a consequence for whoever plays the stream: it
consumes a second of audio per second while less than a second arrives, so a player that starts on
the first chunk runs dry part-way through the line, and the shortfall grows with the length of the
line. Measured against real arrival profiles, a 15-second line at rtf 1.5 needs roughly 7 seconds
of audio buffered before playback starts to get through in one piece; a fixed head start does not
work, because the requirement scales with the length of the line. **Bridging that is the consumer's
job** — it is the side that knows about playback — and the Echokraut plugin does it by growing its
cushion whenever it runs dry.

Set `moss_stream` to `false` (`--moss-stream false`, `F5W_MOSS_STREAM`) if your consumer cannot:
the clip is then delivered in one piece and you wait the full generation before the first sound.

**Two runtimes, and the fast one is the default.** `moss_runtime` picks `onnx` (default) or
`pytorch`. ONNX runs the *same weights*, exported, and is about 2.5x faster on the CPU — measured
end to end through this server, rtf **0.52** against 1.15, with streaming intact. It is the only
speed-up here that costs no audio quality. Two things to know: the graphs are a separate ~763 MB
download, and `moss_onnx_threads` deliberately defaults to at most 4 — past roughly 8 threads
onnxruntime gives the entire win back (16 threads measured as slow as one). If onnxruntime or the
graphs are missing, the engine falls back to the PyTorch runtime and logs why, so MOSS keeps working
and only gets slower.

**The reference clip decides the accent.** MOSS has no language input at all — it works out the
language from the text — so nothing in the model pulls pronunciation towards the language you asked
for. Clone an English speaker and ask for a German line and you get German words with an English
accent. This repository distributes no voices of its own — the voice pack belongs to the Echokraut
plugin, and `src/voicepack.py` only fetches it on first start so a fresh install is not mute — but
that pack is entirely English, so this is the normal case rather than an edge one. A reference clip
recorded in the target language removes most of it. F5 (language-specific finetunes) and XTTS
(explicit language token) are less affected.

**Small**: 312 MB of weights (a 227 MB model plus its separate 85 MB audio tokenizer) against F5's
~5 GB and XTTS's ~2 GB.

**The honest limit:** rtf ~1.25 is *slower than real time*. Streaming hides it for the short lines a
game speaks — playback starts long before generation ends — but a long sentence will be caught up
with. That is the price of a model this small; F5 (0.32) and XTTS (0.44) are faster in total while
being slower to the first sound.

`speed` has no equivalent and is ignored (reported once in the log; the web UI disables the
control). The language field is validated against the 19 languages the model knows, but MOSS infers
the language from the text itself — the value is not passed to the model.


## Languages

Every request may carry a `language` field; how it is treated depends on the backend. `f5` serves
**one language per process**, chosen at startup via `language` (config) or `--language <code>`, with
each language mapping to a distinct model in the `languages` config block. `xtts` and `moss`
each cover all their languages with a **single multilingual model**, so the per-request `language`
picks the target language on the fly — **no restart or reload**. Omitting `language` falls back to
the startup language in every case. `GET /languages` answers this per backend (which is what the web
UI uses to grey the selector out for `f5`).

| Lang | F5 model | Source |
|------|----------|--------|
| `en` | `F5TTS_v1_Base` | official multilingual base (auto-downloaded) |
| `de` | `F5TTS_Base` finetune | `hvoss-techfak/F5-TTS-German` (CC-BY-NC) |
| `fr` | `F5TTS_Base` finetune | `RASPIAUDIO/F5-French-MixedSpeakers-reduced` (CC-BY-NC) |
| `ja` | `F5TTS_Base` finetune | `Jmica/F5TTS` (CC-BY-NC) |

The bootstrap and the container both download **only the active language's** F5 checkpoint;
switching the F5 language is a restart with a different `--language` (`F5W_LANGUAGE` in the
container) that downloads that one. `GET /health` reports the startup language. Language handling is
backend-aware: on `f5`, a per-request `language` is **ignored** — the loaded/startup model is always
used (F5 can only voice its one finetune); on `xtts`, any of its supported codes
(`en es fr de it pt pl tr ru nl cs ar zh-cn ja hu ko hi`) is accepted per request and an unsupported
code returns `400` (note that Chinese is spelled `zh-cn`). Provide a **reference sample in the
target language** (and, for `f5`, ideally a matching `.txt` transcript) for best results. To add/replace an F5 language, edit the `languages`
map in `wrapper/config.json` (verify repo + file names against F5-TTS `SHARED.md`).

## Development

```bash
cd wrapper
uv venv .venv-test --python 3.11
uv pip install --python .venv-test pytest pytest-asyncio httpx fastapi numpy
.venv-test/Scripts/python -m pytest -q   # 0 failures expected
```

The unit suite mocks F5-TTS/torch, so it runs anywhere without GPU or multi-GB downloads.

## Licensing

- **Wrapper code: AGPL-3.0.**
- **The weights differ per engine, and three of them are NON-COMMERCIAL.** They are kept strictly
  separate from this AGPL code and are *not* shipped in this repo — the bootstrap downloads them at
  runtime into `wrapper/models/`.
  - F5-TTS weights (base + finetunes): **CC-BY-NC-4.0** — non-commercial.
  - XTTS-v2 weights: **Coqui Public Model License (CPML)** — non-commercial.
  - MOSS-TTS-Nano weights: **Apache-2.0** — no such restriction. Audio produced with
    `--tts-backend moss` is yours to use commercially.
  - OmniVoice weights: **CC-BY-NC** (the model card names no version) — non-commercial. Its audio
    tokenizer is under the **Boson Higgs Audio 2 Community License**, which incorporates the Meta
    Llama 3 Community License; products or services with more than 100,000 annual active users
    need an expanded licence from Boson AI. Attribution required by that licence:

    > Built with Higgs Materials licensed from Boson AI USA, Inc., Copyright Boson AI USA, Inc., All
    > Rights Reserved and Meta Llama 3 licensed under the Meta Llama 3 Community License, Copyright
    > Meta Platforms, Inc., All Right Reserved. based on Meta Llama 3

  The synthesized audio (model *output*) inherits the terms of whichever engine produced it, so with
  `f5`, `xtts` or `omnivoice` **you may not use it commercially** without a separate license from the rights
  holder. Keep each model's license notice with any distribution and do not relicense the weights.
- The installed Python packages carry their own (mostly permissive) licenses — f5-tts is **MIT**,
  coqui-tts is **MPL-2.0**, omnivoice is **Apache-2.0**, librosa is **ISC**, the rest are BSD/MIT/Apache.
- See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for the complete manifest of installed
  packages and models with their licenses, and [`licenses/`](licenses/) for vendored full-text
  licenses (the CPML, whose original host `coqui.ai` is offline, and the Boson Higgs Audio 2 and
  Meta Llama 3 Community Licenses that cover the OmniVoice audio tokenizer).
