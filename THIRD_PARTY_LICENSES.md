# Third-party licenses

This wrapper **does not bundle or redistribute** any of the packages or model weights below — the
bootstrap downloads them at runtime into the machine-local `.venv/` and `models/` directories. This
file is a manifest of what gets installed and under which license, so downstream users can comply
with those licenses (especially the **non-commercial** model terms).

The wrapper's own code is **AGPL-3.0** (see [`README.md`](README.md) → Licensing).

## ⚠ Most model weights are NON-COMMERCIAL

**Three engines ship non-commercial weights** (F5-TTS CC-BY-NC-4.0, XTTS-v2 CPML, OmniVoice
CC-BY-NC); MOSS-TTS-Nano, Pocket TTS and Qwen3-TTS do not. The synthesized audio (the model
*output*) inherits the terms of whichever model produced it — with F5, XTTS or OmniVoice you may **not** use it
for any purpose that earns direct or indirect payment without a separate commercial license from the
respective rights holder, while audio from MOSS carries no such restriction. Since the active engine is a startup flag, **check which backend
produced a given clip** before
using it commercially; `GET /health` reports it.

| Model | Language(s) | HuggingFace repo | License |
|-------|-------------|------------------|---------|
| F5-TTS base (`F5TTS_v1_Base`) | en (multilingual base) | [`SWivid/F5-TTS`](https://huggingface.co/SWivid/F5-TTS) | [CC-BY-NC-4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| F5-TTS German finetune | de | [`hvoss-techfak/F5-TTS-German`](https://huggingface.co/hvoss-techfak/F5-TTS-German) | CC-BY-NC-4.0 |
| F5-TTS French finetune | fr | [`RASPIAUDIO/F5-French-MixedSpeakers-reduced`](https://huggingface.co/RASPIAUDIO/F5-French-MixedSpeakers-reduced) | CC-BY-NC-4.0 |
| F5-TTS Japanese finetune | ja | [`Jmica/F5TTS`](https://huggingface.co/Jmica/F5TTS) | CC-BY-NC-4.0 |
| XTTS-v2 | en/de/fr/ja (+13 more) | [`coqui/XTTS-v2`](https://huggingface.co/coqui/XTTS-v2) | Coqui Public Model License (CPML) 1.0.0 — see [`licenses/XTTS-v2-CPML.txt`](licenses/XTTS-v2-CPML.txt) |
| MOSS-TTS-Nano (0.1B) | en/de/fr/ja (+15 more) | [`OpenMOSS-Team/MOSS-TTS-Nano`](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano) | **Apache-2.0** — *not* restricted to non-commercial use |
| MOSS Audio Tokenizer Nano | (codec, all languages) | [`OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano`](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano) | **Apache-2.0** — required alongside the model |
| Pocket TTS (Kyutai) — voice-cloning models per language | de/fr/it/es/pt (24 layers), en | Kyutai [`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts) (gated), fetched from our mirror [`jkatzwinkel/pocket-tts-mirror`](https://huggingface.co/jkatzwinkel/pocket-tts-mirror) @ `f78b470` (byte-identical copy of [`lunahr/pocket-tts-ungated`](https://huggingface.co/lunahr/pocket-tts-ungated) @ `d03cd73`) — unmodified | **CC-BY-4.0** (attribution: Kyutai). Kyutai's usage policy: no voice cloning without explicit and lawful consent, no deception or unlawful content |
| Qwen3-TTS 0.6B Base (incl. its 12 Hz speech tokenizer) | en/de/fr/ja/zh/ko/es/it/pt/ru | [`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | **Apache-2.0** — *not* restricted to non-commercial use |
| Qwen3-TTS 1.7B Base (incl. its 12 Hz speech tokenizer) | same | [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | **Apache-2.0** |
| OmniVoice (model, `model.safetensors`) | multilingual (en/de/fr/ja/zh/ko/es/it/pt/ru and many more) | [`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice) | **CC-BY-NC** (the model card gives no version: "The pre-trained model is licensed under the CC-BY-NC due to constraints from its training data") — non-commercial |
| OmniVoice audio tokenizer (`audio_tokenizer/`, same repo; from [`bosonai/higgs-audio-v2-tokenizer`](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer)) | (codec, all languages) | [`k2-fsa/OmniVoice`](https://huggingface.co/k2-fsa/OmniVoice) | **Boson Higgs Audio 2 Community License**, which incorporates the **Meta Llama 3 Community License** — see [`licenses/Boson-Higgs-Audio-2-Community-License.txt`](licenses/Boson-Higgs-Audio-2-Community-License.txt) and [`licenses/Meta-Llama-3-Community-License.txt`](licenses/Meta-Llama-3-Community-License.txt) |

**CPML note:** Coqui Inc. shut down in January 2024, so there is currently no vendor to sell an XTTS
commercial license — treat XTTS-v2 as strictly non-commercial. The full CPML text is vendored at
[`licenses/XTTS-v2-CPML.txt`](licenses/XTTS-v2-CPML.txt) because its original home (`coqui.ai`) is no
longer guaranteed to be online.

**Higgs Audio 2 note:** the OmniVoice download contains Boson AI's audio tokenizer, licensed under
the Boson Higgs Audio 2 Community License, which is based on and incorporates the Meta Llama 3
Community License. Both texts are vendored in [`licenses/`](licenses/) (fetched verbatim from
[`bosonai/higgs-audio-v2-tokenizer`](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer/blob/main/LICENSE)
and [`meta-llama/llama3`](https://github.com/meta-llama/llama3/blob/main/LICENSE); the Llama 3
licence's home is <https://llama.meta.com/llama3/license/>). Two terms of that licence:

- A product or service that uses the Higgs Materials must display the following attribution, which
  this file and the README do:

  > Built with Higgs Materials licensed from Boson AI USA, Inc., Copyright Boson AI USA, Inc., All
  > Rights Reserved and Meta Llama 3 licensed under the Meta Llama 3 Community License, Copyright
  > Meta Platforms, Inc., All Right Reserved. based on Meta Llama 3

  Copies of the materials carry these notices in a "Notice" file: "Meta Llama 3 is licensed under
  the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved." and
  "Boson Higgs Audio 2 is licensed under the Boson Community License, Copyright © Boson AI USA,
  Inc. All Rights Reserved."
- A licensee whose products or services had more than 100,000 annual active users in the preceding
  calendar year must request an expanded licence from Boson AI before exercising any rights under it.
  Use must also follow the Llama 3 Acceptable Use Policy.

## Python packages (installed into `.venv/`)

The bootstrap installs these via `uv pip install` (torch from a backend-specific index; f5-tts +
coqui-tts in one resolution; OmniVoice into its own venv `.venv-omnivoice`; MOSS separately with `--no-deps` from a pinned GitHub archive, because it publishes no PyPI package and its own `torch==2.7.0` pin would otherwise replace the CUDA build with a CPU one). Transitive dependencies not listed here carry their own licenses.

| Package | Role | License |
|---------|------|---------|
| [`torch`](https://github.com/pytorch/pytorch) / `torchaudio` | inference runtime | BSD-3-Clause |
| [`f5-tts`](https://github.com/SWivid/F5-TTS) | F5 backend engine (code only — weights above) | MIT (© 2024 Yushen CHEN) |
| [`coqui-tts`](https://github.com/idiap/coqui-ai-TTS) | XTTS backend engine (maintained idiap fork; code only) | MPL-2.0 |
| [`fastapi`](https://github.com/fastapi/fastapi) | HTTP API | MIT |
| [`uvicorn`](https://github.com/encode/uvicorn) | ASGI server | BSD-3-Clause |
| [`soundfile`](https://github.com/bastibe/python-soundfile) | audio I/O (`torchaudio.load` backend) | BSD-3-Clause |
| [`numpy`](https://github.com/numpy/numpy) | arrays / PCM conversion | BSD-3-Clause |
| [`pydantic`](https://github.com/pydantic/pydantic) | request models | MIT |
| [`huggingface_hub`](https://github.com/huggingface/huggingface_hub) | model download (pulled transitively) | Apache-2.0 |
| [`pocket-tts`](https://github.com/kyutai-labs/pocket-tts) | Pocket backend engine (CPU) | MIT |
| [`faster-qwen3-tts`](https://github.com/andimarafioti/faster-qwen3-tts) | Qwen backend engine (CUDA graphs; own venv `.venv-qwen`) | MIT |
| [`qwen-tts-hf`](https://github.com/andimarafioti/Qwen3-TTS/tree/distribution/qwen-tts-hf) | Qwen3-TTS model code ported to transformers 5 (pulled by faster-qwen3-tts) | Apache-2.0 |
| [`transformers`](https://github.com/huggingface/transformers) | model framework (4.57.x in `.venv`, 5.15.1 in `.venv-qwen`, 5.25.1 in `.venv-omnivoice`) | Apache-2.0 |
| [`omnivoice`](https://github.com/k2-fsa/OmniVoice) | OmniVoice backend engine (code only — weights above; own venv `.venv-omnivoice`) | Apache-2.0 |
| [`accelerate`](https://github.com/huggingface/accelerate) | hard requirement of omnivoice (used by its training code) | Apache-2.0 |
| [`gradio`](https://github.com/gradio-app/gradio) | hard requirement of omnivoice (its demo UI; not used by the wrapper) | Apache-2.0 |
| [`librosa`](https://github.com/librosa/librosa) | audio preprocessing in omnivoice | ISC |
| [`pydub`](https://github.com/jiaaro/pydub) | audio handling in omnivoice | MIT |
| [`tensorboardX`](https://github.com/lanpa/tensorboardX) | hard requirement of omnivoice (not used for inference) | MIT |
| [`webdataset`](https://github.com/webdataset/webdataset) | hard requirement of omnivoice (its data-preparation scripts) | BSD-3-Clause |

## Tooling (not installed into the venv)

| Tool | Role | License |
|------|------|---------|
| [`moss-tts-nano`](https://github.com/OpenMOSS/MOSS-TTS-Nano) | MOSS backend engine (installed `--no-deps` from a pinned source archive, see below) | Apache-2.0 |
| [`sentencepiece`](https://github.com/google/sentencepiece) | tokenizer MOSS needs | Apache-2.0 |
| [`uv`](https://github.com/astral-sh/uv) | fetched by the bootstrap to create the venv / install deps | Apache-2.0 OR MIT |

## Note on the engines

- **f5-tts code is MIT** (permissive) but its **model weights are CC-BY-NC** — the two are separate.
  You may use the f5-tts code commercially; the weights only non-commercially.
- **coqui-tts code is MPL-2.0** (permissive, file-level copyleft) but the **XTTS-v2 weights are
  CPML** (non-commercial). Same split.
- **MOSS-TTS-Nano is Apache-2.0 for both code and weights** — no such split.
- **Pocket TTS weights are CC-BY-4.0** — commercial use allowed with attribution to Kyutai.
- **Qwen3-TTS weights are Apache-2.0**, the engine code MIT/Apache-2.0 — no split either.
- **omnivoice code is Apache-2.0** but the **OmniVoice weights are CC-BY-NC** (non-commercial) and
  its audio tokenizer is under the Boson Higgs Audio 2 Community License (see the note above).

For F5, XTTS and OmniVoice the *weights* — and therefore any synthesized audio — are the binding
non-commercial constraint for typical use of this wrapper; `--tts-backend moss`, `qwen-0.6b` and
`qwen-1.7b` avoid it entirely.
