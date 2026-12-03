# OmniVoice as a TTS engine (steps option 8 / 16 / 32, default 16)

Implementation plan: [2026-12-03-omnivoice-engine](../plans/2026-12-03-omnivoice-engine.md)

## Goal

Add OmniVoice (k2-fsa, pip `omnivoice`, HF `k2-fsa/OmniVoice`) as ONE selectable engine
`omnivoice` of the wrapper. The number of diffusion steps is an option of that engine: the user
picks 8 / 16 / 32 in Echokraut, the plugin / local installer passes it as the start parameter
`--omnivoice-steps`, default 16. Each line is generated in ONE call (no sentence splitting in the
wrapper).

Why (user decisions 2026-12-03, after the load benchmark on the reference RTX 5090 with the game
running, GPU at 98-99 %, 7 German game voices, 9 lines):

| Steps, whole line | First audio (median) | WER | ECAPA vs. reference |
|---|---|---|---|
| 32 | 4.3 s | 0.8 % | 0.832 |
| 16 | 2.2 s | 0.9 % | 0.831 |
| 8 | 1.2 s | 2.7 % | 0.811 |

Earlier run, same voices, 12 sentences: OmniVoice 32 steps WER 0.4 % / ECAPA 0.795 against
Qwen 0.4 % / 0.749 and XTTS 4.1 % / 0.690. Sentence-wise generation saved only 0.2-0.6 s to the
first audio but doubled the GPU time per line (per-call cost is about steps x 0.12 s under load,
almost independent of text length), so it was rejected.

## Starting point

- Engines are registered in `wrapper/src/engines.py` (`EngineSpec`, venv groups `classic` and
  `qwen`), built in `engine._default_factory`, installed per engine by the bootstrap
  (`ENGINE_INSTALLERS` / `ENGINE_VERIFIERS`, lazy install of the active engine only, one venv per
  group). Qwen is the closest template: transformers 5 in its own group, ICL prompt cache
  (`ConditioningCache`), warm-up at start, Whisper fallback for a missing sample transcript,
  `max_chars_per_chunk = 1000` so a line is one sampling run. Start options reach the server
  through config (JSON < ENV `F5W_*` < CLI) and the bootstrap's `_config_env`.
- OmniVoice facts (measured or read from `omnivoice` 0.2.1 on the reference PC):
  - masked discrete diffusion over a fixed-length canvas: no streaming inside one utterance;
    text over ~30 s is chunked internally; output 24 kHz.
  - package requires `torch>=2.4`, `torchaudio>=2.4`, `transformers>=5.3.0`, plus accelerate,
    librosa, pydub, soundfile, gradio, tensorboardx, webdataset (the last three are not used for
    inference but are hard requirements). Benchmark venv: torch 2.8.0+cu128, transformers 5.25.1.
  - the HF repo is self-contained (~3.3 GB: `model.safetensors` 2.45 GB, `audio_tokenizer/`
    0.8 GB Higgs Audio v2 tokenizer, text tokenizer). `from_pretrained` accepts a local folder.
  - `create_voice_clone_prompt(ref_audio, ref_text)` builds a reusable prompt; with
    `ref_text=None` it loads its own Whisper ASR. The first call is cold (11-16 s), later ones
    ~0.15 s.
  - the reference transcript must match the reference audio exactly: a transcript covering only
    part of the clip gave WER ~49 %.
  - on Windows, transformers 5.x loads the liger hub kernels unless `USE_HUB_KERNELS=0`, and those
    need triton, so loading fails without that variable.
  - `generate()` takes `num_step`, `speed`, `language`, `voice_clone_prompt`.
- Licences: `omnivoice` code Apache-2.0; weights "CC-BY-NC" per the model card (no version
  stated); the bundled audio tokenizer is under the Boson Higgs Audio 2 Community License
  (Llama-3 based: attribution notice required in product documentation, extra terms above
  100,000 annual active users).

## Scope

- New backend module `wrapper/src/omnivoice_backend.py` (worker + `python -m` model download)
  and its unit tests.
- Registry: engine `omnivoice` in a new venv group `omnivoice` (`.venv-omnivoice`), GPU only
  like Qwen; factory branch in `engine.py`; language set in `server.py`; `/health` field
  `omnivoice_steps`.
- Config: `omnivoice_steps` (start option, 4..64, default 16), model id, dtype, install pins.
- Bootstrap: installer + verifier for the new group, group-aware transformers pin and
  foundation check (generalised from the current `qwen`-only branch), `USE_HUB_KERNELS=0` in the
  group's child environment.
- `wrapper/.gitignore`: ignore every `.venv-*` folder (found during planning: `.venv-qwen` can
  land in a release zip today).
- `engines.json`: one entry with description, quality and hardware fields; Qwen 0.6B description
  corrected.
- One-click starter `start-omnivoice.bat/.sh`, `tools/windows-test.*` engine lists.
- Licences: `THIRD_PARTY_LICENSES.md` entries and vendored licence texts in `licenses/`,
  README, project docs (`CLAUDE.md` files, `docs/claude/engines.md`).
- A live install-and-speak test on the reference Windows PC, including a steps change.

## Out of scope

- The Echokraut radio buttons and the local installer argument for `--omnivoice-steps` (plugin
  and installer repos; handed over as a next prompt after the merge).
- Sentence splitting, batching or chained prompts in the wrapper (rejected by measurement).
- Streaming inside one utterance (not possible with these weights).
- Docker image support (Qwen is not in the image either).
- `/speaker-embedding` for OmniVoice (answered as unsupported, as for other engines without a
  speaker encoder).
- Release tagging and the release test plan run (separate step, `minVersion` is set here).
- AMD/ROCm testing (allowed as experimental like Qwen, not verified).

## Acceptance criteria

- [x] `KNOWN_BACKENDS`, `ENGINE_INSTALLERS`, `ENGINE_VERIFIERS` and `engines.json` contain
      `omnivoice` and the existing consistency tests pass.
- [x] Unit tests prove: `omnivoice_steps` 8, 16 and 32 reach `generate` as `num_step`, default
      16, CLI and ENV values arrive as int, values outside 4..64 and non-integers are refused at
      start; one request chunk is one `generate` call and a 900-character line is one chunk; an
      empty transcript never reaches the library and is answered with 422 without a worker
      rebuild; the voice prompt is
      computed once per voice and reused; output is flat float32 at 24 kHz; a non-CUDA device is
      refused; `USE_HUB_KERNELS` is `0` after importing the backend module and in the server
      environment of the group; `/health` reports `omnivoice_steps`.
- [x] Bootstrap unit tests prove: the `omnivoice` group installs into `.venv-omnivoice` with its
      exact transformers pin; its foundation check rejects a different transformers version; a
      restart with another `omnivoice_steps` skips `deps` and `model`; `classic` and `qwen`
      behaviour is unchanged (existing tests green).
- [x] `wrapper/.gitignore` and `.dockerignore` ignore every `.venv-*` folder; the release zip
      is proven free of it by a test.
- [x] `VERIFY_LEVEL=quick node .claude/verify.js` is green on the final tree.
- [x] On the reference Windows PC a fresh install through the bootstrap with
      `--tts-backend omnivoice` reaches `ready`; `/health` reports the engine and
      `omnivoice_steps: 16`; `/tts` with a German file sample and with an inline reference each
      return audio with Whisper WER <= 5 % against the requested text; the `tts request done`
      line shows `first` and `generated`.
- [x] Restarting that install with `--omnivoice-steps 8` skips the steps `deps` and `model`
      (log), `/health` reports 8, and the same line takes at most 0.75 x the generation time at 16.
- [x] `THIRD_PARTY_LICENSES.md` names the OmniVoice code, weights, Higgs tokenizer licences and
      the new runtime dependencies, with the attribution notice the Higgs licence requires; the
      licence texts are vendored.

## Post-merge checks

- The plugin repo gets a next prompt (`--project`): radio buttons 8 / 16 / 32 for OmniVoice,
  passing `--omnivoice-steps` through the local installer, update of its embedded
  `engines.json` copy, and OmniVoice items in its release test plan.

## Open questions

None. Confirmed by the user 2026-12-03: display name `OmniVoice`, top of the dropdown with
quality 5 (before Qwen 1.7B), `minVersion` `0.0.3.0`.
