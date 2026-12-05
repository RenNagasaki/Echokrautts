# rocm_win: XTTS and F5 import on AMD's torch 2.9.1 build

Implementation plan: [2026-12-05-rocm-win-xtts-f5-import](../plans/2026-12-05-rocm-win-xtts-f5-import.md)

## Goal

On native Windows ROCm (`gpu_backend` `rocm_win`, AMD RX 9000 / 7000 cards, AMD's torch and torchaudio
2.9.1 wheels) the engines XTTS and F5 install, pass the bootstrap's install verification, download their
weights and start serving. Today every start fails in the verification, so neither engine is usable on
that backend.

## Starting point

Evidence: an installer log from a tester (wrapper 0.0.2.0, RX 9060 XT; the rocm_win install path is
unchanged up to 0.0.3.1). Both causes were confirmed from the package sources on 2026-12-05:

- **XTTS:** `coqui-tts` since 0.27.4 has in `TTS/__init__.py`
  `if is_torch_greater_or_equal("2.9") and not is_torchcodec_available(): raise ImportError(...)`, where
  the availability check is `importlib.util.find_spec("torchcodec") is not None` behind an `lru_cache`.
  In coqui 0.28.0 this guard is the only caller of `is_torchcodec_available()`. The bootstrap always
  uninstalls torchcodec (`_install_engines`, step `torchcodec_remove`), on purpose: audio decoding goes
  through `audio_compat`'s soundfile shim. So `import TTS` raises before any wrapper code can run, and
  `_verify_xtts` fails with "pip install coqui-tts[codec]".
- **F5:** `f5_tts.api` -> `f5_tts.infer.utils_infer` -> `from vocos import Vocos` ->
  `vocos.feature_extractors` -> `from encodec import EncodecModel` -> `encodec.quantization.core_vq` ->
  `encodec.distrib`, which has `def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)`. The default
  is evaluated at import. AMD's Windows torch is built without distributed, so `torch.distributed` has no
  `ReduceOp` and the import dies with an AttributeError. `encodec==0.1.1` is pinned by vocos and has not
  been released since 2022. F5 uses the mel vocos and never instantiates encodec. `src/models.py` also
  imports `f5_tts.api` during the model download, so the download would fail the same way.
- **Error texts:** the engine verifiers end with "It is reinstalled on the next start" or "Delete .venv
  and .state/deps-classic.done and rerun". For an import that fails after a correct install neither is
  true: a restart repairs in place, reinstalls the same packages and fails again.
- The tester log shows only the FIRST import failure per engine. Whether more follow behind them is
  checked by a local spike on torch 2.9.1 (see acceptance criteria), not assumed.

Rejected alternatives (decided with the developer 2026-12-05):

- Install torchcodec on rocm_win: the Windows wheel (0.8.1 and 0.9.1 checked) ships no FFmpeg and loads
  its DLLs in `torchcodec/__init__` (`_core/ops.py`). Without a system FFmpeg every `import torchcodec`
  raises, including the one in transformers' ASR pipeline (`if is_torchcodec_available(): import
  torchcodec`), which would break the F5 ref-text fallback and `/asr-check`. `audio_compat` also switches
  itself off when torchcodec is present.
- Pin `coqui-tts==0.27.3` (last release without the guard) on rocm_win: AMD users would be frozen on an
  old coqui. 192 files differ from 0.28.0, the XTTS core among them, untested against `xtts_backend`.
- Bundle FFmpeg: new external dependency, plus an unverified torchcodec ABI against AMD's torch build.

## Scope

New module `wrapper/src/torch_compat.py` with two functions, both idempotent and stdlib-only at module
level:

- `prepare()`: for every process that imports F5 or XTTS libraries. Stubs `torch.distributed.ReduceOp`
  (and `is_initialized`, returning False) only when `torch.distributed.is_available()` is False and the
  attribute is missing, then applies `audio_compat.ensure_native_audio_loading()`. Never imports an
  engine library.
- `import_coqui()`: only on the XTTS paths, right before the first `from TTS ...` import. Only when the
  torch base version is >= 2.9, torchcodec is not installed and `TTS` is not yet imported: puts a
  placeholder `torchcodec` module (with a `__spec__`) into `sys.modules`, clears a stale coqui cache if
  `TTS.utils.import_utils` is already loaded, imports `TTS`, and removes the placeholder again in a
  `finally`. Later `find_spec("torchcodec")` calls (transformers, audio_compat) answer None again. A
  broken coqui therefore only ever affects XTTS, never F5, MOSS or Pocket in the same venv.

Call sites:

- `prepare()`: `Engine.start` (instead of the direct `audio_compat` call; the server's lifespan awaits it
  before serving, so ASR runs after it too), and the `main()` of `src/models.py` and `src/xtts_backend.py`
  (their `__main__` bodies move into a testable `main()`; `prepare()` runs inside the existing `try`, so a
  failure still ends in `model.download_failed`).
- `import_coqui()`: `xtts_backend._resolve_model_dir` and `XTTSWorker.__init__`, before their `TTS` imports.
- Bootstrap: only the F5 and XTTS verification probes get a prefix that puts the repo's `WRAPPER_ROOT`
  first on `sys.path` and calls `prepare()` (XTTS also `import_coqui()`), so the current `src.torch_compat`
  is used and never the copy installed in the venv. An older installed copy without the module must not
  turn into a failed probe and a venv rebuild for CUDA users. The other engines' probe commands stay
  unchanged.

Error texts:

- An engine import that fails after its install raises `FatalError(i18n.t("boot.engine_unloadable",
  name=..., error=<import error tail>))`, in en, de, fr and ja. Meaning: the engine is installed but does
  not load on this system; a restart installs the same again; please send the log to the developers. The
  English error tail goes into the `{error}` placeholder, so the message keeps its i18n key in NDJSON.
- `_verify_f5` and `_verify_moss` drop "Delete .venv ... rerun"; `_verify_torch`, `_verify_transformers`
  and `_verify_transformers_version` drop the manual delete instruction too (the bootstrap rebuilds a
  broken foundation itself). `_verify_moss_onnx` keeps "It is reinstalled on the next start": that one is
  true (a repairable missing package).

## Out of scope

- Release 0.0.3.1 and any tag, `engines.json` change or release asset.
- Other engines on AMD (MOSS, Pocket, Qwen, OmniVoice), DirectML, ROCm on Linux.
- Plugin and installer code, and entries in the plugin repo's release test plan.
- The torch 2.7.0 pin for CUDA and CPU, and torchcodec handling (it stays uninstalled everywhere).

## Acceptance criteria

- [x] Fake torch 2.9.1 whose `torch.distributed` has no `ReduceOp` and `is_available()` False: a module
      with `def f(op=torch.distributed.ReduceOp.SUM)` imports after `prepare()` and fails without it.
- [x] Fake coqui `TTS` package reproducing the 0.28.0 guard: `import_coqui()` makes it import under torch
      2.9.1 without torchcodec; afterwards `importlib.util.find_spec("torchcodec")` is None and
      `"torchcodec" not in sys.modules`; the placeholder is also gone when the `TTS` import raises.
- [x] On torch 2.7.0 with distributed available, `prepare()` and `import_coqui()` change nothing (no stub,
      no placeholder), and `prepare()` never imports `TTS` on any torch version.
- [x] `Engine.start`, `models.main()` and `xtts_backend.main()` leave the distributed stub in place under
      the fake torch 2.9.1 (result-based tests), and `xtts_backend.download_model` imports a guarded fake
      `TTS` under torch 2.9.1.
- [x] The F5 and XTTS probes import `src.torch_compat` from the repo's `wrapper/src`, also with a cwd
      outside the wrapper and a decoy `src` package earlier on the default path (real subprocess test).
- [x] A failing engine verification emits an NDJSON error with key `boot.engine_unloadable` and the
      import error text; the four languages carry the same placeholders (existing i18n test).
- [x] No engine-import or foundation verifier message tells the user to delete `.venv` or claims the next
      start fixes it.
- [x] Spike on this Mac in a throwaway venv outside the repo (torch/torchaudio 2.9.1 CPU, coqui-tts 0.28.0,
      f5-tts, the transformers pin, torchcodec uninstalled, `ReduceOp` and `is_initialized` removed from
      `torch.distributed` before the imports): the F5 and XTTS verification statements pass, and one short
      synthesis per engine (CPU, a voice-pack clip with its reference text) returns audio. Result recorded in the plan.
- [x] NVIDIA regression with `tools/windows-test.sh` on the gaming PC: install with the old tree, then
      `--keep f5 xtts` with the new one; ready and one `/tts` each, and the existing venv passes the new
      probes without an engine reinstall (`step.deps_present` in the log).
- [x] `node .claude/verify.js` (quick) is green; on macOS `test_bootstrap_rocm_windows.py` stays skipped
      by design.
- [x] `wrapper/src/CLAUDE.md`, `wrapper/bootstrap/CLAUDE.md` and the `src/i18n.py` module docstring
      describe the new behaviour (see the plan's doc artifacts).

## Post-merge checks

- Hand the tester (RX 9060 XT) a build from `python build-release-zip.py` directly, without a release, and
  ask for an install with `--tts-backend xtts` and with `--tts-backend f5`: ready plus one `/tts` per
  engine. This is the only live check on AMD hardware: there is none here and the gaming PC is NVIDIA.
  Until it is reported, the fix counts as "not checkable live" for the next release decision.

## Open questions

None.
