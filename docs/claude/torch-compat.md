# torch-Kompatibilität (`src/audio_compat.py`, `src/torch_compat.py`)
Aus `wrapper/src/CLAUDE.md` verschoben (2026-12-05, Budget). Betrifft vor allem `rocm_win` (AMDs
Windows-torch 2.9.1); Erkennung und Installation siehe `wrapper/src/CLAUDE.md` › gpu_detect und
`wrapper/bootstrap/CLAUDE.md`.

- `src/audio_compat.py` — `ensure_native_audio_loading()`: replaces `torchaudio.load` with a
  soundfile-based implementation **iff** torchaudio ≥ 2.9 AND torchcodec is absent (`_needs_shim` is
  pure → unit-testable without torch). Exists for exactly one backend: AMD's native-Windows ROCm
  build ships torch/torchaudio **2.9.1** and nothing older, and from 2.9 `load` is an alias for
  `load_with_torchcodec` → system FFmpeg. Patching the attribute (rather than the call sites) is
  deliberate: both engines call `torchaudio.load` from inside third-party code
  (`f5_tts.utils_infer`, coqui XTTS) that we do not fork, and attribute lookup happens at call time,
  so one patch reaches all of them. Reached through `torch_compat.prepare()` (top of `Engine.start()`,
  before any worker and therefore any engine library is imported). Idempotent (flag on the function).
- `src/torch_compat.py` — **F5 und XTTS auf AMDs Windows-torch 2.9.1 (2026-12-05, Tester-Log RX 9060 XT).**
  Zwei belegte Importfehler, beide vor jedem Wrapper-Code:
  - **F5:** `f5_tts.api` → vocos → `encodec` 0.1.1 (von vocos gepinnt, seit 2022 tot) hat
    `def all_reduce(..., op=torch.distributed.ReduceOp.SUM)`: der Default wird beim Import ausgewertet,
    AMDs Build hat kein distributed → AttributeError. `prepare()` setzt einen `ReduceOp`-Platzhalter
    (+ `is_initialized` → False), **nur** wenn `torch.distributed.is_available()` False ist; danach
    `audio_compat`. F5 nutzt den Mel-Vocos, encodec wird nie instanziiert.
  - **XTTS:** coqui-tts ab 0.27.4 wirft in `TTS/__init__` ImportError bei torch ≥ 2.9 ohne
    torchcodec (`find_spec` hinter `lru_cache`, einziger Aufrufer in 0.28.0). `import_coqui()` legt
    NUR für die Dauer von `import TTS` einen torchcodec-Platzhalter in `sys.modules` und entfernt ihn
    im `finally`: transformers' ASR-Pipeline macht `if is_torchcodec_available(): import torchcodec`,
    und `audio_compat` schaltet sich bei vorhandenem torchcodec ab; beide müssen danach wieder „kein
    torchcodec" sehen. Ein Cache-False aus einem früheren Fehlversuch wird geleert.
  - **Verworfen:** torchcodec installieren (Windows-Wheel ohne FFmpeg, lädt DLLs schon beim Import →
    bricht ASR), coqui 0.27.3 pinnen (192 Dateien Abstand, XTTS-Kern), FFmpeg bündeln.
  - **Aufrufer:** `prepare()` in `Engine.start`, `models.main()`, `xtts_backend.main()` und den F5/XTTS-
    Probes des Bootstraps; `import_coqui()` NUR auf XTTS-Pfaden (`_resolve_model_dir`,
    `XTTSWorker.__init__`, XTTS-Probe). Ein kaputtes coqui im gemeinsamen classic-venv darf F5/MOSS/
    Pocket nicht mitreißen. Auf CUDA/CPU (torch 2.7, distributed vorhanden) ändert beides nichts.
  - **Live auf AMD ungeprüft** (keine Hardware hier); Tests: `tests/test_torch_compat.py` (Fakes).
