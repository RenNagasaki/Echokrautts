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

## Tempo auf rocm_win (2026-12-06, Tester-Lauf RX 9060 XT gfx1200)
- **Befund (read-only, aus `test-result`):** warm rtf XTTS 8-19, Qwen 0.6B 20-42, Qwen 1.7B 3-14,
  OmniVoice 2,3-2,7, F5 2,8-4,5, Pocket (CPU) 15-20; MOSS (ONNX, CPU) 0,4-0,8 normal.
  - **XTTS/Qwen/OmniVoice = MIOpen-Faltungen:** nur diese drei loggen `MIOpen(HIP): Warning
    [IsEnoughWorkspace] … GemmFwdRest … size: 0` (XTTS 336×, viele Workspace-Größen = viele Shapes).
    Torch gibt MIOpen ohne `cudnn.benchmark` keinen Workspace, für gfx1200 fehlen Find-DB-Einträge →
    Rückfall-Lösung je neuem Shape. Passt zu den Zeiten: XTTS liefert Teil 1 in 0,64 s, danach ~16 s je
    Teil (coqui `inference_stream` dekodiert jedes Mal ALLE bisherigen Latents → neue Länge je Teil);
    Qwen 1.7B 167 → 41 → 27 s und schneller als 0.6B, das davor lief (gemeinsamer Codec-Decoder,
    MIOpen-Cache auf Platte).
  - **F5:** keine MIOpen-Warnung, aber SDPA meldet Flash/Mem-Efficient als „experimental" → Math-Pfad.
    Erwartung aus FLOPs (~1/5 RTX 5090) wäre rtf ~1,6.
  - **Pocket:** teilt die classic-venv mit AMDs torch; Verdacht CPU-Kernel des AMD-Wheels (ohne
    MKL/oneDNN?). Unbelegt bis `bench-venv.txt` (torch-Config + CPU-Matmul) vorliegt.
- **Schalter `rocm_conv`** (`F5W_ROCM_CONV`, `--rocm-conv`; nur `rocm_win`): `miopen` (Default = bisheriges
  Verhalten), `miopen-benchmark` (`cudnn.benchmark`, MIOpen bekommt Workspace, sucht aber je Shape),
  `native` (`cudnn.enabled=False` → torch-eigene GEMM-Faltung über rocBLAS). `torch_compat.use_rocm_conv`
  in `Engine.start` vor dem ersten Worker; ungültiger Wert → `config.rocm_conv_invalid` im Bootstrap
  (vor jeder Installation) bzw. RuntimeError im Server. `/health.rocm_conv` nur auf rocm_win. Auf
  CUDA/CPU wird er weder geprüft noch angewandt.
- **Default bleibt `miopen`, bis der Variantenlauf des Kits (tools/CLAUDE.md › AMD-Test) entscheidet.**
  Kandidaten danach: `rocm_conv` je Engine, `MIOPEN_FIND_MODE=FAST`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`
  (beide reine Umgebungsvariablen, heute nur im Kit gesetzt), Pocket mit CPU-torch in eigener venv.
