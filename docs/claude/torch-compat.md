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
  - **Pocket:** teilte die classic-venv mit AMDs torch; Verdacht CPU-Kernel des AMD-Wheels, im
    Variantenlauf belegt (OpenBLAS, kein MKL, unten).
- **Schalter `rocm_conv`** (`F5W_ROCM_CONV`, `--rocm-conv`; nur `rocm_win`): `miopen` (torch-Standard), `miopen-benchmark` (`cudnn.benchmark`, MIOpen bekommt Workspace, sucht aber je Shape),
  `native` (Default seit 2026-12-06; `cudnn.enabled=False` → torch-eigene GEMM-Faltung über rocBLAS). `torch_compat.use_rocm_conv`
  in `Engine.start` vor dem ersten Worker; ungültiger Wert → `config.rocm_conv_invalid` im Bootstrap
  (vor jeder Installation) bzw. RuntimeError im Server. `/health.rocm_conv` nur auf rocm_win. Auf
  CUDA/CPU wird er weder geprüft noch angewandt.
- **Variantenlauf 2026-12-06 (zweiter Tester-Lauf), warm rtf:** XTTS Standard 8-24 → `native` 0,55-0,65
  (aotriton egal), F5 2,7-4,5 → `native+aotriton` 0,27-0,54, Qwen 1.7B bis 46 → `native` 0,8-0,9, Qwen 0.6B
  `native` 0,7-0,8, OmniVoice → `native+aotriton` 0,12-0,22. `findfast` überall knapp hinter `native`,
  `bench` schlechter als Standard. Bench: MIOpen-Erstaufruf je Länge 4,8-7,9 s (danach 3-6 ms), native
  54 ms / 5-10 ms. CPU: `BLAS_INFO=open`, „MKL not found“, Matmul 31 GFLOP/s (NVIDIA-PC 400).
- **Entschieden (Plan 2026-12-06-rocm-win-speed-defaults):** `rocm_conv` Default `native`; AOTriton per
  Bootstrap-Env an (Hörproben F5/OmniVoice vom User abgenommen); Pocket auf rocm_win in `.venv-cpu`
  (unten › rocm_win im Bootstrap). Verworfen: `MIOPEN_FIND_MODE=FAST` (langsamer als native),
  `miopen-benchmark`, OpenBLAS-Thread-Tuning (ungemessen).
- **Bestätigungslauf 2026-12-06 (dritter Tester-Lauf, neue Defaults ohne Schalter), warm rtf:** XTTS
  0,54-0,66, F5 0,29-0,31, Qwen 0.6B 0,57-0,69, Qwen 1.7B 0,68-0,79, OmniVoice 0,14-0,25, Pocket 0,88-0,93
  (`.venv-cpu`: torch 2.7.0+cpu, `BLAS_INFO=mkl`, Matmul 345 GFLOP/s), MOSS 0,46-0,57. `/health` meldet
  `rocm_conv native`, `rocm_aotriton "1"`. Gegenproben: `xtts+miopen` Kaltstart 82 s, warm bis 112 s für
  8 s Audio; `f5+noaotriton` rtf ~2,7. Alle 9 Läufe OK, keine Tracebacks.

## rocm_win im Bootstrap: CPU-Gruppe und AOTriton (aus wrapper/bootstrap/CLAUDE.md, Budget)
- **CPU-Gruppe `cpu` (`.venv-cpu`, 2026-12-06):** `EngineSpec.cpu_venv_on` nennt Erkennungs-Backends, auf
  denen eine CPU-Engine statt in ihrer Gruppe dort landet; heute nur Pocket auf `rocm_win` (AMDs torch hat
  OpenBLAS statt MKL: 31 statt ~400 GFLOP/s, Pocket rtf 14-31). Jede Stelle fragt `engines.group_for(spec,
  det.backend)` (deps, model, serve; `engines_in(group, backend)` für die installierte Liste), sonst würde
  XTTS auf rocm_win Pocket über den globalen `engine-pocket`-Marker in die AMD-`.venv` nachinstallieren.
  `step_deps` ersetzt für diese Gruppe die Erkennung durch `gpu_detect.cpu_detection()` für den GANZEN
  Schritt: torch 2.7.0, Python 3.11, CPU-Index, Prüfung gegen 2.7.0; `torch_index_override` gilt dort nicht
  (es meint den GPU-Index). Kein `_GROUP_INSTALL_FIELDS`-Eintrag → klassischer transformers-Pin und
  klassische Fundament-Prüfung, passend für Pocket. Der Server in `.venv-cpu` erkennt weiter `rocm_win`;
  `rocm_conv`/AOTriton sind auf CPU-torch wirkungslos, Pocket rechnet wie immer auf der CPU. Alte
  rocm_win-Installationen bauen beim ersten Pocket-Start `.venv-cpu` (die Pocket-Pakete in `.venv` bleiben
  liegen). Ein venv ohne deps-Marker, dessen Engines alle laufen, wird nur geprüft und markiert (vorher
  IndexError bei leerer Liste).
- **AOTriton auf rocm_win:** `_backend_env` setzt `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` per
  `setdefault` für Modell-Download und Server (ein gesetzter Wert, auch `0`, gewinnt); `/health.rocm_aotriton`
  zeigt den wirksamen Wert. `_server_env(config)` behält seine Signatur (Tests patchen es einargumentig).
