# rocm_win speed defaults and a CPU venv for Pocket

Implementation plan: [2026-12-06-rocm-win-speed-defaults](../plans/2026-12-06-rocm-win-speed-defaults.md)

## Goal

Make the engines usable in speed on native Windows ROCm (`rocm_win`) by default, from the
tester's variant run of 2026-12-06 (RX 9060 XT, gfx1200):

- GPU engines: MIOpen off (`rocm_conv=native`) plus AOTriton attention
  (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`) brought warm rtf to XTTS 0.55-0.65, F5 0.27-0.54,
  Qwen 1.7B 0.8-0.9, Qwen 0.6B 0.7-0.8, OmniVoice 0.12-0.22 (default before: 2.6 to 46). Cause: MIOpen
  spends 5-8 s per new tensor shape on gfx1200 (bench: first call 4.8-7.9 s vs 54 ms native).
- Pocket (CPU engine): AMD's torch wheel is built with OpenBLAS and without MKL (31 GFLOP/s CPU matmul
  vs ~400 with the standard wheel), so Pocket runs at rtf 14-31. On rocm_win it gets its own venv with
  the standard CPU torch.

## Starting point

- `rocm_conv` exists (commit fc9623d) with default `miopen`; it is applied only on rocm_win
  (`Engine.start` -> `torch_compat.use_rocm_conv`).
- No AOTriton setting anywhere; the kit sets it per variant.
- Pocket lives in the classic venv group (`.venv`), which on rocm_win carries AMD's torch 2.9.1
  (Python 3.12, wheels by URL). Venv groups are static per engine (`EngineSpec.group`).
- Evidence: the tester's `test-result` folder (result-*.json, bootstrap-*.ndjson, bench-*.txt).

## Scope

1. `rocm_conv` default becomes `native` (still only applied on rocm_win).
2. The bootstrap sets `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` in the env of the server and of the
   model download process when the detection is rocm_win, unless the variable is already set (the
   tester/user can still turn it off with `=0`). `/health` on rocm_win reports the effective value
   (`rocm_aotriton`), so the kit can prove it reached the server.
3. A CPU venv group `cpu` (`.venv-cpu`): an engine spec may name detection backends on which it
   installs there instead of its own group (`EngineSpec.cpu_venv_on`); Pocket names `rocm_win`. The
   group is installed with the standard CPU torch (configured `torch_version` 2.7.0, CPU index,
   configured Python), never with AMD's wheels, and it ignores `torch_index_override` (that names the
   GPU index). deps/model/serve steps all resolve the group through one function
   (`engines.group_for(spec, backend)`). The server inside `.venv-cpu` still detects `rocm_win`;
   `rocm_conv`/AOTriton are no-ops on its CPU torch, and Pocket runs on the CPU as before.
4. Test kit: variants for the old behaviour (`miopen`, `noaotriton`); `AMD-Test.bat` runs a
   confirmation run of all seven engines with the new defaults plus two contrast variants.
5. Tests and docs.

## Out of scope

- CUDA, ROCm-Linux, DirectML, XPU and CPU installs: no behaviour change (Pocket stays in `.venv`
  there).
- Plugin code, releases, `engines.json` (no engine added or removed).
- MOSS (already fast on rocm_win through ONNX) and its PyTorch fallback.
- Removing the now unused Pocket packages from an existing rocm_win `.venv` (harmless leftovers).
- `MIOPEN_FIND_MODE` (slower than `native` in every measured case).

## Acceptance criteria

- [x] `Config().rocm_conv == "native"`; on a non-rocm_win detection `Engine.start` still leaves the
      cudnn flags untouched (existing test stays green).
- [x] The env that `step_model` and `step_serve` hand to their process contains
      `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` on a rocm_win detection, keeps a value already present in
      the environment, and lacks the variable on cuda/cpu detections; `/health.rocm_aotriton` reports it
      on rocm_win only.
- [x] The user has listened to `tts-f5+native+aotriton.wav` and `tts-omnivoice+native+aotriton.wav`
      (tester run 2026-12-06) and accepted them; otherwise scope item 2 is dropped before the merge.
- [x] On a rocm_win detection, `step_deps` for Pocket creates `.venv-cpu` with the configured Python
      (not 3.12), installs torch==config.torch_version from the CPU index (also with
      `torch_index_override` set), installs no AMD wheel, verifies the group against torch 2.7.0 and
      writes `deps-cpu`; the classic venv is not touched.
- [x] An existing rocm_win install with `engine-pocket` from the classic venv builds `.venv-cpu` and
      re-downloads nothing but the model check; XTTS on rocm_win never installs Pocket into `.venv`.
- [x] A venv present without its deps marker while every marked engine imports completes without an
      IndexError and writes the marker.
- [x] On a cuda detection Pocket still installs into `.venv` (classic), unchanged.
- [x] `step_model` and `step_serve` run Pocket from `.venv-cpu` on rocm_win and from `.venv` elsewhere.
- [x] `_stop_stale_processes` covers `.venv-cpu` (engines.GROUPS includes `cpu`).
- [x] Kit: `windows-test-all.ps1` knows `miopen` and `noaotriton`; `windows-test.ps1` records
      `rocm_aotriton`; `windows-test.ps1` and `windows-test-all.ps1` parse under PowerShell 5.1 (checked
      on the Windows PC); `AMD-Test.bat` runs `xtts,f5,moss,pocket,qwen-0.6b,qwen-1.7b,omnivoice,
      xtts+miopen,f5+noaotriton`.
- [x] Docs updated (torch-compat.md, engines.md, wrapper/bootstrap/CLAUDE.md, tools/CLAUDE.md, README incl.
      the Pocket row, CLAUDE.md).
- [x] `VERIFY_LEVEL=quick node .claude/verify.js` green for the final tree.

## Post-merge checks

- Tester run of the new kit on the RX 9060 XT confirms the speeds and that Pocket reports a CPU torch
  2.7.0 in packages-venv-cpu.txt (needs the tester; reported when the result arrives).

## Open questions

None (the listening check is an acceptance criterion).
