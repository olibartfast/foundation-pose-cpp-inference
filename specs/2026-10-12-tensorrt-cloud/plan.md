# Plan — Phase 4 TensorRT Backend on Cloud GPU

## Group 1 — Box + SDK (no code)
- [T-1] Create L4 box; verify `nvcc`/`cudart` (install `nvidia-cuda-toolkit` if missing, watching disk); pre-seed TRT `include/`+`lib/` into `build/_deps/TensorRT-10.13.3.9/`; configure `-DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON`.
  - Checks: `nvidia-smi`, `nvcc --version`, `ls build/_deps/.../include/NvInfer.h`.

## Group 2 — Backend fixes (per-header evidence)
- [T-2] Compile fixes (R-1): build, fix errors using only `NvInfer.h`/`NvOnnxParser.h` declarations.
- [T-3] Dynamic batch (R-2): profile min/opt/max (1/16/256) on A+B at build; runtime `setInputShape` + max-dim buffers + header-provided sync execute; engine cache `data/*.trt` respected on re-run.
- [T-4] `.gitignore` += `*.trt`.

## Group 3 — Acceptance + close
- [T-5] `ctest` full green on L4 (unit + backend + E2E); record engine-build wall time [Q-5].
- [T-6] Local ORT re-verify (backend file is TRT-guarded; quick `ctest` without ONNX move — proves no collateral).
- [T-7] Delete instance; evidence in validation.md; roadmap done.

## Notes
- Direct planner implementation [D-3]; score once per side (cloud ctest, local ctest).
