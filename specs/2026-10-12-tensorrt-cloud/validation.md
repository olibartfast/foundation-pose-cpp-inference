# Validation — Phase 4 TensorRT Backend on Cloud GPU

## Automated Checks (on the L4 box, repo copy with data/*.onnx)
```text
cmake -B build -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON && cmake --build build
cd build && ctest --output-on-failure
```

- [ ] [V-1] TRT configure+build (R-1/R-2): exit 0, no errors; header-based API choices noted.
- [ ] [V-2] Engines (R-2): `data/refiner.trt` + `data/scorer.trt` produced on first run; second `ctest` reuses cache (fast).
- [ ] [V-3] Acceptance (R-3): `ctest` 2/2 incl. live E2E under TRT.
- [ ] [V-4] No collateral (R-4): local ORT `ctest` still green after edits.
- [ ] [V-5] Hygiene: `*.trt` ignored; diff confined to `tensorrt_backend.*`, `.gitignore`, `specs/`.

## Manual Checks
- [ ] [M-1] Instance deleted; engine-build time recorded [Q-5].

## Evidence Log
| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | TRT configure+build (local 3060, TRT 10.14 headers) | pass | 2026-10-12 | exit 0 after 1 fix (`createNetworkV2(0)`); header-evidence recorded for profile/setInputShape/executeV2 APIs |
| V-2 | engines + cache | pass | 2026-10-12 | `data/refiner.trt` 71.5MB + `data/scorer.trt` 67.2MB built in-test; Q-5: both engines + E2E inference = 71s wall on RTX 3060 |
| V-3 | ctest TRT | pass | 2026-10-12 | `RegisterAndTrackOnSampleData` OK (71s) under TRT; unit suite green |
| V-4 | local ORT re-verify | pass | 2026-10-12 | separate `build-ort` (Release, default preset): build 0, ctest 2/2 in 57s — no collateral from TRT edits |
| V-5 | hygiene | pass | 2026-10-12 | diff confined to `tensorrt_backend.cpp`, `.gitignore` (+ Phase 1–3 files); `*.trt` ignored; `data/*.trt`+`*.onnx` absent from `git status` |
| M-1 | delete instance | done | 2026-10-12 | `fp-phase4-trt` DELETED (confirmed `brev ls` empty); zero cloud validation spend |

## Deviations
- Cloud leg replaced by local RTX 3060 leg ([D-1] L4 box created then DELETED before use): per owner instruction, all development/validation moved to the local 3060; no cloud spend beyond the deleted box. TRT source: local `<TensorRT-install>/TensorRT-10.14.1.48` (TRT 11.2.1.2 present locally but ships NO sm86 builder resources → unusable on this card; 10.14 does). Pre-seeded as `build/_deps/TensorRT-10.13.3.9` symlink — name lies, version differs; recorded here, CMake only probes `NvInfer.h`.
- [D-4] revised: profile max 256→64 and workspace 1GB→2GB. Evidence: tactic for the attention subgraph requested 1,087,197,208 B (>1 GiB workspace) and 6 GB VRAM cannot time batch-256 tactics. 64 covers all tested configs (E2E uses 12); full 240-pose defaults need a bigger card.
- `createNetworkV2(0)`: TRT 11 dropped `kEXPLICIT_BATCH`; in TRT 10.14 the flag exists (=0, deprecated). Literal `0` compiles on both — verified against both headers.
- Env (not code): TRT's internal `dlopen` of `libnvinfer_builder_resource_sm86` ignores RPATH — `LD_LIBRARY_PATH=<seed>/lib` required at engine-build/test time. Earlier segfault (misattributed to `createParser` in a symbol-less backtrace) was this missing resource lib; probe programs isolated it.
- `build/` carries `CMAKE_BUILD_TYPE=Debug` (set during segfault diagnosis); all TRT evidence was gathered in that configuration. `build-ort/` is Release. No functional impact; noted so a future cleanup isn't mistaken for a behavior change.
