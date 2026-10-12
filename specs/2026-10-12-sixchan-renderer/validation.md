# Validation — Phase 3 Six-Channel Contract + Renderer Policy

## Automated Checks
```text
cmake --build build && cd build && ctest --output-on-failure
./build/integration_tests --gtest_filter=*RegisterAndTrack*
```

- [ ] [V-1] 6-ch tensors (R-1): new/updated unit test on `build_input_tensor` — 6 channels, RGB/255 exact, XYZ minus translation exact (hand-computed 1×1 or 2×2 case).
- [ ] [V-2] Renderer policy (R-2): build clean; E2E renders at frame size (evidence: E2E passes — projection wrong → crops garbage but test only asserts rigidity... supplement: unit or log assert? Record approach in evidence).
- [ ] [V-3] E2E (R-3): `RegisterAndTrackOnSampleData` PASSES with ONNX (register rigid + initialised + track rigid); SKIPS without; full `ctest` green both ways.
- [ ] [V-4] Docs (R-4): grep shows no stale 4-ch/RGB+Z claims in README/AGENTS.md/packet.
- [ ] [V-5] Warnings: build log has no new warnings in touched files.

## Manual Checks
- [ ] [M-1] Brev T4 repeat green; instance deleted.

## Evidence Log
| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | unit 6-ch (`BuildInputTensor.*`, 10/10 unit) | pass | 2026-10-12 | exact RGB/255 + XYZ-t values on 1×2 case; mismatch-throw covered |
| V-2 | renderer policy | pass | 2026-10-12 | `ensure_size` from refiner+scorer; FBO-only recreate; E2E renders at 640×480 (EGL software fallback warnings only) |
| V-3 | ctest E2E pass + skip | pass | 2026-10-12 | pass: 2/2 in 60s (`RegisterAndTrackOnSampleData` 57s, rigid+initialised+track); skip: 2/2 in 0.19s, both integration tests SKIPPED with ONNX moved aside, restored after |
| V-4 | docs grep | pass | 2026-10-12 | README/AGENTS.md/copilot-instructions 4-ch→6-ch; repo-wide grep for stale claims clean (only `(B,4,4)` pose shapes remain, correct) |
| V-5 | warnings | pass | 2026-10-12 | build log: no warnings in touched `src/` files |
| M-1 | Brev `fp-phase3-verify` (T4) repeat | pass | 2026-10-12 | first run FAILED on E2E (`EGL: failed to initialise` — box DRI unusable); after surfaceless fallback: BUILD_EXIT=0, ctest 2/2 in 30.3s; instance deleted after | |

## Deviations
- One planner-side repair inside the phase (not a worker defect): E2E link needed `Eigen/LU` for `determinant()` in the test TU — 2-line fix, recorded here.
- Cloud-first-failure replan (expected, not failure): Brev T4 EGL default-display init failed → added surfaceless-platform fallback to `init_egl` (R-2 scope, headless-safe constitution rule); local re-verified (59s) then cloud green (30.3s). Finding propagated to tech-stack constraints.
