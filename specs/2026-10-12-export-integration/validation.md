# Validation — Phase 2 Export + Integration Data Path

## Automated Checks
Run from the repository root:

```text
python3 deploy/export_onnx.py --fp_repo /home/oli/repos/FoundationPose \
  --refiner_weights weights/refiner/model_best.pth \
  --scorer_weights weights/scorer/model_best.pth --out_dir data
cmake --build build && cd build && ctest --output-on-failure
```

- [ ] [V-1] Export (R-1): script exits 0; `data/refiner.onnx`, `data/scorer.onnx` exist; input names `[A,B]`, refiner outputs `[trans,rot]`, scorer output rank-1.
- [ ] [V-2] Parity (R-2): B=1 and B=3 shapes + `allclose` vs torch printed PASS.
- [ ] [V-3] C++ backend test (R-3): `ctest` green WITHOUT onnx (SKIP) and WITH onnx (PASS, shapes + finite asserted).
- [ ] [V-4] Sample data (R-4): `data/mesh.obj`, `rgb/depth/mask.png` present; generator re-runnable.
- [ ] [V-5] Hygiene: `git status` shows no `.onnx`; full `git diff` review — no logic touched outside `tests/integration/`, `deploy/`, `.gitignore`.

## Manual Checks
- [ ] [M-1] Brev T4 repeat: same `ctest` green on cloud copy (ships ONNX, not `.pth`); instance deleted after.

## Evidence Log
| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | export script (exact usage cmd) | pass | 2026-10-12 | exit 0; `data/refiner.onnx` 68.2MB `[A,B]→[trans,rot]`, `data/scorer.onnx` 63.9MB `[A,B]→[score]` |
| V-2 | parity check | pass | 2026-10-12 | 4 PASS lines: refiner B=1/B=3 `(B,3),(B,3)`, scorer B=1/B=3 `(B,)` vs torch atol=1e-4 |
| V-3 | ctest skip + pass | pass | 2026-10-12 | skip-path: `BackendLoadsRealOnnx` SKIPPED, ctest 2/2 (0.18s); pass-path: test PASSED (3.4s, shapes + finite) with real ONNX, ctest 2/2 |
| V-4 | sample data | pass | 2026-10-12 | `data/mesh.obj` (42KB wallet) + generator-produced `rgb/depth/mask.png` (K matches test) |
| V-5 | git hygiene | pass | 2026-10-12 | `*.onnx` ignored (pre-existing rule); diff touches `deploy/`, `tests/integration/`, `.gitignore`, `specs/` only |
| M-1 | Brev `fp-phase2-verify` (T4): build + ctest with shipped ONNX | pass | 2026-10-12 | BUILD_EXIT=0, ctest 2/2 (2.18s, backend test ran on real ONNX); instance deleted after | |

## Deviations
- Planner transcribed `deploy/export_onnx.py` directly after two bounded delegated attempts hit step limits with the file unwritten (recipes proven in probes: importlib+stub-Utils, refiner wrapper, manual-MHA scorer wrapper, `mha.set_fastpath_enabled(False)`). Rationale: transcription risk was near-zero with verified oracle numbers (matched: 68.2/63.9MB, same parity lines); a third delegation risked more step burn. Worker isolation rules otherwise respected (no other files touched).
- Load-bearing discovery (recorded, not fixed here): checkpoints prove `c_in=6` (RGB+XYZ), contradicting the repo's 4-ch (RGB+Z) preprocessing contract → Phase 3 owns the C++ tensor fix; DISABLED register E2E stays disabled with pointer. `trans/rot_normalizer` values still assumed (run `config.yml` ungated nowhere).

## Definition of Done (integration)
- [ ] Every automated and manual check executed, with evidence recorded
- [ ] Evidence traced to [R-n]; deviations documented
- [ ] Spec, code, roadmap, and changelog agree — merge as one coherent change
- [ ] Durable discoveries propagated to `tech-stack.md` / `mission.md`
