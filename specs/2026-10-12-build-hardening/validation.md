# Validation — Phase 1 Build Hardening (ORT)

## Automated Checks
Run from the repository root:

```text
cmake --preset default && cmake --build build
cd build && ctest --output-on-failure
./build/unit_tests --gtest_list_tests
```

- [ ] [V-1] Configure + build (R-1): `cmake --preset default && cmake --build build` exits 0.
- [ ] [V-2] Unit suite (R-2): `cd build && ctest --output-on-failure` green; `unit_tests` lists ≥8 TESTs.
- [ ] [V-3] Header self-containment (R-3): `git diff --stat` touches only `src/**/*.cpp`, `src/**/*.hpp`, `include/foundationpose/**/*.hpp` (renderer header if leak fix), no logic lines besides pi/leak.
- [ ] [V-4] No-behaviour-change (R-4): `git diff` shows includes + `M_PI`→`numbers::pi` + leak-handle only.

## Manual Checks
- [ ] [M-1] `git diff` review: each hunk is an include or pi/leak line, nothing else.

## Evidence Log
| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | `cmake --preset default && cmake --build build` | pass | 2026-10-12 | lib + app + both test binaries linked; 2 planner follow-up fixes beyond worker packets: `rotation_grid.hpp` missing `<opencv2/opencv.hpp>`+`<array>`, `renderer.cpp` `GL_GLEXT_PROTOTYPES` for shader entry points |
| V-2 | `cd build && ctest --output-on-failure` | pass | 2026-10-12 | 2/2 passed (UnitTests + IntegrationTests-disabled-trivial); `unit_tests` 8/8 TESTs green |
| V-3 | `git diff --stat` | pass | 2026-10-12 | 10 files: 9 worker + `rotation_grid.hpp`; confined to includes + pi + leak-handle + GL prototypes |
| V-4 | `git diff` logic review | pass | 2026-10-12 | includes + `M_PI`→`numbers::pi_v<float>` (2 sites) + `rbo_xyz_` promotion + prototypes; no behaviour change |
| M-1 | `git diff` hunk review | pass | 2026-10-12 | each hunk include/pi/leak/prototype only |
| T-10 | `cmake --preset debug-sanitizers && cmake --build build-san` | pass | 2026-10-12 | SAN_BUILD_EXIT=0, `fp_inference_lib` built with ASan+UBSan |
| V-1-cloud | Brev `fp-phase1-verify` (T4): `cmake --preset default && cmake --build build` | pass | 2026-10-12 | BUILD_EXIT=0, all targets incl. gmock_main |
| V-2-cloud | Brev T4: `cd build && ctest --output-on-failure` + `unit_tests` | pass | 2026-10-12 | 2/2 ctest, 8/8 unit — identical to local RTX 3060 |

## Deviations
- Acceptance found 2 defects the audit missed (`rotation_grid.hpp` missing OpenCV include; shader GL prototypes). Fixed by planner directly (workers already returned); recorded here per living-spec rule. No silence: both are include-level, zero logic impact.

## Deviations
- None yet.

## Definition of Done (integration)
- [ ] Every automated and manual check executed, with evidence recorded
- [ ] Evidence traced to [R-n]; deviations documented
- [ ] Spec, code, roadmap, and changelog agree — merge as one coherent change
- [ ] Durable discoveries propagated to `tech-stack.md` / `mission.md`
