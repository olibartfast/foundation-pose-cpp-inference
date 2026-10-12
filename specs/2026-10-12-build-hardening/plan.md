# Plan — Phase 1 Build Hardening (ORT)

## Group 1 — Header/portability fixes (no logic change)
- [T-1] `main.cpp`: add `<fstream>` (+ `<stdexcept>` for `runtime_error`) — Deliverable: `std::ofstream` resolves.
- [T-2] `mesh.cpp`: add `<algorithm>`, `<numeric>` — Deliverable: `iota/shuffle/max` resolve.
- [T-3] `rotation_grid.cpp`: add `<algorithm>`, `<array>` (verify), replace `M_PI` with `std::numbers::pi_v<float>` via `<numbers>` — Deliverable: `sort` + pi portable.
- [T-4] `processing_utils.cpp`: add `<limits>` — Deliverable: `numeric_limits` resolves.
- [T-5] `pose_refiner.cpp`: add `<cmath>`, `<numbers>`, replace `M_PI` — Deliverable: `tanh` + pi portable.
- [T-6] `renderer.cpp`: add `<array>` — Deliverable: `std::array` resolves. Leak note: promote local `rbo_xyz` to member `rbo_xyz_` (header + init/destroy) OR `glDeleteRenderbuffers` at end of `init_gl` failure path — smallest safe fix.
- [T-7] Backends: `onnx_runtime_backend.cpp` add `<array>` (+ verify `<algorithm>` for `std::copy`); `tensorrt_backend.cpp` add `<cstdio>` (+ verify `<filesystem>`/`<span>` reachability via header) — Deliverable: both TUs self-contained.
  - Checks: `cmake --preset default` configure clean after each subgroup.

## Group 2 — Verification
- [T-8] Full build: `cmake --preset default && cmake --build build` — Deliverable: exit 0.
- [T-9] Unit + ctest: `./build/unit_tests` then `cd build && ctest --output-on-failure` — Deliverable: all green.
- [T-10] Sanitizer spot-check (optional if time): `cmake --preset debug-sanitizers && cmake --build build-san` — Deliverable: compiles.
- [T-11] Execute everything in `validation.md`, record evidence.

## Notes
- Conventions: keep diffs to include-blocks + pi lines; do not reformat files.
- Orchestration: Groups 1a (T-1..T-5) and 1b (T-6..T-7) are independent — dispatch in parallel with disjoint writable paths; planner merges then runs Group 2 once (score-once discipline).
