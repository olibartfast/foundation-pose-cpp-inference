# Requirements — Phase 1 Build Hardening (ORT)

Spec: `specs/2026-10-12-build-hardening/requirements.md` · Branch: `main` · Roadmap: Phase 1

## Goal
Make the default ONNX Runtime Release build compile warning-clean and keep the existing unit suite green, establishing the baseline for all later inference work.

## In Scope
- [R-1] Default preset configures and builds: `cmake --preset default && cmake --build build` exits 0 (ORT backend, Release).
- [R-2] Unit tests pass: `cd build && ctest --output-on-failure` (at minimum `UnitTests`) green.
- [R-3] Missing-header compile fixes only: `main.cpp` (`<fstream>` for `std::ofstream`), `mesh.cpp` (`<algorithm>`, `<numeric>` for `iota/shuffle/max`), `rotation_grid.cpp` (`<algorithm>` for `sort`, portable pi), `processing_utils.cpp` (`<limits>`), `pose_refiner.cpp` (`<cmath>`, portable pi), `renderer.cpp` (`<array>`), `tensorrt_backend.cpp` (`<cstdio>` for `fprintf`, `<filesystem>` already via header — verify), `onnx_runtime_backend.cpp` (`<array>`, `<algorithm>` for `std::copy`).
- [R-4] No behaviour change: math, crop, render, and inference logic untouched except includes/portable-pi and the `rbo_xyz` handle leak fix if zero-risk (store as member or delete; else defer with note).

## Out of Scope
- Export script rewrite, integration un-DISABLE, renderer resolution/texture redesign, tracking recovery — deferred to Phases 2–3 with pointers in roadmap.
- TensorRT build validation (needs CUDA toolkit + TRT download; Phase 4 on Brev large GPU).

## Decisions
- [D-1] ORT-first, local RTX 3060 for Phase 1; Brev cheap-CUDA box for Phase 4 repeat — Rationale: fastest feedback, no cloud spend until green.
- [D-2] Portable pi via `<numbers>` (`std::numbers::pi`) or `acos(-1)` fallback, not `M_PI` — Rationale: `M_PI` needs `_GNU_SOURCE`, breaks strict builds.
- [D-3] Minimal diffs: headers + leak-handle only — Rationale: keep review to minutes, avoid masking logic bugs.

## Constraints
- C++20, CMake presets `default`; warnings `-Wall -Wextra -Wpedantic` must stay clean.
- Third-party includes stay `SYSTEM`; backend guards unchanged.

## Dependencies
- Codebase: `include/foundationpose/**/*.hpp`, `src/**/*.cpp`, `src/**/*.hpp`, `apps/*.cpp`, `tests/unit/test_processing_utils.cpp` (existing 8 TESTs).
- External: OpenCV, EGL, Eigen/Assimp/GTest via CMake FetchContent; ORT 1.21.0 auto-download.

## Context
- Finding (audit 2026-10-12): full pipeline coded; `export_onnx.py:18-61` stubbed; integration test DISABLED; no TODO/FIXME in `include/` or `src/`.
- Inference: `render_batch()` projects with full-res K but FBO is 160×160 — flagged, deferred to Phase 3.

## Assumptions & Open Questions
- [A-1] Local box has OpenCV + EGL + network for ORT/Eigen/GTest fetch — Basis: prior build-san/ dir exists.
- [Q-1] Brev GPU type for Phase 4 — resolve before Phase 4 (cheap L4 vs A100 for TRT).

## Definition of Done (requirements level)
- [ ] Every [R-n] is implemented or explicitly deferred with a tracked location
- [ ] No In Scope behavior silently dropped; no Out of Scope work smuggled in
