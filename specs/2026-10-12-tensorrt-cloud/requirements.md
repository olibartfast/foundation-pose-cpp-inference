# Requirements — Phase 4 TensorRT Backend on Cloud GPU

Spec: `specs/2026-10-12-tensorrt-cloud/requirements.md` · Branch: `master` · Roadmap: Phase 4

## Goal
Prove the TensorRT backend path end-to-end: it compiles against TRT 10.13, builds engines from the Phase-2 ONNX with dynamic batch, and passes the same acceptance (unit + backend + E2E) on a Brev L4 box.

## In Scope
- [R-1] TRT compile: `tensorrt_backend.cpp` builds against TRT 10.13.3.9 headers — fix API drift ONLY per the downloaded headers (never from memory), minimal diffs.
- [R-2] Dynamic-batch support (expected gap from code read): optimization profile (min/opt/max batch) at engine build; `setInputShape` per run; device buffers sized for max profile dims; sync execute via the API the headers actually provide (`enqueueV3` vs `executeV2` — decide by inspection). FP32 only.
- [R-3] Cloud acceptance on Brev L4 (24GB, cc 8.9): `cmake -B build -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON`, build, `ctest` green incl. live `RegisterAndTrackOnSampleData` (engines cached to `data/*.trt`).
- [R-4] Hygiene: `*.trt` gitignored; no ORT-conditional breakage (default ORT build still green locally after backend edits — backend file is TRT-guarded, so this is a re-verification, not a rebuild risk).

## Out of Scope
- ORT-vs-TRT numeric parity across binaries (bar stays shapes+finite+r cooperation, same as ORT phases).
- Local TRT validation (no CUDA toolkit on this box).
- FP16/INT8, cross-GPU engine portability (engines are GPU-specific; cache is local to `data/`).
- Textured rendering / normalizer calibration (Deferred).

## Decisions
- [D-1] L4 over A100 — Rationale: 24GB is ample for 68MB-class models; ~$0.9/hr vs A100 ~$2+/hr; cc 8.9 fully supports TRT 10 + CUDA 13.
- [D-2] Pre-seed `build/_deps/TensorRT-10.13.3.9/{include,lib}` (partial tar extract) — Rationale: full 6.2GB tarball + extract + build exceeds the 10GB box disk; CMake skips download when `NvInfer.h` exists.
- [D-3] Direct planner implementation — Rationale: tight diagnose→header→fix loop on the box; same pattern as Phase 3.
- [D-4] Engine profile max batch 256 (min 1, opt 16) — Rationale: covers register default 240 if ever run unreduced; memory ~2×590MB worst case fits L4.

## Constraints
- TRT 10.13.3.9 + CUDA 13 (per CMakeLists); EGL surfaceless fallback already in place for headless.
- No behaviour change to ORT path or pipeline logic; backend-interface compatible.

## Dependencies
- Codebase: `src/backends/tensorrt_backend.*`, `CMakeLists.txt` (TRT section, unchanged expected).
- External: CUDA toolkit on box (verify, apt-install if missing); TRT tarball (public URL verified 2026-10-12, 6.18GB); `data/*.onnx` (present).

## Context
- Finding (code read, unverified until headers inspected): backend sets no profile, never calls `setInputShape`, sizes buffers from `-1` dims, uses `executeV2` — all fatal for explicit-batch dynamic models. Confirm each against `NvInfer.h` on the box.
- Finding: TRT download URL redirects (302) to a public 200 (6,184,523,780 bytes) — no auth needed.
- Inference: `enqueueV3` is the TRT-10 sync path; `executeV2` status to be confirmed in headers.

## Assumptions & Open Questions
- [A-3] Brev L4 image has (or can apt-install) CUDA 13 toolkit + driver userspace matching — verify first; if toolkit install exceeds disk, spill to a bigger-disk type per [D-1] fallback chain.
- [Q-5] Engine build time on L4 for the transformer refiner (could be 10+ min) — observe, record.

## Definition of Done (requirements level)
- [ ] Every [R-n] is implemented or explicitly deferred with a tracked location
- [ ] No In Scope behavior silently dropped; no Out of Scope work smuggled in
