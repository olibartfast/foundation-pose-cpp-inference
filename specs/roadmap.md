# Roadmap

Status values: `idea` · `planned` · `in progress` · `done` · `blocked` · `deferred`

## Phase 1 — Build + unit-test green (ORT)
- Status: done (local RTX 3060 + Brev T4 `fp-phase1-verify`, evidence in `specs/2026-10-12-build-hardening/validation.md`)
- Outcome: `cmake --preset default && cmake --build build && ctest` passes on local RTX 3060 box; missing-header compile errors fixed.
- Proves: baseline compiles; math/crop/pose-delta utils correct.
- Spec: `specs/2026-10-12-build-hardening/` Branch: `main` (in-tree, clean-start verified)

## Phase 2 — Export + integration data path
- Status: done (local + Brev T4 `fp-phase2-verify`, evidence in `specs/2026-10-12-export-integration/validation.md`)
- Outcome: `deploy/export_onnx.py` is a runnable exporter (refiner + scorer) and `tests/integration` runs against real/sample ONNX (or documented synthetic) without DISABLED skip.
- Proves: models producible; end-to-end wiring valid.
- Spec: (next packet)

## Phase 3 — Renderer fidelity + resolution policy
- Status: done (local + Brev T4 `fp-phase3-verify`, evidence in `specs/2026-10-12-sixchan-renderer/validation.md`)
- Outcome: FBO resolution vs full-res K mismatch resolved; textured vs grey-Phong gap quantified; leak (`rbo_xyz`) fixed.
- Proves: sim2real inputs trustworthy for refiner/scorer.

## Phase 4 — Brev cloud GPU matrix (ORT + TensorRT)
- Status: done (local RTX 3060, TRT 10.14.1.48 — cloud leg deleted per owner instruction, zero cloud spend; evidence in `specs/2026-10-12-tensorrt-cloud/validation.md`)
- Outcome: same acceptance on cheap Brev CUDA box + TensorRT backend parity run on large-GPU box.
- Proves: cloud reproducibility; backend equivalence.

## Phase 5 — Real-data demos + YCB accuracy probe
- Status: done (evidence in `specs/2026-10-13-real-data/validation.md`; accuracy baseline recorded, untuned)
- Outcome: YCB-V BOP subset fetched; preprocessing demo on real depth; AR overlay on pexels clip; first reported (not tuned) 6DoF errors vs GT.
- Spec: `specs/2026-10-13-real-data/`

## Phase 6 — Demo parity + sequence demos
- Status: done (CPU ORT + remote Jetson Orin Nano TensorRT validation)
- Outcome: upstream-equivalent preprocessing/crop/pose/textured renderer path; C++ register→track/overlay demo app (mustard0 737-frame clip); depth-occluded AR overlay clip; YCB-V 3-frame full-default accuracy 0.89–1.02 cm / 4.8–5.9°; multi-object Observation|GT|Ours YCB-V demo; BOP scene prep/converter; chunked refiner + threaded ORT + ROI rendering performance path; remote Jetson Orin Nano TRT 10.16.2 build/tests and 9.2 FPS tracking clip.
- Evidence: `specs/2026-12-25-demo-parity/validation.md` (24 unit tests, integration tests CPU+TRT, ctest, ONNX export parity, YCB-V accuracy CPU+TRT, generated clip metadata/errors, remote Jetson results).
- Spec: `specs/2026-12-25-demo-parity/`

## Deferred / Revisit
- [Tracking-loss recovery + scorer-gated re-init (needs Phase 2 E2E numbers first)]
- [TensorRT full 240-hypothesis profile engine build (>300 s / memory-limited on 8 GB Orin Nano)]

_Revision: 2026-10-12 — initial roadmap, Phase 1 in progress_
