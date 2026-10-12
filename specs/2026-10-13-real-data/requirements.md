# Requirements — Phase 5 Real-Data Demos + YCB Accuracy Probe

Spec: `specs/2026-10-13-real-data/requirements.md` · Branch: `master` · Roadmap: Phase 5

## Goal
Exercise the pipeline on real data: YCB-Video (BOP) gives RGB-D + meshes + K + GT poses for the first honest accuracy probe; the pexels clip gives real backgrounds for a renderer overlay demo.

## In Scope
- [R-1] Fetch BOP YCB-V subset to `data/ycbv/` (gitignored): `ycbv_base.zip` (camera/GT), `ycbv_models.zip` (meshes), `ycbv_test_bop19.zip` (12 scenes × 75 frames). Verify layout (`scene_camera.json`, `scene_gt.json`, `mask/`, `depth/`, `rgb/`).
- [R-2] Preprocessing demo on real sensor depth: script/notebook-free — extend `deploy/` with `ycbv_probe.py` (stdlib+numpy+opencv) that loads one YCB frame, runs the equivalent of our C++ preprocessing chain, and saves side-by-side depth/xyz visualisations to `data/ycbv/probe/`. (Depth-Anything integration explicitly excluded; demo uses YCB real depth, not pexels.)
- [R-3] AR overlay demo on pexels: new `overlay_app` CMake target — loads `data/mesh.obj`, renders it at a scripted slow-orbit pose over `/home/oli/repos/pexels_walking_segmented.mp4` frames (720p), alpha-blends, writes `data/overlay.mp4` via OpenCV VideoWriter. No depth, no tracking — renderer exercise only.
- [R-4] Real 6DoF probe: run `register_pose` (ORT or TRT, whichever build is active) on 1–3 YCB frames using GT modal masks, report translation/rotation error vs `scene_gt.json`. Expect poor numbers (grey renderer, assumed normalizers) — REPORT ONLY, no tuning in this phase.

## Out of Scope
- Textured rendering, normalizer calibration (accuracy levers — next packet with this probe as baseline).
- Depth-Anything / monodepth integration.
- Tracking over video sequences; multi-object scenes (probe = single target object per frame).
- Committing YCB data (gitignored, documented fetch).

## Decisions
- [D-1] BOP YCB-V `test_bop19` (not full test_all/original) — Rationale: 660MB vs ~10GB+, curated 900 frames with GT.
- [D-2] GT modal masks as `register` input — Rationale: isolates pose quality from segmentation quality.
- [D-3] Depth demo on YCB, overlay demo on pexels — Rationale: each demo uses data that actually supports it; no model dependencies added.
- [D-4] Demo apps are tools, not tests — Rationale: `overlay_app` verified by inspecting output video, not ctest.

## Constraints
- BOP units: models mm, depth uint16 mm, GT t in mm — convert to metres at the boundary (pipeline is metres).
- BOP YCB-V models are bbox-centered already; our `load_mesh` re-centers — record the double-centering check in validation.
- No Python at inference; `deploy/` scripts are offline tooling only.

## Dependencies
- External: HF `bop-benchmark/ycbv` archives (URLs verified 2026-10-13); pexels clip (present).
- Codebase: `Renderer`, `Mesh`, `FoundationPoseEstimator`, exported ONNX/TRT (present).

## Context
- Finding: pexels clip is pre-annotated detector output (person boxes/masks baked in), 720p/25fps/16s, non-rigid subjects, no depth/K — full 6DoF on it would be fiction.
- BOP format: per-scene `scene_camera.json` (K), `scene_gt.json` (obj_id/R/t), `mask/*_*.png`, `depth/*.png` (mm), `rgb/*.png`.

## Assumptions & Open Questions
- [A-4] `ycbv_test_bop19` unzips with `unzip` (single shard) — verify on fetch.
- [Q-6] Baseline accuracy numbers (owner: this phase, R-4 report).

## Definition of Done (requirements level)
- [ ] Every [R-n] is implemented or explicitly deferred with a tracked location
- [ ] No In Scope behavior silently dropped; no Out of Scope work smuggled in
