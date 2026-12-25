# Plan — Phase 5 Real-Data Demos + YCB Accuracy Probe

## Group 1 — Data (no code)
- [T-1] Download base+models+test_bop19 to `data/ycbv/`, unpack, verify scene layout for one scene (000048+). — Deliverable: `data/ycbv/ycbv/{base,models,test/...}` present.

## Group 2 — Demos (parallelisable)
- [T-2] `deploy/ycbv_probe.py`: load scene frame (rgb+depth+mask+K+GT), replicate preprocessing (erode r2, bilateral r2, xyzmap), save visualisation strip; print K, depth stats, GT pose. — Deliverable: `data/ycbv/probe/*.png`.
- [T-3] `overlay_app` (apps/overlay_app.cpp + CMake target): video in → per-frame EGL render of wallet mesh at orbit pose → blend → MP4 out. Args: `--mesh --video --output [--frames --scale]`. Reuse `Mesh`/`Renderer` only. — Deliverable: `data/overlay.mp4` plays, mesh visible and rigidly moving.

## Group 3 — Accuracy probe + close
- [T-4] `deploy/ycbv_accuracy.py` or C++ driver? Decision at implementation: cheapest is extending `inference_app` usage via a small script that calls the built binary per frame? `inference_app` does single-frame register already! Reuse it: feed YCB rgb/depth/mask + K, parse output pose.txt, compare vs GT in Python. No new C++ needed. — Deliverable: error table (trans cm, rot deg) for 3 frames + honest verdict.
- [T-5] Validation evidence, roadmap done, docs note (README real-data section, 5 lines).

## Notes
- Direct planner implementation; demos verified by artefacts (images/video/tables), ctest untouched and must stay green.
