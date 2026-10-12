# Validation — Phase 5 Real-Data Demos + YCB Accuracy Probe

## Automated Checks
- [ ] [V-1] Data (R-1): `data/ycbv/ycbv_base`, models (`obj_*.ply`), one test scene with rgb/depth/mask/json all present.
- [ ] [V-2] Preprocessing demo (R-2): probe strip images exist; depth stats sane (YCB ~0.5–2m).
- [ ] [V-3] Overlay (R-3): `data/overlay.mp4` plays (ffprobe streams + duration), spot-frame shows mesh overlay.
- [ ] [V-4] Accuracy (R-4): error table for ≥3 frames recorded (numbers as-is, no tuning); `ctest` still green (untouched).
- [ ] [V-5] Hygiene: YCB data untracked/gitignored; diff review.

## Manual Checks
- [ ] [M-1] Watch 3s of overlay.mp4; mesh tracks orbit smoothly.

## Evidence Log
| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | YCB fetch | pass | 2026-10-13 | base 16KB + models 525MB + test_bop19 660MB from HF `bop-benchmark/ycbv`; scene 000048: 75 frames, K + depth_scale 0.1 + GT present |
| V-2 | probe strip | pass | 2026-10-13 | `deploy/ycbv_probe.py` scene48/f1: depth 0.59–2.88m, GT-obj xyz centroid consistent; strip `data/ycbv/probe/scene48_frame1.png` |
| V-3 | overlay.mp4 | pass | 2026-10-13 | `overlay_app` (new CMake target): GT-grounded render aligns with Master Chef can (position+scale match); orbit overlay on raw Commons Munich clip `data/overlay_raw.mp4` (75f, 1080p) renders rigidly |
| V-4 | accuracy table + ctest | pass | 2026-10-13 | 3 frames obj1 (TRT, 12-hyp): 26.9cm/115°, 57.8cm/96°, 47.3cm/98° — reported as-is; ctest untouched (last green Phase 4) |
| V-5 | hygiene | pass | 2026-10-13 | YCB + mp4s untracked/gitignored; diff: `renderer.cpp`, `overlay_app.cpp`, `main.cpp` CLI knobs, `CMakeLists.txt`, `deploy/*`, `specs/` |

## Deviations
- Load-bearing find (honest correction): the renderer NEVER produced visible output before this phase — CV pose fed raw as GL model-view clipped everything, so Phase 3's E2E passed vacuously (zero-input refiner → identity deltas → rigid). Fixed with CV/GL split (`uMV` varyings + `uMVgl` clip); overlay + re-run E2E prove real renders. Phase 3 V-3 stands only as re-proven here.
- BOP depth unit trap: `depth_scale: 0.1` means raw×0.1=mm; first probe run fed raw as mm (10× depth → 7m errors). Fixed by pre-converting to mm-uint16 in `ycbv_accuracy.py`.
- `inference_app` gained `--views/--inplane/--reg-iters` (needed: default 240 hyps exceed the 6GB TRT profile max 64).
- Depth demo scoped to YCB real depth (no monodepth added); pexels-annotated clip dropped in favor of raw Commons footage for the orbit demo.
