# Validation — Phase 6 Demo Parity + Sequence Demos

## Automated Checks
```text
cmake --preset default && cmake --build build
./build/unit_tests --gtest_color=no
./build/integration_tests --gtest_color=no
python3 -m py_compile deploy/prepare_bop_scene.py
```

- [x] [V-1] Unit parity suite: 22/22 pass (`test_processing_utils.cpp` +
  `test_pipeline_parity.cpp`), including depth kernels, bbox translation,
  pose delta, center transform, box_3d crop, symmetry clustering, texture load,
  config.yml parsing.
- [x] [V-2] Integration: `RendererCropRendersCentredObject` passes on EGL;
  ONNX-dependent tests still skip cleanly because real models are absent.
- [x] [V-3] `demo_app` synthetic smoke: 3-frame sequence with scripted dummy
  ONNX models (zero refiner delta, zero scores) completes register→track,
  writes `ob_in_cam/*.txt`, `track_vis.mp4` (320×240, 3 frames), prints timings
  (register 66 ms, track avg 19 ms, ~52 FPS on CPU dummy models; not a
  real-model benchmark).
- [x] [V-4] `overlay_app` sequence smoke: textured cube rendered onto 2
  synthetic frames, output MP4 320×240/2 frames, centre pixel changed vs
  background (texture/renderer path active).
- [ ] [V-5] Real `demo_data/mustard0` accuracy/tracking clip and YCB-V clip:
  **UNRUN / blocked** — workspace lacks upstream checkpoints (HF 401), exported
  ONNX models, `demo_data/mustard0`, and an NVIDIA GPU. Do not claim demo
  replication complete until run with assets; compare against upstream Python
  pose/overlay output and record cm/deg errors.
- [ ] [V-6] TensorRT profile with default 240 hypotheses: **UNRUN** — no GPU;
  existing 6 GB evidence remains the profile-max=64 constraint.

## Evidence Log
| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | `./build/unit_tests` | pass | 2026-12-25 | 22/22 tests green |
| V-2 | `./build/integration_tests` | pass | 2026-12-25 | 1 pass + 2 skips (no ONNX) |
| V-3 | `demo_app` dummy-ONNX synthetic sequence | pass | 2026-12-25 | 3 poses, MP4, timing log |
| V-4 | `overlay_app --rgb-dir --poses-dir` cube smoke | pass | 2026-12-25 | 2 frames; center pixel [134,128,80] vs bg [37,49,57] |
| V-5 | real demo data/models | blocked | 2026-12-25 | assets absent in environment |
| V-6 | TRT 240-hyp GPU run | blocked | 2026-12-25 | no GPU in environment |

## Deviations / Remaining Work
- Uncertainty: real-model parity still needs Python oracle fixtures captured next
  to the demo data; current parity fixtures encode upstream source formulas but
  cannot measure real-pose error without weights.
- Exact AR-maze scene is not shipped by upstream; `overlay_app` sequence mode is
  the reusable pose-driven textured+depth-occluded AR path.
- `prepare_bop_scene.py` runtime verification requires `numpy`, `opencv`, and
  `trimesh` (already dependencies of existing `deploy/ycbv_*` scripts); only
  `py_compile` ran here.
