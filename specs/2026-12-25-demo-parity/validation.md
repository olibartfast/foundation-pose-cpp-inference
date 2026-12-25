# Validation — Phase 6 Demo Parity + Sequence Demos

## Automated Checks
```text
cmake --preset default && cmake --build build
./build/unit_tests --gtest_color=no
./build/integration_tests --gtest_color=no
cd build && ctest --output-on-failure
python3 -m py_compile deploy/prepare_bop_scene.py deploy/ycbv_accuracy.py deploy/ycbv_scene_demo.py
```

- [x] [V-1] Unit parity suite: **24/24 pass** (`test_processing_utils.cpp` +
  `test_pipeline_parity.cpp`): upstream depth kernels, bbox-centre translation,
  `box_3d` crop, texture + original bbox load, sym clustering, pose delta,
  center transform, normalized/raw translation decode, `normalize_xyz`
  invalid/out-of-bounds masking, block-list `config.yml` parsing.
- [x] [V-2] Integration tests with real exported ONNX + generated sample data:
  **3/3 pass** — `RegisterAndTrackOnSampleData`, `RendererCropRendersCentredObject`,
  `BackendLoadsRealOnnx`; `ctest` 2/2 pass.
- [x] [V-3] Upstream weights downloaded (`gdown` Google Drive folder) and exported
  with CPU PyTorch 2.16.0 via `deploy/export_onnx.py`; ONNX parity PASS for
  refiner B=1/3 and scorer B=1/3 (`data/refiner.onnx` 68.2 MB,
  `data/scorer.onnx` 63.9 MB).
- [x] [V-4] Actual checkpoint `config.yml` inspected and loaded: refiner
  `trans_normalizer=[0.02,0.02,0.05]`, `rot_normalizer=0.34906585` rad,
  `normalize_xyz=true`, crop 1.2; scorer `crop_ratio=1.1`,
  `normalize_xyz=true`; block-sequence YAML and `'Infinity'` parsed.
- [x] [V-5] Real YCB-V BOP registration accuracy (scene 000048 obj 1, GT modal
  mask, full defaults 40×6=240 hypotheses, 5 refiner iterations, batch 64):
  | frame | trans_cm | rot_deg (symmetry-aware) | elapsed | max RSS |
  |---|---|---|---|---|
  | 000001 | 1.02 | 4.82 | 73.2 s | 6.12 GB |
  | 000036 | 0.89 | 5.41 | 73.7 s | 6.10 GB |
  | 000047 | 0.93 | 5.91 | 74.1 s | 6.07 GB |
  Reduced-config script (`deploy/ycbv_accuracy.py --views 6 --inplane 180
  --reg-iters 5`): frame 1 1.0 cm/4.6°, frame 36 0.9 cm/17.1°, frame 47
  0.9 cm/4.5°. Full defaults were used for the sign-off table.
- [x] [V-6] EGL crop-render smoke test and debug render comparison confirmed
  ROI rendering, texture loading (diffuse map + UVs), and silhouette alignment
  (full render silhouette vs GT mask IoU 1.0 on YCB frame 1).
- [x] [V-7] Robot-mustard sequence (`demo_data/mustard0`, 737 frames, full
  defaults, CPU ORT 16 threads): `build/demo_app` registered frame 0 in
  **73.9 s**, tracked 736 frames at **230.9 ms/frame (4.3 FPS)**,
  **4:24 wall** total, max RSS **6.12 GB**; wrote 737 pose files and
  `robot_mustard_cpp.mp4` (**640×480, 30 FPS, 737 frames, 24.5667 s**,
  same frame count/duration as upstream asset). Overlay bbox/axes aligns on
  inspected frames 100/400/736; isolated renders compared against upstream
  video at frames 100/400 match tracked orientation.
- [x] [V-8] AR overlay: `overlay_app` sequence mode with tracked mustard poses
  + diffuse texture + depth occlusion processed **463 frames in 6.9 s** and
  wrote `ar_overlay_mustard.mp4` (**640×480, 30 FPS, 463 frames, 15.4333 s**,
  matching upstream `ar_maze_c.mp4` frame count/fps/duration).
- [x] [V-9] Multi-object YCB-V comparison: `deploy/ycbv_scene_demo.py` on scene
  000048 frames 1/36/47 (5 objects each; 6 views×180°, 5 refine iters) produced
  `ycbv_scene_demo.mp4` (**1920×504, 30 FPS, 90 frames, 3.0 s**,
  Observation | GT | Ours panel format matching upstream `ycbv_tracking_c.mp4`).
  Error range across 15 object/frame runs: **0.11–1.92 cm**, **2.4–17.2°**
  (object 1 frame 36 was 17.2° at reduced hypotheses; full defaults give
  5.41° above). Visually inspected frame 1: GT and Ours mesh overlays match the
  observation.
- [x] [V-10] TensorRT validation on remote **Jetson Orin Nano Super** (`oli@100.122.149.16`,
  8 GB unified memory, 6 cores, JetPack R39.2.0, CUDA 13.2, system TensorRT
  10.16.2):
  - CMake TensorRT build with system headers/libs symlinked into
    `build/_deps/TensorRT-10.13.3.9/{include,lib}` (plus CMake CUDA-include
    fix `92e110e`) succeeded.
  - Remote unit tests **24/24 pass**.
  - Remote integration tests with TRT backend + real ONNX models: **2 passed,
    1 skipped** (`BackendLoadsRealOnnx` skipped because ONNX Runtime was OFF);
    `RegisterAndTrackOnSampleData` passed in 278 s including first-time engine
    build; cached engines `data/refiner.trt` 71.5 MB / `data/scorer.trt` 67.2 MB
    (profile max 64) subsequently reuse.
  - Remote YCB-V accuracy (12-hyp/5-iter config, TRT): frame 1 1.02 cm/4.81°,
    frame 36 0.93 cm/17.24°, frame 47 0.93 cm/4.37° (matches CPU).
  - Remote mustard0 737-frame TRT clip: register **684.5 ms**, tracking
    **109.1 ms/frame = 9.2 FPS** (2 refine iters), 1m41 wall including video
    encode; output `~/fp_work/out/robot_mustard_trt.mp4` (640×480, 30 FPS,
    737 frames, 24.5667 s).
  - Full 240-hypothesis TRT scorer profile attempt (`FP_TRT_MAX_BATCH=256`)
    exceeded a 300 s engine-build timeout on Orin; restored profile-max-64
    engines. Full 240-hyp TRT registration remains untested on this hardware;
    reduced-profile path is verified.

## Evidence Log
| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | `./build/unit_tests` | pass | 2026-12-25 | 24/24 tests green |
| V-2 | `./build/integration_tests` + `ctest` | pass | 2026-12-25 | 3/3 integration, 2/2 ctest |
| V-3 | `deploy/export_onnx.py` | pass | 2026-12-25 | torch 2.16.0+cpu; B=1/3 parity |
| V-4 | real `config.yml` values | pass | 2026-12-25 | parsed block lists/radians/normalize_xyz |
| V-5 | YCB-V 3-frame full-default accuracy | pass | 2026-12-25 | 0.89–1.02 cm; 4.82–5.91° |
| V-6 | crop render debug + IoU | pass | 2026-12-25 | silhouette IoU 1.0 at GT |
| V-7 | mustard0 737-frame tracking clip | pass | 2026-12-25 | 4.3 FPS tracking on CPU |
| V-8 | mustard0 463-frame depth-occluded AR clip | pass | 2026-12-25 | 6.9 s render |
| V-9 | YCB-V multi-object 3-panel clip | pass | 2026-12-25 | 15 object/frame errors logged |
| V-10 | TensorRT Jetson Orin Nano build/tests/clip | pass | 2026-12-25 | TRT 10.16.2; tests pass; 9.2 FPS tracking; max-256 engine build timed out at 300 s |

## External Assets Used (not committed; git-ignored/downloaded)
- `/home/oli/fp_work/assets/weights/{2023-10-28-18-33-37,2024-01-11-20-02-45}`
- `/home/oli/fp_work/assets/demo_data/mustard0/mustard0`
- `/home/oli/fp_work/assets/ycbv/{models,test/000048}` (HF `bop-benchmark/ycbv`)
- Exported `data/refiner.onnx`, `data/scorer.onnx`, generated `data/rgb.png`,
  `data/depth.png`, `data/mask.png` (all ignored by git).

## Deviations / Notes
- Exact upstream `ar_maze_c.mp4` scene/script is not published; our AR
  replacement uses tracked `mustard0` poses with diffuse texture and
  depth-aware occlusion at the same frame count/duration/fps (640×480 vs
  upstream 1280×720).
- Robot demo video is single-panel 640×480 bbox+axes overlay vs upstream's
  2-panel 1280×480 format; frame count, duration, and tracked pose orientation
  were checked against the upstream asset.
- YCB multi-object demo uses reduced 12-hypothesis/5-iteration config for
  runtime; full-default accuracy is recorded separately in V-5.
- Remote Jetson TensorRT build needed `-Wno-array-bounds -Wno-stringop-overflow`
  for Assimp with GCC 13.3 `-Werror`; system TRT 10.16.2 headers/libs were
  symlinked into the path CMake probes. Profile max >64 requires a longer
  engine build / more memory on Orin; profile-64 reduced-hyp path is verified.
- Bug fixes discovered during real-asset validation:
  - `normalize_xyz=true` requires raw refiner trans × `mesh_diameter/2` (no
    `tanh`/normalizer); fixed in `decode_translation_delta`.
  - Mesh diameter must cover all vertices (upstream `n_sample=10000`, not 1000);
    fixed default and removed drift.
  - BOP-to-demo mesh conversion must attach `obj_*.png` diffuse texture to the
    PLY UVs; otherwise grey renderer caused rotation drift during tracking.
  - Renderer must interpolate per-vertex diffuse intensity (Gouraud), not
    per-fragment normal dot, to match upstream `nvdiffrast_render`.
- `prepare_bop_scene.py` / `ycbv_scene_demo.py` require `numpy`, `opencv`,
  `trimesh`, `PIL` (same offline tooling deps as existing `deploy/ycbv_*`).
