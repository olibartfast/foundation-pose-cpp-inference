# Plan — Phase 6 Demo Parity + Sequence Demos

## Methodology Stack (from select-development-methodologies)
1. **Demonstration-Driven:** capture upstream behavior as code-level reference
   (`box_3d` crop, upstream depth kernels, pose delta, center transform,
   textured ambient/diffuse render) and demo artifacts.
2. **TDD:** write parity tests in `tests/unit/test_pipeline_parity.cpp` before/with
   fixes; add EGL crop-render integration smoke test.
3. **Spec convergence:** record evidence in validation.md and keep roadmap/README
   aligned; no speculative metrics.

## Execution Slices
- [T-1] Fix `processing_utils`: upstream erode/bilateral, box_3d crop transform
  with `mesh_diameter`, keep 6-channel tensor contract.
- [T-2] Fix `rotation_grid` / estimator: upstream look-at up axis, mask-bbox
  translation center, direct camera-frame translation delta, center pose
  transform, symmetry-aware `cluster_poses`, pass iterations explicitly.
- [T-3] Renderer: load diffuse textures/UVs via Assimp, upload GL texture,
  ambient=0.8/diffuse=0.5 lighting with light_dir_neg=-Z, add
  `render_batch_crops` with clip-space ROI transform; refiner/scorer use
  direct 160×160 crops instead of full-frame readback + warp.
- [T-4] Config loader `config_io`: optional checkpoint `config.yml` parsing for
  normalizers/crop/resize/normalize_xyz/trans_rep/rot_rep/use_normal; wire
  `--refiner-config` / `--scorer-config` into apps.
- [T-5] Add `demo_app` (sequence register→track, pose files, bbox+axes overlay
  MP4, latency stats) and CMake target.
- [T-6] Upgrade `overlay_app` sequence mode (`--rgb-dir --poses-dir
  --depth-dir`) for pose-driven textured AR overlay + depth occlusion while
  preserving video/scripted mode.
- [T-7] Add `deploy/prepare_bop_scene.py` to convert a BOP YCB-V scene/object
  to demo_app layout (mm→m mesh/depth, masks, K, GT poses).
- [T-8] Build/test on CPU ORT + EGL software; smoke-test demo_app with dummy
  ONNX models and overlay_app with synthetic textured cube.
- [T-9] Real-asset validation: download upstream weights/demo_data via gdown
  and YCB-V BOP subset via HuggingFace; export ONNX with CPU PyTorch; verify
  actual `config.yml` values (`trans_normalizer=[0.02,0.02,0.05]`,
  `rot_normalizer=0.34906585 rad`, `normalize_xyz=true`, scorer
  `crop_ratio=1.1`), texture-bearing BOP mesh conversion, and multi-frame
  registration accuracy vs GT.
- [T-10] Step-5 performance: ORT hardware threads (`FP_ORT_THREADS`),
  chunked refiner inference (`--batch-size`, removes full-240 OOM),
  ROI 160×160 rendering, configurable TensorRT profile env
  (`FP_TRT_MAX_BATCH` etc.), timing/FPS capture from demo_app.
- [T-11] Render and inspect real demo artifacts on the available CPU:
  `demo_app` Tracking overlay on mustard0, `overlay_app` pose-driven
  depth-occluded AR clip, and `deploy/ycbv_scene_demo.py` Observation|GT|Ours
  multi-object panels with GT error table.
