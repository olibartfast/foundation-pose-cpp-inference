# Requirements — Phase 6 Demo Parity + Sequence Demos

Spec: `specs/2026-12-25-demo-parity/requirements.md` · Branch: `main` · Roadmap: Phase 6

## Goal
Close the deterministic pipeline-parity gaps and add the missing sequence/demo
applications needed to reproduce upstream `robot_mustard.mp4`,
`ycbv_tracking_c.mp4`, and an AR overlay like `ar_maze_c.mp4`.

## Methodology Selection (`select-development-methodologies`)
- **Primary: Demonstration-Driven Development** — upstream FoundationPose source
  (`Utils.py`, `estimater.py`, `predict_pose_refine.py`, `predict_score.py`) and
  its demo outputs are the concrete reference contract; parity fixtures assert
  the observable transforms/preprocessing/rendering behavior.
- **Supporting: TDD** — deterministic C++ fixes are pinned by failing-first tests
  in `tests/unit/test_pipeline_parity.cpp` and the renderer crop integration test.
- **Supporting: lightweight Spec-Driven Development** — this existing
  `specs/YYYY-MM-DD-<name>/{requirements,plan,validation}.md` packet records
  intent and convergence with shipped code.
- **Explicit non-adoption:** EDD (no probabilistic LLM output being evaluated),
  BDD/ADD (single maintainer; existing spec criteria already agreed), PDD
  (prompts are not a source of truth).

## In Scope
- [R-1] **Pipeline parity:** upstream-equivalent depth erode/bilateral kernels,
  mask-bbox-centre translation init, `box_3d` crop transform with direct
  160×160 ROI rendering, texture + ambient/diffuse rendering, mesh-centre
  coordinate transform, refiner pose-delta translation semantics, iteration
  propagation, symmetry-aware rotation clustering, optional checkpoint
  `config.yml` loading (including per-axis `trans_normalizer`, radian
  `rot_normalizer`, block-list YAML values, and `normalize_xyz=true`
  background/out-of-bounds masking).
- [R-2] **Deterministic correctness gates:** unit parity fixtures for every
  R-1 fix plus an EGL crop render smoke test; existing integration tests must
  remain green/skip without ONNX assets.
- [R-3] **Robot demo app:** C++ `demo_app` reading a `demo_data`-style RGB-D
  sequence, register frame 0 with mask, track remaining frames, write
  `ob_in_cam/<id>.txt`, draw 3D bbox + XYZ axes, write overlay MP4, print
  register/track latency.
- [R-4] **YCB-V + AR runners:** offline BOP-to-demo-scene converter
  (`deploy/prepare_bop_scene.py`, including BOP diffuse texture assignment),
  multi-object `Observation | GT | Ours` demo (`deploy/ycbv_scene_demo.py`),
  and pose-driven sequence mode for `overlay_app` with optional depth-aware
  occlusion and textured/untextured rendering.
- [R-5] **Performance path:** renderer avoids full-resolution readback + warp
  for inference crops; ROI rendering at 160×160; ORT intra-op threads
  configurable (`FP_ORT_THREADS`, default hardware concurrency); bounded
  refiner batch chunks (`--batch-size`, default 64) keep 240-hypothesis
  registration under memory limits; TRT profile bounds configurable via
  env; demo app reports register/track timing and FPS.

## Out of Scope / Explicitly Deferred
- Live segmentation/mask discovery for arbitrary scenes (demo data provides
  masks).
- Exact AR-maze scene assets (not shipped upstream; replacement AR scene uses
  tracked poses + depth occlusion).
- TensorRT engines with full 240-hypothesis profile on 8 GB Orin Nano;
  profile-64 reduced-hyp TRT path is validated on remote Jetson Orin Nano,
  while `FP_TRT_MAX_BATCH=256` full-profile engine build exceeded 300 s there.
- Exact upstream AR maze scene capture (not published); replacement AR overlay
  uses tracked demo poses with depth occlusion.

## Constraints
- No Python at inference time; `deploy/prepare_bop_scene.py` is offline data
  conversion only.
- Preserve upstream coordinate/pose conventions and public C++ API where possible.
- Warnings clean under project flags; tests deterministic and headless-safe.
