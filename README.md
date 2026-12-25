# foundation-pose-cpp-inference

C++ inference engine for [FoundationPose](https://github.com/NVlabs/FoundationPose) — a model-based 6DoF object pose estimation system from NVlabs.

Given an RGB-D frame, an object mask, a 3D mesh of the object, and a camera intrinsic matrix **K**, it outputs a 4×4 pose matrix (object-in-camera). No Python runtime dependency at inference time.

---

## Prerequisites

| Dependency | Notes |
|---|---|
| CMake ≥ 3.18 | |
| C++20 compiler | GCC 12+ or Clang 16+ |
| OpenCV | `sudo apt-get install libopencv-dev` |
| EGL (headless OpenGL) | `sudo apt-get install libegl1-mesa-dev` |
| CUDA toolkit | Required for TensorRT backend only |

Backend SDKs (ONNX Runtime 1.21.0, TensorRT 10.13.3.9) and third-party libraries (Eigen 3.4.0, Assimp 5.3.1, GoogleTest 1.12.1) are **auto-downloaded** by CMake on first configure — no manual install required.

If Assimp is already installed system-wide (`libassimp-dev`) it will be used directly; otherwise it is fetched and built as a static library.

---

## Exporting models to ONNX

The two pretrained FoundationPose checkpoints must be exported from PyTorch before use:

```python
# RefineNet  (weights/2023-10-28-18-33-37/model_best.pth)
torch.onnx.export(
    refiner, (A, B), "refiner.onnx",
    input_names=["A", "B"],
    output_names=["trans", "rot"],
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}},
)

# ScoreNet  (weights/2024-01-11-20-02-45/model_best.pth)
torch.onnx.export(
    scorer, (A, B), "scorer.onnx",
    input_names=["A", "B"],
    output_names=["score_logit"],
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}},
)
```

Both networks share the same input layout: `A` and `B` are `(B, 6, 160, 160)` float32 tensors — RGB (normalised 0–1) plus the XYZ map translated by the candidate pose (`xyz - t`, metres, `normalize_xyz=False`).

---

## Deployment & Model Export

The FoundationPose pretrained checkpoints must be exported from PyTorch to ONNX format before they can be used with this C++ engine.

### 1. Download Checkpoints
Download the pretrained checkpoints from the official upstream [weights folder](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i) and keep the checkpoint timestamps intact:

```text
weights/
├── 2023-10-28-18-33-37/model_best.pth   # RefineNet
└── 2024-01-11-20-02-45/model_best.pth   # ScoreNet
```

Each checkpoint folder also includes a `config.yml` used by `--refiner-config` / `--scorer-config`.

### 2. Export to ONNX
A template script is provided in [`deploy/export_onnx.py`](deploy/export_onnx.py). Copy this script into your **[FoundationPose repository](https://github.com/NVlabs/FoundationPose)** (to access the model definitions) and run:

```bash
# In the FoundationPose repo:
python export_onnx.py \
  --refiner_weights /path/to/weights/refiner/model_best.pth \
  --scorer_weights /path/to/weights/scorer/model_best.pth
```

Finally, move the generated `.onnx` files to your `data/` directory or update your runtime arguments.

---

## Project layout

```
include/foundationpose/       Public API headers (backends/ for inference backend interfaces)
src/core/                     Estimator and config I/O
src/pose/                     Pose preprocessing and rotation-grid utilities
src/geometry/                 Mesh loading and bounding box computation
src/render/                   Headless EGL renderer
src/models/                   RefineNet / ScoreNet wrappers
src/backends/                 ONNX Runtime and TensorRT backend implementations
apps/                         inference_app, demo_app, overlay_app entry points
tests/{unit,integration,benchmark}/  GoogleTest suites and optional benchmarks
cmake/Dependencies.cmake      Third-party dependency configuration
deploy/                       Python model export and dataset helpers
specs/                        Feature specs and validation evidence
```

---

## Build

```bash
# Default: ONNX Runtime backend, Release
cmake --preset default && cmake --build build

# TensorRT backend
cmake -B build -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON && cmake --build build

# Debug with AddressSanitizer + UBSan
cmake --preset debug-sanitizers && cmake --build build-san
```

Optional CMake flags:

| Flag | Default | Description |
|---|---|---|
| `-DWERROR=ON` | OFF | Treat warnings as errors |
| `-DSANITIZERS=ON` | OFF | Enable ASan + UBSan |
| `-DBENCHMARKS=ON` | OFF | Build Google Benchmark targets (requires tests) |
| `-DFOUNDATIONPOSE_BUILD_APPS=ON/OFF` | ON top-level | Build `inference_app`, `demo_app`, and `overlay_app` |
| `-DFOUNDATIONPOSE_BUILD_TESTS=ON/OFF` | ON top-level | Build tests/benchmarks and fetch GoogleTest (defaults OFF as a subproject) |

---

## Inference pipeline

### Two-phase operation

**`register()`** — first frame:
1. Sample ~240 rotation hypotheses from an icosphere grid (40 viewpoints × 6 in-plane rotations).
2. Estimate initial translation by back-projecting the depth centroid of the object mask using **K**.
3. Assign that translation to all rotation hypotheses → pose batch `(N, 4, 4)`.
4. Run **RefineNet** (5 iterations) on the full batch.
5. Run **ScoreNet** on the refined batch; return the highest-scoring pose.

**`track_one()`** — every subsequent frame:
1. Start from the previous frame's pose (single hypothesis).
2. Run **RefineNet** (2 iterations).
3. Return the updated 4×4 pose.

### Neural networks

| Model | Inputs | Outputs |
|---|---|---|
| **RefineNet** | `A (B,6,160,160)`, `B (B,6,160,160)` | `trans (B,3)`, `rot (B,3)` |
| **ScoreNet** | `A (B,6,160,160)`, `B (B,6,160,160)` | `score (B,)` |

- `A` = rendered view of the mesh at the candidate pose.
- `B` = observed camera crop around the projected pose.
- The refiner output is applied as an egocentric delta: `new_pose = delta_pose @ old_pose`.

### Rendering

Offscreen OpenGL rendering via **EGL** (no display required, headless-safe). Renders are batched at 512 poses per call and produce an RGB image and an XYZ map for each candidate pose. Both rendered and observed patches are warped to 160×160 using a perspective crop transform computed from the projected 3D bounding box.

### Depth preprocessing

Raw depth is eroded (radius 2) then bilateral-filtered (radius 2) before any pose estimation step.

---

## Architecture

Strategy Pattern for backend abstraction:

```
InferenceBackend  (abstract, foundationpose::backend)
├── OnnxRuntimeBackend   src/backends/onnx_runtime_backend.*
└── TensorRtBackend      src/backends/tensorrt_backend.*
```

`FoundationPoseEstimator` owns one **RefineNet** instance and one **ScoreNet** instance, each wrapping an `InferenceBackend`. Its test-friendly constructor accepts `std::unique_ptr<InferenceBackend>` for each model to enable mocking without touching the filesystem.

---

## Test

```bash
# All tests
cmake --build build --target run_tests

# Via CTest
cd build && ctest --output-on-failure

# Single test
./build/unit_tests --gtest_filter=Suite.Case
./build/integration_tests --gtest_filter=Suite.Case
```

Tests live in `tests/unit/`, `tests/integration/`, and `tests/benchmark/`.

---

## Lint / Format

```bash
find include src apps tests -type f \( -name '*.cpp' -o -name '*.hpp' \) -exec clang-format -i {} +
clang-tidy src/**/*.cpp apps/*.cpp -- -std=c++20 -Iinclude
pre-commit run --all-files   # clang-format + cppcheck
```

---

## Demo apps

These demo applications are intended to **reproduce the upstream
[FoundationPose demo videos](https://github.com/NVlabs/FoundationPose#demos)** with the C++ inference engine:

- Robotic application demo: `robot_mustard.mp4` — `demo_app` register-then-track
  sequence with pose overlay ([demo data](https://drive.google.com/drive/folders/1pRyFmxYXmAnpku7nGRioZaKrVJtIsroP) `demo_data/mustard0`, upstream [`run_demo.py`](https://github.com/NVlabs/FoundationPose/blob/main/run_demo.py)).
- AR application demo: `ar_maze_c.mp4` — pose-driven textured/depth-occluded
  overlay via `overlay_app` (upstream AR scene assets are not published; this
  is a reusable replacement AR scene driven by tracked poses).
- Results on YCB-Video dataset: `ycbv_tracking_c.mp4` — multi-object
  `Observation | GT | Ours` comparison via `deploy/ycbv_scene_demo.py`
  (upstream [`run_ycb_video.py`](https://github.com/NVlabs/FoundationPose/blob/main/run_ycb_video.py) / keyframe evaluation).

These demos are parity targets for the upstream demonstration results, not a
new benchmark claim.

### Sequence tracking (robot / YCB-V demos)

`demo_app` mirrors upstream `run_demo.py`: it reads a scene with `rgb/`,
`depth/` (uint16 mm), `masks/` (first-frame mask) and `cam_K.txt`, registers on
frame 0, tracks every subsequent frame, writes `ob_in_cam/<frame>.txt`, draws
a 3D bounding box + XYZ axes overlay, and writes `track_vis.mp4`.

```bash
./build/demo_app \
  --mesh data/demo_data/mustard0/mesh/textured_simple.obj \
  --scene data/demo_data/mustard0 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --output-dir debug/mustard0
```

For a BOP YCB-V scene/object, convert the offline dataset layout first:

```bash
python3 deploy/prepare_bop_scene.py \
  --bop-root data/ycbv/ycbv --scene 48 --obj 1 \
  --out data/demo_data/ycbv_000048_obj_000001 --max-frames 75

./build/demo_app --mesh data/demo_data/ycbv_000048_obj_000001/mesh.obj \
  --scene data/demo_data/ycbv_000048_obj_000001 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --output-dir debug/ycbv_000048_obj_000001
```

For a robot manipulation sequence from
[YCBInEOAT](https://github.com/wenbowen123/iros20-6d-pose-tracking) (e.g. the
`bleach0` sequence), convert the sequence into the same layout first:

```bash
python3 deploy/prepare_ycbineoat_scene.py \
  --input data/ycbineoat/bleach0 \
  --out data/demo_data/ycbineoat_bleach0 \
  --start-frame 0 --end-frame 119 --obj-id 12 \
  --models-dir data/ycbv/ycbv/models

./build/demo_app --mesh data/demo_data/ycbineoat_bleach0/mesh.obj \
  --scene data/demo_data/ycbineoat_bleach0 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --output-dir debug/ycbineoat_bleach0
```

If you have the upstream checkpoint `config.yml` files ([weights folder](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i)), pass them with
`--refiner-config <path> --scorer-config <path>` so normalizers, crop ratio,
resize, and `normalize_xyz` are not assumed.

Refiner candidates are processed in bounded chunks (`--batch-size`, default 64)
so the default 240-hypothesis registration fits in memory. ONNX Runtime uses
all CPU threads by default; override with `FP_ORT_THREADS=<n>`. For TensorRT,
the dynamic-batch profile defaults to max 64 (validated on 6 GB); on a larger
GPU set `FP_TRT_MAX_BATCH=256` (and optionally `FP_TRT_OPT_BATCH=64`) and
delete the cached `data/*.trt` engine so it rebuilds with the new profile.

### Pose-driven AR overlay

```bash
./build/overlay_app \
  --mesh data/demo_data/mustard0/mesh/textured_simple.obj \
  --rgb-dir data/demo_data/mustard0/rgb \
  --poses-dir debug/mustard0/ob_in_cam \
  --depth-dir data/demo_data/mustard0/depth \
  --cam-k data/demo_data/mustard0/cam_K.txt \
  --output debug/ar_overlay.mp4
```

Without `--depth-dir` the mesh is alpha-blended; with it, rendered pixels behind
observed scene depth are occluded. `--untextured` renders grey shaded meshes
(useful for GT-vs-estimate visualizations). For virtual-object AR demos, pass a
different mesh with `--mesh-scale <s>` and `--blend 1.0`; add
`--inset-original` to draw the unmodified camera view in a red-bordered inset
bottom-right. The legacy scripted/fixed-pose `--video` mode remains available.

Both `demo_app` and `overlay_app` accept `--stats` to burn a statistics panel
into the output video (frame progress, registration/tracking or render timings
and FPS; `demo_app` also shows translation/rotation error when a `gt_poses/`
directory is present) and `--label <text>` to set the panel title. `demo_app`
also accepts `--dual-view` to write a side-by-side video matching the upstream
tracking demo layout: camera frame with pose overlay on the left and the
rendered object mesh on a black background on the right.

### YCB-V multi-object comparison (Observation | GT | Ours)

```bash
python3 deploy/ycbv_scene_demo.py \
  --bop-root data/ycbv/ycbv --scene 48 --frames 1 36 47 \
  --refiner-config weights/2023-10-28-18-33-37/config.yml \
  --scorer-config weights/2024-01-11-20-02-45/config.yml \
  --out data/ycbv_scene_demo.mp4
```

The script converts BOP meshes with their diffuse textures, runs
`inference_app` per object/mask, renders GT and estimated meshes through
`overlay_app --untextured`, and writes an `Observation | GT | Ours` video in
the upstream `ycbv_tracking_c.mp4` panel format. Pass `--stats` to draw the
frame/object count and mean translation/rotation error on the Observation panel.

---

## Contributing

This repository follows trunk-based development on `main`: short-lived `change/<slug>` and `fix/<slug>` branches, releases from tested trunk commits, and optional stabilization-only `release/<version>` branches. See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, release, feature-flag, and backport contract.

### Resources

- **Upstream FoundationPose**
  - [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) — upstream repository
  - [Upstream README](https://github.com/NVlabs/FoundationPose/blob/main/readme.md) — setup, demo scripts, and data/weights downloads
  - [Project page](https://nvlabs.github.io/FoundationPose/) · [Paper (arXiv)](https://arxiv.org/abs/2312.08344)
  - [Demo data](https://drive.google.com/drive/folders/1pRyFmxYXmAnpku7nGRioZaKrVJtIsroP) · [Network weights](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i)
- **BOP — Benchmark for 6D Object Pose Estimation**
  - [BOP home](https://bop.felk.cvut.cz/home/) · [Datasets](https://bop.felk.cvut.cz/datasets/) · [Leaderboards](https://bop.felk.cvut.cz/leaderboards/)
  - [BOP datasets on Hugging Face](https://huggingface.co/bop-benchmark) — [YCB-V](https://huggingface.co/datasets/bop-benchmark/ycbv), [LMO](https://huggingface.co/datasets/bop-benchmark/lmo), [T-LESS](https://huggingface.co/datasets/bop-benchmark/tless), [HOPE](https://huggingface.co/datasets/bop-benchmark/hope)
