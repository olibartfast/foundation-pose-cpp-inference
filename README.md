# foundation-pose-cpp-inference

C++ inference engine for [FoundationPose](https://github.com/NVlabs/FoundationPose) — a model-based 6DoF object pose estimation system from NVlabs.

Given an RGB-D frame, an object mask, a 3D mesh of the object, and a camera intrinsic matrix **K**, it outputs a 4×4 pose matrix (object-in-camera). No Python runtime dependency at inference time.

**Video showcase:** [FoundationPose C++ on Jetson Orin Nano — Tracking, AR & YCB-V Demos](https://www.youtube.com/watch?v=eD-p7wFPflM)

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

The two pretrained FoundationPose checkpoints must be exported separately from PyTorch before use — there is no single combined ONNX file for the global pipeline:

```python
# RefineNet  (weights/2023-10-28-18-33-37/model_best.pth)
torch.onnx.export(
    refiner, (A, B), "refiner.onnx",
    input_names=["A", "B"],
    output_names=["trans", "rot"],
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}, "trans": {0: "B"}, "rot": {0: "B"}},
)

# ScoreNet  (weights/2024-01-11-20-02-45/model_best.pth)
torch.onnx.export(
    scorer, (A, B), "scorer.onnx",
    input_names=["A", "B"],
    output_names=["score"],
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}, "score": {0: "B"}},
)
```

Both networks share the same input layout: `A` and `B` are `(B, 6, 160, 160)` float32 tensors — RGB (normalised 0–1) plus the XYZ map translated by the candidate pose (`xyz - t`, metres, `normalize_xyz=False`). The exact model I/O contract is enforced at load time; see [Model I/O contract](#model-io-contract).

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
Use [`deploy/export_onnx.py`](deploy/export_onnx.py) from the repository root. It
imports the model definitions from your local **[FoundationPose repository](https://github.com/NVlabs/FoundationPose)**
read-only and writes both ONNX files to `data/`:

```bash
python3 deploy/export_onnx.py \
  --fp_repo /path/to/FoundationPose \
  --refiner_weights /path/to/weights/2023-10-28-18-33-37/model_best.pth \
  --scorer_weights /path/to/weights/2024-01-11-20-02-45/model_best.pth \
  --out_dir data
```

This writes `data/refiner.onnx` and `data/scorer.onnx` and verifies ONNX/torch
parity for batch sizes 1 and 3.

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

### Global pipeline contract

The global FoundationPose "model" is a **serial two-model cascade, not an ensemble**:

- **RefineNet** iteratively updates candidate poses using egocentric deltas.
- **ScoreNet** ranks refined candidates during registration only; its scores are
  used for `argmax` selection and are **not** fed back into RefineNet.
- There is no averaging, voting, or parallel ensembling between the two models.
- Tracking uses **RefineNet only** — ScoreNet is not run and no mask is required.
- No single combined ONNX represents the global pipeline. `FoundationPoseEstimator`
  orchestrates the two exported ONNX models plus C++ depth preprocessing, EGL
  rendering/cropping, pose-delta composition, and candidate selection.

#### Global inputs

| API | Inputs |
|---|---|
| `register_pose(rgb, depth, mask, K)` | observed RGB frame, float32 depth (metres), first-frame object mask, camera intrinsics `K`, mesh + estimator config |
| `track(rgb, depth, K)` | observed RGB frame, float32 depth (metres), camera intrinsics `K`, mesh + estimator config, previous frame's pose |

#### Global data flow and intermediate handoff

```mermaid
flowchart TD
    subgraph REG["register_pose() — first frame"]
        GIN["Global inputs:<br/>rgb, depth, mask, K, mesh + config"]
        PRE["Depth preprocessing<br/>erode + bilateral"]
        TRANS["Mask-bbox translation estimate<br/>+ rotation grid → N candidate poses (N,4,4)"]
        REF["RefineNet × 5 iterations<br/>inputs: A, B (N,6,160,160) float32<br/>outputs: trans (N,3), rot (N,3)"]
        POSE["C++ pose update<br/>new_pose = delta_pose @ old_pose<br/>refined poses (N,4,4)"]
        SCORE["ScoreNet<br/>inputs: A, B (N,6,160,160) float32<br/>rendered/warped at refined poses<br/>output: score (N,)"]
        ARG["argmax(score)<br/>scores not fed back to RefineNet"]
        OUT["Global final output:<br/>4×4 object-in-camera pose (Eigen::Matrix4f)<br/>original mesh coordinates"]

        GIN --> PRE --> TRANS --> REF
        REF -->|"trans, rot deltas"| POSE
        POSE -->|"new A/B crops"| SCORE
        SCORE -->|"score (N,) — ranking only"| ARG --> OUT
    end

    subgraph TRK["track() — subsequent frames"]
        TIN["Global inputs:<br/>rgb, depth, K, mesh + config<br/>+ previous frame pose"]
        TREF["RefineNet × 2 iterations (B=1)<br/>no ScoreNet, no mask"]
        TOUT["Global final output:<br/>4×4 object-in-camera pose"]

        TIN --> TREF --> TOUT
    end
```

| Handoff stage | Data | Shape / type | Producer → consumer |
|---|---|---|---|
| Global inputs → RefineNet | `A` rendered 6-channel crop, `B` observed 6-channel crop | `(B,6,160,160)` float32 | renderer/warp + pose batch → RefineNet |
| RefineNet → pose update | `trans`, `rot` (axis-angle) | `(B,3)` each, float32 | RefineNet → `PoseRefiner` decode/composition |
| Refined poses → ScoreNet | new `A`/`B` crops rendered/warped at refined poses | `(B,6,160,160)` float32 | renderer/warp → ScoreNet |
| ScoreNet → final selection | `score` | `(B,)` float32 | `argmax` only; not fed back to RefineNet |

**Global final output:** one `Eigen::Matrix4f` = 4×4 object-in-camera pose in the
original mesh coordinate frame. `register_pose()` returns the highest-scoring
refined pose; `track()` returns the RefineNet-updated pose.

### Two-phase operation

**`register_pose()`** — first frame:
1. Sample ~240 rotation hypotheses from an icosphere grid (40 viewpoints × 6 in-plane rotations).
2. Estimate initial translation from the depth/mask using **K**.
3. Assign that translation to all rotation hypotheses → pose batch `(N, 4, 4)`.
4. Run **RefineNet** (5 iterations by default) on the candidate batch.
5. Run **ScoreNet** on the refined candidates; return the highest-scoring pose.

**`track()`** — every subsequent frame:
1. Start from the previous frame's pose (single hypothesis).
2. Run **RefineNet** (2 iterations by default).
3. Return the updated 4×4 pose.

### Model I/O contract

The pipeline composes two separately exported ONNX models. Both backends validate
this contract at load time (`get_io_contract()` + `validate_model_io`) and reject a
mismatched model with an error listing the observed metadata. The model wrappers
also verify that the loaded model has the expected role (RefineNet vs ScoreNet)
and validate runtime output shapes before reading them. Dimensions marked `B` are
dynamic; all tensors are `float32`.

| Model | Inputs (ordered) | Outputs (ordered) |
|---|---|---|
| **RefineNet** | `A (B,6,160,160)`, `B (B,6,160,160)` | `trans (B,3)`, `rot (B,3)` |
| **ScoreNet** | `A (B,6,160,160)`, `B (B,6,160,160)` | `score (B,)` |

- Inputs must be named exactly `A` and `B` in that order, with 6 channels
  (RGB + pose-relative XYZ), H/W matching the configured input size (160×160 by
  default), and a dynamic batch dimension.
- Outputs must be named and ordered `trans`, `rot` for RefineNet or `score` for
  ScoreNet, with dynamic batch dimension.
- `A` = rendered view of the mesh at the candidate pose.
- `B` = observed camera crop around the projected pose.
- The refiner output is applied as an egocentric delta: `new_pose = delta_pose @ old_pose`.
- During registration, ScoreNet ranks the refined candidate poses; during tracking
  only RefineNet runs.

### Pose output and downstream usage

`register_pose()` and `track()` both return one `Eigen::Matrix4f` — the object-in-camera
pose `T_cam_obj`:

```text
T_cam_obj = [ R  t ]     p_cam = R * p_mesh + t
            [ 0  1 ]     R: 3x3 rotation, t: 3x1 translation in metres
```

- Coordinates are in the standard camera frame (`+X` right, `+Y` down, `+Z` forward),
  matching `K`; `p_mesh` is in the original mesh coordinate frame.
- Pose files contain 16 row-major whitespace-separated values (4 lines × 4 columns):
  `inference_app --output pose.txt` writes the single-frame result, while `demo_app`
  writes per-frame `ob_in_cam/<frame_stem>.txt`. Ground-truth files use the same format.
- For a robot/base frame, compose with the user-supplied camera extrinsic:
  `T_base_obj = T_base_cam @ T_cam_obj`. The estimator itself runs in camera coordinates.
- The demo scene converters center meshes at the origin, so the pose files apply
  directly when rendering the loaded demo mesh. For a mesh with a nonzero original
  bounding-box center, convert to the renderer's centered mesh frame with
  `T_cam_centered = T_cam_obj @ T(+mesh.center)` (as `demo_app --dual-view` does).

```mermaid
flowchart LR
    EST["FoundationPoseEstimator<br/>register_pose() / track()"] --> POSE["4×4 T_cam_obj<br/>pose.txt or ob_in_cam/*.txt"]
    POSE --> TRACK["demo_app<br/>6D tracking + bbox/axes overlay<br/>optional GT stats / dual-view video"]
    POSE --> AR["overlay_app<br/>textured or untextured AR overlay<br/>optional depth occlusion / virtual object scale"]
    POSE --> ACC["deploy/ycbv_accuracy.py<br/>single-frame translation/rotation error"]
    POSE --> MULTI["deploy/ycbv_scene_demo.py<br/>Observation &#124; GT &#124; Ours multi-object panels"]
    POSE --> ROBOT["Downstream robotics / perception<br/>apply T_base_cam @ T_cam_obj"]
```

| Consumer | How the 4×4 pose output is used |
|---|---|
| **`inference_app`** | Runs one-frame `register_pose()` and saves the pose (default `pose.txt`); this file is the input to accuracy probes and external tools. |
| **`demo_app` — 6D tracking** | Registers on frame 0 from the mask, then calls `track()` per frame (the estimator keeps the previous pose internally). Writes `ob_in_cam/<frame>.txt` for every frame and draws the object bounding box + XYZ axes by projecting 3D points with `K` (`u = fx*X/Z + cx`, `v = fy*Y/Z + cy`). Supports `--stats` with optional live GT error and `--dual-view` rendered mesh. |
| **`overlay_app` — AR overlay** | Sequence mode reads `--poses-dir/<stem>.txt` matching each `--rgb-dir` frame, renders the mesh at that pose with the same `K`, and alpha-blends it (`--blend`, default 0.65). With `--depth-dir`, rendered pixels behind observed depth by more than `--depth-tol` (default 0.02 m) are occluded. `--mesh-scale` fits a virtual object mesh; `--untextured`, `--inset-original`, and single-pose `--video --pose` modes are also supported. The overlay stage does not run inference or need a mask. |
| **`deploy/ycbv_scene_demo.py`** | Runs `inference_app` per frame/object/mask, reads each estimated 4×4 pose for error metrics, and renders both estimated and GT poses through `overlay_app --untextured` for `Observation \| GT \| Ours` panels. |
| **`deploy/ycbv_accuracy.py`** | Runs one-frame registration and compares the output pose with GT: translation error `||t_est - t_gt||` (metres, reported in cm) and rotation error `acos(clamp((trace(R_est R_gt^T) - 1) / 2, -1, 1))` in degrees, with object symmetry handling for BOP objects. |
| **Downstream robotics / AR / rendering** | Treat the pose as `T_cam_obj`: project mesh points with `K`, align scene geometry with `p_cam = R*p_mesh + t`, or transform into a robot/base frame via `T_base_cam @ T_cam_obj`. |

#### 6D tracking recipe

1. Call `register_pose(rgb0, depth0, mask0, K)` on the first frame, then
   `track(rgb, depth, K)` on each subsequent frame. `demo_app` does this for you
   and writes the result per frame to `ob_in_cam/<rgb_stem>.txt`.
2. To draw a 2D pose overlay (as `demo_app` does), transform mesh bounding-box
   corners/axes with `T_cam_obj` and project with `K`:
   `u = fx * X / Z + cx`, `v = fy * Y / Z + cy`.
3. To consume the tracking result in robotics/world coordinates, apply your
   calibrated camera extrinsic: `T_base_obj = T_base_cam @ T_cam_obj`.
4. The same pose folder can be replayed as a rendered mesh by passing
   `--poses-dir <...>/ob_in_cam` to `overlay_app` (or `--dual-view` in
   `demo_app`).

#### AR overlay recipe

1. Produce per-frame pose files named `<rgb_stem>.txt` (from `demo_app`,
   `inference_app`, or your own pose source). The file name must match the
   corresponding `--rgb-dir` frame stem.
2. Run `overlay_app` with `--mesh`, `--rgb-dir`, `--poses-dir`, `--cam-k`, and
   `--output`; it renders the mesh with EGL at each frame's `T_cam_obj` and
   `K`, then alpha-blends it into the camera frame.
3. Optional controls: `--depth-dir` for depth-aware occlusion (`--depth-tol`),
   `--mesh-scale` for a differently sized virtual mesh, `--blend 1.0`,
   `--untextured` for GT-vs-estimate comparisons, and `--inset-original` for a
   red-bordered original-view inset.
4. No mask or neural inference is needed at the overlay stage; only images,
   optional depth, `K`, mesh, and the 4×4 pose files. See the full runnable
   command in [Pose-driven AR overlay](#pose-driven-ar-overlay).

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

### Integration test data

`integration_tests` uses sample files under `data/` (working directory is the
repository root). `data/mesh.obj` is committed; the other files are git-ignored
and the integration test skips gracefully when they are absent:

| File(s) | How to obtain |
|---|---|
| `data/refiner.onnx`, `data/scorer.onnx` | Export with [`deploy/export_onnx.py`](deploy/export_onnx.py); see [Deployment & Model Export](#deployment--model-export) |
| `data/rgb.png`, `data/depth.png`, `data/mask.png` | `python3 deploy/gen_sample_data.py` |

Run `python3 deploy/gen_sample_data.py` to generate the PNGs; it prints the matching camera intrinsics. Once the models and PNGs are in `data/`, run `ctest --output-on-failure` (or `./build/integration_tests`) to exercise the real-ONNX tests and the `register_pose()` → `track()` sample-data test. See [`data/README.md`](data/README.md) for the fixture details.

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
[FoundationPose demo videos](https://github.com/NVlabs/FoundationPose#demos)** with the C++ inference engine.
For the pose output contract and how each demo consumes the 4×4 `T_cam_obj` result,
see [Pose output and downstream usage](#pose-output-and-downstream-usage).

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

## Reproducing the showcase on Jetson with public datasets

These steps reproduce the Jetson TensorRT showcase clips using generic public
RGB-D datasets (YCBInEOAT and BOP YCB-V/LMO/T-LESS/HOPE). No upstream
`demo_data` is required.

### 1. Build on Jetson with TensorRT

On aarch64 Jetson, point the CMake TensorRT probe at JetPack's system
TensorRT/CUDA headers and libraries, then configure with TensorRT enabled:

```bash
mkdir -p build/_deps/TensorRT-10.13.3.9
ln -sfn /usr/include/aarch64-linux-gnu build/_deps/TensorRT-10.13.3.9/include
ln -sfn /usr/lib/aarch64-linux-gnu build/_deps/TensorRT-10.13.3.9/lib
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DFOUNDATIONPOSE_BUILD_TESTS=OFF
cmake --build build -j2
```

Copy exported `data/refiner.onnx` and `data/scorer.onnx` to the Jetson (and
optionally the checkpoint `config.yml` files). The first run builds
`data/refiner.trt` and `data/scorer.trt` next to the ONNX models; delete those
files to force an engine rebuild.

- Default TRT batch profile max is 64. Use `--views 6 --inplane 180` (12
  hypotheses) or `--views 12 --inplane 90` (48) on 8 GB Orin boards. Full
  240-hypothesis registration requires `FP_TRT_MAX_BATCH=256` before building
  engines (slow/memory-limited on 8 GB).
- CPU ONNX builds can run full defaults (`--views 40 --inplane 60`) but
  registration takes ~1 min and ~6 GB RAM.
- Pass the checkpoint configs when available:
  `--refiner-config weights/2023-10-28-18-33-37/config.yml
  --scorer-config weights/2024-01-11-20-02-45/config.yml`.

### 2. Offline dataset preparation

Offline converters need Python 3 with `numpy`, `opencv`, `trimesh`, `Pillow`;
inference on the Jetson remains C++-only.

#### A. Robot manipulation sequences: YCBInEOAT

Example `bleach0` (other sequences: `cracker_box*` → obj 2, `sugar_box*` → obj
3, `tomato_soup_can*` → obj 4, `mustard*` → obj 5):

```bash
mkdir -p data/ycbineoat data/ycbv/ycbv
curl -fL -o data/ycbineoat/bleach0.tar.gz \
  https://archive.cs.rutgers.edu/archive/a/2020/pracsys/Bowen/iros2020/YCBInEOAT/bleach0.tar.gz
tar xzf data/ycbineoat/bleach0.tar.gz -C data/ycbineoat \
  --exclude='bleach0/bleach0.bag' \
  --exclude='bleach0/depth_filled/*' \
  --exclude='bleach0/gt_mask/vis*'

# YCB-V BOP meshes + diffuse textures
curl -fL -o data/ycbv/ycbv_models.zip \
  https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_models.zip
unzip -q data/ycbv/ycbv_models.zip -d data/ycbv/ycbv

# Convert sequence -> demo_app/overlay_app layout
python3 deploy/prepare_ycbineoat_scene.py \
  --input data/ycbineoat/bleach0 \
  --out data/demo_data/ycbineoat_bleach0 \
  --start-frame 0 --end-frame -1 --obj-id 12 \
  --models-dir data/ycbv/ycbv/models
```

The output scene has `rgb/`, aligned `depth/` (uint16 mm), first-frame
`masks/`, `cam_K.txt`, textured `mesh.obj` (metres), and `gt_poses/`.

Dual-view tracking like upstream (left: camera + pose, right: rendered mesh) with live stats:

```bash
./build/demo_app \
  --mesh data/demo_data/ycbineoat_bleach0/mesh.obj \
  --scene data/demo_data/ycbineoat_bleach0 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --views 6 --inplane 180 --reg-iters 5 --track-iters 2 --fps 17.337 \
  --dual-view --stats \
  --label "YCBInEOAT bleach0 | Jetson TRT | Robot tracking" \
  --output-dir data/demo_data/ycbineoat_bleach0/debug \
  --video data/demo_data/ycbineoat_bleach0/robot_tracking.mp4
```

Use `--fps 30` for standard 30 fps output (shorter clip) or source fps
(`17.337` for `bleach0`) to preserve real-time speed.

Virtual-object AR overlay with the red-bordered `Original` inset:

```bash
python3 deploy/export_bop_mesh.py \
  --models-dir data/ycbv/ycbv/models \
  --obj-id 5 --out data/demo_data/ar_assets/mustard_bottle

./build/overlay_app \
  --mesh data/demo_data/ar_assets/mustard_bottle/mesh.obj --mesh-scale 1.3 \
  --rgb-dir data/demo_data/ycbineoat_bleach0/rgb \
  --poses-dir data/demo_data/ycbineoat_bleach0/debug/ob_in_cam \
  --depth-dir data/demo_data/ycbineoat_bleach0/depth \
  --cam-k data/demo_data/ycbineoat_bleach0/cam_K.txt \
  --fps 17.337 --blend 1.0 --inset-original --stats \
  --label "YCBInEOAT bleach0 | Jetson TRT | Virtual AR overlay" \
  --output data/demo_data/ycbineoat_bleach0/ar_tracking.mp4
```

`--mesh-scale` fits the virtual mesh to the tracked object size; `--depth-dir`
adds occlusion by the robot/scene; omit `--inset-original` for plain AR.

#### B. Generic BOP datasets (YCB-V, LMO, T-LESS, HOPE, …)

Archives live at `https://huggingface.co/datasets/bop-benchmark/<dataset>`
(`*_base.zip`, `*_models.zip`, `*_test_bop19.zip`, `*_test_all.zip`). Unpack to
`data/<ds>/<ds>/{models,test/<scene>}`. `prepare_bop_scene.py` handles BOP
`depth_scale`, mm→m mesh conversion, textures, and GT poses:

```bash
python3 deploy/prepare_bop_scene.py \
  --bop-root data/ycbv/ycbv --scene 48 --obj 1 \
  --out data/demo_data/ycbv_000048_obj1 \
  --start-frame 1 --end-frame 600 --max-frames 600

./build/demo_app \
  --mesh data/demo_data/ycbv_000048_obj1/mesh.obj \
  --scene data/demo_data/ycbv_000048_obj1 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --views 6 --inplane 180 --reg-iters 5 --track-iters 2 \
  --dual-view --stats \
  --label "YCB-V scene 48 obj 1 | Jetson TRT | Robot tracking" \
  --output-dir data/demo_data/ycbv_000048_obj1/debug \
  --video data/demo_data/ycbv_000048_obj1/robot_tracking.mp4
```

Notes:

- `*_test_bop19.zip` is a sparse keyframe subset (not continuous video). Use
  `*_test_all.zip` (large) or a contiguous frame window for tracking demos;
  `--start-frame/--end-frame` selects the window.
- Prefer textured datasets/models; geometry-only models (e.g. LMO) track less
  robustly with the diffuse-texture renderer.
- For manual frame extraction, pass the right `--depth-scale` if depth PNGs
  were not converted to millimetres (e.g. raw YCB-V `depth_scale=0.1` →
  `--depth-scale 0.0001` on the CLI).

Multi-object **Observation | GT | Ours** panel with stats:

```bash
python3 deploy/ycbv_scene_demo.py \
  --bop-root data/ycbv/ycbv --scene 48 --frames 1 36 47 \
  --views 6 --inplane 180 --reg-iters 5 --hold-frames 40 --stats \
  --out data/demo_data/ycbv_panel.mp4
```

Single-frame accuracy probe:

```bash
python3 deploy/ycbv_accuracy.py \
  --root data/ycbv/ycbv --scene 48 --obj 1 \
  --refiner-config weights/2023-10-28-18-33-37/config.yml \
  --scorer-config weights/2024-01-11-20-02-45/config.yml
```

#### C. Other RGB-D datasets or a RealSense D435 capture

Provide the same scene contract:

- `rgb/<stem>.png` — RGB frames
- `depth/<stem>.png` — aligned depth, uint16 mm (default `--depth-scale 0.001`)
  or float32 metres (`--depth-scale 1.0`)
- `masks/<first_stem>.png` — first-frame object mask (`>0` = object)
- `cam_K.txt` — 9 row-major intrinsics values
- object mesh in metres (`--mesh`), optional `gt_poses/<stem>.txt` for live
  error stats

For a D435, align depth to color (`rs2::align(RS2_STREAM_COLOR)`), use the
color-stream intrinsics as K, and save the aligned depth as uint16 mm. Then run
the same `demo_app` / `overlay_app` commands.

### 3. Move prepared data to the Jetson

Convert offline on a workstation and copy only converted scenes (not raw
archives):

```bash
tar czf - -C data/demo_data ycbineoat_bleach0 | \
  ssh <jetson> 'tar xzf - -C <repo>/data/demo_data'
```

Run the commands above on the Jetson; videos and `debug/ob_in_cam/*.txt` poses
are written under the scene/output directories.

---

## Contributing

This repository follows trunk-based development on `main`: short-lived `change/<slug>` and `fix/<slug>` branches, releases from tested trunk commits, and optional stabilization-only `release/<version>` branches. See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, release, feature-flag, and backport contract.

### Resources

- **Showcase video**
  - [FoundationPose C++ on Jetson Orin Nano — Tracking, AR & YCB-V Demos (YouTube)](https://www.youtube.com/watch?v=eD-p7wFPflM)
- **Upstream FoundationPose**
  - [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) — upstream repository
  - [Upstream README](https://github.com/NVlabs/FoundationPose/blob/main/readme.md) — setup, demo scripts, and data/weights downloads
  - [Project page](https://nvlabs.github.io/FoundationPose/) · [Paper (arXiv)](https://arxiv.org/abs/2312.08344)
  - [Demo data](https://drive.google.com/drive/folders/1pRyFmxYXmAnpku7nGRioZaKrVJtIsroP) · [Network weights](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i)
- **BOP — Benchmark for 6D Object Pose Estimation**
  - [BOP home](https://bop.felk.cvut.cz/home/) · [Datasets](https://bop.felk.cvut.cz/datasets/) · [Leaderboards](https://bop.felk.cvut.cz/leaderboards/)
  - [BOP datasets on Hugging Face](https://huggingface.co/bop-benchmark) — [YCB-V](https://huggingface.co/datasets/bop-benchmark/ycbv), [LMO](https://huggingface.co/datasets/bop-benchmark/lmo), [T-LESS](https://huggingface.co/datasets/bop-benchmark/tless), [HOPE](https://huggingface.co/datasets/bop-benchmark/hope)
