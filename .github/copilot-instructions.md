# Copilot Instructions

## Project Overview

C++ inference engine for [FoundationPose](https://github.com/NVlabs/FoundationPose) — a model-based 6DoF object pose estimation system from NVlabs. Given an RGB-D frame, an object mask, a 3D mesh of the object, and a camera intrinsic matrix **K**, it outputs a 4×4 pose matrix (object-in-camera). No Python runtime dependency. Follows the same patterns as [rf-detr-cpp-inference](https://github.com/olibartfast/rf-detr-cpp-inference).

## Branching (Trunk-Based Development)

`main` is the single always-releasable trunk. Work on short-lived `change/<slug>` (or `fix/<slug>`) branches based on current verified `origin/main`; keep one small scoped change and owner per branch, and delete branches after integration. Do not add a long-lived `develop` branch or merge one in-progress change branch into another. Releases are tagged from tested trunk commits; optional `release/<version>` branches are only for stabilization/backports, with fixes made on trunk first and cherry-picked in. See `CONTRIBUTING.md` for details.

## Build

```bash
# Default (ONNX Runtime backend, Release)
cmake --preset default && cmake --build build

# TensorRT backend
cmake -B build -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON && cmake --build build

# Debug with sanitizers
cmake --preset debug-sanitizers && cmake --build build-san

# Optional flags:  -DWERROR=ON  -DSANITIZERS=ON  -DBENCHMARKS=ON
```

Backend SDKs (ONNX Runtime, TensorRT) are **auto-downloaded** by CMake into `build/_deps/`. OpenCV must be installed (`sudo apt-get install libopencv-dev`).

## Test

```bash
cmake --build build --target run_tests          # all tests
cd build && ctest --output-on-failure           # via ctest
./build/unit_tests --gtest_filter=Suite.Case    # single test
```

Tests live in `tests/unit/`, `tests/integration/`, `tests/benchmark/`. GoogleTest + GMock for unit; Google Benchmark opt-in via `-DBENCHMARKS=ON`.

## Lint / Format

```bash
clang-format -i src/**/*.cpp src/**/*.hpp
clang-tidy src/*.cpp -- -std=c++20
pre-commit run --all-files   # clang-format + cppcheck
```

## FoundationPose Inference Pipeline

### Pretrained models

Two `.pth` checkpoints (downloaded separately from the FoundationPose release):
- **Refiner**: `weights/2023-10-28-18-33-37/model_best.pth` + `config.yml`
- **Scorer**: `weights/2024-01-11-20-02-45/model_best.pth` + `config.yml`

For C++ inference both must be exported to ONNX (or TensorRT engine) from Python before use:
```python
torch.onnx.export(model, (A, B), "refiner.onnx", input_names=["A","B"],
                  output_names=["trans","rot"], dynamic_axes={"A":{0:"B"},"B":{0:"B"}})
```

### Model I/O shapes

Both networks share the same encoder: a shallow ResNet followed by a Transformer encoder.

| Model | Inputs | Outputs |
|---|---|---|
| **RefineNet** | `A (B,6,H,W)`, `B (B,6,H,W)` | `trans (B,3)`, `rot (B,3)` |
| **ScoreNet** | `A (B,6,H,W)`, `B (B,6,H,W)` | `score (B,)` |

- `H=W=160` (from the pretrained config `input_resize`).
- Channel layout: RGB (3 ch, float32, normalised 0–1) + **pose-relative XYZ** (`xyz - t`, metres, 3 ch) → 6 channels total (`c_in=6`, proven by checkpoint weight shapes).
- `A` = rendered view of the mesh at the candidate pose. `B` = observed camera crop.

### Two-phase operation

**Pose initialisation (`register`)** — first frame only:
1. Sample ~240 rotation hypotheses from an icosphere grid (40 viewpoints × 6 in-plane rotations, then clustered).
2. Estimate initial translation: back-project the depth centroid of the object mask using **K**.
3. Assign that translation to all rotation hypotheses → pose batch of shape `(N, 4, 4)`.
4. Run **Refiner** iteratively (default 5 iterations) on the full batch.
5. Run **Scorer** on the refined batch; return the highest-scoring 4×4 pose.

**Pose tracking (`track_one`)** — every subsequent frame:
1. Start from the previous frame's pose (single hypothesis).
2. Run **Refiner** (default 2 iterations).
3. Return the updated 4×4 pose.

### Rendering (critical non-ML step)

Before every network forward pass, for each candidate pose the 3D mesh is rendered offscreen to produce:
- `rgb_r` — lit colour render of the mesh
- `xyz_map_r` — per-pixel 3D point in camera space `(H, W, 3)`

The Python code uses nvdiffrast, but since differentiability is not needed at inference time, C++ uses **OpenGL offscreen rendering via EGL** (no display required, works on headless servers).

Renders are batched (512 poses per call). Both the render and the live camera frame are then **cropped and warped** to `(160, 160)` using a perspective transform (`tf_to_crops`) computed from the projected 3D bounding box of the mesh at each candidate pose.

### Depth preprocessing

Before anything else, the raw depth image is:
1. **Eroded** (radius = 2) — removes noisy foreground edges.
2. **Bilateral-filtered** (radius = 2) — smooths while preserving edges.

### XYZ map

`depth2xyzmap(depth, K)` — unprojects every pixel using the camera intrinsics into a `(H, W, 3)` float map of 3D points in camera space. The Z-channel of this map (normalised by mesh diameter) is the 4th input channel to both networks.

### Pose delta application (Refiner output)

The refiner outputs a *delta* in egocentric space, not an absolute pose:
- `rot` (axis-angle, 3 values) → convert to rotation matrix via `so3_exp_map`, then transpose.
- `trans` (3 values, scaled by `trans_normalizer` from config) → translation delta in camera space.
- Update rule: `new_pose = egocentric_delta(old_pose, trans_delta, rot_mat_delta)`

### Mesh handling

- Load mesh (e.g. with [Open3D](https://www.open3d.org/) or [Assimp](https://github.com/assimp/assimp)).
- Center it at its bounding-box midpoint (`model_center`); store the offset to add back to all output poses.
- Voxel-downsample the point cloud at `vox_size = max(diameter/20, 0.003)` for hypothesis generation.
- Build `mesh_tensors` (vertices, faces, normals, UV, texture) as GPU buffers for the renderer.

## Architecture

**Strategy Pattern** for backend abstraction (same as rf-detr-cpp-inference):

```
InferenceBackend (abstract, foundationpose::backend namespace)
├── OnnxRuntimeBackend   (src/backends/onnx_runtime_backend.*)
└── TensorRtBackend      (src/backends/tensorrt_backend.*)
```

- `create_backend()` selects the backend at **compile time** via `USE_ONNX_RUNTIME` / `USE_TENSORRT`.
- There are **two separate model instances** (refiner + scorer), each owning an `InferenceBackend`.
- `FoundationPoseEstimator` owns both models and orchestrates the full pipeline.
- Test-friendly constructor accepts `std::unique_ptr<InferenceBackend>` per model for mocking.

## Key Conventions

- **C++20**; CMakePresets.json defines `default` and `debug-sanitizers` presets.
- **clang-format**: LLVM base, `IndentWidth: 4`, `ColumnLimit: 120`, `SortIncludes: CaseSensitive`.
- **clang-tidy**: `bugprone-*`, `cppcoreguidelines-*`, `modernize-*`, `performance-*`, `readability-*`, `clang-analyzer-*`; `HeaderFilterRegex: src/.*`.
- Third-party headers included as `SYSTEM` to suppress their warnings.
- Backend-specific code guarded by `#ifdef USE_ONNX_RUNTIME` / `#ifdef USE_TENSORRT`.
- `[[nodiscard]]` on all getters and pure-query methods.
- `std::span<const float>` for input data; `std::filesystem::path` for file paths.
- Pose matrices are 4×4 column-major `float` — use `Eigen::Matrix4f`.


## Build

```bash
# Default (ONNX Runtime backend, Release)
cmake --preset default && cmake --build build

# TensorRT backend
cmake -B build -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON && cmake --build build

# Debug with sanitizers
cmake --preset debug-sanitizers && cmake --build build-san

# Optional flags
#   -DWERROR=ON       treat warnings as errors
#   -DSANITIZERS=ON   enable ASan + UBSan
#   -DBENCHMARKS=ON   build Google Benchmark targets
```

Backend SDKs (ONNX Runtime, TensorRT) are **auto-downloaded** by CMake into `build/_deps/` on first configure — no manual install required. OpenCV must be installed on the system (`sudo apt-get install libopencv-dev`).

## Test

```bash
# All tests
cmake --build build --target run_tests

# Or via ctest
cd build && ctest --output-on-failure

# Single test
./build/unit_tests --gtest_filter=TestSuiteName.TestName
./build/integration_tests --gtest_filter=TestSuiteName.TestName
```

Tests are in `tests/unit/`, `tests/integration/`, and `tests/benchmark/`. GoogleTest + GMock for unit tests; Google Benchmark (opt-in via `-DBENCHMARKS=ON`).

## Lint / Format

```bash
clang-format -i src/**/*.cpp src/**/*.hpp
clang-tidy src/*.cpp -- -std=c++20
pre-commit run --all-files   # clang-format + cppcheck
```

## FoundationPose Inference Pipeline

The Python source to port lives in:
- `estimater.py` — `FoundationPose` class: top-level `register()` and `track_one()` entry points
- `learning/training/predict_pose_refine.py` — `PoseRefinePredictor`: runs `RefineNet`
- `learning/training/predict_score.py` — `ScorePredictor`: runs `ScoreNetMultiPair`

### Two-phase operation

**Pose initialisation (`register`)** — called on the first frame:
1. Sample ~240 rotation hypotheses from an icosphere grid (40 viewpoints × 6 in-plane rotations).
2. Estimate initial translation by back-projecting the depth centroid of the object mask.
3. Assign that translation to every rotation hypothesis → initial pose batch.
4. Run **Refiner** (N iterations) on the full batch to refine all hypotheses.
5. Run **Scorer** on the refined batch; return the highest-scoring pose.

**Pose tracking (`track_one`)** — called on every subsequent frame:
1. Start from the last known pose (single hypothesis).
2. Run **Refiner** (fewer iterations than registration) on that single pose.
3. Return the updated pose.

### Two neural networks

Both networks receive a **pair of cropped image patches**:
- **A** = rendered view of the 3D mesh at the candidate pose (RGB + XYZ map, `[B, 6, H, W]`)
- **B** = observed camera frame cropped around the projected pose (RGB + XYZ map, `[B, 6, H, W]`)

**RefineNet** (`weights/2023-10-28-18-33-37/model_best.pth`):
- Input: concatenated `[rgbA, xyz_mapA]` and `[rgbB, xyz_mapB]`, each `(B, 6, H, W)`
- Output: `trans` (3D translation delta) + `rot` (axis-angle or 6D rotation delta)
- The pose update is applied as an *egocentric delta*: `new_pose = delta_pose @ old_pose`

**ScoreNet** (`weights/2024-01-11-20-02-45/model_best.pth`):
- Same pair input format as RefineNet
- Output: `score_logit` scalar per hypothesis
- Used only during `register()` to pick the best hypothesis

### Rendering step (critical bottleneck)

Before each network forward pass, for each candidate pose the 3D mesh is rendered offscreen to produce:
- `rgb_r` — rendered colour image
- `depth_r` / `xyz_map_r` — per-pixel 3D coordinates in camera space

The Python code uses **nvdiffrast** (`dr.RasterizeCudaContext`). In C++ this must be replaced with one of:
- OpenGL offscreen rendering via EGL (portable, no display)
- CUDA-based rasterisation (nvdiffrast has C++ bindings)

The render is done in batches of 512 poses at a time.

### Crop windowing

`compute_crop_window_tf_batch` computes a 3×3 perspective transform (`tf_to_crops`) that crops and warps a region of the image around the projected 3D bounding box of the mesh at each candidate pose. Both rendered patches and observed patches are warped with this same transform before being fed to the networks.

### Depth preprocessing

Before any pose estimation, the raw depth image is:
1. Eroded (radius = 2) to remove noisy depth edges.
2. Bilateral-filtered (radius = 2) for smoothing.

### XYZ map

`depth2xyzmap(depth, K)` — unprojects every pixel using camera intrinsics to produce a `(H, W, 3)` float map of 3D points in camera space. Used as the "xyz" channel input to both networks.

### Mesh handling

- The mesh is loaded (e.g. via [trimesh](https://trimesh.org/) in Python) and centered at its bounding-box midpoint.
- The centering offset (`model_center`) is added back to all output poses.
- The mesh diameter is used to set voxel-downsampling resolution and to normalise translation outputs.
- `mesh_tensors` is a dict of GPU tensors (vertices, faces, normals, UV, texture) used by the renderer.

## Architecture

The inference pipeline follows a **Strategy Pattern** for backend abstraction (same as rf-detr-cpp-inference):

```
InferenceBackend (abstract, foundationpose::backend namespace)
├── OnnxRuntimeBackend   (src/backends/onnx_runtime_backend.*)
└── TensorRtBackend      (src/backends/tensorrt_backend.*)
```

- `create_backend()` is a factory that selects the backend at **compile time** via `USE_ONNX_RUNTIME` / `USE_TENSORRT` defines.
- There are **two separate model instances** (refiner + scorer), each wrapping an `InferenceBackend`.
- The main `FoundationPoseEstimator` class owns both models and orchestrates the full pipeline.
- It exposes a test-friendly constructor accepting `std::unique_ptr<InferenceBackend>` for each model to allow mocking.

## Key Conventions

- **C++20**, CMakePresets.json defines `default` (Release + ORT) and `debug-sanitizers` presets.
- **clang-format**: LLVM base style, `IndentWidth: 4`, `ColumnLimit: 120`, `SortIncludes: CaseSensitive`, `Standard: c++20`.
- **clang-tidy**: `bugprone-*`, `cppcoreguidelines-*`, `modernize-*`, `performance-*`, `readability-*`, `clang-analyzer-*` enabled; see `.clang-tidy` for suppressed checks. `HeaderFilterRegex` scoped to `src/.*`.
- Third-party headers included as `SYSTEM` to suppress their warnings.
- Backend-specific code is guarded by `#ifdef USE_ONNX_RUNTIME` / `#ifdef USE_TENSORRT`.
- `[[nodiscard]]` on all getters and pure-query methods.
- Use `std::span<const float>` for input data parameters; `std::filesystem::path` for file paths.
- Pose matrices are 4×4 column-major `float` stored as `std::array<float, 16>` or `Eigen::Matrix4f`.


## Build

```bash
# Default (ONNX Runtime backend, Release)
cmake --preset default && cmake --build build

# TensorRT backend
cmake -B build -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON && cmake --build build

# Debug with sanitizers
cmake --preset debug-sanitizers && cmake --build build-san

# Optional flags
#   -DWERROR=ON       treat warnings as errors
#   -DSANITIZERS=ON   enable ASan + UBSan
#   -DBENCHMARKS=ON   build Google Benchmark targets
```

Backend SDKs (ONNX Runtime, TensorRT) are **auto-downloaded** by CMake into `build/_deps/` on first configure — no manual install required. OpenCV must be installed on the system (`sudo apt-get install libopencv-dev`).

## Test

```bash
# All tests
cmake --build build --target run_tests

# Or via ctest
cd build && ctest --output-on-failure

# Single test
./build/unit_tests --gtest_filter=TestSuiteName.TestName
./build/integration_tests --gtest_filter=TestSuiteName.TestName
```

Tests are in `tests/unit/`, `tests/integration/`, and `tests/benchmark/`. GoogleTest + GMock are used for unit tests; Google Benchmark for benchmarks (opt-in via `-DBENCHMARKS=ON`).

## Lint / Format

```bash
# Format (clang-format 18)
clang-format -i src/**/*.cpp src/**/*.hpp

# Tidy (checks scoped to src/ headers only)
clang-tidy src/*.cpp -- -std=c++20

# Pre-commit hooks (clang-format + cppcheck)
pre-commit run --all-files
```

## Architecture

The inference pipeline follows a **Strategy Pattern** for backend abstraction:

```
InferenceBackend (abstract, rfdetr::backend namespace)
├── OnnxRuntimeBackend   (src/backends/onnx_runtime_backend.*)
└── TensorRtBackend      (src/backends/tensorrt_backend.*)
```

- `create_backend()` is a factory function that selects the backend at **compile time** based on `USE_ONNX_RUNTIME` / `USE_TENSORRT` preprocessor defines — only one backend is compiled into the binary.
- The main inference class wraps the backend and owns the pipeline: `preprocess_image()` → `run_inference()` → `postprocess_outputs()`.
- The main inference class has a **test-friendly constructor** that accepts a `std::unique_ptr<InferenceBackend>` for dependency injection/mocking without touching the filesystem.
- `VideoPipeline` handles frame-level orchestration for video/stream input.
- `processing_utils` contains image pre/post-processing helpers (resize, normalize, draw).

## Key Conventions

- **C++20**, CMakePresets.json defines `default` (Release + ORT) and `debug-sanitizers` presets.
- **clang-format**: LLVM base style, `IndentWidth: 4`, `ColumnLimit: 120`, `SortIncludes: CaseSensitive`, `Standard: c++20`.
- **clang-tidy**: `bugprone-*`, `cppcoreguidelines-*`, `modernize-*`, `performance-*`, `readability-*`, `clang-analyzer-*` enabled; see `.clang-tidy` for the disabled suppressions. `HeaderFilterRegex` is scoped to `src/.*` — third-party headers are included as `SYSTEM` to suppress their warnings.
- Backend-specific code is guarded by `#ifdef USE_ONNX_RUNTIME` / `#ifdef USE_TENSORRT`.
- `[[nodiscard]]` on all getters and pure-query methods.
- Backend namespace: `rfdetr::backend` (or equivalent for this project).
- Use `std::span<const float>` for input data parameters (avoid copies).
- Use `std::filesystem::path` for all file path parameters.
- Output tensor data is cached in the main inference class between `run_inference()` and `postprocess_outputs()` calls.
