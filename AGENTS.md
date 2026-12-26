# FoundationPose C++ Inference Engine

A standalone C++20 inference engine for [FoundationPose](https://github.com/NVlabs/FoundationPose), providing 6DoF object pose estimation from RGB-D data without Python dependencies.

## Project Overview

This project implements the full FoundationPose pipeline in C++, enabling real-time object tracking and pose estimation. It supports both ONNX Runtime and NVIDIA TensorRT as inference backends and utilizes headless OpenGL (EGL) for candidate pose rendering and evaluation.

### Core Features
- **Two-Phase Estimation:** 
  - `register_pose()`: Global search using ~240 icosphere viewpoints for initial pose estimation (first frame).
  - `track()`: Local refinement based on the previous frame's pose (subsequent frames).
- **Neural Network Architecture:**
  - **RefineNet:** Iteratively predicts egocentric delta poses to align the object mesh with the observation.
  - **ScoreNet:** Ranks candidate poses to select the most accurate one during the registration phase.
- **Headless Rendering:** Uses EGL for offscreen OpenGL rendering of the object mesh at various candidate poses.
- **Backend Agnostic:** Strategy pattern allows switching between ONNX Runtime and TensorRT.

### Global Pipeline Contract
The global FoundationPose pipeline is a **serial two-model cascade, not an ensemble**:
RefineNet iteratively refines candidate poses, then ScoreNet ranks refined candidates
during registration only. ScoreNet scores are used only for `argmax` selection and
are not fed back into RefineNet. Tracking runs RefineNet only (no ScoreNet, no mask).
There is no single combined ONNX for the global pipeline; `FoundationPoseEstimator`
orchestrates the two separately exported models plus C++ depth preprocessing, EGL
rendering/cropping, pose composition, and candidate selection.

- **Global inputs:**
  - `register_pose(rgb, depth, mask, K)`: BGR frame (`cv::Mat`, OpenCV convention),
    float32 depth in metres, first-frame object mask, camera intrinsics `K`, mesh +
    estimator config.
  - `track(rgb, depth, K)`: BGR frame (`cv::Mat`), float32 depth in metres, camera
    intrinsics `K`, mesh + estimator config, previous frame pose.
- **Intermediate handoff:** RefineNet consumes `A` (rendered) and `B` (observed)
  6-channel crops `(B,6,160,160)` and outputs `trans (B,3)`, `rot (B,3)`. C++ applies
  them as egocentric deltas (`new_pose = delta_pose @ old_pose`), renders/warps new
  `A`/`B` crops at the refined poses, and feeds them to ScoreNet, which outputs
  `score (B,)` for candidate ranking only.
- **Global final output:** one 4×4 object-in-camera pose (`Eigen::Matrix4f`) in the
  original mesh coordinate frame.

```mermaid
flowchart TD
    subgraph REG["register_pose() — first frame"]
        GIN["Global inputs:<br/>rgb, depth, mask, K, mesh + config"]
        PRE["Depth preprocessing<br/>erode + bilateral"]
        TRANS["Mask-bbox translation estimate<br/>+ rotation grid → N candidate poses (N,4,4)"]
        REF["RefineNet × 5 iterations<br/>inputs: A, B (N,6,160,160) float32<br/>outputs: trans (N,3), rot (N,3)"]
        POSE["C++ pose update<br/>new_pose = delta_pose @ old_pose<br/>refined poses (N,4,4)"]
        SCORE["ScoreNet<br/>inputs: A, B (N,6,160,160) float32 at refined poses<br/>output: score (N,)"]
        ARG["argmax(score)<br/>scores not fed back to RefineNet"]
        OUT["Global final output:<br/>4×4 object-in-camera pose<br/>original mesh coordinates"]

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

- **Per-model I/O contract (enforced at load time by both backends):**
  - Inputs, in order: `A`, `B` — float32, `(B,6,160,160)`, dynamic batch `B`.
  - RefineNet outputs, in order: `trans`, `rot` — float32, `(B,3)`, dynamic batch.
  - ScoreNet output: `score` — float32, `(B,)`, dynamic batch.
  - See `docs/pipeline-contract.md` and `validate_model_io()` in
    `include/foundationpose/backends/inference_backend.hpp`.
  - RefineNet is chunked (`--batch-size`, default 64); ScoreNet evaluates all
    candidates in one batch (max 64 on default TensorRT profile).

### Pose Output and Downstream Usage
- **Output convention:** `T_cam_obj` is a 4×4 object-in-camera pose `[R t; 0 1]`
  mapping original mesh coordinates to camera coordinates (`p_cam = R*p_mesh + t`);
  camera frame is `+X` right, `+Y` down, `+Z` forward, translation in metres.
  Pose files are 4×4 row-major whitespace-separated text (ground truth uses the same).
- **`inference_app`:** single-frame `register_pose()`, saves `--output` (default
  `pose.txt`).
- **`demo_app` (6D tracking):** register frame 0 with mask, then `track()` per frame;
  writes `ob_in_cam/<frame>.txt`, projects bbox corners/XYZ axes with `K`, optional
  GT error stats and `--dual-view` rendered mesh video.
- **`overlay_app` (AR overlay):** sequence mode consumes `--poses-dir/<stem>.txt`
  matching `--rgb-dir` frames, renders textured/untextured mesh at the pose with the
  same `K`, alpha-blends (`--blend`), optionally occludes with `--depth-dir`
  (`--depth-tolerance`), supports `--mesh-scale` virtual objects, `--inset-original`,
  and single-pose `--video --pose`; inference/mask not needed at overlay time.
- **`deploy/ycbv_scene_demo.py`:** runs `inference_app` per object/mask, uses poses for
  error stats and renders GT/Ours via `overlay_app --untextured` into
  `Observation | GT | Ours` panels. **`deploy/ycbv_accuracy.py`:** one-frame probe
  comparing translation (cm) and rotation (deg, symmetry-aware) with GT.
- **Other consumers:** compose with user camera extrinsics (`T_base_obj = T_base_cam @
  T_cam_obj`) for robot/base frames. `load_mesh()` centers vertices and stores the
  offset in `mesh.center`; `demo_app --dual-view` and `overlay_app` convert pose
  files with `T_cam_centered = T_cam_obj @ T(+mesh.center)`. Converter scripts scale
  to metres but do not re-center meshes.

## Architecture & Technology Stack

### Main Components
- **`FoundationPoseEstimator`**: The high-level API orchestrating the pipeline.
- **`InferenceBackend`**: Abstract base class for model execution (ONNX/TensorRT).
- **`Renderer`**: EGL-based renderer for generating synthetic views and XYZ maps.
- **`Mesh`**: Manages 3D object geometry using Assimp.
- **`PoseRefiner` / `PoseScorer`**: High-level wrappers for the respective neural networks.
- **`ProcessingUtils`**: Implements depth preprocessing (bilateral filtering, erosion), perspective warping, and tensor normalization.

### Tech Stack
- **Language:** C++20 (GCC 12+ / Clang 16+)
- **Build System:** CMake ≥ 3.21 for presets (`CMakeLists.txt` minimum 3.18)
- **Inference:** ONNX Runtime 1.21.0, TensorRT 10.13.3.9
- **Graphics:** OpenGL/EGL (Mesa/NVIDIA)
- **Computer Vision:** OpenCV
- **Linear Algebra:** Eigen 3.4.0
- **Testing:** GoogleTest, Google Benchmark

## Deployment & Model Export

The FoundationPose pretrained checkpoints must be exported from PyTorch to ONNX format before they can be used with this C++ engine. This is the **required first step** for deployment.

### 1. Requirements for Export
- Python 3.x
- PyTorch
- [FoundationPose repository](https://github.com/NVlabs/FoundationPose) and its dependencies

### 2. Export Process
Download the pretrained PyTorch checkpoints from the official upstream [weights folder](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i) and place them under `weights/`:

```text
weights/
├── 2023-10-28-18-33-37/model_best.pth   # RefineNet
└── 2024-01-11-20-02-45/model_best.pth   # ScoreNet
```

The following snippet (executed within the [FoundationPose](https://github.com/NVlabs/FoundationPose) environment) will generate the necessary `.onnx` files:

```python
import torch

# Load your RefineNet and ScoreNet models (weights from original repo)
# RefineNet  (e.g., weights/2023-10-28-18-33-37/model_best.pth)
# ScoreNet   (e.g., weights/2024-01-11-20-02-45/model_best.pth)

# Export RefineNet
torch.onnx.export(
    refiner, (A, B), "refiner.onnx",
    input_names=["A", "B"],
    output_names=["trans", "rot"],
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}, "trans": {0: "B"}, "rot": {0: "B"}},
)

# Export ScoreNet
torch.onnx.export(
    scorer, (A, B), "scorer.onnx",
    input_names=["A", "B"],
    output_names=["score"],
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}, "score": {0: "B"}},
)
```

Both models expect `A` and `B` as `(B, 6, 160, 160)` float32 tensors (RGB + pose-relative XYZ).
The exported input/output names, order, dtypes, shapes, and dynamic batch dimensions are
validated by the C++ backends at load time.

## Building and Running

### Prerequisites
```bash
sudo apt-get install cmake libopencv-dev libegl1-mesa-dev
# For TensorRT backend: CUDA Toolkit
```

### Build Commands
The project uses CMake presets for configuration:

```bash
# Default (ONNX Runtime, Release)
cmake --preset default && cmake --build build

# TensorRT backend
cmake -B build -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON && cmake --build build

# Debug with AddressSanitizer + UBSan
cmake --preset debug-sanitizers && cmake --build build-san
```

### Testing & Benchmarking
```bash
# Run all tests
cmake --build build --target run_tests

# Run benchmarks (if -DBENCHMARKS=ON)
./build/benchmarks
```

## Development Conventions

- **Branching (Trunk-Based Development):** `main` is the single always-releasable trunk. Create short-lived `change/<slug>` (or `fix/<slug>`) branches from current verified `origin/main`, keep one small scoped change per branch and owner, and delete the branch after integration. Do not add a long-lived `develop` branch or nest change branches. Releases come from tested trunk commits and immutable tags; optional `release/<version>` branches are only for stabilization/backports, with trunk-first fixes cherry-picked in. See `CONTRIBUTING.md` for the full branch, release, feature-flag, and backport contract.
- **Style:** Adheres to `.clang-format`. Format `include/`, `src/`, `apps/`, and `tests/` (`find include src apps tests -type f \( -name '*.cpp' -o -name '*.hpp' \) -exec clang-format -i {} +`) before committing.
- **Linting:** `clang-tidy` is used for static analysis. A `pre-commit` configuration is provided for local automation.
- **Error Handling:** Uses standard C++ exceptions for fatal errors and `std::optional` or return codes for recoverable states.
- **Warnings:** Compiled with high warning levels (`-Wall -Wextra -Wpedantic`). Treat warnings as errors with `-DWERROR=ON`.
- **Backend Strategy:** New backends should implement the `foundationpose::backend::InferenceBackend` interface.

## Key Files

| Path | Description |
|---|---|
| `include/foundationpose/foundation_pose_estimator.hpp` | Primary public API for registration and tracking. |
| `include/foundationpose/backends/inference_backend.hpp` | Strategy interface for inference engines. |
| `include/foundationpose/config.hpp` | Pipeline parameters (iterations, normalizers, thresholds). |
| `include/foundationpose/processing_utils.hpp` | Core image processing and tensor preparation logic. |
| `include/foundationpose/renderer.hpp` | Headless EGL rendering interface. |
| `include/foundationpose/mesh.hpp` | 3D mesh loading and bounding box computation. |
| `src/core/` | Estimator and config I/O. |
| `src/pose/` | Depth/tensor preprocessing and rotation-grid utilities. |
| `src/geometry/`, `src/render/`, `src/models/`, `src/backends/` | Component implementations. |
| `apps/` | `inference_app`, `demo_app`, `overlay_app` entry points. |
| `tests/{unit,integration,benchmark}/` | GoogleTest suites and optional benchmarks. |
| `CMakeLists.txt`, `cmake/Dependencies.cmake` | Build targets and dependency setup. |
| `CMakePresets.json` | Pre-configured build environments. |
