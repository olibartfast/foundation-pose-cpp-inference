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
- **Build System:** CMake 3.18+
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
- FoundationPose original repository and its dependencies

### 2. Export Process
You can download the pretrained PyTorch checkpoints directly using `wget`:

```bash
mkdir -p weights/refiner weights/scorer
# RefineNet (2023-10-28)
wget -O weights/refiner/model_best.pth https://huggingface.co/ffurfaro/foundationpose-weights/resolve/main/2023-10-28-18-33-37/model_best.pth
# ScoreNet (2024-01-11)
wget -O weights/scorer/model_best.pth https://huggingface.co/ffurfaro/foundationpose-weights/resolve/main/2024-01-11-20-02-45/model_best.pth
```

The following snippet (executed within the original FoundationPose environment) will generate the necessary `.onnx` files:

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
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}},
)

# Export ScoreNet
torch.onnx.export(
    scorer, (A, B), "scorer.onnx",
    input_names=["A", "B"],
    output_names=["score_logit"],
    dynamic_axes={"A": {0: "B"}, "B": {0: "B"}},
)
```

Both models expect `A` and `B` as `(B, 6, 160, 160)` float32 tensors (RGB + pose-relative XYZ).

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
