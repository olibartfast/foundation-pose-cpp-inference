# foundation-pose-cpp-inference

C++20 inference engine for [FoundationPose](https://github.com/NVlabs/FoundationPose) —
model-based 6DoF object pose estimation from RGB-D data, with no Python runtime
dependency at inference time.

Given an RGB-D frame, an object mask, a 3D mesh, and camera intrinsics **K**, it
outputs a 4×4 object-in-camera pose `T_cam_obj` (`p_cam = R * p_mesh + t`, metres).
The C++ API accepts OpenCV **BGR** images (`cv::Mat`, `CV_8UC3`).

[![FoundationPose C++ on Jetson Orin Nano — Tracking, AR & YCB-V Demos](https://img.youtube.com/vi/eD-p7wFPflM/hqdefault.jpg)](https://www.youtube.com/watch?v=eD-p7wFPflM)

---

## Quick start

### 1. Prerequisites

| Dependency | Notes |
|---|---|
| CMake ≥ 3.21 | `CMakePresets.json` uses preset version 3 (`CMakeLists.txt` minimum is 3.18 for manual configure) |
| C++20 compiler | GCC 12+ or Clang 16+ |
| OpenCV | `sudo apt-get install libopencv-dev` |
| EGL (headless OpenGL) | `sudo apt-get install libegl1-mesa-dev` |
| CUDA toolkit | Required for TensorRT backend only |

CMake auto-downloads/fetches ONNX Runtime 1.21.0, TensorRT 10.13.3.9, Eigen 3.4.0,
Assimp 5.3.1 (or uses system Assimp), and GoogleTest 1.12.1. **The ONNX Runtime
and TensorRT binary downloads are x86_64 only** (the TensorRT archive targets
x86_64 CUDA 13.0). aarch64/Jetson setups need system libraries; see the
[Jetson guide](docs/jetson.md).

### 2. Build

```bash
# Default: ONNX Runtime backend, Release
cmake --preset default && cmake --build build -j2
```

### 3. Export models to ONNX

Python dependencies: `torch`, `numpy`, `omegaconf`, `onnx`, `onnxruntime` (plus a
local checkout of the upstream FoundationPose repo for its model definitions and
the downloaded `.pth` checkpoints). See [Model export](#model-export) below.

```bash
python3 deploy/export_onnx.py \
  --fp_repo /path/to/FoundationPose \
  --refiner_weights /path/to/weights/2023-10-28-18-33-37/model_best.pth \
  --scorer_weights /path/to/weights/2024-01-11-20-02-45/model_best.pth \
  --out_dir data
```

### 4. Generate sample data and run inference

```bash
python3 deploy/gen_sample_data.py   # creates data/rgb.png, depth.png, mask.png

./build/inference_app \
  --mesh data/mesh.obj \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --rgb data/rgb.png --depth data/depth.png --mask data/mask.png \
  --fx 572.4 --fy 573.6 --cx 325.3 --cy 242.0 \
  --views 12 --inplane 90 --output pose.txt
```

### Minimal C++ API example

```cpp
#include <foundationpose/foundation_pose_estimator.hpp>

// rgb: CV_8UC3 BGR; depth: CV_32F metres; mask: CV_8UC1/32F (>0 = object)
foundationpose::Intrinsics K{572.4f, 0.f, 325.3f, 0.f, 573.6f, 242.f, 0.f, 0.f, 1.f};
foundationpose::FoundationPoseEstimator est("data/refiner.onnx", "data/scorer.onnx", "data/mesh.obj");

Eigen::Matrix4f pose = est.register_pose(rgb, depth, mask, K); // first frame (needs mask)
pose = est.track(rgb, depth, K);                               // subsequent frames
// pose is T_cam_obj: maps original mesh coordinates to camera coordinates (metres)
```

More detail: [pipeline contract](docs/pipeline-contract.md),
[pose output and demos](docs/pose-output-and-demos.md),
[FoundationPose vs classic CV](docs/foundationpose-vs-classic-cv.md).

---

## What it does

The global "model" is a **serial two-model cascade, not an ensemble**, and there
is no single combined ONNX file. `FoundationPoseEstimator` orchestrates two
separately exported models plus C++ depth preprocessing, EGL rendering/cropping,
pose composition, and candidate selection:

- **RefineNet** (`refiner.onnx`): iteratively refines candidate poses using
  egocentric `trans`/`rot` deltas.
- **ScoreNet** (`scorer.onnx`): ranks refined candidates during registration
  only; scores are used for `argmax` selection and not fed back to RefineNet.
- **Tracking** uses RefineNet only (no ScoreNet, no mask).

```mermaid
flowchart LR
    IN["BGR rgb, depth, mask, K, mesh"] --> REG["register_pose()<br/>rotation grid + translation init"]
    REG --> REF["RefineNet × 5<br/>pose-delta updates"]
    REF --> SCORE["ScoreNet<br/>rank all candidates"]
    SCORE --> OUT["4×4 T_cam_obj<br/>ob_in_cam/*.txt"]
    IN --> TRK["track() per frame<br/>previous pose"]
    TRK --> REF2["RefineNet × 2"] --> OUT
```

Full input/intermediate/final data flow, model I/O contract, rendering behavior,
and batch limits: [docs/pipeline-contract.md](docs/pipeline-contract.md).

---

## Results

Measured on the showcase/demo runs recorded in
[validation evidence](specs/2026-12-25-demo-parity/validation.md):

| Setup | Result |
|---|---|
| Jetson Orin Nano Super, TensorRT, tracking (mustard0) | 109.1 ms/frame (9.2 FPS) |
| Jetson Orin Nano Super, TensorRT, registration (mustard0 clip) | 684.5 ms |
| CPU ONNX Runtime, 16 threads, tracking (mustard0) | 230.9 ms/frame (4.3 FPS) |
| CPU ONNX Runtime, 16 threads, registration (240 hypotheses) | ~74 s, 6.12 GB max RSS |
| YCB-V scene 48, object 1, 3 frames, full defaults | 0.89–1.02 cm, 4.82–5.91° |

**Caveats:** these are small showcase/validation samples, not a benchmark claim
(the YCB-V result is 3 frames of one object in one scene; Jetson used system
TensorRT 10.16.2 symlinked into the CMake-expected `TensorRT-10.13.3.9` folder).
`deploy/ycbv_accuracy.py` defaults to a reduced 12-hypothesis / 2-iteration
config; pass `--views 40 --inplane 60 --reg-iters 5` for the full-default row
and expect ~74 s/run on CPU. `deploy/ycbv_scene_demo.py` uses a reduced
12-hypothesis/5-iteration config for runtime. On a default TensorRT build
(max batch 64), ScoreNet fails on >64 candidates; use reduced hypotheses or
rebuild with `FP_TRT_MAX_BATCH=256` (see [pipeline contract](docs/pipeline-contract.md#batch-limits-important-for-tensorrt)).

---

## Build

```bash
# Default: ONNX Runtime backend, Release (preset)
cmake --preset default && cmake --build build -j2

# TensorRT backend (explicit Release)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON && cmake --build build -j2

# Debug with AddressSanitizer + UBSan
cmake --preset debug-sanitizers && cmake --build build-san -j2
```

Optional CMake flags:

| Flag | Default | Description |
|---|---|---|
| `-DWERROR=ON` | OFF | Treat warnings as errors |
| `-DSANITIZERS=ON` | OFF | Enable ASan + UBSan |
| `-DBENCHMARKS=ON` | OFF | Build Google Benchmark targets (requires tests) |
| `-DFOUNDATIONPOSE_BUILD_APPS=ON/OFF` | ON top-level | Build `inference_app`, `demo_app`, and `overlay_app` |
| `-DFOUNDATIONPOSE_BUILD_TESTS=ON/OFF` | ON top-level | Build tests/benchmarks and fetch GoogleTest (defaults OFF as a subproject) |

Notes:

- **Both backends enabled:** if both `USE_ONNX_RUNTIME` and `USE_TENSORRT` are
  ON, ONNX Runtime wins (`create_backend()` checks `USE_ONNX_RUNTIME` first).
  Disable ONNX Runtime explicitly for a TensorRT build.
- **Platform support:** auto-downloaded ONNX Runtime/TensorRT archives are
  x86_64 only; TensorRT archive is built for CUDA 13.0 and still needs a CUDA
  toolkit. See [Jetson guide](docs/jetson.md) for aarch64 system-library setup.

---

## Model export

Download the upstream checkpoints and keep their timestamps:

```text
weights/
├── 2023-10-28-18-33-37/model_best.pth   # RefineNet
└── 2024-01-11-20-02-45/model_best.pth   # ScoreNet
```

Each folder also includes a `config.yml` used by `--refiner-config` /
`--scorer-config`.

Use [`deploy/export_onnx.py`](deploy/export_onnx.py) from the repository root.
It imports model definitions from your local upstream FoundationPose checkout
(read-only), wraps RefineNet and ScoreNet, uses a trace-safe manual attention
implementation for ScoreNet, sets `dynamo=False`, and verifies ONNX/torch parity
for batch sizes 1 and 3:

```bash
python3 deploy/export_onnx.py \
  --fp_repo /path/to/FoundationPose \
  --refiner_weights /path/to/weights/2023-10-28-18-33-37/model_best.pth \
  --scorer_weights /path/to/weights/2024-01-11-20-02-45/model_best.pth \
  --out_dir data
```

This writes `data/refiner.onnx` and `data/scorer.onnx`. Export dependencies
(not needed at C++ inference time): Python 3, `torch`, `numpy`, `omegaconf`,
`onnx`, `onnxruntime`. The model contract is validated by both C++ backends at
load time ([contract details](docs/pipeline-contract.md#model-io-contract)).

---

## Tests and sample data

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
`integration_tests` uses sample files under `data/` (run from repo root);
`data/mesh.obj` is committed, the rest are git-ignored and tests skip gracefully
when absent:

| File(s) | How to obtain |
|---|---|
| `data/refiner.onnx`, `data/scorer.onnx` | [`deploy/export_onnx.py`](deploy/export_onnx.py); see [Model export](#model-export) |
| `data/rgb.png`, `data/depth.png`, `data/mask.png` | `python3 deploy/gen_sample_data.py` |

`deploy/gen_sample_data.py` prints the matching camera intrinsics
`fx=572.4, fy=573.6, cx=325.3, cy=242.0`. See
[`data/README.md`](data/README.md) for the committed fixture provenance.

---

## Demos

Detailed commands, options, and downstream pose usage are in
[pose output and demos](docs/pose-output-and-demos.md) and the
[Jetson/public-dataset guide](docs/jetson.md).

- **6D tracking (`demo_app`):** sequence register-then-track, writes
  `ob_in_cam/<frame>.txt` and an overlay video (`--dual-view` for rendered mesh).
- **AR overlay (`overlay_app`):** pose-driven textured/untextured mesh overlay
  with optional depth occlusion (`--depth-tolerance`), virtual mesh scale
  (`--mesh-scale`), and original-view inset (`--inset-original`).
- **YCB-V comparison (`deploy/ycbv_scene_demo.py`):** multi-object
  `Observation | GT | Ours` panels; **accuracy probe
  (`deploy/ycbv_accuracy.py`)**: translation/rotation error vs GT.
- **Dataset converters:** `deploy/prepare_bop_scene.py`,
  `deploy/prepare_ycbineoat_scene.py`, `deploy/export_bop_mesh.py`.

Quick tracking example (reduced 48-hypothesis config so it also works on default
TensorRT max-batch-64 builds):

```bash
./build/demo_app \
  --mesh data/demo_data/mustard0/mesh/textured_simple.obj \
  --scene data/demo_data/mustard0 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --views 12 --inplane 90 \
  --output-dir debug/mustard0
```

Quick AR overlay example using the tracked poses:

```bash
./build/overlay_app \
  --mesh data/demo_data/mustard0/mesh/textured_simple.obj \
  --rgb-dir data/demo_data/mustard0/rgb \
  --poses-dir debug/mustard0/ob_in_cam \
  --depth-dir data/demo_data/mustard0/depth \
  --cam-k data/demo_data/mustard0/cam_K.txt \
  --output debug/ar_overlay.mp4
```

---

## Documentation

| Document | Contents |
|---|---|
| [docs/pipeline-contract.md](docs/pipeline-contract.md) | Global pipeline, inputs/intermediate tensors, model I/O contract, preprocessing (`normalize_xyz`), rendering, batch limits, backend precedence |
| [docs/pose-output-and-demos.md](docs/pose-output-and-demos.md) | `T_cam_obj` convention, pose-file format, 6D tracking/AR/YCB-V recipes and demo commands |
| [docs/foundationpose-vs-classic-cv.md](docs/foundationpose-vs-classic-cv.md) | Comparison with classic feature/PnP/ICP pipelines and trade-offs |
| [docs/jetson.md](docs/jetson.md) | Jetson/aarch64 TensorRT build, public dataset prep, showcase reproduction |
| [data/README.md](data/README.md) | Committed sample mesh provenance and integration-test data |

---

## Contributing and formatting

Trunk-based development on `main`: short-lived `change/<slug>` and `fix/<slug>`
branches from verified `origin/main`, releases from tested trunk commits, and
optional stabilization-only `release/<version>` branches. See
[CONTRIBUTING.md](CONTRIBUTING.md).

```bash
find include src apps tests -type f \( -name '*.cpp' -o -name '*.hpp' \) -exec clang-format -i {} +
clang-tidy src/**/*.cpp apps/*.cpp -- -std=c++20 -Iinclude
pre-commit run --all-files
```

---

## License

Original C++ code and documentation in this repository are licensed under the
[MIT License](LICENSE).

This project is not affiliated with NVIDIA and does not include FoundationPose
source code or pretrained weights. The upstream
[NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) repository and
its pretrained weights are distributed under the NVIDIA Source Code License,
whose use limitation (Section 3.3) restricts use and derivative works to
**non-commercial research or evaluation purposes**; redistribution also carries
conditions (include the license, retain notices). Exported ONNX models derived
from those weights remain subject to upstream terms. Review the
[upstream LICENSE](https://github.com/NVlabs/FoundationPose/blob/main/LICENSE)
before commercial use or redistribution.

---

## Resources

- **Showcase video:** [FoundationPose C++ on Jetson Orin Nano — Tracking, AR & YCB-V Demos](https://www.youtube.com/watch?v=eD-p7wFPflM)
- **Upstream FoundationPose:** [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) · [README](https://github.com/NVlabs/FoundationPose/blob/main/readme.md) · [Project page](https://nvlabs.github.io/FoundationPose/) · [Paper](https://arxiv.org/abs/2312.08344)
- **Upstream demo data / weights:** [Demo data](https://drive.google.com/drive/folders/1pRyFmxYXmAnpku7nGRioZaKrVJtIsroP) · [Network weights](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i)
- **BOP benchmark:** [Home](https://bop.felk.cvut.cz/home/) · [Datasets](https://bop.felk.cvut.cz/datasets/) · [Hugging Face](https://huggingface.co/bop-benchmark)
