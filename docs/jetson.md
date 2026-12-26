# Jetson and public-dataset showcase guide

These steps reproduce the Jetson TensorRT showcase clips using generic public
RGB-D datasets (YCBInEOAT and BOP YCB-V/LMO/T-LESS/HOPE). No upstream
`demo_data` is required.

## 1. Build on Jetson with TensorRT

CMake's automatic downloads are **x86_64 only**:

- ONNX Runtime download: `onnxruntime-linux-x64-1.21.0` (x86_64).
- TensorRT download: `TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz`
  (x86_64, CUDA 13.0). A CUDA toolkit providing headers/`cudart` is still
  required separately.

For aarch64 Jetson, point the CMake TensorRT probe at JetPack's system
TensorRT/CUDA headers and libraries via the expected directory name:

```bash
mkdir -p build/_deps/TensorRT-10.13.3.9
ln -sfn /usr/include/aarch64-linux-gnu build/_deps/TensorRT-10.13.3.9/include
ln -sfn /usr/lib/aarch64-linux-gnu build/_deps/TensorRT-10.13.3.9/lib
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_ONNX_RUNTIME=OFF -DUSE_TENSORRT=ON -DFOUNDATIONPOSE_BUILD_TESTS=OFF
cmake --build build -j2
```

The directory name is the version CMake probes (`TensorRT-10.13.3.9`), not
necessarily the installed version. The validated Jetson Orin Nano Super used
JetPack R39.2.0, CUDA 13.2, and **system TensorRT 10.16.2** symlinked into
`build/_deps/TensorRT-10.13.3.9/{include,lib}`.

The ONNX Runtime auto-download is also x86_64-only, so a CPU ONNX build does
not work on aarch64 out of the box: you must provide/install an aarch64 ONNX
Runtime manually and wire it into the build (or use the system TensorRT path
above). Full-default CPU ONNX runs (~74 s, ~6 GB RAM) were measured on x86_64,
not on Jetson.

Copy exported `data/refiner.onnx` and `data/scorer.onnx` to the Jetson (and
optionally checkpoint `config.yml` files). The first run builds
`data/refiner.trt` and `data/scorer.trt` next to the ONNX models; delete those
files to force a rebuild.

- Default TRT dynamic-batch profile max is 64. **ScoreNet sends all candidates
  in one batch** (not chunked; cross-attention attends across candidates), so
  full 240-hypothesis registration fails on a default-max-64 TRT build. Use
  `--views 6 --inplane 180` (12 hypotheses) or `--views 12 --inplane 90` (48)
  on 8 GB Orin boards. Full 240-hypothesis registration requires
  `FP_TRT_MAX_BATCH=256` before building engines; the build is slow and
  memory-limited on 8 GB Orin (timed out at 300 s in validation).
- RefineNet candidates are chunked (`--batch-size`, default 64).
- Pass checkpoint configs when available:
  `--refiner-config weights/2023-10-28-18-33-37/config.yml
  --scorer-config weights/2024-01-11-20-02-45/config.yml`.

## 2. Offline dataset preparation

Offline converters need Python 3 with `numpy`, `opencv`, `trimesh`, `Pillow`;
inference on Jetson remains C++-only.

### A. Robot manipulation sequences: YCBInEOAT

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
Converters scale to metres but do not re-center meshes; `load_mesh()` centers
internally and apps apply pose-center correction.

Dual-view tracking with live stats:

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
adds occlusion by the robot/scene.

### B. Generic BOP datasets (YCB-V, LMO, T-LESS, HOPE, …)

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

Single-frame accuracy probe (full defaults shown explicitly):

```bash
python3 deploy/ycbv_accuracy.py \
  --root data/ycbv/ycbv --scene 48 --obj 1 \
  --views 40 --inplane 60 --reg-iters 5 \
  --refiner-config weights/2023-10-28-18-33-37/config.yml \
  --scorer-config weights/2024-01-11-20-02-45/config.yml
```

`ycbv_accuracy.py` defaults are reduced (12 hypotheses, 2 iterations), so the
explicit flags are needed for the full-default numbers.

### C. Move prepared data to Jetson

Convert offline on a workstation and copy only converted scenes:

```bash
tar czf - -C data/demo_data ycbineoat_bleach0 | \
  ssh <jetson> 'tar xzf - -C <repo>/data/demo_data'
```

Run the commands above on the Jetson; videos and `debug/ob_in_cam/*.txt` poses
are written under the scene/output directories.
