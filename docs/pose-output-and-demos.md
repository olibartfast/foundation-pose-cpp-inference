# Pose output, demos, and downstream usage

## Pose output contract

`register_pose()` and `track()` both return one `Eigen::Matrix4f` — the
object-in-camera pose `T_cam_obj`:

```text
T_cam_obj = [ R  t ]     p_cam = R * p_mesh + t
            [ 0  1 ]     R: 3x3 rotation, t: 3x1 translation in metres
```

- Coordinates are in the standard camera frame (`+X` right, `+Y` down, `+Z`
  forward), matching `K`; `p_mesh` is in the original mesh coordinate frame.
- Pose files contain 16 row-major whitespace-separated values (4 lines × 4
  columns): `inference_app --output pose.txt` writes a single-frame result;
  `demo_app` writes per-frame `ob_in_cam/<frame_stem>.txt`. Ground truth uses
  the same format.
- For a robot/base frame, compose with your user-supplied camera extrinsic:
  `T_base_obj = T_base_cam @ T_cam_obj`. The estimator runs in camera
  coordinates.
- `load_mesh()` centers mesh vertices at their bounding-box midpoint and keeps
  the original offset in `mesh.center`. Pose files are in the original mesh
  frame; `demo_app --dual-view` and `overlay_app` convert to the renderer's
  centered mesh frame with `T_cam_centered = T_cam_obj @ T(+mesh.center)`.
  The offline scene converters (`prepare_bop_scene.py`,
  `prepare_ycbineoat_scene.py`, `export_bop_mesh.py`) scale meshes to metres but
  do not re-center them.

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
| **`inference_app`** | Runs one-frame `register_pose()` and saves the pose (default `pose.txt`); input to accuracy probes and external tools. |
| **`demo_app` — 6D tracking** | Registers frame 0 from the mask, then calls `track()` per frame (estimator keeps previous pose internally). Writes `ob_in_cam/<frame>.txt` and draws the object bbox + XYZ axes by projecting 3D points with `K` (`u = fx*X/Z + cx`, `v = fy*Y/Z + cy`). Supports `--stats` with optional live GT error and `--dual-view` rendered mesh. |
| **`overlay_app` — AR overlay** | Sequence mode reads `--poses-dir/<stem>.txt` matching each `--rgb-dir` frame, renders the mesh at that pose with the same `K`, and alpha-blends it (`--blend`, default 0.65). With `--depth-dir`, rendered pixels behind observed depth by more than `--depth-tolerance` (default 0.02 m) are occluded. `--mesh-scale` fits a virtual object; `--untextured`, `--inset-original`, and single-pose `--video --pose` modes are supported. No inference/mask at overlay time. |
| **`deploy/ycbv_scene_demo.py`** | Runs `inference_app` per frame/object/mask, reads each estimated 4×4 pose for error metrics, and renders estimated and GT poses through `overlay_app --untextured` for `Observation \| GT \| Ours` panels. |
| **`deploy/ycbv_accuracy.py`** | Runs one-frame registration and compares with GT: translation error `norm(t_est - t_gt)` in metres (reported in cm) and rotation error `acos(clamp((trace(R_est * R_gt^T) - 1) / 2, -1, 1))` in degrees, with BOP symmetry handling. |
| **Downstream robotics / AR / rendering** | Treat pose as `T_cam_obj`: project mesh points with `K`, align scene geometry with `p_cam = R*p_mesh + t`, or transform to robot/base via `T_base_cam @ T_cam_obj`. |

## Recipes

### 6D tracking

1. Call `register_pose(rgb0, depth0, mask0, K)` on the first frame, then
   `track(rgb, depth, K)` on subsequent frames. `demo_app` does this and writes
   `ob_in_cam/<rgb_stem>.txt`.
2. For 2D visualization, transform original mesh bbox corners/axes with
   `T_cam_obj` and project with `K`:
   `u = fx * X / Z + cx`, `v = fy * Y / Z + cy`.
3. For robotics/world coordinates apply `T_base_obj = T_base_cam @ T_cam_obj`.
4. Replay the pose folder as a rendered mesh with
   `overlay_app --poses-dir <...>/ob_in_cam` or `demo_app --dual-view`.

### AR overlay

1. Produce per-frame pose files named `<rgb_stem>.txt` matching the
   `--rgb-dir` frame stems.
2. Run `overlay_app` with `--mesh`, `--rgb-dir`, `--poses-dir`, `--cam-k`, and
   `--output`; it renders each frame's `T_cam_obj` at `K` and alpha-blends it.
3. Optional controls: `--depth-dir` for depth-aware occlusion
   (`--depth-tolerance`), `--mesh-scale`, `--blend 1.0`, `--untextured`, and
   `--inset-original`.
4. No mask or neural inference is needed at overlay time.

## Demo applications

These reproduce the upstream
[FoundationPose demo videos](https://github.com/NVlabs/FoundationPose#demos):
`robot_mustard.mp4` (register-then-track), `ar_maze_c.mp4` (pose-driven AR
overlay replacement), and `ycbv_tracking_c.mp4` (`Observation | GT | Ours`).
They are parity targets for the upstream demonstrations, not a new benchmark
claim.

> **TensorRT default batch limit:** `overlay_app` has no inference batch limit;
> `demo_app`/`inference_app` run ScoreNet on all candidates in one batch. The
> default TensorRT profile max is 64, so commands below use
> `--views 12 --inplane 90` (48 candidates) to work on both ORT and default
> TensorRT builds. For full 240 hypotheses (`--views 40 --inplane 60`) on
> TensorRT, rebuild engines with `FP_TRT_MAX_BATCH=256` and delete
> `data/*.trt`; on CPU ONNX Runtime full defaults work but are much slower.

### Sequence tracking (`demo_app`)

`demo_app` mirrors upstream `run_demo.py`: reads a scene with `rgb/`, `depth/`
(uint16 mm), `masks/` (first-frame mask) and `cam_K.txt`, registers frame 0,
tracks remaining frames, writes `ob_in_cam/<frame>.txt`, draws a 3D bbox + XYZ
axes overlay, and writes `track_vis.mp4`.

```bash
./build/demo_app \
  --mesh data/demo_data/mustard0/mesh/textured_simple.obj \
  --scene data/demo_data/mustard0 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --views 12 --inplane 90 \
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
  --views 12 --inplane 90 \
  --output-dir debug/ycbv_000048_obj_000001
```

For a YCBInEOAT sequence (e.g. `bleach0`), convert first:

```bash
python3 deploy/prepare_ycbineoat_scene.py \
  --input data/ycbineoat/bleach0 \
  --out data/demo_data/ycbineoat_bleach0 \
  --start-frame 0 --end-frame 119 --obj-id 12 \
  --models-dir data/ycbv/ycbv/models

./build/demo_app --mesh data/demo_data/ycbineoat_bleach0/mesh.obj \
  --scene data/demo_data/ycbineoat_bleach0 \
  --refiner data/refiner.onnx --scorer data/scorer.onnx \
  --views 12 --inplane 90 \
  --output-dir debug/ycbineoat_bleach0
```

Pass checkpoint configs when available:
`--refiner-config <path> --scorer-config <path>` so normalizers, crop ratio,
resize, and `normalize_xyz` are not assumed. ONNX Runtime uses all CPU threads
by default; override with `FP_ORT_THREADS=<n>`.

### Pose-driven AR overlay (`overlay_app`)

```bash
./build/overlay_app \
  --mesh data/demo_data/mustard0/mesh/textured_simple.obj \
  --rgb-dir data/demo_data/mustard0/rgb \
  --poses-dir debug/mustard0/ob_in_cam \
  --depth-dir data/demo_data/mustard0/depth \
  --cam-k data/demo_data/mustard0/cam_K.txt \
  --output debug/ar_overlay.mp4
```

Without `--depth-dir`, the mesh is alpha-blended; with it, rendered pixels
behind observed scene depth by more than `--depth-tolerance` (default 0.02 m)
are occluded. `--untextured` renders grey shaded meshes. For virtual-object AR,
pass a different mesh with `--mesh-scale <s>` and `--blend 1.0`; add
`--inset-original` for a red-bordered original-view inset bottom-right. The
legacy scripted/fixed-pose `--video` mode remains available.

Both `demo_app` and `overlay_app` accept `--stats` (stats panel) and `--label`.
`demo_app` also accepts `--dual-view`.

### YCB-V multi-object comparison

```bash
python3 deploy/ycbv_scene_demo.py \
  --bop-root data/ycbv/ycbv --scene 48 --frames 1 36 47 \
  --refiner-config weights/2023-10-28-18-33-37/config.yml \
  --scorer-config weights/2024-01-11-20-02-45/config.yml \
  --out data/ycbv_scene_demo.mp4
```

`ycbv_scene_demo.py` converts BOP meshes with diffuse textures, runs
`inference_app` per object/mask, renders GT/estimated meshes through
`overlay_app --untextured`, and writes the `Observation | GT | Ours` video.
Pass `--stats` for frame/object count and mean translation/rotation error.
Its defaults are reduced (`--views 6 --inplane 180`, so 12 hypotheses; 5
iterations).

### YCB-V accuracy probe

```bash
python3 deploy/ycbv_accuracy.py \
  --root data/ycbv/ycbv --scene 48 --obj 1 \
  --views 40 --inplane 60 --reg-iters 5 \
  --refiner-config weights/2023-10-28-18-33-37/config.yml \
  --scorer-config weights/2024-01-11-20-02-45/config.yml
```

`deploy/ycbv_accuracy.py` defaults to **12 hypotheses** (`--views 6
--inplane 180`) and **2 refine iterations**; the explicit full-default flags
above reproduce the 240-hypothesis/5-iteration table entry in the main README.
The script also defaults to 3 frames (first/middle/last) containing the object.

### Scene layout for other RGB-D datasets / RealSense D435

Provide:

- `rgb/<stem>.png` — frames (loaded as BGR by OpenCV)
- `depth/<stem>.png` — aligned depth, uint16 mm (`--depth-scale 0.001`) or
  float32 metres (`--depth-scale 1.0`)
- `masks/<first_stem>.png` — first-frame mask (`>0` = object)
- `cam_K.txt` — 9 row-major intrinsics values
- object mesh in metres (`--mesh`), optional `gt_poses/<stem>.txt` for stats

For D435 align depth to color (`rs2::align(RS2_STREAM_COLOR)`), use color-stream
intrinsics, save aligned depth as uint16 mm, and run the same commands.
For public dataset download/prep commands on Jetson, see
[Jetson guide](jetson.md).
