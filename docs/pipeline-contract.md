# Pipeline and model contract

## Global pipeline contract

The global FoundationPose pipeline is a **serial two-model cascade, not an
ensemble**:

- **RefineNet** iteratively updates candidate poses using egocentric deltas.
- **ScoreNet** ranks refined candidates during registration only; scores are
  used for `argmax` selection and are **not** fed back into RefineNet.
- No averaging, voting, or parallel ensembling between the models.
- Tracking runs **RefineNet only** — no ScoreNet, no mask.
- There is no single combined ONNX for the global pipeline.
  `FoundationPoseEstimator` orchestrates the two separately exported ONNX
  models plus C++ depth preprocessing, EGL rendering/cropping, pose-delta
  composition, and candidate selection.

### Global inputs

| API | Inputs |
|---|---|
| `register_pose(rgb, depth, mask, K)` | observed **BGR** frame (`cv::Mat` CV_8UC3, OpenCV convention), float32 depth in metres, first-frame object mask (`CV_8UC1` or `CV_32F`, `>0` = object), camera intrinsics `K`, mesh + estimator config |
| `track(rgb, depth, K)` | observed **BGR** frame, float32 depth in metres, camera intrinsics `K`, mesh + estimator config, previous frame's pose |

The C++ API takes OpenCV BGR images (`cv::imread(..., IMREAD_COLOR)`). The
preprocessing layer swizzles channels into model-order **R, G, B** for the
network tensors.

### Data flow and intermediate handoff

```mermaid
flowchart TD
    subgraph REG["register_pose() — first frame"]
        GIN["Global inputs:<br/>BGR rgb, depth, mask, K, mesh + config"]
        PRE["Depth preprocessing<br/>erode + bilateral"]
        TRANS["Mask-bbox translation estimate<br/>+ rotation grid → N candidate poses (N,4,4)"]
        REF["RefineNet × 5 iterations<br/>inputs: A, B (N,6,160,160) float32<br/>outputs: trans (N,3), rot (N,3)"]
        POSE["C++ pose update<br/>new_pose = delta_pose @ old_pose<br/>refined poses (N,4,4)"]
        SCORE["ScoreNet<br/>inputs: A, B (N,6,160,160) float32<br/>all N candidates in one batch<br/>output: score (N,)"]
        ARG["argmax(score)<br/>scores not fed back to RefineNet"]
        OUT["Global final output:<br/>4×4 object-in-camera pose (Eigen::Matrix4f)<br/>original mesh coordinates"]

        GIN --> PRE --> TRANS --> REF
        REF -->|"trans, rot deltas"| POSE
        POSE -->|"new A/B crops"| SCORE
        SCORE -->|"score (N,) — ranking only"| ARG --> OUT
    end

    subgraph TRK["track() — subsequent frames"]
        TIN["Global inputs:<br/>BGR rgb, depth, K, mesh + config<br/>+ previous frame pose"]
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

**Global final output:** one `Eigen::Matrix4f` = 4×4 object-in-camera pose in
the original mesh coordinate frame. `register_pose()` returns the
highest-scoring refined pose; `track()` returns the RefineNet-updated pose.
See [pose output and demos](pose-output-and-demos.md).

### Two-phase operation

**`register_pose()`** — first frame:

1. Sample rotation hypotheses from an icosphere grid (defaults: 40 viewpoints ×
   6 in-plane rotations = ~240 candidates).
2. Estimate initial translation from the depth/mask bounding box using `K`
   (median valid depth inside mask).
3. Assign that translation to all rotation hypotheses → pose batch `(N,4,4)`.
4. Run **RefineNet** (5 iterations by default) on the candidate batch.
5. Run **ScoreNet** on all refined candidates; return the highest-scoring pose.

**`track()`** — every subsequent frame:

1. Start from the previous frame's pose (single hypothesis).
2. Run **RefineNet** (2 iterations by default).
3. Return the updated 4×4 pose.

#### Batch limits (important for TensorRT)

- RefineNet candidates are processed in bounded chunks (`--batch-size`, default
  64) in `PoseRefiner`.
- **ScoreNet processes all candidates in one batch** (its cross-attention
  attends across candidates; it is not chunked). The TensorRT dynamic-batch
  profile defaults to max 64, so full 240-hypothesis registration fails on a
  default TensorRT build with `batch outside profile range`.
- On default TensorRT builds use reduced candidates, e.g.
  `--views 12 --inplane 90` (48) or `--views 6 --inplane 180` (12), or rebuild
  the engine with `FP_TRT_MAX_BATCH=256` (and optionally
  `FP_TRT_OPT_BATCH=64`) before first run; delete cached `data/*.trt` files to
  force rebuild. The full-256 profile is slow/memory-limited on 8 GB Orin.
- CPU ONNX Runtime can run full defaults (`--views 40 --inplane 60`), but
  registration is slow and memory-heavy (see results in the
  [main README](../README.md#results)).

### Preprocessing / tensor layout

Model inputs `A` and `B` are `(B,6,H,W)` float32 (H=W=160 by default):

- Channels 0–2: RGB in model order, normalised to `[0,1]` (input `cv::Mat` is
  BGR, converted inside `build_input_tensor`).
- Channels 3–5: pose-relative XYZ. Both `RefinerConfig::normalize_xyz` and
  `ScorerConfig::normalize_xyz` default to **`true`**, matching the upstream
  checkpoint `config.yml` files (`normalize_xyz: true`). With this default,
  XYZ is `(xyz - t_candidate) * 2 / mesh_diameter`; pixels with original
  `Z < 0.001 m` or scaled `|coord| >= 2` are zeroed (background/out-of-bounds
  masking).
- The legacy `normalize_xyz=false` branch (`xyz - t` in metres, no masking) is
  only used if a checkpoint config explicitly overrides it.
- RefineNet translation deltas are decoded with `raw_trans * mesh_diameter/2`
  when `normalize_xyz=true` (or `tanh(raw) * trans_normalizer` otherwise);
  rotation deltas are `tanh(raw_rot) * rot_normalizer` radians as an
  axis-angle vector.

### Model I/O contract

The pipeline composes two separately exported ONNX models. Both backends
validate this contract at load time (`get_io_contract()` +
`validate_model_io`) and reject a mismatched model with an error listing the
observed metadata. `PoseRefiner`/`PoseScorer` verify the loaded model has the
expected role and validate runtime output shapes before reading them.
Dimensions marked `B` are dynamic; all tensors are `float32`.

| Model | Inputs (ordered) | Outputs (ordered) |
|---|---|---|
| **RefineNet** | `A (B,6,160,160)`, `B (B,6,160,160)` | `trans (B,3)`, `rot (B,3)` |
| **ScoreNet** | `A (B,6,160,160)`, `B (B,6,160,160)` | `score (B,)` |

- Inputs must be named exactly `A` and `B` in that order, with 6 channels
  (RGB + pose-relative XYZ), spatial size matching the configured input size
  (160×160 default), and a dynamic batch dimension.
- Outputs must be named and ordered `trans`, `rot` for RefineNet or `score` for
  ScoreNet, with dynamic batch dimension.
- `A` = rendered view of the mesh at the candidate pose; `B` = observed camera
  crop around the projected pose.
- The refiner output is applied as an egocentric delta:
  `new_pose = delta_pose @ old_pose`.

### Rendering

Offscreen OpenGL rendering via **EGL** (no display required, headless-safe).
For inference, `Renderer::render_batch_crops` draws each rendered candidate
crop directly at the configured model input resolution (160×160 by default)
using the projected 3D bounding-box crop transform; there is no fixed 512-pose
batch limit and no full-resolution render/readback. Observed RGB/XYZ crops are
warped from the full frame into the same crop windows. The generic
`Renderer::render_batch` full-frame path is used by the demo/overlay apps.

### Depth preprocessing

Raw depth is eroded (radius 2) then bilateral-filtered (radius 2) before pose
estimation.

## Architecture and backends

```
InferenceBackend  (abstract, foundationpose::backend)
├── OnnxRuntimeBackend   src/backends/onnx_runtime_backend.*
└── TensorRtBackend      src/backends/tensorrt_backend.*
```

- `FoundationPoseEstimator` owns one `PoseRefiner` and one `PoseScorer`.
- Mock-backend injection constructors (`std::unique_ptr<InferenceBackend>`)
  exist on `PoseRefiner` and `PoseScorer`, not on `FoundationPoseEstimator`.
- Backend selection is compile-time via `USE_ONNX_RUNTIME` / `USE_TENSORRT`.
  **If both are enabled, ONNX Runtime wins** (`#if defined(USE_ONNX_RUNTIME)`
  takes precedence in `create_backend()`); disable one explicitly when
  building TensorRT.
