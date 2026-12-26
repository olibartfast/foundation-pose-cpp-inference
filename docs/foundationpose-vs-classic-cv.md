# FoundationPose vs a classic CV pipeline

Both approaches take RGB, depth, an object mask, camera intrinsics `K`, and a
3D mesh, and can produce the same output contract: a 4×4 object-in-camera pose
`T_cam_obj` in metres.

## Classic CV pipeline

A typical classical 6DoF pipeline is:

1. **Features** — ORB/SIFT/AKAZE features between the observed image and an
   object template/reference view, or contour/edge features.
2. **Correspondences** — 2D–3D matches from the mesh/texture, or 3D–3D matches
   from depth/point clouds.
3. **Robust initial pose** — `solvePnPRansac` / PnP / Umeyama.
4. **Geometric refinement** — ICP, point-to-plane alignment between observed
   depth and rendered/model geometry, or edge/image alignment.
5. **Tracking** — ICP/optical flow/Kalman/particle filter from the previous
   pose, with re-detection when tracking is lost.

Properties:

- No learned weights; explicit features, thresholds, cost functions, and
  optimizers.
- Fast and lightweight on CPU; transparent and easy to inspect/debug.
- Accurate with textured objects, good depth/calibration, and a good mesh.
- Fragile with textureless/dark/reflective objects, occlusion, symmetry
  ambiguity, and large viewpoint changes unless carefully engineered.

## FoundationPose in this repo

FoundationPose is a **hybrid render-and-compare pipeline**. It keeps classical
geometry for the scaffolding:

- Depth erode/bilateral preprocessing.
- Mask-bounding-box translation initialisation and rotation hypothesis grid.
- Perspective crop transforms and EGL rendering of the mesh at candidate poses.
- Camera projection/composition (`p_cam = R * p_mesh + t`) and output
  `T_cam_obj`.
- Optional symmetry-aware candidate handling.

It replaces the hand-crafted matching/registration cost with two learned models:

1. **RefineNet** consumes rendered/observed 6-channel crops `A`, `B`
   `(B,6,160,160)` and outputs egocentric translation/rotation deltas
   `trans (B,3)`, `rot (B,3)`, applied iteratively:
   `new_pose = delta_pose @ old_pose`.
2. **ScoreNet** consumes refined candidate crops and outputs `score (B,)`;
   registration selects the highest-scoring candidate.

Registration uses both models; tracking uses only RefineNet from the previous
pose (no mask, no ScoreNet). This is a serial two-model cascade, not an
ensemble. See [the pipeline contract](pipeline-contract.md).

## Practical differences

| Aspect | Classic CV | FoundationPose |
|---|---|---|
| Core mechanism | Explicit features + geometry/optimization | Learned render-and-compare models + geometry |
| Model assets | None / algorithm code | `refiner.onnx`, `scorer.onnx` exported from upstream checkpoints |
| Hardware | CPU-friendly | CPU ONNX Runtime possible; GPU/TensorRT much faster |
| Deployment contract | Code + parameters | Per-model tensor contracts (validated at load time here), export/versioning, runtimes |
| Textureless/occlusion robustness | Hard, requires tuning | Learned priors help, but still depends on mesh/render/inputs |
| Debuggability | High — inspect features/cost/inliers | Lower — inspect candidates/scores/deltas |
| Latency/memory | Often much lower | Registration with 240 hypotheses is heavy (~6 GB RSS at default CPU settings) |
| Failure modes | Feature starvation, bad matches, local minima | Model mismatch, poor render/crop, drift, candidate/score failure |
| Downstream compatibility | Same `T_cam_obj` format | Same `T_cam_obj` format |

The demos (`demo_app`, `overlay_app`, accuracy scripts) only consume the 4×4
pose output, so a classical pipeline could in principle replace the neural core
if it writes the same pose files — but it would need its own registration and
tracking logic and may trade away FoundationPose's learned robustness.
