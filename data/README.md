# `data/`

Committed sample fixture:

## `mesh.obj`

- **Purpose:** Integration-test sample mesh for
  `tests/integration/integration_test_foundation_pose.cpp`
  (`RegisterAndTrackOnSampleData`). It is not part of FoundationPose, the
  pretrained checkpoints, or a benchmark dataset.
- **Source:** Byte-for-byte copy of `rt-6d-pose/models/wallet/mesh.obj`
  (added in commit `e14f5d0` per
  `specs/2026-10-12-export-integration/plan.md` `[T-4]`).
- **Provenance:** The source `model.yaml` records `provenance: procedural-fallback`,
  `units: m`, dimensions `[0.13, 0.10, 0.03]` m, 386 vertices, 768 faces.
  Exported with `trimesh` (hence the `# https://github.com/mikedh/trimesh`
  header).
- **Companion files:** The OBJ references `material.mtl` / `material_0`, but
  those material/texture files are not committed; only geometry is needed by
  the integration test.

Other files under `data/` (`refiner.onnx`, `scorer.onnx`, generated PNGs, demo
scenes, datasets) are git-ignored runtime/download artefacts; see `README.md`
and `deploy/gen_sample_data.py`.
