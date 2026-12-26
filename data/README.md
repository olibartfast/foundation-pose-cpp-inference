# `data/`

Committed sample fixture:

## `mesh.obj`

- **What it is:** A small procedurally generated wallet proxy mesh used only as
  sample geometry for
  `tests/integration/integration_test_foundation_pose.cpp`
  (`RegisterAndTrackOnSampleData`). It is not part of FoundationPose, the
  pretrained checkpoints, or a public benchmark dataset, and it is not a scan
  of a real wallet.
- **How it was generated:** In an internal companion prototype repository
  (`rt-6d-pose`, not published and not required to understand or use this
  repo), a box of `0.13 x 0.10 x 0.03` metres was created with
  `trimesh.creation.box(...)` and loop-subdivided three times, producing
  386 vertices / 768 faces. It was exported to Wavefront OBJ by `trimesh`
  (hence the `# https://github.com/mikedh/trimesh` header) and marked
  `provenance: procedural-fallback` in that project's `model.yaml`
  (placeholder scale/dimensions, units metres).
- **Copy history:** Imported into this repo in commit `e14f5d0` per
  `specs/2026-10-12-export-integration/plan.md` `[T-4]`; the geometry is
  unchanged, with only the two-line provenance comment prepended to the OBJ
  header.
- **Companion files:** The OBJ references `material.mtl` / `material_0`, but
  those material/texture files are not committed; only geometry is needed by
  the integration test.

Other files under `data/` (`refiner.onnx`, `scorer.onnx`, generated PNGs, demo
scenes, datasets) are git-ignored runtime/download artefacts; see `README.md`
and `deploy/gen_sample_data.py`.
