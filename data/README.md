# `data/`

Only `mesh.obj` and this file are committed. Everything else here (models,
generated images, demo scenes, datasets, downloaded archives) is git-ignored.

## `mesh.obj`

A procedurally generated, wallet-sized proxy used by the
`RegisterAndTrackOnSampleData` integration test. It is not a scan of a real
object, and it does not come from FoundationPose, its checkpoints, or a
benchmark dataset.

| Property | Value |
|---|---|
| Units | metres |
| Extents | ≈ 0.115 × 0.087 × 0.026 m (actual: 0.11492432 × 0.08693168 × 0.02607950 m) |
| Size | 386 vertices, 768 faces |
| Shape | Smooth, rounded box after loop subdivision |

To reproduce the geometry:

```python
import trimesh

box = trimesh.creation.box((0.13, 0.10, 0.03))
mesh = box.subdivide_loop(iterations=3)  # smooths and shrinks the box
```

The input box was `0.13 × 0.10 × 0.03 m`; the committed mesh is the subdivided
result, about 12% smaller per axis. Use the actual mesh extents, not the input
box dimensions, for scale or diameter calculations.

The OBJ references a `material.mtl` that is intentionally not committed; the
loader ignores the missing material library and still loads the geometry. The
integration test only needs the geometry.

## Files needed by the integration test

The test is skipped if any of these are missing.

| File | Source |
|---|---|
| `refiner.onnx`, `scorer.onnx` | [`deploy/export_onnx.py`](../deploy/export_onnx.py); see the [main README](../README.md) |
| `rgb.png`, `depth.png`, `mask.png` | `python3 deploy/gen_sample_data.py` |

For demo scenes and datasets, see the [main README](../README.md).

## License

Original repository code and documentation are licensed under the
[MIT License](../LICENSE). Upstream FoundationPose code and pretrained weights
are not included here and remain under NVIDIA's non-commercial Source Code
License; see the License section of the [main README](../README.md#license).
