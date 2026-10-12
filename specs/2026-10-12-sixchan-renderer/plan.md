# Plan — Phase 3 Six-Channel Contract + Renderer Policy

## Group 1 — 6-ch tensors (R-1)
- [T-1] `processing_utils.hpp/cpp`: `build_input_tensor(rgb_crops, xyz_crops, translations, mesh_diameter, normalize_xyz=false)` → `(B,6,H,W)`: RGB/255 then `(XYZ - t)` metres; if `normalize_xyz` true → ÷ (diameter/2) (no invalid-zeroing; document). Remove `xyz_to_z_channel` use in pipeline (keep function or drop — decide at edit, no other callers expected).
- [T-2] `pose_refiner.cpp` + `pose_scorer.cpp`: pass per-pose translations (`poses[b].topRightCorner<3,1>()`) + `mesh_diameter` + cfg flag; update input `shape` `{B,6,H,W}` and `initialize` hint `{1,6,...}`.

## Group 2 — Renderer policy (R-2)
- [T-3] `renderer.hpp/cpp`: `ensure_size(w,h)`; split FBO creation out of `init_gl` so resize recreates color/xyz/depth attachments + viewport without touching VAO/VBO/shader; call from refiner/scorer with `rgb.cols/rows` before `render_batch`. `destroy()` stays complete.

## Group 3 — E2E + docs (R-3, R-4)
- [T-4] Integration test: enable + extend to register→track with reduced `EstimatorConfig`; orthogonality + `is_initialised` + track rigidity asserts; keep SKIP-when-absent.
- [T-5] README/AGENTS.md 4-ch→6-ch sync (I/O tables, `c_in`, channel-layout bullets).
- [T-6] Local acceptance (build + full ctest with ONNX), then Brev T4 repeat (ships ONNX+data, no .pth), delete instance; record evidence.

## Notes
- Direct planner implementation per [D-4]; acceptance scored once locally + once cloud.
