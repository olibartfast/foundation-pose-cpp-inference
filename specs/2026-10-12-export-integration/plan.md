# Plan — Phase 2 Export + Integration Data Path

## Group 1 — Exporter + Python verification
- [T-1] Rewrite `deploy/export_onnx.py`: argparse (`--fp_repo`, `--refiner_weights`, `--scorer_weights`, `--out_dir`, `--opset 17`); build minimal cfg (`use_BN=True`); construct `RefineNet(cfg,c_in=6)` + `ScoreNetMultiPair(cfg,c_in=6)`; load state_dicts (bare vs `['model']`); eval mode; export refiner `(A,B)→(trans,rot)` and scorer wrapper `(A,B)→(score (B,))` with `dynamic_axes` batch on all inputs/outputs. — Deliverable: script runs end-to-end.
  - Checks: `python3 deploy/export_onnx.py --fp_repo /home/oli/repos/FoundationPose --refiner_weights weights/refiner/model_best.pth --scorer_weights weights/scorer/model_best.pth --out_dir data`
- [T-2] Verification step (same script `--verify` or inline): onnxruntime session on both outputs, B=1 + B=3 random `(B,6,160,160)`; assert shapes `(B,3),(B,3)`, `(B,)` and `allclose(torch, ort, atol=1e-4)`. — Deliverable: parity proof printed.
- [T-3] `.gitignore`: add `data/*.onnx` (keep `data/mesh.obj` + generated PNGs committable). — Deliverable: `git status` clean of ONNX.

## Group 2 — Sample data + C++ integration test
- [T-4] `data/mesh.obj`: copy wallet mesh (42KB). `deploy/gen_sample_data.py`: deterministic synthetic `rgb.png` (640×480 BGR), `depth.png` (16-bit mm, ~1m + gradient), `mask.png` (center rect), prints the K used. — Deliverable: `data/` layout complete minus ONNX.
- [T-5] New `TEST(FoundationPoseIntegration, BackendLoadsRealOnnx)` in `tests/integration/`: skip gracefully if `data/refiner.onnx` or `data/scorer.onnx` missing; else `OnnxRuntimeBackend` init + `run_inference` on fixed-seed random `(2,6,160,160)`; expect shapes + finite. Update DISABLED register test comment → points to Phase 3 (6-ch fix). — Deliverable: test compiles in `integration_tests` binary.
  - Checks: `cmake --build build && cd build && ctest --output-on-failure` (green with AND without ONNX present).

## Group 3 — Cloud repeat + close
- [T-6] Brev cheap T4: new instance, copy repo + `data/*.onnx` (no `.pth`, no FP repo), build, `ctest`, **delete instance**. — Deliverable: cloud evidence in validation.md.
- [T-7] Execute everything in `validation.md`, record evidence; update roadmap + tech-stack notes (6-ch contract).

## Notes
- T-1/T-2 sequential (same worker, needs torch env discovery); T-4/T-5 parallelisable with T-1 after interfaces freeze (file paths `data/*.onnx`). Planner merges, scores once per side (local ctest), once cloud.
