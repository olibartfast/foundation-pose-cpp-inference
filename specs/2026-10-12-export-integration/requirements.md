# Requirements — Phase 2 Export + Integration Data Path

Spec: `specs/2026-10-12-export-integration/requirements.md` · Branch: `master` · Roadmap: Phase 2

## Goal
Make the two FoundationPose checkpoints producible as ONNX from the real `.pth` files with verified I/O, and prove the C++ backends load and run them (shapes + values), exposing the full end-to-end contract for Phase 3.

## In Scope
- [R-1] Runnable exporter `deploy/export_onnx.py`: imports `RefineNet` / `ScoreNetMultiPair` from the FoundationPose repo (via `--fp_repo` path arg), constructs with `use_BN=True, c_in=6` (proven by weight shapes, see Context), loads `weights/refiner/model_best.pth` (raw state_dict) and `weights/scorer/model_best.pth` (`ckpt['model']`), exports:
  - `refiner.onnx`: inputs `(A,B)` float32 dynamic-batch, outputs `trans (B,3)`, `rot (B,3)`.
  - `scorer.onnx`: wrapper `forward(A,B)` calling `net(A,B,L=A.shape[0])`, output `score (B,)` squeezed, dynamic batch. (Wrapper required: native forward needs explicit `L`; tracing a constant `L` would bake batch.)
- [R-2] Python verification (same script or `--verify` step): onnxruntime loads both, runs B=1 and B=3 random inputs, asserts output shapes and `allclose` vs torch (parity proof).
- [R-3] C++ backend integration test (real ONNX): new non-disabled `TEST` in `tests/integration/` that `GTEST_SKIP()`s when `data/*.onnx` absent, else loads both models via `OnnxRuntimeBackend`, runs random `(B,6,160,160)` B=2 input, asserts output shapes `(2,3),(2,3)` and `(2,)` and finite values.
- [R-4] Sample data: `data/mesh.obj` (copied wallet mesh, 42KB), `deploy/gen_sample_data.py` generating `data/rgb.png`, `data/depth.png` (16-bit mm), `data/mask.png` + documented K; integration `data/` layout documented in test header.

## Out of Scope
- C++ 6-channel tensor fix (`build_input_tensor` currently emits 4-ch RGB+Z; models need 6-ch RGB+XYZ) → Phase 3. Reason: changes preprocessing contract + renderer XYZ handling; needs its own packet.
- `trans_normalizer` / `rot_normalizer` calibration (run `config.yml` unavailable; HF gated) → Phase 3. C++ defaults (0.02 / 20.0°) stay as-is with open question.
- Enabling the DISABLED full `register_pose` E2E (blocked on 6-ch fix) → Phase 3. Its comment must point at Phase 3, not claim imminent enablement.
- TensorRT engine build → Phase 4.
- No `FoundationPoseEstimator` mock-backend ctor (README claims one; header lacks it) — noted, not smuggled in.

## Decisions
- [D-1] Opset 17 — Rationale: ORT 1.21 (C++) and 1.27 (verify) both support it; avoids legacy-opset risk of v12.
- [D-2] Scorer wrapper with shape-derived `L` + `squeeze(0)` to rank-1 `(B,)` — Rationale: keeps 2-input/1-output contract the C++ scorer already implements; `(B,)` vs `(1,B)` memory-identical but rank matches `scores(B)` read.
- [D-3] `GTEST_SKIP()` (not DISABLED) for model-dependent test — Rationale: ctest stays green without models; runs automatically once `data/*.onnx` present (e.g. Brev Phase-2 repeat ships ONNX, not `.pth`).
- [D-4] Export runs on local box (torch 2.12+cu130 present); Brev repeat validates C++ side only.

## Constraints
- Constitution: C++20, ORT backend, headless; Python allowed in `deploy/` only (never at inference time).
- Exported files stay out of git (`data/*.onnx` gitignored); `data/mesh.obj` + generator script committed.

## Dependencies
- Codebase: `src/backends/onnx_runtime_backend.*`, `tests/integration/*`, `CMakeLists.txt` (integration target).
- External: `/home/oli/repos/FoundationPose` model defs (read-only, never vendored); torch 2.12, onnx, onnxruntime 1.27, omegaconf (all present locally); `weights/*.pth` (present).

## Context
- Finding (weight inspection 2026-10-12): first-conv weights `(64,6,7,7)` in BOTH checkpoints → `c_in=6` (RGB + full XYZ map, cf. Python `torch.cat([rgbAs, xyz_mapAs], dim=1)` in `predict_pose_refine.py:75-76`); contradicts README/C++ "4 channels". Source: `python3 -c torch.load` on both `.pth`.
- Finding: scorer `.pth` is `{model, optimizer, ...}` ckpt; refiner `.pth` is a bare state_dict. Source: same inspection.
- Finding: run `config.yml` files absent locally; HF gated (auth wall 2026-10-12). Normalizer values stay assumed.
- Inference: `ScoreNetMultiPair.forward(A,B,L)` reshapes to `(bs,L)` with `bs=B//L`; wrapper with `L=B` gives `bs=1`, output `(1,B)` → squeeze → `(B,)`.

## Assumptions & Open Questions
- [A-1] `use_BN=True` for both runs — Basis: `running_mean` keys in both state_dicts.
- [Q-2] True `trans_normalizer`/`rot_normalizer` per run (owner: Phase 3; try HF auth or original authors).
- [Q-3] (from Phase 1, still open) Brev GPU type for Phase 4 TensorRT.

## Definition of Done (requirements level)
- [ ] Every [R-n] is implemented or explicitly deferred with a tracked location
- [ ] No In Scope behavior silently dropped; no Out of Scope work smuggled in
