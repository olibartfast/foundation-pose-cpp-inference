# Requirements — Phase 3 Six-Channel Contract + Renderer Policy

Spec: `specs/2026-10-12-sixchan-renderer/requirements.md` · Branch: `master` · Roadmap: Phase 3

## Goal
Make the C++ preprocessing emit exactly what the exported models consume (6-ch RGB + pose-relative XYZ), render at the input frame resolution, and prove it by enabling the full `register_pose` → `track` E2E test on real ONNX.

## In Scope
- [R-1] 6-ch input tensors: `build_input_tensor` emits `(B,6,H,W)` = RGB/255 + `(XYZ - t_pose)` in metres per crop (matches Python `transform_batch`/`transform_depth_to_xyzmap` with `normalize_xyz=False`: rgb/255, xyz minus candidate translation, NO invalid-zeroing, zfar=inf). Signature gains per-pose translations; `normalize_xyz=true` path (÷ radius + zeroing) implemented only if trivial, else explicit `throw`/skip with note.
- [R-2] Renderer/input-resolution policy: FBO matches the input frame (`ensure_size(cols,rows)` called from `PoseRefiner::refine` + `PoseScorer::score` before `render_batch`; FBO attachments recreated on change, mesh VAO/VBO preserved). Projection then agrees with full-res K by construction.
- [R-3] E2E test live: `DISABLED_RegisterOnSampleData` → enabled `RegisterAndTrackOnSampleData` on `data/` (mesh.obj + generated PNGs + exported ONNX), asserting: no throw, rotation orthogonal (`R*R^T≈I`), `is_initialised()`, and a follow-up `track()` returns a rigid pose. Reduced config (`min_n_views=6, inplane_step=180 → 12 hyps, register_refine_iter=2, track_refine_iter=1`) for runtime — same code path, ~10× cheaper. GTEST_SKIP when ONNX absent (unchanged pattern).
- [R-4] Docs sync: README + AGENTS.md + packet updated 4-ch (RGB+Z) → 6-ch (RGB+XYZ pose-relative) everywhere, incl. model I/O tables and `c_in` statements.

## Out of Scope
- Textured rendering (UV/texture ignored, grey Phong stays) → Deferred; E2E asserts wiring/rigidity, not pose accuracy.
- `trans/rot_normalizer` calibration (still assumed 0.02 / 20°; Q-2 open) → later accuracy phase.
- TensorRT → Phase 4. Estimator mock-backend ctor → noted, not added.

## Decisions
- [D-1] `normalize_xyz=False` semantics (subtract-only) — Rationale: matches both predictor defaults; keeps port minimal.
- [D-2] `ensure_size` + FBO-only recreate (no VAO/VBO churn) — Rationale: smallest correct resize; mesh upload stays once-per-estimator.
- [D-3] Reduced-hypothesis E2E config — Rationale: full 240-hyp default would make every ctest run 5–15 min on CPU; path coverage identical.
- [D-4] Direct planner implementation (no delegation) — Rationale: all discovery done by planner in prior turns; remaining work is mechanical edits across already-read files; verified by the single acceptance run.

## Constraints
- C++20, warnings clean; no Python at inference; backend I/O names/shapes unchanged (verified Phase 2).
- `build_input_tensor` empty-crops throw stays.

## Dependencies
- Codebase: `processing_utils.*`, `pose_refiner.cpp`, `pose_scorer.cpp`, `renderer.*`, `foundation_pose_estimator.*`, `tests/integration/*`, `data/*`, exported ONNX (present locally).
- External: none new.

## Context
- Finding (Python `h5_dataset.py:79-126,137-170`): inputs are `[rgb/255; xyz - poseA.t]` metres, per-candidate pose, no masking when `normalize_xyz=False`; scorer path identical.
- Finding (Python `predict_pose_refine.py:75-76`): 6 channels = 3 RGB + 3 XYZ (not RGB+Z).
- Finding (`renderer.cpp`, `foundation_pose_estimator.cpp:17`): FBO 160×160 + full-res K = wrong NDC projection; must render at frame size.
- Inference: Python renders bbox-crops directly at 160; C++ warps full-frame renders with the same bbox tf — approximately equal once resolutions match; residual sampling differences accepted (accuracy phase later).

## Assumptions & Open Questions
- [A-2] Normalizers 0.02 / 20° (unchanged, still uncalibrated) — carried from Q-2.
- [Q-4] Textured rendering needed for real accuracy? (owner: accuracy phase; likely yes.)

## Definition of Done (requirements level)
- [ ] Every [R-n] is implemented or explicitly deferred with a tracked location
- [ ] No In Scope behavior silently dropped; no Out of Scope work smuggled in
