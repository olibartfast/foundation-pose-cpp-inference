# Mission — foundation-pose-cpp-inference

## Problem
FoundationPose (NVlabs) is Python + nvdiffrast bound. Robotics users need headless C++ 6DoF pose estimation from RGB-D + mask + mesh + K with no Python runtime.

## Audience
For: C++ robotics/perception engineers deploying on CUDA workstations and cloud GPUs.
Explicitly not for: training, mesh reconstruction, or mobile/embedded without EGL+OpenGL.

## Product Promise
Single-frame `register_pose()` (global icosphere hypotheses + RefineNet + ScoreNet) and per-frame `track()` (RefineNet only) behind a backend-agnostic `InferenceBackend`, bit-compatible with exported FoundationPose ONNX checkpoints.

## Success Criteria
- `cmake --preset default && cmake --build build` succeeds on clean Ubuntu + CUDA box.
- `ctest` unit suite passes; integration `register` runs on sample data with real ONNX models.
- ORT and TensorRT backends produce matching pose outputs within tolerance on same inputs.

## Product Principles
- Thin verifiable phases; validation evidence recorded, never aspirational.
- No Python at inference time; EGL headless rendering only.

## Open Questions
- None blocking Phase 1.

_Revision: 2026-10-12 — initial constitution_
