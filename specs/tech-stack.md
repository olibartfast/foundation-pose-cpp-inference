# Tech Stack — foundation-pose-cpp-inference

## Fixed (must not be changed per feature)
- Language: C++20 (GCC 12+ / Clang 16+), CMake ≥ 3.18, presets `default` + `debug-sanitizers`.
- Inference: ONNX Runtime 1.21.0 (default), TensorRT 10.13.3.9 (opt-in, CUDA required). Compile-time backend switch via `USE_ONNX_RUNTIME` / `USE_TENSORRT`.
- Graphics: OpenGL 3.3 + EGL headless (no display). CV: OpenCV core/imgproc/imgcodecs. Linalg: Eigen 3.4.0, Assimp 5.3.1 (system or FetchContent).
- Testing: GoogleTest/GMock unit + integration, CTest entry, opt-in Google Benchmark. clang-format LLVM (IndentWidth 4, ColumnLimit 120), clang-tidy bugprone/cppcoreguidelines/modernize/performance/readability.

## Preferred (follow unless recorded reason not to)
- Strategy pattern `foundationpose::backend::InferenceBackend`; two model instances (refiner + scorer) owned by `FoundationPoseEstimator`.
- Every `.cpp` self-sufficient in includes (IWYU); GL extension prototypes via `GL_GLEXT_PROTOTYPES` in `renderer.cpp` (learned Phase 1).
- `[[nodiscard]]` on getters/pure queries; `std::span<const float>` for tensor inputs; `std::filesystem::path` for files; poses as `Eigen::Matrix4f`.
- Third-party includes as `SYSTEM`; backend code guarded by `#ifdef`.

## Open (decide per feature, record decision)
- Renderer resolution policy (full-res render vs 160×160 FBO) — Phase 3 decision.
- Brev instance type per validation run (cost vs TensorRT need).

## Explicit Non-Choices
- No Python/nvdiffrast at inference — EGL rasterisation only.
- No ORM, no client framework, no mobile backends in this repo.

## Constraints (cross-feature)
- Headless-safe: must run on servers without X/Wayland.
- Warnings `-Wall -Wextra -Wpedantic` clean; `-DWERROR=ON` supported.
- Render batch 512 poses/call; refiner register 5 iters / track 2 iters defaults.
- Model I/O contract (proven Phase 2 from checkpoint weights): `A,B = (B,6,160,160)` RGB+XYZ pose-relative, refiner → `trans/rot (B,3)`, scorer → `score (B,)`; dynamic batch. C++ conformant since Phase 3.
- EGL init tries default display then surfaceless-platform fallback (proven Phase 3 on cloud T4 with unusable DRI).
- Inference image path (Phase 6): upstream-equivalent depth erode/bilateral kernels, `box_3d` crop transform, direct 160×160 ROI rendering, textured ambient 0.8 + diffuse 0.5 shading; optional checkpoint `config.yml` overrides normalizers/crop/normalize_xyz. Sequence demos: `demo_app` (register→track→bbox/axes MP4) and `overlay_app` sequence mode (textured + depth-occluded).
- TensorRT backend (proven Phase 4, TRT 10.14, FP32): profile min/opt/max batch 1/16/64, 2 GiB workspace, `executeV2` + `setInputShape`; engines cached to `data/*.trt` (GPU-specific, gitignored). TRT's internal `dlopen` needs its `lib/` on `LD_LIBRARY_PATH` at engine-build time. Seed TRT via `build/_deps/TensorRT-<ver>` symlink to a local install (name must match `CMakeLists.txt` probe).

## Open Questions
- [Q-1] Minimum Brev GPU for TensorRT engine build+parity check (owner: this phase).

_Revision: 2026-10-12 — initial constitution_
