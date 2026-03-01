#pragma once

#include "backends/inference_backend.hpp"
#include "config.hpp"
#include "mesh.hpp"
#include "renderer.hpp"

#include <Eigen/Core>
#include <filesystem>
#include <memory>
#include <vector>

namespace foundationpose {

/**
 * Wraps the RefineNet ONNX model.
 * Runs N iterations of pose refinement on a batch of candidate poses.
 */
class PoseRefiner {
  public:
    explicit PoseRefiner(const std::filesystem::path &model_path,
                         const RefinerConfig &cfg = RefinerConfig{});

    // Test-friendly constructor: inject a mock backend
    PoseRefiner(std::unique_ptr<backend::InferenceBackend> backend,
                const RefinerConfig &cfg = RefinerConfig{});

    /**
     * Refine a batch of candidate poses.
     *
     * @param poses         Input/output poses (object-in-camera), modified in place.
     * @param mesh          Centered mesh (vertices already at origin).
     * @param renderer      Shared offscreen renderer.
     * @param rgb           Observed RGB image (H, W, 3) CV_8UC3.
     * @param xyz_map       Observed XYZ map   (H, W, 3) CV_32FC3.
     * @param K             Camera intrinsics.
     * @param mesh_diameter Mesh diameter in metres.
     */
    void refine(std::vector<Eigen::Matrix4f> &poses, const Mesh &mesh, Renderer &renderer,
                const cv::Mat &rgb, const cv::Mat &xyz_map, const Intrinsics &K,
                float mesh_diameter);

  private:
    std::unique_ptr<backend::InferenceBackend> backend_;
    RefinerConfig cfg_;
    std::vector<int64_t> input_shape_; // [B, 4, H, W]
};

} // namespace foundationpose
