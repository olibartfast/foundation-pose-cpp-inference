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
 * Wraps the ScoreNet ONNX model.
 * Scores a batch of candidate poses; returns a score per pose.
 */
class PoseScorer {
  public:
    explicit PoseScorer(const std::filesystem::path &model_path,
                        const ScorerConfig &cfg = ScorerConfig{});

    // Test-friendly constructor: inject a mock backend
    PoseScorer(std::unique_ptr<backend::InferenceBackend> backend,
               const ScorerConfig &cfg = ScorerConfig{});

    /**
     * Score all candidate poses.
     *
     * @returns Score per pose (higher = better).
     */
    std::vector<float> score(const std::vector<Eigen::Matrix4f> &poses, const Mesh &mesh,
                             Renderer &renderer, const cv::Mat &rgb, const cv::Mat &depth,
                             const Intrinsics &K, float mesh_diameter);

  private:
    std::unique_ptr<backend::InferenceBackend> backend_;
    ScorerConfig cfg_;
};

} // namespace foundationpose
