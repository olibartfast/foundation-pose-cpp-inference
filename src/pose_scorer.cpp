#include "pose_scorer.hpp"
#include "processing_utils.hpp"

namespace foundationpose {

PoseScorer::PoseScorer(const std::filesystem::path &model_path, const ScorerConfig &cfg)
    : backend_(backend::create_backend()), cfg_(cfg)
{
    backend_->initialize(model_path, {1, 6, cfg_.input_height, cfg_.input_width});
}

PoseScorer::PoseScorer(std::unique_ptr<backend::InferenceBackend> backend,
                       const ScorerConfig &cfg)
    : backend_(std::move(backend)), cfg_(cfg)
{
}

std::vector<float> PoseScorer::score(const std::vector<Eigen::Matrix4f> &poses, const Mesh &mesh,
                                      Renderer &renderer, const cv::Mat &rgb,
                                      const cv::Mat &depth, const Intrinsics &K,
                                      float mesh_diameter)
{
    const int B = static_cast<int>(poses.size());
    const int H = cfg_.input_height;
    const int W = cfg_.input_width;

    // Build observed xyz map from depth
    const cv::Mat xyz_map = depth2xyzmap(depth, K);

    // Render mesh at all poses (at input frame resolution)
    renderer.ensure_size(rgb.cols, rgb.rows);
    std::vector<cv::Mat> rgb_renders;
    std::vector<cv::Mat> xyz_renders;
    renderer.render_batch(poses, K, rgb_renders, xyz_renders);

    // Compute crop transforms
    auto tf_to_crops = compute_crop_window_tf_batch(mesh.vertices, poses, K,
                                                     cfg_.crop_ratio, W, H);

    // Warp observed and rendered crops
    auto rgb_obs_crops = warp_perspective_batch(rgb, tf_to_crops, W, H, cv::INTER_LINEAR);
    auto xyz_obs_crops = warp_perspective_batch(xyz_map, tf_to_crops, W, H, cv::INTER_NEAREST);

    std::vector<cv::Mat> rgb_rend_crops;
    std::vector<cv::Mat> xyz_rend_crops;
    for (int b = 0; b < B; ++b) {
        cv::Mat rrgb;
        cv::Mat rxyz;
        cv::warpPerspective(rgb_renders[static_cast<size_t>(b)], rrgb,
                            tf_to_crops[static_cast<size_t>(b)], {W, H}, cv::INTER_LINEAR);
        cv::warpPerspective(xyz_renders[static_cast<size_t>(b)], rxyz,
                            tf_to_crops[static_cast<size_t>(b)], {W, H}, cv::INTER_NEAREST);
        rgb_rend_crops.push_back(std::move(rrgb));
        xyz_rend_crops.push_back(std::move(rxyz));
    }

    // Build tensors A (rendered) and B (observed), 6 channels each
    std::vector<Eigen::Vector3f> translations(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        translations[static_cast<size_t>(b)] =
            poses[static_cast<size_t>(b)].topRightCorner<3, 1>();
    }
    auto tensor_A = build_input_tensor(rgb_rend_crops, xyz_rend_crops, translations,
                                       mesh_diameter, cfg_.normalize_xyz);
    auto tensor_B = build_input_tensor(rgb_obs_crops, xyz_obs_crops, translations,
                                       mesh_diameter, cfg_.normalize_xyz);

    const std::vector<int64_t> shape{B, 6, H, W};
    backend_->run_inference(tensor_A, tensor_B, shape);

    // Read score_logit (B,)
    const auto out_shape = backend_->get_output_shape(0);
    std::vector<float> scores(static_cast<size_t>(B));
    backend_->get_output_data(0, scores.data(), scores.size());
    return scores;
}

} // namespace foundationpose
