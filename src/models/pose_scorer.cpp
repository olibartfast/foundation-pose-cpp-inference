#include <foundationpose/pose_scorer.hpp>

#include <foundationpose/processing_utils.hpp>

namespace foundationpose {

PoseScorer::PoseScorer(const std::filesystem::path &model_path, const ScorerConfig &cfg)
    : backend_(backend::create_backend()), cfg_(cfg) {
    backend_->initialize(model_path, {1, 6, cfg_.input_height, cfg_.input_width});
}

PoseScorer::PoseScorer(std::unique_ptr<backend::InferenceBackend> backend, const ScorerConfig &cfg)
    : backend_(std::move(backend)), cfg_(cfg) {}

std::vector<float> PoseScorer::score(const std::vector<Eigen::Matrix4f> &poses, const Mesh &mesh, Renderer &renderer,
                                     const cv::Mat &rgb, const cv::Mat &depth, const Intrinsics &K,
                                     float mesh_diameter) {
    const int B = static_cast<int>(poses.size());
    const int H = cfg_.input_height;
    const int W = cfg_.input_width;

    // Build observed xyz map from depth
    const cv::Mat xyz_map = depth2xyzmap(depth, K);

    // Compute upstream box_3d crop transforms and render directly at 160×160.
    auto tf_to_crops = compute_crop_window_tf_batch(mesh.vertices, poses, K, cfg_.crop_ratio, W, H, mesh_diameter);
    std::vector<cv::Mat> rgb_rend_crops;
    std::vector<cv::Mat> xyz_rend_crops;
    renderer.render_batch_crops(poses, K, rgb.cols, rgb.rows, tf_to_crops, rgb_rend_crops, xyz_rend_crops);
    for (auto &rendered : rgb_rend_crops) {
        cv::Mat bgr;
        cv::cvtColor(rendered, bgr, cv::COLOR_RGB2BGR);
        rendered = std::move(bgr);
    }

    // Warp observed crops into the same windows.
    auto rgb_obs_crops = warp_perspective_batch(rgb, tf_to_crops, W, H, cv::INTER_LINEAR);
    auto xyz_obs_crops = warp_perspective_batch(xyz_map, tf_to_crops, W, H, cv::INTER_NEAREST);

    // Build tensors A (rendered) and B (observed), 6 channels each
    std::vector<Eigen::Vector3f> translations(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        translations[static_cast<size_t>(b)] = poses[static_cast<size_t>(b)].topRightCorner<3, 1>();
    }
    auto tensor_A = build_input_tensor(rgb_rend_crops, xyz_rend_crops, translations, mesh_diameter, cfg_.normalize_xyz);
    auto tensor_B = build_input_tensor(rgb_obs_crops, xyz_obs_crops, translations, mesh_diameter, cfg_.normalize_xyz);

    const std::vector<int64_t> shape{B, 6, H, W};
    backend_->run_inference(tensor_A, tensor_B, shape);

    // Read score_logit (B,)
    const auto out_shape = backend_->get_output_shape(0);
    std::vector<float> scores(static_cast<size_t>(B));
    backend_->get_output_data(0, scores.data(), scores.size());
    return scores;
}

} // namespace foundationpose
