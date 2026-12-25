#include "pose_refiner.hpp"

#include "processing_utils.hpp"
#include "rotation_grid.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace foundationpose {

PoseRefiner::PoseRefiner(const std::filesystem::path &model_path, const RefinerConfig &cfg)
    : backend_(backend::create_backend()), cfg_(cfg) {
    input_shape_ = backend_->initialize(model_path, {1, 6, cfg_.input_height, cfg_.input_width});
}

PoseRefiner::PoseRefiner(std::unique_ptr<backend::InferenceBackend> backend, const RefinerConfig &cfg)
    : backend_(std::move(backend)), cfg_(cfg) {}

void PoseRefiner::refine(std::vector<Eigen::Matrix4f> &poses, const Mesh &mesh, Renderer &renderer, const cv::Mat &rgb,
                         const cv::Mat &xyz_map, const Intrinsics &K, float mesh_diameter, int iterations) {
    const int B = static_cast<int>(poses.size());
    const int H = cfg_.input_height;
    const int W = cfg_.input_width;

    for (int iter = 0; iter < iterations; ++iter) {
        // 1. Upstream box_3d crop transforms + direct ROI rendering at 160×160.
        auto tf_to_crops = compute_crop_window_tf_batch(mesh.vertices, poses, K, cfg_.crop_ratio, W, H, mesh_diameter);
        std::vector<cv::Mat> rgb_rend_crops;
        std::vector<cv::Mat> xyz_rend_crops;
        renderer.render_batch_crops(poses, K, rgb.cols, rgb.rows, tf_to_crops, rgb_rend_crops, xyz_rend_crops);
        // Renderer readback is RGB bytes (GL_RGB); convert to the BGR container
        // expected by build_input_tensor (matching cv::imread observed crops).
        for (auto &rendered : rgb_rend_crops) {
            cv::Mat bgr;
            cv::cvtColor(rendered, bgr, cv::COLOR_RGB2BGR);
            rendered = std::move(bgr);
        }

        // 2. Warp observed image/xyz into the same crops (B crops, one per pose).
        auto rgb_obs_crops = warp_perspective_batch(rgb, tf_to_crops, W, H, cv::INTER_LINEAR);
        auto xyz_obs_crops = warp_perspective_batch(xyz_map, tf_to_crops, W, H, cv::INTER_NEAREST);

        // 3. Build NCHW tensors A (rendered) and B (observed), 6 channels each
        std::vector<Eigen::Vector3f> translations(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            translations[static_cast<size_t>(b)] = poses[static_cast<size_t>(b)].topRightCorner<3, 1>();
        }
        auto tensor_A =
            build_input_tensor(rgb_rend_crops, xyz_rend_crops, translations, mesh_diameter, cfg_.normalize_xyz);
        auto tensor_B =
            build_input_tensor(rgb_obs_crops, xyz_obs_crops, translations, mesh_diameter, cfg_.normalize_xyz);

        const std::vector<int64_t> shape{B, 6, H, W};
        backend_->run_inference(tensor_A, tensor_B, shape);

        // 6. Read trans (B,3) and rot (B,3 axis-angle) outputs
        const auto trans_shape = backend_->get_output_shape(0);
        const auto rot_shape = backend_->get_output_shape(1);
        std::vector<float> trans_data(static_cast<size_t>(B * 3));
        std::vector<float> rot_data(static_cast<size_t>(B * 3));
        backend_->get_output_data(0, trans_data.data(), trans_data.size());
        backend_->get_output_data(1, rot_data.data(), rot_data.size());

        // 7. Decode deltas and update poses
        std::vector<Eigen::Vector3f> trans_deltas(static_cast<size_t>(B));
        std::vector<Eigen::Matrix3f> rot_deltas(static_cast<size_t>(B));

        for (int b = 0; b < B; ++b) {
            const auto &tn = cfg_.trans_normalizer;
            trans_deltas[static_cast<size_t>(b)] = {
                std::tanh(trans_data[static_cast<size_t>(b * 3 + 0)]) * tn[0],
                std::tanh(trans_data[static_cast<size_t>(b * 3 + 1)]) * tn[1],
                std::tanh(trans_data[static_cast<size_t>(b * 3 + 2)]) * tn[2],
            };

            const float rn = cfg_.rot_normalizer * std::numbers::pi_v<float> / 180.f;
            Eigen::Vector3f axis_angle{
                std::tanh(rot_data[static_cast<size_t>(b * 3 + 0)]) * rn,
                std::tanh(rot_data[static_cast<size_t>(b * 3 + 1)]) * rn,
                std::tanh(rot_data[static_cast<size_t>(b * 3 + 2)]) * rn,
            };
            rot_deltas[static_cast<size_t>(b)] = so3_exp_map(axis_angle).transpose();
        }

        poses = egocentric_delta_pose_to_pose(poses, trans_deltas, rot_deltas);
    }
}

} // namespace foundationpose
