#include <algorithm>
#include <cmath>
#include <foundationpose/pose_refiner.hpp>
#include <foundationpose/processing_utils.hpp>
#include <pose/rotation_grid.hpp>
#include <stdexcept>

namespace foundationpose {

PoseRefiner::PoseRefiner(const std::filesystem::path &model_path, const RefinerConfig &cfg)
    : backend_(backend::create_backend()), cfg_(cfg) {
    const std::vector<int64_t> expected_shape{1, 6, cfg_.input_height, cfg_.input_width};
    input_shape_ = backend_->initialize(model_path, expected_shape);
    const auto kind = backend::validate_model_io(backend_->get_io_contract(), expected_shape, model_path.string());
    if (kind != backend::ModelKind::Refiner) {
        throw std::runtime_error(model_path.string() + ": expected Refiner model with outputs (trans, rot)");
    }
}

PoseRefiner::PoseRefiner(std::unique_ptr<backend::InferenceBackend> backend, const RefinerConfig &cfg)
    : backend_(std::move(backend)), cfg_(cfg) {}

void PoseRefiner::refine(std::vector<Eigen::Matrix4f> &poses, const Mesh &mesh, Renderer &renderer, const cv::Mat &rgb,
                         const cv::Mat &xyz_map, const Intrinsics &K, float mesh_diameter, int iterations) {
    if (poses.empty()) {
        return;
    }
    const int B = static_cast<int>(poses.size());
    const int H = cfg_.input_height;
    const int W = cfg_.input_width;
    const int chunk_size = std::max(1, cfg_.inference_batch_size);

    for (int iter = 0; iter < iterations; ++iter) {
        // Refinement is independent per candidate; process bounded chunks so
        // CPU/GPU activations stay within memory without changing math.
        for (int start = 0; start < B; start += chunk_size) {
            const int n = std::min(chunk_size, B - start);
            std::vector<Eigen::Matrix4f> chunk_poses(poses.begin() + start, poses.begin() + start + n);

            // 1. Upstream box_3d crop transforms + direct ROI rendering at 160×160.
            auto tf_to_crops =
                compute_crop_window_tf_batch(mesh.vertices, chunk_poses, K, cfg_.crop_ratio, W, H, mesh_diameter);
            std::vector<cv::Mat> rgb_rend_crops;
            std::vector<cv::Mat> xyz_rend_crops;
            renderer.render_batch_crops(chunk_poses, K, rgb.cols, rgb.rows, tf_to_crops, rgb_rend_crops,
                                        xyz_rend_crops);
            // Renderer readback is RGB bytes (GL_RGB); convert to the BGR container
            // expected by build_input_tensor (matching cv::imread observed crops).
            for (auto &rendered : rgb_rend_crops) {
                cv::Mat bgr;
                cv::cvtColor(rendered, bgr, cv::COLOR_RGB2BGR);
                rendered = std::move(bgr);
            }

            // 2. Warp observed image/xyz into the same crops (n crops, one per pose).
            auto rgb_obs_crops = warp_perspective_batch(rgb, tf_to_crops, W, H, cv::INTER_LINEAR);
            auto xyz_obs_crops = warp_perspective_batch(xyz_map, tf_to_crops, W, H, cv::INTER_NEAREST);

            // 3. Build NCHW tensors A (rendered) and B (observed), 6 channels each
            std::vector<Eigen::Vector3f> translations(static_cast<size_t>(n));
            for (int b = 0; b < n; ++b) {
                translations[static_cast<size_t>(b)] = chunk_poses[static_cast<size_t>(b)].topRightCorner<3, 1>();
            }
            auto tensor_A =
                build_input_tensor(rgb_rend_crops, xyz_rend_crops, translations, mesh_diameter, cfg_.normalize_xyz);
            auto tensor_B =
                build_input_tensor(rgb_obs_crops, xyz_obs_crops, translations, mesh_diameter, cfg_.normalize_xyz);

            const std::vector<int64_t> shape{n, 6, H, W};
            backend_->run_inference(tensor_A, tensor_B, shape);
            if (backend_->get_output_count() != 2) {
                throw std::runtime_error("PoseRefiner: model must produce 2 outputs (trans, rot)");
            }
            const std::vector<int64_t> expected_output{static_cast<int64_t>(n), 3};
            if (backend_->get_output_shape(0) != expected_output || backend_->get_output_shape(1) != expected_output) {
                throw std::runtime_error("PoseRefiner: unexpected output shape; expected trans/rot (N, 3)");
            }

            // 6. Read trans (n,3) and rot (n,3 axis-angle) outputs
            std::vector<float> trans_data(static_cast<size_t>(n * 3));
            std::vector<float> rot_data(static_cast<size_t>(n * 3));
            backend_->get_output_data(0, trans_data.data(), trans_data.size());
            backend_->get_output_data(1, rot_data.data(), rot_data.size());

            // 7. Decode deltas and update poses
            std::vector<Eigen::Vector3f> trans_deltas(static_cast<size_t>(n));
            std::vector<Eigen::Matrix3f> rot_deltas(static_cast<size_t>(n));

            for (int b = 0; b < n; ++b) {
                const Eigen::Vector3f raw_trans{trans_data[static_cast<size_t>(b * 3 + 0)],
                                                trans_data[static_cast<size_t>(b * 3 + 1)],
                                                trans_data[static_cast<size_t>(b * 3 + 2)]};
                trans_deltas[static_cast<size_t>(b)] =
                    decode_translation_delta(raw_trans, cfg_.trans_normalizer, cfg_.normalize_xyz, mesh_diameter);

                // Upstream config.yml stores rot_normalizer in radians and
                // predict_pose_refine multiplies tanh(rot) by it directly.
                const float rn = cfg_.rot_normalizer;
                Eigen::Vector3f axis_angle{
                    std::tanh(rot_data[static_cast<size_t>(b * 3 + 0)]) * rn,
                    std::tanh(rot_data[static_cast<size_t>(b * 3 + 1)]) * rn,
                    std::tanh(rot_data[static_cast<size_t>(b * 3 + 2)]) * rn,
                };
                rot_deltas[static_cast<size_t>(b)] = so3_exp_map(axis_angle).transpose();
            }

            const auto updated = egocentric_delta_pose_to_pose(chunk_poses, trans_deltas, rot_deltas);
            for (int b = 0; b < n; ++b) {
                poses[static_cast<size_t>(start + b)] = updated[static_cast<size_t>(b)];
            }
        }
    }
}

} // namespace foundationpose
