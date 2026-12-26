#include <foundationpose/foundation_pose_estimator.hpp>

#include <foundationpose/processing_utils.hpp>
#include <pose/rotation_grid.hpp>

#include <algorithm>
#include <stdexcept>

namespace foundationpose {

Eigen::Matrix4f centered_pose_to_original(const Eigen::Matrix4f &pose_centered, const Eigen::Vector3f &mesh_center) {
    Eigen::Matrix4f tf_to_center = Eigen::Matrix4f::Identity();
    tf_to_center.topRightCorner<3, 1>() = -mesh_center;
    return pose_centered * tf_to_center;
}

Eigen::Matrix4f original_pose_to_centered(const Eigen::Matrix4f &pose_original, const Eigen::Vector3f &mesh_center) {
    Eigen::Matrix4f tf_to_centered = Eigen::Matrix4f::Identity();
    tf_to_centered.topRightCorner<3, 1>() = mesh_center;
    return pose_original * tf_to_centered;
}

FoundationPoseEstimator::FoundationPoseEstimator(const std::filesystem::path &refiner_model,
                                                 const std::filesystem::path &scorer_model,
                                                 const std::filesystem::path &mesh_file, const EstimatorConfig &cfg)
    : cfg_(cfg), mesh_(load_mesh(mesh_file)), renderer_(cfg.refiner.input_width, cfg.refiner.input_height),
      refiner_(refiner_model, cfg.refiner), scorer_(scorer_model, cfg.scorer) {
    renderer_.upload_mesh(mesh_);
}

cv::Mat FoundationPoseEstimator::preprocess_depth(const cv::Mat &depth) const {
    cv::Mat d = erode_depth(depth, 2);
    d = bilateral_filter_depth(d, 2);
    return d;
}

Eigen::Matrix4f FoundationPoseEstimator::register_pose(const cv::Mat &rgb, const cv::Mat &depth, const cv::Mat &mask,
                                                       const Intrinsics &K) {
    const cv::Mat d = preprocess_depth(depth);

    // Check we have enough valid depth inside the mask
    int valid_count = 0;
    for (int v = 0; v < d.rows; ++v) {
        for (int u = 0; u < d.cols; ++u) {
            float m = (mask.depth() == CV_8U) ? static_cast<float>(mask.at<uint8_t>(v, u)) : mask.at<float>(v, u);
            if (m > 0.f && d.at<float>(v, u) >= 0.001f) {
                ++valid_count;
            }
        }
    }
    if (valid_count < 4) {
        throw std::runtime_error("register_pose: not enough valid depth pixels in mask");
    }

    // Build rotation hypothesis grid and set initial translation
    auto poses = make_rotation_grid(cfg_.min_n_views, cfg_.inplane_step, cfg_.symmetry_tfs);
    const Eigen::Vector3f center = guess_translation(d, mask, K);
    for (auto &p : poses) {
        p.topRightCorner<3, 1>() = center;
    }

    // Run XYZ map for observed frame
    const cv::Mat xyz_map = depth2xyzmap(d, K);

    // Refine all hypotheses
    refiner_.refine(poses, mesh_, renderer_, rgb, xyz_map, K, mesh_.diameter, cfg_.register_refine_iter);

    // Score refined hypotheses
    auto scores = scorer_.score(poses, mesh_, renderer_, rgb, d, K, mesh_.diameter);

    // Pick best pose
    const auto best_it = std::max_element(scores.begin(), scores.end());
    const size_t best_idx = static_cast<size_t>(std::distance(scores.begin(), best_it));
    pose_last_ = poses[best_idx];

    // Return pose in original (non-centred) mesh coordinates
    return centered_pose_to_original(poses[best_idx], mesh_.center);
}

Eigen::Matrix4f FoundationPoseEstimator::track(const cv::Mat &rgb, const cv::Mat &depth, const Intrinsics &K) {
    if (!pose_last_.has_value()) {
        throw std::runtime_error("track: call register_pose first");
    }

    const cv::Mat d = preprocess_depth(depth);
    const cv::Mat xyz_map = depth2xyzmap(d, K);

    std::vector<Eigen::Matrix4f> poses{*pose_last_};

    refiner_.refine(poses, mesh_, renderer_, rgb, xyz_map, K, mesh_.diameter, cfg_.track_refine_iter);

    pose_last_ = poses[0];
    return centered_pose_to_original(poses[0], mesh_.center);
}

} // namespace foundationpose
