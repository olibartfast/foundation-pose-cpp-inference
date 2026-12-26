#pragma once

#include <foundationpose/config.hpp>
#include <foundationpose/mesh.hpp>
#include <foundationpose/pose_refiner.hpp>
#include <foundationpose/pose_scorer.hpp>
#include <foundationpose/renderer.hpp>

#include <Eigen/Core>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <optional>

namespace foundationpose {

/**
 * Convert a pose expressed against the centered mesh (vertices shifted by
 * -mesh_center) back to the original mesh coordinate frame:
 * pose_centered @ T(-mesh_center). Matches upstream get_tf_to_centered_mesh().
 */
Eigen::Matrix4f centered_pose_to_original(const Eigen::Matrix4f &pose_centered, const Eigen::Vector3f &mesh_center);

/**
 * Convert an original-mesh-frame pose (as returned by register_pose()/track())
 * to the centered-mesh frame expected by Renderer:
 * pose_original @ T(+mesh_center).
 */
Eigen::Matrix4f original_pose_to_centered(const Eigen::Matrix4f &pose_original, const Eigen::Vector3f &mesh_center);

/**
 * Top-level 6DoF pose estimator.
 *
 * Usage:
 *   FoundationPoseEstimator est(refiner_model, scorer_model, mesh_file, cfg);
 *
 *   // First frame — needs object mask
 *   Eigen::Matrix4f pose = est.register_pose(rgb, depth, mask, K);
 *
 *   // Every subsequent frame
 *   pose = est.track(rgb, depth, K);
 */
class FoundationPoseEstimator {
  public:
    FoundationPoseEstimator(const std::filesystem::path &refiner_model, const std::filesystem::path &scorer_model,
                            const std::filesystem::path &mesh_file, const EstimatorConfig &cfg = EstimatorConfig{});

    /**
     * Estimate pose from scratch given an object mask (first frame).
     *
     * Returns T_cam_obj: a 4×4 object-in-camera pose mapping original mesh
     * coordinates to camera coordinates (p_cam = R * p_mesh + t, metres,
     * +X right / +Y down / +Z forward). Save as row-major 4×4 text for
     * demo_app/overlay_app/accuracy tools, or compose with a camera extrinsic
     * (T_base_obj = T_base_cam * T_cam_obj) for robot/base frames.
     *
     * @param rgb   BGR image CV_8UC3.
     * @param depth Float32 depth in metres CV_32F.
     * @param mask  Binary object mask CV_8UC1 or CV_32F (>0 = object).
     * @param K     Camera intrinsics.
     * @returns 4×4 object-in-camera pose (world coordinates, mesh at original position).
     */
    [[nodiscard]] Eigen::Matrix4f register_pose(const cv::Mat &rgb, const cv::Mat &depth, const cv::Mat &mask,
                                                const Intrinsics &K);

    /**
     * Track pose from the previous frame (no mask needed after the first frame).
     * Returns T_cam_obj in the same convention as register_pose(); suitable for
     * drawing bbox/axes by projection with K, writing per-frame pose files for
     * overlay_app (AR overlay), or transforming to a robot/base frame.
     *
     * @returns Updated 4×4 object-in-camera pose.
     */
    [[nodiscard]] Eigen::Matrix4f track(const cv::Mat &rgb, const cv::Mat &depth, const Intrinsics &K);

    [[nodiscard]] bool is_initialised() const noexcept { return pose_last_.has_value(); }

  private:
    cv::Mat preprocess_depth(const cv::Mat &depth) const;

    EstimatorConfig cfg_;
    Mesh mesh_;
    Renderer renderer_;
    PoseRefiner refiner_;
    PoseScorer scorer_;

    std::optional<Eigen::Matrix4f> pose_last_; // pose wrt. centered mesh
};

} // namespace foundationpose
