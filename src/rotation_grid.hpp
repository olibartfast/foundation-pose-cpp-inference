#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>

#include <array>
#include <vector>

namespace foundationpose {

/**
 * Sample camera-in-object orientations uniformly on a geodesic icosphere.
 * Each returned matrix is a 4×4 camera-to-object transform.
 */
std::vector<Eigen::Matrix4f> sample_views_icosphere(int n_views = 40);

/**
 * Build the full rotation hypothesis grid:
 * n_views icosphere viewpoints × (360/inplane_step) in-plane rotations,
 * converted to object-in-camera transforms.
 */
std::vector<Eigen::Matrix4f> make_rotation_grid(int min_n_views = 40, int inplane_step = 60);

/**
 * Estimate initial object translation from depth and mask.
 * Back-projects the median depth inside the mask using K.
 *
 * @param depth     Float32 depth image (metres).
 * @param mask      Uint8 or float32 mask (>0 = object).
 * @param K         Camera intrinsics.
 * @returns 3D translation estimate in camera space.
 */
Eigen::Vector3f guess_translation(const cv::Mat &depth, const cv::Mat &mask,
                                  const std::array<float, 9> &K);

/**
 * so3_exp_map: axis-angle vector (3,) → rotation matrix (3×3).
 * Equivalent to Rodrigues' rotation formula.
 */
Eigen::Matrix3f so3_exp_map(const Eigen::Vector3f &axis_angle);

/**
 * Apply an egocentric pose delta to a batch of poses.
 * new_pose[i] = delta_pose[i] @ old_pose[i]
 * where delta_pose is built from trans_delta and rot_mat_delta.
 */
std::vector<Eigen::Matrix4f> egocentric_delta_pose_to_pose(
    const std::vector<Eigen::Matrix4f> &poses,
    const std::vector<Eigen::Vector3f> &trans_deltas,
    const std::vector<Eigen::Matrix3f> &rot_mat_deltas);

} // namespace foundationpose
