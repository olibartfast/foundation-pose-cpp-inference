#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <array>
#include <opencv2/opencv.hpp>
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
 * converted to object-in-camera transforms, then greedily clustered with
 * symmetry transforms to match upstream `mycpp.cluster_poses(30, ...)`.
 */
std::vector<Eigen::Matrix4f> make_rotation_grid(int min_n_views = 40, int inplane_step = 60,
                                                const std::vector<Eigen::Matrix4f> &symmetry_tfs = {});

/**
 * Greedy rotation clustering matching upstream `cluster_poses`:
 * angle_diff in degrees, dist_diff in metres, symmetry-aware.
 */
std::vector<Eigen::Matrix4f> cluster_poses(const std::vector<Eigen::Matrix4f> &poses_in, float angle_diff_deg,
                                           float dist_diff, const std::vector<Eigen::Matrix4f> &symmetry_tfs);

/**
 * Estimate initial object translation from depth and mask.
 * Uses the mask bounding-box centre and median valid depth inside the mask,
 * matching upstream FoundationPose.
 *
 * @param depth     Float32 depth image (metres).
 * @param mask      Uint8 or float32 mask (>0 = object).
 * @param K         Camera intrinsics.
 * @returns 3D translation estimate in camera space.
 */
Eigen::Vector3f guess_translation(const cv::Mat &depth, const cv::Mat &mask, const std::array<float, 9> &K);

/**
 * so3_exp_map: axis-angle vector (3,) → rotation matrix (3×3).
 * Equivalent to Rodrigues' rotation formula.
 */
Eigen::Matrix3f so3_exp_map(const Eigen::Vector3f &axis_angle);

/**
 * Decode RefineNet's raw trans output exactly like upstream
 * predict_pose_refine:
 *  - normalize_xyz == false: tanh(raw) * trans_normalizer
 *  - normalize_xyz == true:  raw * (mesh_diameter / 2)
 */
Eigen::Vector3f decode_translation_delta(const Eigen::Vector3f &raw, const std::array<float, 3> &trans_normalizer,
                                         bool normalize_xyz, float mesh_diameter);

/**
 * Apply a refiner pose delta matching upstream FoundationPose:
 * rotation is pre-multiplied (rot_mat_delta @ old_R), while translation delta
 * is added directly in camera coordinates (old_t + trans_delta).
 */
std::vector<Eigen::Matrix4f> egocentric_delta_pose_to_pose(const std::vector<Eigen::Matrix4f> &poses,
                                                           const std::vector<Eigen::Vector3f> &trans_deltas,
                                                           const std::vector<Eigen::Matrix3f> &rot_mat_deltas);

} // namespace foundationpose
