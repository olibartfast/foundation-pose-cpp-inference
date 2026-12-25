#pragma once

#include <foundationpose/config.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>
#include <vector>

namespace foundationpose {

// --- Depth preprocessing ---

/**
 * Depth discontinuity filter matching upstream FoundationPose:
 * reject a pixel only when >80% of its in-bounds neighbourhood is invalid or
 * differs from the centre depth by more than 1 mm; otherwise keep the original
 * centre depth. Pixels outside [0.001, zfar) become zero.
 */
cv::Mat erode_depth(const cv::Mat &depth, int radius = 2, float zfar = 100.f);

/**
 * Bilateral depth filter matching upstream FoundationPose:
 * spatial Gaussian (sigmaD=2) with a 1 cm band around the local valid mean,
 * sigmaR=100000, preserving invalid pixels as zero.
 */
cv::Mat bilateral_filter_depth(const cv::Mat &depth, int radius = 2, float zfar = 100.f);

// --- XYZ map ---

/**
 * Unproject depth image to 3D points using camera intrinsics.
 * Returns (H, W, 3) CV_32FC3 map; pixels with depth <= 0.001 are set to zero.
 */
cv::Mat depth2xyzmap(const cv::Mat &depth, const Intrinsics &K);

// --- Crop windowing ---

/**
 * For each candidate pose, compute the 3×3 transform that maps source image
 * pixels into a (out_h, out_w) crop window using upstream's `box_3d` method:
 * centre on the pose translation, radius = mesh_diameter * crop_ratio / 2 in
 * camera-space X/Y, project centre + four radial points, and build a square
 * pixel-coordinate crop transform.
 *
 * @param vertices  Mesh vertices (kept in the signature for API compatibility).
 * @param poses     Candidate poses (B, 4, 4), row-major float.
 * @param K         Camera intrinsics.
 * @param crop_ratio  Padding factor around the bounding box.
 * @param out_w/out_h Output crop size in pixels.
 * @param mesh_diameter Mesh diameter in metres.
 * @returns Vector of B (3×3) transforms as cv::Mat CV_64F.
 */
std::vector<cv::Mat> compute_crop_window_tf_batch(const std::vector<Eigen::Vector3f> &vertices,
                                                  const std::vector<Eigen::Matrix4f> &poses, const Intrinsics &K,
                                                  float crop_ratio, int out_w, int out_h, float mesh_diameter);

/**
 * Apply a batch of perspective transforms (tf_to_crops) to a single source image,
 * producing one warped crop per transform.
 */
std::vector<cv::Mat> warp_perspective_batch(const cv::Mat &src, const std::vector<cv::Mat> &tf_to_crops, int out_w,
                                            int out_h, int interpolation = cv::INTER_LINEAR);

// --- Normalisation ---

/**
 * Build a 6-channel (B, 6, H, W) float32 tensor for one batch of crops.
 * Channel layout: R, G, B (normalised 0–1), X, Y, Z where XYZ is translated
 * by the candidate pose in metres. When normalize_xyz is true, it matches
 * upstream transform_depth_to_xyzmap: scale by 2/mesh_diameter and zero pixels
 * whose original Z < 0.001 m or whose scaled |coord| >= 2 (background mask).
 *
 * @param rgb_crops   One (H, W, 3) crop per pose (CV_8UC3 or CV_32FC3 BGR).
 * @param xyz_crops   One (H, W, 3) CV_32FC3 xyz map crop per pose.
 * @param translations  Candidate translations (B,), one per crop.
 * @param mesh_diameter  Used only when normalize_xyz is true.
 * @param normalize_xyz  Divide translated XYZ by mesh_radius (default false).
 * @returns Flattened NCHW float32 vector ready for inference.
 */
std::vector<float> build_input_tensor(const std::vector<cv::Mat> &rgb_crops, const std::vector<cv::Mat> &xyz_crops,
                                      const std::vector<Eigen::Vector3f> &translations, float mesh_diameter,
                                      bool normalize_xyz = false);

} // namespace foundationpose
