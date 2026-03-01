#pragma once

#include "config.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>

#include <vector>

namespace foundationpose {

// --- Depth preprocessing ---

/** Morphological erosion of depth map; sets eroded pixels to 0. */
cv::Mat erode_depth(const cv::Mat &depth, int radius = 2);

/** Edge-preserving bilateral filter on depth map. */
cv::Mat bilateral_filter_depth(const cv::Mat &depth, int radius = 2);

// --- XYZ map ---

/**
 * Unproject depth image to 3D points using camera intrinsics.
 * Returns (H, W, 3) CV_32FC3 map; pixels with depth <= 0.001 are set to zero.
 */
cv::Mat depth2xyzmap(const cv::Mat &depth, const Intrinsics &K);

// --- Crop windowing ---

/**
 * For each candidate pose, compute the 3×3 perspective transform that maps the
 * projected 3D bounding box of the mesh into a (out_h, out_w) crop window.
 *
 * @param vertices  Mesh vertices (N, 3), row-major float.
 * @param poses     Candidate poses (B, 4, 4), row-major float.
 * @param K         Camera intrinsics.
 * @param crop_ratio  Padding factor around the bounding box (default 1.2).
 * @param out_w/out_h Output crop size in pixels.
 * @returns Vector of B (3×3) perspective transforms as cv::Mat CV_64F.
 */
std::vector<cv::Mat> compute_crop_window_tf_batch(const std::vector<Eigen::Vector3f> &vertices,
                                                   const std::vector<Eigen::Matrix4f> &poses,
                                                   const Intrinsics &K, float crop_ratio,
                                                   int out_w, int out_h);

/**
 * Apply a batch of perspective transforms (tf_to_crops) to a single source image,
 * producing one warped crop per transform.
 */
std::vector<cv::Mat> warp_perspective_batch(const cv::Mat &src,
                                            const std::vector<cv::Mat> &tf_to_crops,
                                            int out_w, int out_h,
                                            int interpolation = cv::INTER_LINEAR);

// --- Normalisation ---

/**
 * Normalise xyz_map to a single-channel depth image:
 * extracts the Z component and clamps to [0, zfar].
 */
cv::Mat xyz_to_z_channel(const cv::Mat &xyz_map, float zfar = 3.0f);

/**
 * Build a 4-channel (B, 4, H, W) float32 tensor for one batch of crops.
 * Channel layout: R, G, B (normalised 0–1), Z (normalised by mesh diameter).
 *
 * @param rgb_crops   One (H, W, 3) CV_32FC3 crop per pose.
 * @param xyz_crops   One (H, W, 3) CV_32FC3 xyz map crop per pose.
 * @param mesh_diameter  Used to normalise the Z channel.
 * @returns Flattened NCHW float32 vector ready for inference.
 */
std::vector<float> build_input_tensor(const std::vector<cv::Mat> &rgb_crops,
                                      const std::vector<cv::Mat> &xyz_crops,
                                      float mesh_diameter);

} // namespace foundationpose
