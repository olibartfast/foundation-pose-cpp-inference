#include <foundationpose/processing_utils.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace foundationpose {

cv::Mat erode_depth(const cv::Mat &depth, int radius, float zfar) {
    cv::Mat out(depth.rows, depth.cols, CV_32F, cv::Scalar(0.f));
    for (int v = 0; v < depth.rows; ++v) {
        for (int u = 0; u < depth.cols; ++u) {
            const float d_ori = depth.at<float>(v, u);
            if (d_ori < 0.001f || d_ori >= zfar) {
                out.at<float>(v, u) = 0.f;
                continue;
            }
            float bad_cnt = 0.f;
            float total = 0.f;
            for (int du = -radius; du <= radius; ++du) {
                const int uu = u + du;
                if (uu < 0 || uu >= depth.cols) {
                    continue;
                }
                for (int dv = -radius; dv <= radius; ++dv) {
                    const int vv = v + dv;
                    if (vv < 0 || vv >= depth.rows) {
                        continue;
                    }
                    const float cur = depth.at<float>(vv, uu);
                    total += 1.f;
                    if (cur < 0.001f || cur >= zfar || std::abs(cur - d_ori) > 0.001f) {
                        bad_cnt += 1.f;
                    }
                }
            }
            out.at<float>(v, u) = (bad_cnt / total > 0.8f) ? 0.f : d_ori;
        }
    }
    return out;
}

cv::Mat bilateral_filter_depth(const cv::Mat &depth, int radius, float zfar) {
    constexpr float kSigmaD = 2.f;
    constexpr float kSigmaR = 100000.f;
    constexpr float kDepthBand = 0.01f;
    cv::Mat out(depth.rows, depth.cols, CV_32F, cv::Scalar(0.f));
    for (int v = 0; v < depth.rows; ++v) {
        for (int u = 0; u < depth.cols; ++u) {
            float mean_depth = 0.f;
            int num_valid = 0;
            for (int du = -radius; du <= radius; ++du) {
                const int uu = u + du;
                if (uu < 0 || uu >= depth.cols) {
                    continue;
                }
                for (int dv = -radius; dv <= radius; ++dv) {
                    const int vv = v + dv;
                    if (vv < 0 || vv >= depth.rows) {
                        continue;
                    }
                    const float cur = depth.at<float>(vv, uu);
                    if (cur >= 0.001f && cur < zfar) {
                        ++num_valid;
                        mean_depth += cur;
                    }
                }
            }
            if (num_valid == 0) {
                continue;
            }
            mean_depth /= static_cast<float>(num_valid);
            const float depth_center = depth.at<float>(v, u);
            float sum_weight = 0.f;
            float sum = 0.f;
            for (int du = -radius; du <= radius; ++du) {
                const int uu = u + du;
                if (uu < 0 || uu >= depth.cols) {
                    continue;
                }
                for (int dv = -radius; dv <= radius; ++dv) {
                    const int vv = v + dv;
                    if (vv < 0 || vv >= depth.rows) {
                        continue;
                    }
                    const float cur = depth.at<float>(vv, uu);
                    if (cur >= 0.001f && cur < zfar && std::abs(cur - mean_depth) < kDepthBand) {
                        const float spatial = static_cast<float>((u - uu) * (u - uu) + (v - vv) * (v - vv));
                        const float diff = depth_center - cur;
                        const float weight =
                            std::exp(-spatial / (2.f * kSigmaD * kSigmaD) - (diff * diff) / (2.f * kSigmaR * kSigmaR));
                        sum_weight += weight;
                        sum += weight * cur;
                    }
                }
            }
            if (sum_weight > 0.f && num_valid > 0) {
                out.at<float>(v, u) = sum / sum_weight;
            }
        }
    }
    return out;
}

cv::Mat depth2xyzmap(const cv::Mat &depth, const Intrinsics &K) {
    const float fx = K[0];
    const float fy = K[4];
    const float cx = K[2];
    const float cy = K[5];

    cv::Mat xyz(depth.rows, depth.cols, CV_32FC3, cv::Scalar(0.f, 0.f, 0.f));

    for (int v = 0; v < depth.rows; ++v) {
        for (int u = 0; u < depth.cols; ++u) {
            const float z = depth.at<float>(v, u);
            if (z > 0.001f) {
                auto &p = xyz.at<cv::Vec3f>(v, u);
                p[0] = (static_cast<float>(u) - cx) * z / fx;
                p[1] = (static_cast<float>(v) - cy) * z / fy;
                p[2] = z;
            }
        }
    }
    return xyz;
}

// Project a 3D point to 2D image coordinates
static cv::Point2f project(const Eigen::Vector3f &pt, const Intrinsics &K) {
    return {K[0] * pt.x() / pt.z() + K[2], K[4] * pt.y() / pt.z() + K[5]};
}

std::vector<cv::Mat> compute_crop_window_tf_batch(const std::vector<Eigen::Vector3f> &vertices,
                                                  const std::vector<Eigen::Matrix4f> &poses, const Intrinsics &K,
                                                  float crop_ratio, int out_w, int out_h, float mesh_diameter) {
    (void)vertices; // bounds come from mesh diameter, matching upstream box_3d
    std::vector<cv::Mat> transforms;
    transforms.reserve(poses.size());

    const float radius = mesh_diameter * crop_ratio / 2.f;
    const std::array<Eigen::Vector3f, 5> offsets{
        Eigen::Vector3f{0.f, 0.f, 0.f},    Eigen::Vector3f{radius, 0.f, 0.f},  Eigen::Vector3f{-radius, 0.f, 0.f},
        Eigen::Vector3f{0.f, radius, 0.f}, Eigen::Vector3f{0.f, -radius, 0.f},
    };

    for (const auto &pose : poses) {
        const Eigen::Vector3f center = pose.topRightCorner<3, 1>();
        std::array<cv::Point2f, 5> uvs{};
        for (size_t i = 0; i < offsets.size(); ++i) {
            const Eigen::Vector3f p = center + offsets[i];
            if (p.z() <= 0.f) {
                throw std::runtime_error("compute_crop_window_tf_batch: object behind camera");
            }
            uvs[i] = project(p, K);
        }
        float radius_px = 0.f;
        for (size_t i = 1; i < uvs.size(); ++i) {
            radius_px = std::max(radius_px, std::abs(uvs[i].x - uvs[0].x));
            radius_px = std::max(radius_px, std::abs(uvs[i].y - uvs[0].y));
        }
        const float left = std::nearbyint(uvs[0].x - radius_px);
        const float right = std::nearbyint(uvs[0].x + radius_px);
        const float top = std::nearbyint(uvs[0].y - radius_px);
        const float bottom = std::nearbyint(uvs[0].y + radius_px);

        cv::Mat tf = cv::Mat::eye(3, 3, CV_64F);
        const double sx = static_cast<double>(out_w) / static_cast<double>(std::max(right - left, 1.f));
        const double sy = static_cast<double>(out_h) / static_cast<double>(std::max(bottom - top, 1.f));
        tf.at<double>(0, 0) = sx;
        tf.at<double>(0, 2) = -static_cast<double>(left) * sx;
        tf.at<double>(1, 1) = sy;
        tf.at<double>(1, 2) = -static_cast<double>(top) * sy;
        transforms.push_back(tf);
    }
    return transforms;
}

std::vector<cv::Mat> warp_perspective_batch(const cv::Mat &src, const std::vector<cv::Mat> &tf_to_crops, int out_w,
                                            int out_h, int interpolation) {
    std::vector<cv::Mat> result;
    result.reserve(tf_to_crops.size());
    const cv::Size out_size{out_w, out_h};
    for (const auto &tf : tf_to_crops) {
        cv::Mat warped;
        cv::warpPerspective(src, warped, tf, out_size, interpolation);
        result.push_back(std::move(warped));
    }
    return result;
}

std::vector<float> build_input_tensor(const std::vector<cv::Mat> &rgb_crops, const std::vector<cv::Mat> &xyz_crops,
                                      const std::vector<Eigen::Vector3f> &translations, float mesh_diameter,
                                      bool normalize_xyz) {
    if (rgb_crops.empty()) {
        throw std::invalid_argument("build_input_tensor: empty crops");
    }
    if (translations.size() != rgb_crops.size() || xyz_crops.size() != rgb_crops.size()) {
        throw std::invalid_argument("build_input_tensor: crops/translations size mismatch");
    }
    const int B = static_cast<int>(rgb_crops.size());
    const int H = rgb_crops[0].rows;
    const int W = rgb_crops[0].cols;
    const int C = 6; // RGB (3) + XYZ (3)

    std::vector<float> tensor(static_cast<size_t>(B * C * H * W), 0.f);
    const float xyz_scale = (normalize_xyz && mesh_diameter > 0.f) ? (2.f / mesh_diameter) : 1.f;

    for (int b = 0; b < B; ++b) {
        const cv::Mat &rgb = rgb_crops[static_cast<size_t>(b)];
        const cv::Mat &xyz = xyz_crops[static_cast<size_t>(b)];
        const Eigen::Vector3f &t = translations[static_cast<size_t>(b)];

        // Convert to float [0,1] if needed
        cv::Mat rgb_f;
        if (rgb.depth() == CV_8U) {
            rgb.convertTo(rgb_f, CV_32FC3, 1.0 / 255.0);
        } else {
            rgb_f = rgb;
        }

        const size_t chw = static_cast<size_t>(H * W);
        for (int v = 0; v < H; ++v) {
            for (int u = 0; u < W; ++u) {
                const cv::Vec3f &pixel = rgb_f.at<cv::Vec3f>(v, u);
                const cv::Vec3f &xyz_p = xyz.at<cv::Vec3f>(v, u);
                const size_t base = static_cast<size_t>(b * C * H * W + v * W + u);
                tensor[base] = pixel[2];           // R (OpenCV is BGR)
                tensor[base + chw] = pixel[1];     // G
                tensor[base + 2 * chw] = pixel[0]; // B

                const bool invalid_z = xyz_p[2] < 0.001f;
                float x = xyz_p[0] - t.x();
                float y = xyz_p[1] - t.y();
                float z = xyz_p[2] - t.z();
                if (normalize_xyz) {
                    x *= xyz_scale;
                    y *= xyz_scale;
                    z *= xyz_scale;
                    const bool out_of_bounds = std::abs(x) >= 2.f || std::abs(y) >= 2.f || std::abs(z) >= 2.f;
                    if (invalid_z || out_of_bounds) {
                        x = 0.f;
                        y = 0.f;
                        z = 0.f;
                    }
                }
                tensor[base + 3 * chw] = x;
                tensor[base + 4 * chw] = y;
                tensor[base + 5 * chw] = z;
            }
        }
    }
    return tensor;
}

} // namespace foundationpose
