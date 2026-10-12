#include "processing_utils.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace foundationpose {

cv::Mat erode_depth(const cv::Mat &depth, int radius)
{
    cv::Mat eroded;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                               cv::Size(2 * radius + 1, 2 * radius + 1));
    cv::erode(depth, eroded, kernel);
    return eroded;
}

cv::Mat bilateral_filter_depth(const cv::Mat &depth, int radius)
{
    cv::Mat filtered;
    // sigmaColor and sigmaSpace tuned to match the Python bilateral filter behaviour
    cv::bilateralFilter(depth, filtered, 2 * radius + 1, 0.5, static_cast<double>(radius));
    return filtered;
}

cv::Mat depth2xyzmap(const cv::Mat &depth, const Intrinsics &K)
{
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
static cv::Point2f project(const Eigen::Vector3f &pt, const Intrinsics &K)
{
    return {K[0] * pt.x() / pt.z() + K[2], K[4] * pt.y() / pt.z() + K[5]};
}

std::vector<cv::Mat> compute_crop_window_tf_batch(const std::vector<Eigen::Vector3f> &vertices,
                                                   const std::vector<Eigen::Matrix4f> &poses,
                                                   const Intrinsics &K, float crop_ratio,
                                                   int out_w, int out_h)
{
    std::vector<cv::Mat> transforms;
    transforms.reserve(poses.size());

    for (const auto &pose : poses) {
        // Project all mesh vertices under this pose and find 2D bounding box
        float u_min = std::numeric_limits<float>::max();
        float u_max = std::numeric_limits<float>::lowest();
        float v_min = std::numeric_limits<float>::max();
        float v_max = std::numeric_limits<float>::lowest();

        for (const auto &v : vertices) {
            Eigen::Vector4f ph{v.x(), v.y(), v.z(), 1.f};
            Eigen::Vector4f pc = pose * ph;
            if (pc.z() <= 0.f) {
                continue;
            }
            auto uv = project({pc.x(), pc.y(), pc.z()}, K);
            u_min = std::min(u_min, uv.x);
            u_max = std::max(u_max, uv.x);
            v_min = std::min(v_min, uv.y);
            v_max = std::max(v_max, uv.y);
        }

        const float uc = (u_min + u_max) / 2.f;
        const float vc = (v_min + v_max) / 2.f;
        const float half_w = (u_max - u_min) / 2.f * crop_ratio;
        const float half_h = (v_max - v_min) / 2.f * crop_ratio;
        const float side = std::max(half_w, half_h); // square crop

        // Source corners (clockwise from top-left)
        std::array<cv::Point2f, 4> src_pts{
            cv::Point2f{uc - side, vc - side},
            cv::Point2f{uc + side, vc - side},
            cv::Point2f{uc + side, vc + side},
            cv::Point2f{uc - side, vc + side},
        };
        std::array<cv::Point2f, 4> dst_pts{
            cv::Point2f{0.f, 0.f},
            cv::Point2f{static_cast<float>(out_w - 1), 0.f},
            cv::Point2f{static_cast<float>(out_w - 1), static_cast<float>(out_h - 1)},
            cv::Point2f{0.f, static_cast<float>(out_h - 1)},
        };

        transforms.push_back(cv::getPerspectiveTransform(src_pts.data(), dst_pts.data()));
    }
    return transforms;
}

std::vector<cv::Mat> warp_perspective_batch(const cv::Mat &src,
                                            const std::vector<cv::Mat> &tf_to_crops,
                                            int out_w, int out_h, int interpolation)
{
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

std::vector<float> build_input_tensor(const std::vector<cv::Mat> &rgb_crops,
                                      const std::vector<cv::Mat> &xyz_crops,
                                      const std::vector<Eigen::Vector3f> &translations,
                                      float mesh_diameter, bool normalize_xyz)
{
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
    const float xyz_scale =
        (normalize_xyz && mesh_diameter > 0.f) ? (2.f / mesh_diameter) : 1.f;

    for (int b = 0; b < B; ++b) {
        const cv::Mat &rgb = rgb_crops[static_cast<size_t>(b)];
        const cv::Mat &xyz = xyz_crops[static_cast<size_t>(b)];
        const Eigen::Vector3f &t = translations[static_cast<size_t>(b)];

        // Convert to float [0,1] if needed
        cv::Mat rgb_f;
        if (rgb.depth() == CV_8U) {
            rgb.convertTo(rgb_f, CV_32FC3, 1.0 / 255.0);
        }
        else {
            rgb_f = rgb;
        }

        const size_t chw = static_cast<size_t>(H * W);
        for (int v = 0; v < H; ++v) {
            for (int u = 0; u < W; ++u) {
                const cv::Vec3f &pixel = rgb_f.at<cv::Vec3f>(v, u);
                const cv::Vec3f &xyz_p = xyz.at<cv::Vec3f>(v, u);
                const size_t base = static_cast<size_t>(b * C * H * W + v * W + u);
                tensor[base] = pixel[2];                         // R (OpenCV is BGR)
                tensor[base + chw] = pixel[1];                   // G
                tensor[base + 2 * chw] = pixel[0];               // B
                tensor[base + 3 * chw] = (xyz_p[0] - t.x()) * xyz_scale; // X
                tensor[base + 4 * chw] = (xyz_p[1] - t.y()) * xyz_scale; // Y
                tensor[base + 5 * chw] = (xyz_p[2] - t.z()) * xyz_scale; // Z
            }
        }
    }
    return tensor;
}

} // namespace foundationpose
