#include "foundation_pose_estimator.hpp"
#include <gtest/gtest.h>

// Integration tests require model files and test data in data/.
// Skip gracefully when they are absent.

TEST(FoundationPoseIntegration, DISABLED_RegisterOnSampleData)
{
    // To enable: place refiner.onnx, scorer.onnx, mesh.obj,
    // rgb.png, depth.png, mask.png in data/ and remove DISABLED_ prefix.
    const std::filesystem::path data{"data"};
    foundationpose::FoundationPoseEstimator est(
        data / "refiner.onnx", data / "scorer.onnx", data / "mesh.obj");

    cv::Mat rgb = cv::imread((data / "rgb.png").string(), cv::IMREAD_COLOR);
    cv::Mat depth_raw = cv::imread((data / "depth.png").string(), cv::IMREAD_ANYDEPTH);
    cv::Mat mask = cv::imread((data / "mask.png").string(), cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(rgb.empty());
    ASSERT_FALSE(depth_raw.empty());
    ASSERT_FALSE(mask.empty());

    cv::Mat depth;
    depth_raw.convertTo(depth, CV_32F, 1.0 / 1000.0);

    foundationpose::Intrinsics K{572.4f, 0.f, 325.3f, 0.f, 573.6f, 242.0f, 0.f, 0.f, 1.f};
    Eigen::Matrix4f pose = est.register_pose(rgb, depth, mask, K);

    // Rotation part should be orthogonal
    Eigen::Matrix3f R = pose.topLeftCorner<3, 3>();
    EXPECT_TRUE((R * R.transpose()).isApprox(Eigen::Matrix3f::Identity(), 1e-3f));
}
