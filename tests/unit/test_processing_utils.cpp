#include "processing_utils.hpp"
#include "rotation_grid.hpp"

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <opencv2/opencv.hpp>

using namespace foundationpose;

// --- depth2xyzmap ---

TEST(Depth2XYZMap, ZeroDepthGivesZeroXYZ)
{
    cv::Mat depth = cv::Mat::zeros(4, 4, CV_32F);
    Intrinsics K{500.f, 0.f, 2.f, 0.f, 500.f, 2.f, 0.f, 0.f, 1.f};
    cv::Mat xyz = depth2xyzmap(depth, K);
    EXPECT_EQ(xyz.type(), CV_32FC3);
    for (int v = 0; v < xyz.rows; ++v) {
        for (int u = 0; u < xyz.cols; ++u) {
            EXPECT_FLOAT_EQ(xyz.at<cv::Vec3f>(v, u)[2], 0.f);
        }
    }
}

TEST(Depth2XYZMap, PrincipalRayIsCorrect)
{
    // At principal point (cx, cy), X and Y should be 0
    cv::Mat depth(5, 5, CV_32F, cv::Scalar(1.0f));
    Intrinsics K{500.f, 0.f, 2.f, 0.f, 500.f, 2.f, 0.f, 0.f, 1.f};
    cv::Mat xyz = depth2xyzmap(depth, K);
    const auto p = xyz.at<cv::Vec3f>(2, 2); // pixel (u=2,v=2) = principal point
    EXPECT_NEAR(p[0], 0.f, 1e-5f);
    EXPECT_NEAR(p[1], 0.f, 1e-5f);
    EXPECT_NEAR(p[2], 1.f, 1e-5f);
}

// --- erode_depth ---

TEST(ErodeDepth, OutputSameSize)
{
    cv::Mat depth(10, 10, CV_32F, cv::Scalar(1.0f));
    cv::Mat result = erode_depth(depth, 1);
    EXPECT_EQ(result.size(), depth.size());
}

// --- guess_translation ---

TEST(GuessTranslation, EmptyMaskReturnsZero)
{
    cv::Mat depth(10, 10, CV_32F, cv::Scalar(1.0f));
    cv::Mat mask = cv::Mat::zeros(10, 10, CV_8U);
    Intrinsics K{500.f, 0.f, 5.f, 0.f, 500.f, 5.f, 0.f, 0.f, 1.f};
    Eigen::Vector3f t = guess_translation(depth, mask, K);
    EXPECT_FLOAT_EQ(t.norm(), 0.f);
}

// --- so3_exp_map ---

TEST(So3ExpMap, ZeroAxisAngleIsIdentity)
{
    Eigen::Matrix3f R = so3_exp_map(Eigen::Vector3f::Zero());
    EXPECT_TRUE(R.isApprox(Eigen::Matrix3f::Identity(), 1e-5f));
}

TEST(So3ExpMap, RotationIsOrthogonal)
{
    Eigen::Vector3f aa{0.1f, 0.2f, 0.3f};
    Eigen::Matrix3f R = so3_exp_map(aa);
    EXPECT_TRUE((R * R.transpose()).isApprox(Eigen::Matrix3f::Identity(), 1e-5f));
    EXPECT_NEAR(R.determinant(), 1.f, 1e-5f);
}

// --- make_rotation_grid ---

TEST(RotationGrid, SizeIsCorrect)
{
    auto grid = make_rotation_grid(40, 60);
    // 40 views × (360/60) = 40 × 6 = 240, but icosphere may give slightly more
    EXPECT_GE(static_cast<int>(grid.size()), 200);
}

TEST(RotationGrid, PosesAreRigid)
{
    auto grid = make_rotation_grid(10, 60);
    for (const auto &p : grid) {
        Eigen::Matrix3f R = p.topLeftCorner<3, 3>();
        EXPECT_TRUE((R * R.transpose()).isApprox(Eigen::Matrix3f::Identity(), 1e-4f));
    }
}
