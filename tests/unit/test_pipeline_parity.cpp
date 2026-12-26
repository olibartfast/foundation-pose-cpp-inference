#include <foundationpose/config_io.hpp>
#include <foundationpose/foundation_pose_estimator.hpp>
#include <foundationpose/mesh.hpp>
#include <foundationpose/processing_utils.hpp>
#include <pose/rotation_grid.hpp>

#include <Eigen/Geometry>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <numbers>
#include <opencv2/opencv.hpp>

using namespace foundationpose;

namespace {

Eigen::Matrix4f pose_from_rot_trans(const Eigen::Matrix3f &R, const Eigen::Vector3f &t) {
    Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
    P.topLeftCorner<3, 3>() = R;
    P.topRightCorner<3, 1>() = t;
    return P;
}

Eigen::Matrix3f rot_z_deg(float deg) {
    const float rad = deg * std::numbers::pi_v<float> / 180.f;
    return Eigen::AngleAxisf(rad, Eigen::Vector3f::UnitZ()).toRotationMatrix();
}

} // namespace

// --- Depth preprocessing parity with upstream FoundationPose kernels ---

TEST(DepthParity, ErodeKeepsFlatDepth) {
    cv::Mat depth(5, 5, CV_32F, cv::Scalar(1.0f));
    const cv::Mat out = erode_depth(depth, 2);
    for (int v = 0; v < out.rows; ++v) {
        for (int u = 0; u < out.cols; ++u) {
            EXPECT_FLOAT_EQ(out.at<float>(v, u), 1.0f);
        }
    }
}

TEST(DepthParity, ErodeRejectsSingleDepthSpike) {
    cv::Mat depth(5, 5, CV_32F, cv::Scalar(1.0f));
    depth.at<float>(2, 2) = 1.1f;
    const cv::Mat out = erode_depth(depth, 2);
    // Centre: 24/25 neighbours differ by >1 mm -> rejected.
    EXPECT_FLOAT_EQ(out.at<float>(2, 2), 0.0f);
    // Adjacent pixel only has one bad neighbour out of its in-bounds window.
    EXPECT_FLOAT_EQ(out.at<float>(2, 1), 1.0f);
}

TEST(DepthParity, ErodeRejectsPixelSurroundedByInvalid) {
    cv::Mat depth = cv::Mat::zeros(5, 5, CV_32F);
    depth.at<float>(2, 2) = 1.0f;
    const cv::Mat out = erode_depth(depth, 2);
    EXPECT_FLOAT_EQ(out.at<float>(2, 2), 0.0f);
    EXPECT_FLOAT_EQ(out.at<float>(0, 0), 0.0f);
}

TEST(DepthParity, BilateralKeepsFlatDepthAndZerosAllInvalid) {
    const cv::Mat all_invalid = cv::Mat::zeros(5, 5, CV_32F);
    const cv::Mat zero_out = bilateral_filter_depth(all_invalid, 2);
    for (int v = 0; v < zero_out.rows; ++v) {
        for (int u = 0; u < zero_out.cols; ++u) {
            EXPECT_FLOAT_EQ(zero_out.at<float>(v, u), 0.0f);
        }
    }

    cv::Mat depth(7, 7, CV_32F, cv::Scalar(1.0f));
    const cv::Mat out = bilateral_filter_depth(depth, 2);
    for (int v = 0; v < out.rows; ++v) {
        for (int u = 0; u < out.cols; ++u) {
            EXPECT_NEAR(out.at<float>(v, u), 1.0f, 1e-6f);
        }
    }
}

TEST(DepthParity, BilateralRejectsDepthsOutsideOneCentimetreBand) {
    cv::Mat depth(7, 7, CV_32F, cv::Scalar(1.0f));
    depth.at<float>(3, 3) = 1.05f; // >1 cm from local mean (~1.001)
    const cv::Mat out = bilateral_filter_depth(depth, 2);
    EXPECT_LT(out.at<float>(3, 3), 1.01f);
    EXPECT_LT(out.at<float>(3, 2), 1.01f);
}

// --- Translation initialisation uses mask bbox centre, not pixel centroid ---

TEST(TranslationParity, UsesMaskBoundingBoxCentre) {
    // L-shaped mask: bbox centre (2,2), mask-pixel centroid (1.667,1.667).
    cv::Mat depth(5, 5, CV_32F, cv::Scalar(2.0f));
    cv::Mat mask = cv::Mat::zeros(5, 5, CV_8U);
    mask.at<uint8_t>(1, 1) = 255;
    mask.at<uint8_t>(1, 3) = 255;
    mask.at<uint8_t>(3, 1) = 255;
    const Intrinsics K{100.f, 0.f, 2.f, 0.f, 100.f, 2.f, 0.f, 0.f, 1.f};
    const Eigen::Vector3f t = guess_translation(depth, mask, K);
    EXPECT_NEAR(t.x(), 0.f, 1e-5f);
    EXPECT_NEAR(t.y(), 0.f, 1e-5f);
    EXPECT_NEAR(t.z(), 2.f, 1e-5f);
}

// --- Pose delta matches upstream egocentric_delta_pose_to_pose ---

TEST(PoseDeltaParity, AddsTranslationInCameraFrame) {
    const Eigen::Matrix3f R0 = rot_z_deg(30.f);
    const Eigen::Matrix4f pose = pose_from_rot_trans(R0, {1.f, 2.f, 3.f});
    const Eigen::Vector3f trans_delta{0.1f, 0.2f, 0.3f};
    const Eigen::Matrix3f rot_delta = rot_z_deg(90.f);
    const auto out = egocentric_delta_pose_to_pose({pose}, {trans_delta}, {rot_delta});
    ASSERT_EQ(out.size(), 1u);

    const Eigen::Vector3f expected_t{1.1f, 2.2f, 3.3f};
    const Eigen::Vector3f got_t = out[0].topRightCorner<3, 1>();
    const Eigen::Matrix3f got_r = out[0].topLeftCorner<3, 3>();
    EXPECT_TRUE(got_t.isApprox(expected_t, 1e-5f));
    EXPECT_TRUE(got_r.isApprox(rot_delta * R0, 1e-5f));
}

TEST(PoseDeltaParity, DecodesTranslationWithNormalizeXyzBranch) {
    const std::array<float, 3> tn{0.02f, 0.02f, 0.05f};
    const Eigen::Vector3f raw{0.3f, -0.4f, 0.5f};
    // normalize_xyz=false: tanh(raw)*normalizer componentwise.
    const Eigen::Vector3f legacy = decode_translation_delta(raw, tn, false, 0.2f);
    EXPECT_NEAR(legacy.x(), std::tanh(0.3f) * 0.02f, 1e-6f);
    EXPECT_NEAR(legacy.y(), std::tanh(-0.4f) * 0.02f, 1e-6f);
    EXPECT_NEAR(legacy.z(), std::tanh(0.5f) * 0.05f, 1e-6f);
    // normalize_xyz=true: raw output * mesh_radius (no tanh / normalizer).
    const Eigen::Vector3f normalized = decode_translation_delta(raw, tn, true, 0.2f);
    EXPECT_NEAR(normalized.x(), 0.3f * 0.1f, 1e-6f);
    EXPECT_NEAR(normalized.y(), -0.4f * 0.1f, 1e-6f);
    EXPECT_NEAR(normalized.z(), 0.5f * 0.1f, 1e-6f);
}

// --- Center coordinate conversion matches upstream pose @ T(-center) ---

TEST(CenterTransformParity, MapsCenteredPoseBackToOriginalMeshCoordinates) {
    const Eigen::Vector3f center{0.5f, -1.f, 2.f};
    const Eigen::Vector3f v_centered{0.1f, 0.2f, 0.3f};
    const Eigen::Vector3f v_original = v_centered + center;
    const Eigen::Matrix4f pose_centered = pose_from_rot_trans(rot_z_deg(45.f), {0.7f, -0.2f, 1.5f});

    const Eigen::Matrix4f pose_original = centered_pose_to_original(pose_centered, center);
    const Eigen::Matrix3f R_orig = pose_original.topLeftCorner<3, 3>();
    const Eigen::Vector3f t_orig = pose_original.topRightCorner<3, 1>();
    const Eigen::Vector3f got = R_orig * v_original + t_orig;
    const Eigen::Matrix3f R_cent = pose_centered.topLeftCorner<3, 3>();
    const Eigen::Vector3f t_cent = pose_centered.topRightCorner<3, 1>();
    const Eigen::Vector3f expected = R_cent * v_centered + t_cent;
    EXPECT_TRUE(got.isApprox(expected, 1e-5f));
}

TEST(CenterTransformParity, OriginalToCenteredRoundTripsAndMatchesRenderer) {
    const Eigen::Vector3f center{0.5f, -1.f, 2.f};
    const Eigen::Matrix4f pose_centered = pose_from_rot_trans(rot_z_deg(45.f), {0.7f, -0.2f, 1.5f});
    const Eigen::Matrix4f pose_original = centered_pose_to_original(pose_centered, center);

    const Eigen::Matrix4f round_trip = original_pose_to_centered(pose_original, center);
    EXPECT_TRUE(round_trip.isApprox(pose_centered, 1e-5f));

    // The renderer uploads centered vertices; applying the original-frame pose
    // directly (the old overlay_app bug) would translate by R*center.
    const Eigen::Vector3f v_centered{0.1f, 0.2f, 0.3f};
    const Eigen::Vector3f v_original = v_centered + center;
    const Eigen::Matrix4f render_pose = original_pose_to_centered(pose_original, center);
    const Eigen::Vector3f got = render_pose.topLeftCorner<3, 3>() * v_centered + render_pose.topRightCorner<3, 1>();
    const Eigen::Vector3f expected =
        pose_original.topLeftCorner<3, 3>() * v_original + pose_original.topRightCorner<3, 1>();
    EXPECT_TRUE(got.isApprox(expected, 1e-5f));
}

// --- Upstream box_3d crop window transform ---

TEST(CropTransformParity, Box3dCentresAndScalesCrop) {
    const Intrinsics K{100.f, 0.f, 50.f, 0.f, 100.f, 50.f, 0.f, 0.f, 1.f};
    const Eigen::Matrix4f pose = pose_from_rot_trans(Eigen::Matrix3f::Identity(), {0.f, 0.f, 1.f});
    // mesh_diameter=1, crop_ratio=1.2 -> radius=0.6m -> 60px at z=1m.
    const auto tfs = compute_crop_window_tf_batch({}, {pose}, K, 1.2f, 160, 160, 1.0f);
    ASSERT_EQ(tfs.size(), 1u);
    const cv::Mat &tf = tfs[0];
    // Source x in [-10,110] maps to [0,160]: scale 160/120, tx=10*160/120.
    EXPECT_NEAR(tf.at<double>(0, 0), 160.0 / 120.0, 1e-9);
    EXPECT_NEAR(tf.at<double>(0, 2), -(-10.0) * 160.0 / 120.0, 1e-9);
    EXPECT_NEAR(tf.at<double>(1, 1), 160.0 / 120.0, 1e-9);
    EXPECT_NEAR(tf.at<double>(1, 2), -(-10.0) * 160.0 / 120.0, 1e-9);

    const double cx = tf.at<double>(0, 0) * 50.0 + tf.at<double>(0, 2);
    const double cy = tf.at<double>(1, 1) * 50.0 + tf.at<double>(1, 2);
    EXPECT_NEAR(cx, 80.0, 1e-9);
    EXPECT_NEAR(cy, 80.0, 1e-9);
}

// --- Symmetry-aware clustering ---

TEST(RotationGridParity, ClustersSmallRotationsAndUsesSymmetries) {
    const Eigen::Matrix4f p0 = pose_from_rot_trans(rot_z_deg(0.f), Eigen::Vector3f::Zero());
    const Eigen::Matrix4f p20 = pose_from_rot_trans(rot_z_deg(20.f), Eigen::Vector3f::Zero());
    const Eigen::Matrix4f p90 = pose_from_rot_trans(rot_z_deg(90.f), Eigen::Vector3f::Zero());
    const auto clustered = cluster_poses({p0, p20, p90}, 30.f, 99999.f, {});
    ASSERT_EQ(clustered.size(), 2u);

    // A 30° cluster threshold would normally keep both; a 180° symmetry makes
    // p180 equivalent to p0.
    const Eigen::Matrix4f p180 = pose_from_rot_trans(rot_z_deg(180.f), Eigen::Vector3f::Zero());
    const Eigen::Matrix4f sym180 = pose_from_rot_trans(rot_z_deg(180.f), Eigen::Vector3f::Zero());
    const auto sym_clustered = cluster_poses({p0, p180}, 30.f, 99999.f, {sym180});
    EXPECT_EQ(sym_clustered.size(), 1u);
}

TEST(BuildInputTensorParity, NormalizeXYZMasksBackgroundAndOutOfBounds) {
    cv::Mat rgb(1, 3, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat xyz(1, 3, CV_32FC3);
    xyz.at<cv::Vec3f>(0, 0) = {1.f, 2.f, 3.f}; // relative (0.5,1,1.5): valid
    xyz.at<cv::Vec3f>(0, 1) = {0.f, 0.f, 0.f}; // background: invalid Z
    xyz.at<cv::Vec3f>(0, 2) = {3.f, 2.f, 3.f}; // relative X=2.5 >= 2: masked
    const std::vector<Eigen::Vector3f> t{Eigen::Vector3f{0.5f, 1.f, 1.5f}};
    const auto ten = build_input_tensor({rgb}, {xyz}, t, 2.0f, true);
    ASSERT_EQ(ten.size(), 18u);
    // NCHW B=1, C=6, H=1, W=3 -> channel stride 3.
    EXPECT_FLOAT_EQ(ten[9], 0.5f);
    EXPECT_FLOAT_EQ(ten[12], 1.0f);
    EXPECT_FLOAT_EQ(ten[15], 1.5f);
    // Background pixel (offset 1) and out-of-bounds pixel (offset 2) are zero.
    EXPECT_FLOAT_EQ(ten[9 + 1], 0.f);
    EXPECT_FLOAT_EQ(ten[12 + 1], 0.f);
    EXPECT_FLOAT_EQ(ten[15 + 1], 0.f);
    EXPECT_FLOAT_EQ(ten[9 + 2], 0.f);
    EXPECT_FLOAT_EQ(ten[12 + 2], 0.f);
    EXPECT_FLOAT_EQ(ten[15 + 2], 0.f);
}

// --- Checkpoint config.yml loading ---

TEST(ConfigIOParity, ParsesRefinerAndScorerConfigs) {
    const auto dir = std::filesystem::temp_directory_path() / "fp_config_io_test";
    std::filesystem::create_directories(dir);
    const auto refiner_yml = dir / "refiner_config.yml";
    {
        std::ofstream ofs(refiner_yml);
        ofs << "input_resize:\n"
            << "- 160\n"
            << "- 160\n"
            << "zfar: 'Infinity'\n"
            << "crop_ratio: 1.25\n"
            << "normalize_xyz: true\n"
            << "trans_normalizer:\n"
            << "- 0.03\n"
            << "- 0.04\n"
            << "- 0.05\n"
            << "rot_normalizer: 0.3490658503988659\n"
            << "trans_rep: tracknet\n"
            << "rot_rep: axis_angle\n"
            << "use_normal: false\n"
            << "use_BN: true\n";
    }

    RefinerConfig rcfg;
    ASSERT_TRUE(load_refiner_config_file(refiner_yml, rcfg));
    EXPECT_FLOAT_EQ(rcfg.crop_ratio, 1.25f);
    EXPECT_FLOAT_EQ(rcfg.trans_normalizer[0], 0.03f);
    EXPECT_FLOAT_EQ(rcfg.trans_normalizer[1], 0.04f);
    EXPECT_FLOAT_EQ(rcfg.trans_normalizer[2], 0.05f);
    EXPECT_FLOAT_EQ(rcfg.rot_normalizer, 0.3490658503988659f);
    EXPECT_TRUE(rcfg.normalize_xyz);
    EXPECT_TRUE(std::isinf(rcfg.zfar));

    ScorerConfig scfg;
    ASSERT_TRUE(load_scorer_config_file(refiner_yml, scfg));
    EXPECT_FLOAT_EQ(scfg.crop_ratio, 1.25f);

    RefinerConfig missing;
    EXPECT_FALSE(load_refiner_config_file(dir / "nope.yml", missing));

    std::filesystem::remove_all(dir);
}

// --- Mesh loading captures original bbox + diffuse texture ---

TEST(MeshParity, LoadsTextureAndOriginalBoundingBox) {
    const auto dir = std::filesystem::temp_directory_path() / "fp_mesh_texture_test";
    std::filesystem::create_directories(dir);
    const auto tex_path = dir / "tex.png";
    cv::Mat tex(2, 2, CV_8UC3, cv::Scalar(10, 20, 30)); // BGR -> RGB (30,20,10)
    ASSERT_TRUE(cv::imwrite(tex_path.string(), tex));

    {
        std::ofstream mtl(dir / "mesh.mtl");
        mtl << "newmtl mat\nKd 1 1 1\nmap_Kd tex.png\n";
    }
    {
        std::ofstream obj(dir / "mesh.obj");
        obj << "mtllib mesh.mtl\n"
            << "v 0 0 0\nv 2 0 0\nv 0 4 0\n"
            << "vt 0 0\nvt 1 0\nvt 0 1\n"
            << "vn 0 0 1\n"
            << "usemtl mat\n"
            << "f 1/1/1 2/2/1 3/3/1\n";
    }

    const Mesh mesh = load_mesh(dir / "mesh.obj");
    EXPECT_EQ(mesh.vertices.size(), 3u);
    EXPECT_TRUE(mesh.has_texture());
    ASSERT_EQ(mesh.texture_width, 2);
    ASSERT_EQ(mesh.texture_height, 2);
    ASSERT_EQ(mesh.texture_rgb.size(), 12u);
    EXPECT_EQ(mesh.texture_rgb[0], 30);
    EXPECT_EQ(mesh.texture_rgb[1], 20);
    EXPECT_EQ(mesh.texture_rgb[2], 10);
    EXPECT_TRUE(mesh.center.isApprox(Eigen::Vector3f{1.f, 2.f, 0.f}, 1e-5f));
    EXPECT_TRUE(mesh.bbox_min.isApprox(Eigen::Vector3f{0.f, 0.f, 0.f}, 1e-5f));
    EXPECT_TRUE(mesh.bbox_max.isApprox(Eigen::Vector3f{2.f, 4.f, 0.f}, 1e-5f));

    std::filesystem::remove_all(dir);
}
