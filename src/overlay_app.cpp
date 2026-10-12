// overlay_app: AR-style demo — renders a mesh at a scripted orbit pose over
// video frames and writes an MP4. Exercises Mesh + Renderer on real
// backgrounds. No depth, no tracking, no inference backends.

#include "config.hpp"
#include "mesh.hpp"
#include "renderer.hpp"

#include <opencv2/opencv.hpp>

#include <Eigen/Geometry>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>

static void print_usage(const char *prog)
{
    std::cerr << "Usage: " << prog << "\n"
              << "  --mesh    <path>  Object mesh (.obj or .ply)\n"
              << "  --video   <path>  Input video (e.g. mp4) or single image\n"
              << "  --output  <path>  Output video (mp4)\n"
              << "  [--frames <n>]    Max frames (default 100)\n"
              << "  [--pose <path>]   4x4 pose file (row-major); default: slow orbit\n"
              << "  [--fx --fy --cx --cy] Camera intrinsics (default fx=fy=800,\n"
              << "                    cx/cy = frame center)\n";
}

int main(int argc, char **argv)
{
    std::filesystem::path mesh_path;
    std::filesystem::path video_path;
    std::filesystem::path output_path{"overlay.mp4"};
    std::filesystem::path pose_path; // optional 4x4 pose file (row-major text)
    float fx = 800.f, fy = 800.f, cx = -1.f, cy = -1.f; // cx/cy default: frame center
    int max_frames = 100;

    for (int i = 1; i < argc; ++i) {
        const std::string arg{argv[i]};
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + arg);
            }
            return {argv[++i]};
        };
        if (arg == "--mesh") {
            mesh_path = next();
        }
        else if (arg == "--video") {
            video_path = next();
        }
        else if (arg == "--output") {
            output_path = next();
        }
        else if (arg == "--frames") {
            max_frames = std::stoi(next());
        }
        else if (arg == "--pose") {
            pose_path = next();
        }
        else if (arg == "--fx") {
            fx = std::stof(next());
        }
        else if (arg == "--fy") {
            fy = std::stof(next());
        }
        else if (arg == "--cx") {
            cx = std::stof(next());
        }
        else if (arg == "--cy") {
            cy = std::stof(next());
        }
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }
    if (mesh_path.empty() || video_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        cv::VideoCapture cap(video_path.string());
        if (!cap.isOpened()) {
            throw std::runtime_error("Cannot open video: " + video_path.string());
        }
        const int src_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        const int src_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 0.0) {
            fps = 25.0;
        }

        cv::VideoWriter writer(output_path.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                               fps, {src_w, src_h});
        if (!writer.isOpened()) {
            throw std::runtime_error("Cannot open writer: " + output_path.string());
        }

        foundationpose::Mesh mesh = foundationpose::load_mesh(mesh_path);
        foundationpose::Renderer renderer(src_w, src_h);
        renderer.upload_mesh(mesh);

        // Fake pinhole intrinsics for the video frame.
        if (cx < 0.f) {
            cx = static_cast<float>(src_w) / 2.f;
        }
        if (cy < 0.f) {
            cy = static_cast<float>(src_h) / 2.f;
        }
        foundationpose::Intrinsics K{fx, 0.f, cx, 0.f, fy, cy, 0.f, 0.f, 1.f};

        // Fixed GT-style pose (row-major 4x4 text) or scripted slow orbit.
        Eigen::Matrix4f fixed_pose = Eigen::Matrix4f::Identity();
        bool use_fixed_pose = false;
        if (!pose_path.empty()) {
            std::ifstream ifs(pose_path);
            if (!ifs) {
                throw std::runtime_error("Cannot open pose file: " + pose_path.string());
            }
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    if (!(ifs >> fixed_pose(r, c))) {
                        throw std::runtime_error("Bad pose file: " + pose_path.string());
                    }
                }
            }
            use_fixed_pose = true;
        }

        cv::Mat frame;
        int n = 0;
        while (n < max_frames && cap.read(frame)) {
            Eigen::Matrix4f pose;
            if (use_fixed_pose) {
                pose = fixed_pose;
            }
            else {
                const float angle = static_cast<float>(n) / static_cast<float>(max_frames) *
                                    2.f * std::numbers::pi_v<float>;
                pose = Eigen::Matrix4f::Identity();
                pose.topLeftCorner<3, 3>() =
                    (Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitY()) *
                     Eigen::AngleAxisf(-0.3f, Eigen::Vector3f::UnitX()))
                        .toRotationMatrix();
                pose.topRightCorner<3, 1>() = Eigen::Vector3f{0.f, 0.f, 0.5f};
            }

            std::vector<cv::Mat> rgb_renders;
            std::vector<cv::Mat> xyz_renders;
            renderer.render_batch({pose}, K, rgb_renders, xyz_renders);

            // Renderer outputs RGB; video is BGR. Foreground = valid XYZ depth.
            cv::Mat render_bgr;
            cv::cvtColor(rgb_renders[0], render_bgr, cv::COLOR_RGB2BGR);
            const cv::Mat &xyz = xyz_renders[0];
            for (int v = 0; v < src_h; ++v) {
                for (int u = 0; u < src_w; ++u) {
                    if (xyz.at<cv::Vec3f>(v, u)[2] > 0.001f) {
                        cv::Vec3b &dst = frame.at<cv::Vec3b>(v, u);
                        const cv::Vec3b &src = render_bgr.at<cv::Vec3b>(v, u);
                        for (int c = 0; c < 3; ++c) {
                            dst[c] = static_cast<uint8_t>(0.35f * dst[c] + 0.65f * src[c]);
                        }
                    }
                }
            }
            writer.write(frame);
            ++n;
        }
        std::cout << "Wrote " << n << " frames to " << output_path << "\n";
    }
    catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
