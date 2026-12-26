// overlay_app: AR-style demo / renderer-overlay tool.
// Modes:
//  1) Scripted or fixed-pose overlay over a video/image (`--video`, optional `--pose`)
//  2) Pose-driven sequence overlay (`--rgb-dir`, `--poses-dir`, optional
//     `--depth-dir` for depth-aware occlusion) using textured rendering.

#include <foundationpose/config.hpp>
#include <foundationpose/mesh.hpp>
#include <foundationpose/renderer.hpp>

#include <Eigen/Geometry>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog << "\n"
              << "  --mesh    <path>  Object mesh (.obj or .ply, textures supported)\n"
              << "  --output  <path>  Output video (mp4)\n"
              << "  Input mode A (video): --video <path> [--pose <4x4 file>]\n"
              << "  Input mode B (sequence): --rgb-dir <dir> --poses-dir <dir>\n"
              << "  [--depth-dir <dir>]       Optional depth frames for occlusion\n"
              << "  [--depth-scale <s>]       Raw depth -> metres (default 0.001)\n"
              << "  [--depth-tolerance <m>]   Occlusion tolerance (default 0.02)\n"
              << "  [--cam-k <path>]          Camera K text file (3x3 row-major)\n"
              << "  [--fx --fy --cx --cy]     Camera intrinsics if no cam_k\n"
              << "  [--frames <n>]            Max frames (video default 100; sequence all)\n"
              << "  [--fps <n>]               Output FPS (default 30 sequence / source video)\n"
              << "  [--blend <0..1>]          Render opacity (default 0.65)\n"
              << "  [--mesh-scale <s>]        Scale virtual mesh around object centre (default 1.0)\n"
              << "  [--inset-original]        Draw original camera view inset (bottom-right)\n"
              << "  [--untextured]            Use grey shaded mesh (visualization)\n"
              << "  [--stats]                 Burn timing statistics into the video\n"
              << "  [--label <text>]          Title shown in the statistics panel\n";
}

std::string lower_ext(const fs::path &p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

std::vector<fs::path> sorted_images(const fs::path &dir) {
    if (!fs::exists(dir)) {
        throw std::runtime_error("Missing image directory: " + dir.string());
    }
    std::vector<fs::path> files;
    for (const auto &entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string ext = lower_ext(entry.path());
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::map<std::string, fs::path> images_by_stem(const fs::path &dir) {
    std::map<std::string, fs::path> result;
    if (!fs::exists(dir)) {
        return result;
    }
    for (const auto &path : sorted_images(dir)) {
        result[path.stem().string()] = path;
    }
    return result;
}

bool load_pose_file(const fs::path &path, Eigen::Matrix4f &pose) {
    std::ifstream ifs(path);
    if (!ifs) {
        return false;
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (!(ifs >> pose(r, c))) {
                return false;
            }
        }
    }
    return true;
}

foundationpose::Intrinsics load_intrinsics(const fs::path &cam_k_path, float fx, float fy, float cx, float cy) {
    if (!cam_k_path.empty() && fs::exists(cam_k_path)) {
        std::ifstream ifs(cam_k_path);
        foundationpose::Intrinsics K{};
        for (float &v : K) {
            if (!(ifs >> v)) {
                throw std::runtime_error("Bad camera K file: " + cam_k_path.string());
            }
        }
        return K;
    }
    if (fx != 0.f && fy != 0.f) {
        return foundationpose::Intrinsics{fx, 0.f, cx, 0.f, fy, cy, 0.f, 0.f, 1.f};
    }
    return foundationpose::Intrinsics{800.f, 0.f, -1.f, 0.f, 800.f, -1.f, 0.f, 0.f, 1.f};
}

cv::Mat load_depth_metres(const fs::path &path, double depth_scale) {
    const cv::Mat raw = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (raw.empty()) {
        throw std::runtime_error("Failed to load depth: " + path.string());
    }
    cv::Mat depth;
    if (raw.depth() == CV_16U) {
        raw.convertTo(depth, CV_32F, depth_scale);
    } else if (raw.depth() == CV_32F) {
        depth = raw.clone();
        if (depth_scale != 1.0) {
            depth *= static_cast<float>(depth_scale);
        }
    } else {
        raw.convertTo(depth, CV_32F, depth_scale);
    }
    if (depth.channels() != 1) {
        cv::extractChannel(depth, depth, 0);
    }
    return depth;
}

void draw_original_inset(cv::Mat &frame, const cv::Mat &original) {
    if (frame.empty() || original.empty()) {
        return;
    }
    const int inset_w = std::max(120, static_cast<int>(0.34 * static_cast<double>(frame.cols)));
    const int inset_h = std::max(90, static_cast<int>(inset_w * static_cast<double>(frame.rows) /
                                                     static_cast<double>(frame.cols)));
    const int margin = 10;
    const int x = frame.cols - inset_w - margin;
    const int y = frame.rows - inset_h - margin;
    if (x < 0 || y < 0) {
        return;
    }
    cv::Mat resized;
    cv::resize(original, resized, {inset_w, inset_h});
    resized.copyTo(frame(cv::Rect(x, y, inset_w, inset_h)));
    cv::rectangle(frame, cv::Rect(x - 2, y - 2, inset_w + 4, inset_h + 4), cv::Scalar(0, 0, 255), 3);
    int baseline = 0;
    constexpr double text_scale = 0.55;
    const std::string text = "Original";
    const cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, text_scale, 1, &baseline);
    const int tx = x + inset_w - text_size.width - 8;
    const int ty = y + inset_h - baseline - 6;
    cv::putText(frame, text, {tx, ty}, cv::FONT_HERSHEY_SIMPLEX, text_scale, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(frame, text, {tx, ty}, cv::FONT_HERSHEY_SIMPLEX, text_scale, cv::Scalar(255, 255, 255), 1,
                cv::LINE_AA);
}

void draw_stats_panel(cv::Mat &img, const std::vector<std::string> &lines) {
    if (img.empty() || lines.empty()) {
        return;
    }
    constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
    constexpr double scale = 0.45;
    constexpr int thickness = 1;
    int line_height = 0;
    int max_width = 0;
    for (const auto &line : lines) {
        int baseline = 0;
        const cv::Size sz = cv::getTextSize(line, font, scale, thickness, &baseline);
        max_width = std::max(max_width, sz.width);
        line_height = std::max(line_height, sz.height + baseline);
    }
    constexpr int pad = 8;
    const int x0 = 10;
    const int y0 = 10;
    const cv::Rect box(x0, y0, max_width + 2 * pad, line_height * static_cast<int>(lines.size()) + 2 * pad);
    cv::Mat overlay = img.clone();
    cv::rectangle(overlay, box, cv::Scalar(0, 0, 0), cv::FILLED);
    cv::addWeighted(overlay, 0.55, img, 0.45, 0.0, img);
    int y = y0 + pad + line_height - 4;
    for (const auto &line : lines) {
        cv::putText(img, line, {x0 + pad, y}, font, scale, cv::Scalar(0, 0, 0), thickness + 2, cv::LINE_AA);
        cv::putText(img, line, {x0 + pad, y}, font, scale, cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
        y += line_height;
    }
}

} // namespace

int main(int argc, char **argv) {
    fs::path mesh_path;
    fs::path video_path;
    fs::path rgb_dir;
    fs::path poses_dir;
    fs::path depth_dir;
    fs::path cam_k_path;
    fs::path pose_path;
    fs::path output_path{"overlay.mp4"};
    float fx = 800.f;
    float fy = 800.f;
    float cx = -1.f;
    float cy = -1.f;
    int max_frames = 0; // 0 = all sequence frames; video mode defaults to 100
    double fps = 0.0;
    double depth_scale = 0.001;
    float depth_tol = 0.02f;
    float blend = 0.65f;
    float mesh_scale = 1.0f;
    bool untextured = false;
    bool show_stats = false;
    bool inset_original = false;
    std::string label;

    try {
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
            } else if (arg == "--video") {
                video_path = next();
            } else if (arg == "--rgb-dir") {
                rgb_dir = next();
            } else if (arg == "--poses-dir") {
                poses_dir = next();
            } else if (arg == "--depth-dir") {
                depth_dir = next();
            } else if (arg == "--cam-k") {
                cam_k_path = next();
            } else if (arg == "--output") {
                output_path = next();
            } else if (arg == "--frames") {
                max_frames = std::stoi(next());
            } else if (arg == "--fps") {
                fps = std::stod(next());
            } else if (arg == "--depth-scale") {
                depth_scale = std::stod(next());
            } else if (arg == "--depth-tolerance") {
                depth_tol = std::stof(next());
            } else if (arg == "--blend") {
                blend = std::stof(next());
            } else if (arg == "--mesh-scale") {
                mesh_scale = std::stof(next());
            } else if (arg == "--inset-original") {
                inset_original = true;
            } else if (arg == "--untextured") {
                untextured = true;
            } else if (arg == "--stats") {
                show_stats = true;
            } else if (arg == "--label") {
                label = next();
            } else if (arg == "--pose") {
                pose_path = next();
            } else if (arg == "--fx") {
                fx = std::stof(next());
            } else if (arg == "--fy") {
                fy = std::stof(next());
            } else if (arg == "--cx") {
                cx = std::stof(next());
            } else if (arg == "--cy") {
                cy = std::stof(next());
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }
        if (mesh_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }
        const bool sequence_mode = !rgb_dir.empty();
        if (sequence_mode && poses_dir.empty()) {
            throw std::runtime_error("--rgb-dir requires --poses-dir");
        }
        if (!sequence_mode && video_path.empty()) {
            print_usage(argv[0]);
            return 1;
        }
        blend = std::clamp(blend, 0.f, 1.f);
        if (show_stats && label.empty()) {
            label = sequence_mode ? rgb_dir.parent_path().filename().string() : video_path.stem().string();
        }

        foundationpose::Mesh mesh = foundationpose::load_mesh(mesh_path);
        if (mesh_scale != 1.0f) {
            for (auto &v : mesh.vertices) {
                v *= mesh_scale;
            }
        }
        // load_mesh shifts vertices by -mesh.center; pose files are expressed in
        // the original mesh frame, so convert file/native poses for rendering.
        Eigen::Matrix4f to_centered = Eigen::Matrix4f::Identity();
        to_centered.topRightCorner<3, 1>() = mesh.center;
        foundationpose::Intrinsics K = load_intrinsics(cam_k_path, fx, fy, cx, cy);

        std::vector<cv::Mat> rgb_pool;
        std::vector<fs::path> rgb_paths;
        std::vector<Eigen::Matrix4f> frame_poses;
        std::vector<fs::path> depth_paths;
        int src_w = 0;
        int src_h = 0;

        if (sequence_mode) {
            rgb_paths = sorted_images(rgb_dir);
            if (rgb_paths.empty()) {
                throw std::runtime_error("No frames in " + rgb_dir.string());
            }
            if (max_frames > 0 && static_cast<size_t>(max_frames) < rgb_paths.size()) {
                rgb_paths.resize(static_cast<size_t>(max_frames));
            }
            const auto depth_by_stem = images_by_stem(depth_dir);
            for (const auto &p : rgb_paths) {
                Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
                const fs::path pose_file = poses_dir / (p.stem().string() + ".txt");
                if (!load_pose_file(pose_file, pose)) {
                    throw std::runtime_error("Missing/invalid pose file: " + pose_file.string());
                }
                frame_poses.push_back(pose);
                if (!depth_dir.empty()) {
                    const auto it = depth_by_stem.find(p.stem().string());
                    if (it == depth_by_stem.end()) {
                        throw std::runtime_error("Missing depth for frame " + p.stem().string());
                    }
                    depth_paths.push_back(it->second);
                }
            }
            const cv::Mat first = cv::imread(rgb_paths[0].string(), cv::IMREAD_COLOR);
            if (first.empty()) {
                throw std::runtime_error("Failed to load RGB: " + rgb_paths[0].string());
            }
            src_w = first.cols;
            src_h = first.rows;
            if (fps <= 0.0) {
                fps = 30.0;
            }
        } else {
            cv::VideoCapture cap(video_path.string());
            if (!cap.isOpened()) {
                throw std::runtime_error("Cannot open video: " + video_path.string());
            }
            src_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            src_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
            const double src_fps = cap.get(cv::CAP_PROP_FPS);
            if (fps <= 0.0) {
                fps = (src_fps > 0.0) ? src_fps : 25.0;
            }
            int n = 0;
            const int video_limit = max_frames > 0 ? max_frames : 100;
            cv::Mat frame;
            while (n < video_limit && cap.read(frame)) {
                rgb_pool.push_back(frame.clone());
                ++n;
            }
            if (rgb_pool.empty()) {
                throw std::runtime_error("No frames decoded from " + video_path.string());
            }
        }

        if (K[2] < 0.f) {
            K[2] = static_cast<float>(src_w) / 2.f;
        }
        if (K[5] < 0.f) {
            K[5] = static_cast<float>(src_h) / 2.f;
        }

        foundationpose::Renderer renderer(src_w, src_h);
        renderer.upload_mesh(mesh, !untextured);

        cv::VideoWriter writer(output_path.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, {src_w, src_h});
        if (!writer.isOpened()) {
            throw std::runtime_error("Cannot open writer: " + output_path.string());
        }

        const size_t n_frames = sequence_mode ? rgb_paths.size() : rgb_pool.size();
        double render_ms_total = 0.0;
        for (size_t n = 0; n < n_frames; ++n) {
            const auto frame_t0 = std::chrono::steady_clock::now();
            cv::Mat frame = sequence_mode ? cv::imread(rgb_paths[n].string(), cv::IMREAD_COLOR) : rgb_pool[n].clone();
            if (frame.empty()) {
                throw std::runtime_error("Empty RGB frame at index " + std::to_string(n));
            }
            cv::Mat original_frame;
            if (inset_original) {
                original_frame = frame.clone();
            }

            Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
            bool pose_from_file = false;
            if (sequence_mode) {
                pose = frame_poses[n];
                pose_from_file = true;
            } else if (!pose_path.empty()) {
                if (!load_pose_file(pose_path, pose)) {
                    throw std::runtime_error("Cannot open/parse pose file: " + pose_path.string());
                }
                pose_from_file = true;
            } else {
                const float angle = static_cast<float>(n) / static_cast<float>(std::max<size_t>(1, n_frames)) * 2.f *
                                    std::numbers::pi_v<float>;
                pose.topLeftCorner<3, 3>() = (Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitY()) *
                                              Eigen::AngleAxisf(-0.3f, Eigen::Vector3f::UnitX()))
                                                 .toRotationMatrix();
                pose.topRightCorner<3, 1>() = Eigen::Vector3f{0.f, 0.f, 0.5f};
            }
            const Eigen::Matrix4f render_pose = pose_from_file ? pose * to_centered : pose;

            std::vector<cv::Mat> rgb_renders;
            std::vector<cv::Mat> xyz_renders;
            renderer.render_batch({render_pose}, K, rgb_renders, xyz_renders);
            cv::Mat render_bgr;
            cv::cvtColor(rgb_renders[0], render_bgr, cv::COLOR_RGB2BGR);
            const cv::Mat &xyz = xyz_renders[0];

            cv::Mat obs_depth;
            if (sequence_mode && !depth_dir.empty()) {
                obs_depth = load_depth_metres(depth_paths[n], depth_scale);
            }

            for (int v = 0; v < src_h; ++v) {
                cv::Vec3b *dst_row = frame.ptr<cv::Vec3b>(v);
                const cv::Vec3b *src_row = render_bgr.ptr<cv::Vec3b>(v);
                const cv::Vec3f *xyz_row = xyz.ptr<cv::Vec3f>(v);
                const float *depth_row = obs_depth.empty() ? nullptr : obs_depth.ptr<float>(v);
                for (int u = 0; u < src_w; ++u) {
                    const float rz = xyz_row[u][2];
                    if (rz <= 0.001f) {
                        continue;
                    }
                    if (depth_row != nullptr && depth_row[u] > 0.001f && rz > depth_row[u] + depth_tol) {
                        continue; // occluded by observed scene depth
                    }
                    for (int c = 0; c < 3; ++c) {
                        dst_row[u][c] = static_cast<uint8_t>((1.f - blend) * dst_row[u][c] + blend * src_row[u][c]);
                    }
                }
            }
            const auto frame_t1 = std::chrono::steady_clock::now();
            const double frame_ms = std::chrono::duration<double, std::milli>(frame_t1 - frame_t0).count();
            render_ms_total += frame_ms;
            if (inset_original) {
                draw_original_inset(frame, original_frame);
            }
            if (show_stats) {
                std::vector<std::string> lines;
                if (!label.empty()) {
                    lines.push_back(label);
                }
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(1) << "Frame " << (n + 1) << "/" << n_frames << " ("
                    << (100.0 * static_cast<double>(n + 1) / static_cast<double>(n_frames)) << "%)";
                lines.push_back(oss.str());
                oss.str("");
                oss.clear();
                const double avg_ms = render_ms_total / static_cast<double>(n + 1);
                oss << std::fixed << std::setprecision(1) << "Render " << frame_ms << " ms | Avg " << avg_ms << " ms ("
                    << (1000.0 / avg_ms) << " FPS)";
                lines.push_back(oss.str());
                oss.str("");
                oss.clear();
                oss << "Pose t [" << std::fixed << std::setprecision(3) << pose(0, 3) << ", " << pose(1, 3) << ", "
                    << pose(2, 3) << "] m";
                lines.push_back(oss.str());
                draw_stats_panel(frame, lines);
            }
            writer.write(frame);
        }
        writer.release();
        std::cout << "Wrote " << n_frames << " frames to " << output_path.string() << "\n";
    } catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
