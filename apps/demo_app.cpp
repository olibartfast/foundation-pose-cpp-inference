// demo_app: C++ equivalent of upstream FoundationPose `run_demo.py`.
// Reads an RGB-D sequence (demo_data/mustard0-style layout), registers on the
// first frame with a mask, tracks every subsequent frame, writes per-frame
// poses, and renders a 3D-bounding-box + XYZ-axes overlay video.

#include <foundationpose/config_io.hpp>
#include <foundationpose/foundation_pose_estimator.hpp>
#include <foundationpose/mesh.hpp>
#include <foundationpose/renderer.hpp>

#include <Eigen/LU>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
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
              << "  --mesh <path>          Object mesh (.obj/.ply, textures supported)\n"
              << "  --refiner <path>       RefineNet ONNX model\n"
              << "  --scorer <path>        ScoreNet ONNX model\n"
              << "  --scene <dir>          Scene dir with rgb/, depth/, masks/, cam_K.txt\n"
              << "  [--output-dir <dir>]   Output dir (default: debug)\n"
              << "  [--video <path>]       Overlay MP4 (default: <output-dir>/track_vis.mp4)\n"
              << "  [--no-video]           Skip overlay video\n"
              << "  [--save-frames]        Also write track_vis/<id>.png per frame\n"
              << "  [--max-frames <n>]     Maximum frames (default: all)\n"
              << "  [--fps <n>]            Output video FPS (default 30)\n"
              << "  [--depth-scale <s>]    Raw depth -> metres (default 0.001 for mm PNG)\n"
              << "  [--zfar <m>]           Drop depth >= zfar; 0 = no limit (default 0)\n"
              << "  [--cam-k <path>]       Camera K text file (default: <scene>/cam_K.txt)\n"
              << "  [--fx --fy --cx --cy]  Camera intrinsics fallback if no cam_K file\n"
              << "  [--refiner-config <p>] Optional checkpoint config.yml for refiner\n"
              << "  [--scorer-config <p>]  Optional checkpoint config.yml for scorer\n"
              << "  [--views <n>]          Icosphere viewpoints (default 40)\n"
              << "  [--inplane <deg>]      In-plane step degrees (default 60)\n"
              << "  [--reg-iters <n>]      Register refine iterations (default 5)\n"
              << "  [--track-iters <n>]    Track refine iterations (default 2)\n"
              << "  [--batch-size <n>]     Refiner inference chunk size (default 64)\n"
              << "  [--stats]              Burn timing/accuracy statistics into the video\n"
              << "  [--label <text>]       Title shown in the statistics panel\n"
              << "  [--gt-poses <dir>]    Optional GT poses dir (default: <scene>/gt_poses)\n"
              << "  [--dual-view]          Side-by-side video: camera overlay | rendered mesh\n";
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

foundationpose::Intrinsics load_intrinsics(const fs::path &cam_k_path, float fx, float fy, float cx, float cy) {
    if (!cam_k_path.empty() && fs::exists(cam_k_path)) {
        std::ifstream ifs(cam_k_path);
        if (!ifs) {
            throw std::runtime_error("Cannot open camera K: " + cam_k_path.string());
        }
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
    throw std::runtime_error("Missing cam_K.txt and no --fx/--fy fallback provided");
}

cv::Mat load_depth_metres(const fs::path &path, double depth_scale, float zfar) {
    const cv::Mat raw = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (raw.empty()) {
        throw std::runtime_error("Failed to load depth: " + path.string());
    }
    cv::Mat depth;
    if (raw.depth() == CV_16U) {
        raw.convertTo(depth, CV_32F, static_cast<double>(depth_scale));
    } else if (raw.depth() == CV_32F) {
        depth = raw.clone();
        if (depth_scale != 1.0) {
            depth *= static_cast<float>(depth_scale);
        }
    } else {
        raw.convertTo(depth, CV_32F, static_cast<double>(depth_scale));
    }
    if (depth.channels() != 1) {
        cv::extractChannel(depth, depth, 0);
    }
    if (zfar > 0.f) {
        for (int v = 0; v < depth.rows; ++v) {
            float *row = depth.ptr<float>(v);
            for (int u = 0; u < depth.cols; ++u) {
                if (row[u] < 0.001f || row[u] >= zfar) {
                    row[u] = 0.f;
                }
            }
        }
    }
    return depth;
}

bool project_point(const Eigen::Matrix4f &pose, const foundationpose::Intrinsics &K, const Eigen::Vector3f &p,
                   cv::Point2f &out) {
    const Eigen::Vector3f pc = pose.topLeftCorner<3, 3>() * p + pose.topRightCorner<3, 1>();
    if (pc.z() <= 0.001f) {
        return false;
    }
    out = {K[0] * pc.x() / pc.z() + K[2], K[4] * pc.y() / pc.z() + K[5]};
    return true;
}

void draw_line3d(cv::Mat &img, const Eigen::Matrix4f &pose, const foundationpose::Intrinsics &K,
                 const Eigen::Vector3f &a, const Eigen::Vector3f &b, const cv::Scalar &color, int thickness) {
    cv::Point2f pa;
    cv::Point2f pb;
    if (project_point(pose, K, a, pa) && project_point(pose, K, b, pb)) {
        cv::line(img, pa, pb, color, thickness, cv::LINE_AA);
    }
}

void draw_bbox_and_axes(cv::Mat &frame, const foundationpose::Mesh &mesh, const Eigen::Matrix4f &pose,
                        const foundationpose::Intrinsics &K) {
    const Eigen::Vector3f &bmin = mesh.bbox_min;
    const Eigen::Vector3f &bmax = mesh.bbox_max;
    const Eigen::Vector3f corners[8] = {
        {bmin.x(), bmin.y(), bmin.z()}, {bmax.x(), bmin.y(), bmin.z()}, {bmin.x(), bmax.y(), bmin.z()},
        {bmax.x(), bmax.y(), bmin.z()}, {bmin.x(), bmin.y(), bmax.z()}, {bmax.x(), bmin.y(), bmax.z()},
        {bmin.x(), bmax.y(), bmax.z()}, {bmax.x(), bmax.y(), bmax.z()},
    };
    static constexpr int edges[12][2] = {
        {0, 1}, {0, 2}, {1, 3}, {2, 3}, {4, 5}, {4, 6}, {5, 7}, {6, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };
    for (const auto &e : edges) {
        draw_line3d(frame, pose, K, corners[e[0]], corners[e[1]], {0, 255, 0}, 2);
    }

    // Axes originate at the object centre (original mesh bbox midpoint).
    const Eigen::Vector3f center_cam = pose.topLeftCorner<3, 3>() * mesh.center + pose.topRightCorner<3, 1>();
    const float scale = 0.1f;
    const Eigen::Matrix3f R = pose.topLeftCorner<3, 3>();
    const Eigen::Vector3f axes[3] = {
        center_cam + R.col(0) * scale,
        center_cam + R.col(1) * scale,
        center_cam + R.col(2) * scale,
    };
    const cv::Scalar colors[3] = {{0, 0, 255}, {0, 255, 0}, {255, 0, 0}};
    cv::Point2f origin;
    if (project_point(Eigen::Matrix4f::Identity(), K, center_cam, origin)) {
        for (int i = 0; i < 3; ++i) {
            cv::Point2f tip;
            if (project_point(Eigen::Matrix4f::Identity(), K, axes[i], tip)) {
                cv::arrowedLine(frame, origin, tip, colors[i], 2, cv::LINE_AA);
            }
        }
    }
}

void write_pose(const fs::path &path, const Eigen::Matrix4f &pose) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("Cannot write pose: " + path.string());
    }
    ofs << std::setprecision(9);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (c > 0) {
                ofs << ' ';
            }
            ofs << pose(r, c);
        }
        ofs << '\n';
    }
}

bool load_pose_matrix(const fs::path &path, Eigen::Matrix4f &pose) {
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
    fs::path refiner_path;
    fs::path scorer_path;
    fs::path scene_dir;
    fs::path output_dir{"debug"};
    fs::path video_path;
    fs::path cam_k_path;
    fs::path refiner_config_path;
    fs::path scorer_config_path;
    fs::path gt_poses_dir;
    std::string label;
    bool write_video = true;
    bool save_frames = false;
    bool show_stats = false;
    bool dual_view = false;
    int max_frames = 0;
    double fps = 30.0;
    double depth_scale = 0.001;
    float zfar = 0.f;
    float fx = 0.f;
    float fy = 0.f;
    float cx = 0.f;
    float cy = 0.f;
    int min_n_views = 40;
    int inplane_step = 60;
    int reg_iters = 5;
    int track_iters = 2;
    int refiner_batch_size = 64;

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
            } else if (arg == "--refiner") {
                refiner_path = next();
            } else if (arg == "--scorer") {
                scorer_path = next();
            } else if (arg == "--scene") {
                scene_dir = next();
            } else if (arg == "--output-dir") {
                output_dir = next();
            } else if (arg == "--video") {
                video_path = next();
            } else if (arg == "--no-video") {
                write_video = false;
            } else if (arg == "--save-frames") {
                save_frames = true;
            } else if (arg == "--max-frames") {
                max_frames = std::stoi(next());
            } else if (arg == "--fps") {
                fps = std::stod(next());
            } else if (arg == "--depth-scale") {
                depth_scale = std::stod(next());
            } else if (arg == "--zfar") {
                zfar = std::stof(next());
            } else if (arg == "--cam-k") {
                cam_k_path = next();
            } else if (arg == "--refiner-config") {
                refiner_config_path = next();
            } else if (arg == "--scorer-config") {
                scorer_config_path = next();
            } else if (arg == "--fx") {
                fx = std::stof(next());
            } else if (arg == "--fy") {
                fy = std::stof(next());
            } else if (arg == "--cx") {
                cx = std::stof(next());
            } else if (arg == "--cy") {
                cy = std::stof(next());
            } else if (arg == "--views") {
                min_n_views = std::stoi(next());
            } else if (arg == "--inplane") {
                inplane_step = std::stoi(next());
            } else if (arg == "--reg-iters") {
                reg_iters = std::stoi(next());
            } else if (arg == "--track-iters") {
                track_iters = std::stoi(next());
            } else if (arg == "--batch-size") {
                refiner_batch_size = std::stoi(next());
            } else if (arg == "--stats") {
                show_stats = true;
            } else if (arg == "--label") {
                label = next();
            } else if (arg == "--gt-poses") {
                gt_poses_dir = next();
            } else if (arg == "--dual-view") {
                dual_view = true;
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }
        if (mesh_path.empty() || refiner_path.empty() || scorer_path.empty() || scene_dir.empty()) {
            print_usage(argv[0]);
            return 1;
        }

        const auto rgb_files = sorted_images(scene_dir / "rgb");
        if (rgb_files.empty()) {
            throw std::runtime_error("No RGB frames in " + (scene_dir / "rgb").string());
        }
        const auto depth_by_stem = images_by_stem(scene_dir / "depth");
        auto mask_by_stem = images_by_stem(scene_dir / "masks");
        if (mask_by_stem.empty()) {
            mask_by_stem = images_by_stem(scene_dir / "mask");
        }
        if (cam_k_path.empty()) {
            cam_k_path = scene_dir / "cam_K.txt";
        }
        if (gt_poses_dir.empty() && fs::exists(scene_dir / "gt_poses")) {
            gt_poses_dir = scene_dir / "gt_poses";
        }
        if (show_stats && label.empty()) {
            label = scene_dir.filename().string();
        }
        const foundationpose::Intrinsics K = load_intrinsics(cam_k_path, fx, fy, cx, cy);

        fs::create_directories(output_dir / "ob_in_cam");
        if (save_frames) {
            fs::create_directories(output_dir / "track_vis");
        }
        if (write_video && video_path.empty()) {
            video_path = output_dir / "track_vis.mp4";
        }
        if (write_video && !video_path.parent_path().empty()) {
            fs::create_directories(video_path.parent_path());
        }

        const foundationpose::Mesh mesh_for_viz = foundationpose::load_mesh(mesh_path);
        foundationpose::EstimatorConfig cfg;
        cfg.min_n_views = min_n_views;
        cfg.inplane_step = inplane_step;
        cfg.register_refine_iter = reg_iters;
        cfg.track_refine_iter = track_iters;
        cfg.refiner.inference_batch_size = refiner_batch_size;
        foundationpose::load_refiner_config_file(refiner_config_path, cfg.refiner);
        foundationpose::load_scorer_config_file(scorer_config_path, cfg.scorer);
        foundationpose::FoundationPoseEstimator estimator(refiner_path, scorer_path, mesh_path, cfg);

        const size_t total =
            max_frames > 0 ? std::min(rgb_files.size(), static_cast<size_t>(max_frames)) : rgb_files.size();
        std::unique_ptr<foundationpose::Renderer> view_renderer;
        cv::VideoWriter writer;
        bool writer_open = false;
        double track_ms_total = 0.0;
        double register_ms = 0.0;
        int track_count = 0;

        for (size_t i = 0; i < total; ++i) {
            const fs::path &rgb_path = rgb_files[i];
            const std::string id = rgb_path.stem().string();
            const cv::Mat rgb = cv::imread(rgb_path.string(), cv::IMREAD_COLOR);
            if (rgb.empty()) {
                throw std::runtime_error("Failed to load RGB: " + rgb_path.string());
            }
            const auto depth_it = depth_by_stem.find(id);
            if (depth_it == depth_by_stem.end()) {
                throw std::runtime_error("Missing depth for frame " + id);
            }
            const cv::Mat depth = load_depth_metres(depth_it->second, depth_scale, zfar);

            Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
            double frame_track_ms = 0.0;
            if (i == 0) {
                const auto mask_it = mask_by_stem.find(id);
                if (mask_it == mask_by_stem.end()) {
                    throw std::runtime_error("Missing first-frame mask for " + id + " in masks/");
                }
                const cv::Mat mask = cv::imread(mask_it->second.string(), cv::IMREAD_GRAYSCALE);
                if (mask.empty()) {
                    throw std::runtime_error("Failed to load mask: " + mask_it->second.string());
                }
                const auto t0 = std::chrono::steady_clock::now();
                pose = estimator.register_pose(rgb, depth, mask, K);
                const auto t1 = std::chrono::steady_clock::now();
                register_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::cout << "registered frame " << id << " in " << register_ms << " ms\n";
            } else {
                const auto t0 = std::chrono::steady_clock::now();
                pose = estimator.track(rgb, depth, K);
                const auto t1 = std::chrono::steady_clock::now();
                frame_track_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                track_ms_total += frame_track_ms;
                ++track_count;
            }

            const fs::path pose_path = output_dir / "ob_in_cam" / (id + ".txt");
            write_pose(pose_path, pose);

            if (write_video || save_frames) {
                cv::Mat vis = rgb.clone();
                draw_bbox_and_axes(vis, mesh_for_viz, pose, K);
                if (show_stats) {
                    std::vector<std::string> lines;
                    if (!label.empty()) {
                        lines.push_back(label);
                    }
                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(1) << "Frame " << (i + 1) << "/" << total << " ("
                        << (100.0 * static_cast<double>(i + 1) / static_cast<double>(total)) << "%)";
                    lines.push_back(oss.str());
                    oss.str("");
                    oss.clear();
                    oss << std::fixed << std::setprecision(1);
                    if (i == 0) {
                        oss << "Register " << register_ms << " ms";
                    } else {
                        oss << "Track " << frame_track_ms << " ms (" << (1000.0 / frame_track_ms) << " FPS)";
                    }
                    if (track_count > 0) {
                        const double avg_ms = track_ms_total / static_cast<double>(track_count);
                        oss << " | Avg " << avg_ms << " ms (" << (1000.0 / avg_ms) << " FPS)";
                    }
                    lines.push_back(oss.str());

                    Eigen::Matrix4f gt_pose = Eigen::Matrix4f::Identity();
                    if (!gt_poses_dir.empty() && load_pose_matrix(gt_poses_dir / (id + ".txt"), gt_pose)) {
                        const double trans_cm =
                            static_cast<double>((pose.topRightCorner<3, 1>() - gt_pose.topRightCorner<3, 1>()).norm()) *
                            100.0;
                        const Eigen::Matrix3f r_delta = pose.topLeftCorner<3, 3>() * gt_pose.topLeftCorner<3, 3>().transpose();
                        const double cos_angle = std::clamp((static_cast<double>(r_delta.trace()) - 1.0) / 2.0, -1.0, 1.0);
                        const double rot_deg = std::acos(cos_angle) * 180.0 / std::numbers::pi;
                        oss.str("");
                        oss.clear();
                        oss << "GT err " << std::fixed << std::setprecision(2) << trans_cm << " cm / " << rot_deg
                            << " deg";
                        lines.push_back(oss.str());
                    }
                    oss.str("");
                    oss.clear();
                    oss << "Pose t [" << std::fixed << std::setprecision(3) << pose(0, 3) << ", " << pose(1, 3)
                        << ", " << pose(2, 3) << "] m";
                    lines.push_back(oss.str());
                    draw_stats_panel(vis, lines);
                }
                if (dual_view) {
                    if (!view_renderer) {
                        view_renderer = std::make_unique<foundationpose::Renderer>(rgb.cols, rgb.rows);
                        view_renderer->upload_mesh(mesh_for_viz, true);
                    }
                    Eigen::Matrix4f to_centered = Eigen::Matrix4f::Identity();
                    to_centered.topRightCorner<3, 1>() = mesh_for_viz.center;
                    const Eigen::Matrix4f pose_centered = pose * to_centered;
                    std::vector<cv::Mat> rgb_renders;
                    std::vector<cv::Mat> xyz_renders;
                    view_renderer->render_batch({pose_centered}, K, rgb_renders, xyz_renders);
                    cv::Mat rendered_bgr;
                    cv::cvtColor(rgb_renders[0], rendered_bgr, cv::COLOR_RGB2BGR);
                    cv::Mat right = cv::Mat::zeros(rgb.rows, rgb.cols, CV_8UC3);
                    rendered_bgr.copyTo(right);
                    cv::Mat combined;
                    cv::hconcat(vis, right, combined);
                    vis = combined;
                }
                if (save_frames) {
                    cv::imwrite((output_dir / "track_vis" / (id + ".png")).string(), vis);
                }
                if (write_video) {
                    if (!writer_open) {
                        writer.open(video_path.string(), cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
                                    {vis.cols, vis.rows});
                        if (!writer.isOpened()) {
                            throw std::runtime_error("Cannot open video writer: " + video_path.string());
                        }
                        writer_open = true;
                    }
                    writer.write(vis);
                }
            }
            if (i == 0 || (i + 1) % 25 == 0 || i + 1 == total) {
                std::cout << "frame " << (i + 1) << "/" << total << " id=" << id << "\n";
            }
        }
        if (writer_open) {
            writer.release();
            std::cout << "Wrote video: " << video_path.string() << "\n";
        }
        if (track_count > 0) {
            std::cout << std::fixed << std::setprecision(1) << "register_ms=" << register_ms
                      << " track_ms_avg=" << track_ms_total / track_count
                      << " track_fps=" << 1000.0 / (track_ms_total / track_count) << "\n";
        }
        std::cout << "Poses written to " << (output_dir / "ob_in_cam").string() << "\n";
    } catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
