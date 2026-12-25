#include <foundationpose/config_io.hpp>
#include <foundationpose/foundation_pose_estimator.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <string>

static void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog << "\n"
              << "  --mesh       <path>   Object mesh (.obj or .ply)\n"
              << "  --refiner    <path>   RefineNet ONNX model\n"
              << "  --scorer     <path>   ScoreNet ONNX model\n"
              << "  --rgb        <path>   RGB image (BGR, 8-bit)\n"
              << "  --depth      <path>   Depth image (16-bit PNG, millimetres)\n"
              << "  --mask       <path>   Object mask (8-bit, >0 = object)\n"
              << "  --fx --fy --cx --cy   Camera intrinsics\n"
              << "  [--output    <path>]  Output pose text file (default: pose.txt)\n"
              << "  [--refiner-config <p>] Optional checkpoint config.yml for refiner\n"
              << "  [--scorer-config <p>]  Optional checkpoint config.yml for scorer\n"
              << "  [--views <n>]         Icosphere viewpoints (default 40)\n"
              << "  [--inplane <deg>]     In-plane step degrees (default 60)\n"
              << "  [--reg-iters <n>]     Register refine iterations (default 5)\n"
              << "  [--batch-size <n>]    Refiner inference chunk size (default 64)\n";
}

int main(int argc, char **argv) {
    std::filesystem::path mesh_path;
    std::filesystem::path refiner_path;
    std::filesystem::path scorer_path;
    std::filesystem::path rgb_path;
    std::filesystem::path depth_path;
    std::filesystem::path mask_path;
    std::filesystem::path output_path{"pose.txt"};
    std::filesystem::path refiner_config_path;
    std::filesystem::path scorer_config_path;
    float fx = 0.f;
    float fy = 0.f;
    float cx = 0.f;
    float cy = 0.f;
    int min_n_views = 40;
    int inplane_step = 60;
    int reg_iters = 5;
    int refiner_batch_size = 64;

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
        } else if (arg == "--rgb") {
            rgb_path = next();
        } else if (arg == "--depth") {
            depth_path = next();
        } else if (arg == "--mask") {
            mask_path = next();
        } else if (arg == "--output") {
            output_path = next();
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
        } else if (arg == "--batch-size") {
            refiner_batch_size = std::stoi(next());
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (mesh_path.empty() || refiner_path.empty() || scorer_path.empty() || rgb_path.empty() || depth_path.empty() ||
        mask_path.empty() || fx == 0.f || fy == 0.f) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        // Load images
        cv::Mat rgb = cv::imread(rgb_path.string(), cv::IMREAD_COLOR);
        if (rgb.empty()) {
            throw std::runtime_error("Failed to load RGB: " + rgb_path.string());
        }

        // Depth: 16-bit PNG in millimetres → float32 metres
        cv::Mat depth_raw = cv::imread(depth_path.string(), cv::IMREAD_ANYDEPTH);
        if (depth_raw.empty()) {
            throw std::runtime_error("Failed to load depth: " + depth_path.string());
        }
        cv::Mat depth;
        depth_raw.convertTo(depth, CV_32F, 1.0 / 1000.0);

        cv::Mat mask = cv::imread(mask_path.string(), cv::IMREAD_GRAYSCALE);
        if (mask.empty()) {
            throw std::runtime_error("Failed to load mask: " + mask_path.string());
        }

        // Camera intrinsics
        foundationpose::Intrinsics K{fx, 0.f, cx, 0.f, fy, cy, 0.f, 0.f, 1.f};

        // Build estimator
        foundationpose::EstimatorConfig cfg;
        cfg.min_n_views = min_n_views;
        cfg.inplane_step = inplane_step;
        cfg.register_refine_iter = reg_iters;
        cfg.refiner.inference_batch_size = refiner_batch_size;
        foundationpose::load_refiner_config_file(refiner_config_path, cfg.refiner);
        foundationpose::load_scorer_config_file(scorer_config_path, cfg.scorer);
        foundationpose::FoundationPoseEstimator estimator(refiner_path, scorer_path, mesh_path, cfg);

        // Run registration
        std::cout << "Running pose registration...\n";
        const Eigen::Matrix4f pose = estimator.register_pose(rgb, depth, mask, K);

        std::cout << "Pose (object-in-camera):\n" << pose << "\n";

        // Save pose
        std::ofstream ofs(output_path);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                ofs << pose(r, c);
                if (c < 3) {
                    ofs << " ";
                }
            }
            ofs << "\n";
        }
        std::cout << "Pose saved to " << output_path << "\n";
    } catch (const std::exception &ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
