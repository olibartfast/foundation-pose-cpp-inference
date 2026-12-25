#pragma once

#include <Eigen/Core>
#include <array>
#include <string>
#include <vector>

namespace foundationpose {

// Camera intrinsics (row-major: K[0]=fx, K[2]=cx, K[4]=fy, K[5]=cy, K[8]=1)
using Intrinsics = std::array<float, 9>;

struct RendererConfig {
    int input_width{160};
    int input_height{160};
    float crop_ratio{1.2f};
    float zfar{3.0f};
};

struct RefinerConfig : RendererConfig {
    // Pretrained 2023-10-28 RefineNet config.yml values (radians for rot).
    std::array<float, 3> trans_normalizer{0.02f, 0.02f, 0.05f};
    float rot_normalizer{0.3490658503988659f}; // radians, from config.yml
    std::string rot_rep{"axis_angle"};
    bool normalize_xyz{true};
    int iterations{5};
    int inference_batch_size{64}; // chunk independent candidates to bound CPU/GPU memory
};

struct ScorerConfig : RendererConfig {
    // Pretrained 2024-01-11 ScoreNet config.yml uses crop_ratio 1.1.
    ScorerConfig() { crop_ratio = 1.1f; }
    bool normalize_xyz{true};
    int iterations{1}; // scorer is single-pass
};

struct EstimatorConfig {
    RefinerConfig refiner{};
    ScorerConfig scorer{};
    int register_refine_iter{5};
    int track_refine_iter{2};
    int min_n_views{40};                         // icosphere viewpoints
    int inplane_step{60};                        // degrees between in-plane rotations
    std::vector<Eigen::Matrix4f> symmetry_tfs{}; // object symmetry transforms
};

} // namespace foundationpose
