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
    std::array<float, 3> trans_normalizer{0.02f, 0.02f, 0.02f}; // per-axis, from config.yml
    float rot_normalizer{20.0f};                                // degrees, from config.yml
    std::string rot_rep{"axis_angle"};
    bool normalize_xyz{false};
    int iterations{5};
};

struct ScorerConfig : RendererConfig {
    bool normalize_xyz{false};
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
