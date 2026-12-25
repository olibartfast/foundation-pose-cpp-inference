#pragma once

#include <foundationpose/config.hpp>

#include <filesystem>

namespace foundationpose {

/**
 * Apply supported top-level keys from a FoundationPose checkpoint config.yml
 * (trans_normalizer, rot_normalizer, input_resize, crop_ratio, normalize_xyz,
 * trans_rep, rot_rep, use_normal, zfar). Returns false if the file is absent.
 * Throws on malformed values or unsupported representations.
 */
bool load_refiner_config_file(const std::filesystem::path &path, RefinerConfig &cfg);

/** Scorer counterpart (input_resize, crop_ratio, normalize_xyz, use_normal, zfar). */
bool load_scorer_config_file(const std::filesystem::path &path, ScorerConfig &cfg);

} // namespace foundationpose
