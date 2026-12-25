#include <foundationpose/config_io.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace foundationpose {

namespace {

std::string trim(const std::string &s) {
    size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) {
        ++begin;
    }
    size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(begin, end - begin);
}

std::string unquote(std::string s) {
    s = trim(s);
    if (s.size() >= 2 && ((s.front() == '\'' && s.back() == '\'') || (s.front() == '"' && s.back() == '"'))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::map<std::string, std::string> parse_flat_yaml(const std::filesystem::path &path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open config file: " + path.string());
    }
    std::map<std::string, std::string> values;
    std::string last_key;
    std::string line;
    while (std::getline(ifs, line)) {
        const auto hash = line.find('#');
        if (hash != std::string::npos) {
            line = line.substr(0, hash);
        }
        const std::string trimmed = trim(line);
        if (trimmed.empty()) {
            continue;
        }
        if (trimmed.rfind("- ", 0) == 0) {
            // Block sequence item belonging to the preceding empty-valued key
            // (OmegaConf emits e.g. input_resize:\n- 160\n- 160).
            if (!last_key.empty()) {
                const std::string item = trim(trimmed.substr(2));
                if (!values[last_key].empty()) {
                    values[last_key] += ", ";
                }
                values[last_key] += item;
            }
            continue;
        }
        if (line.front() == ' ' || line.front() == '\t') {
            continue; // nested mapping not used by supported top-level keys
        }
        const auto colon = trimmed.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key = trim(trimmed.substr(0, colon));
        const std::string value = trim(trimmed.substr(colon + 1));
        if (key.empty()) {
            continue;
        }
        if (value.empty()) {
            values[key] = "";
            last_key = key;
        } else {
            values[key] = value;
            last_key.clear();
        }
    }
    return values;
}

float parse_float(const std::string &raw, const std::string &key) {
    std::string s = unquote(raw);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "inf" || s == "+inf" || s == ".inf" || s == "infinity" || s == "+infinity") {
        return std::numeric_limits<float>::infinity();
    }
    try {
        size_t used = 0;
        const float value = std::stof(s, &used);
        if (used == 0) {
            throw std::invalid_argument("empty");
        }
        return value;
    } catch (const std::exception &) {
        throw std::runtime_error("Bad float for config key '" + key + "': " + raw);
    }
}

bool parse_bool(const std::string &raw, const std::string &key) {
    std::string s = unquote(raw);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "true" || s == "yes" || s == "1") {
        return true;
    }
    if (s == "false" || s == "no" || s == "0") {
        return false;
    }
    throw std::runtime_error("Bad bool for config key '" + key + "': " + raw);
}

std::vector<float> parse_float_list(const std::string &raw, const std::string &key) {
    std::string s = trim(raw);
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = s.substr(1, s.size() - 2);
    }
    std::replace(s.begin(), s.end(), ',', ' ');
    std::istringstream iss(s);
    std::vector<float> values;
    std::string token;
    while (iss >> token) {
        values.push_back(parse_float(token, key));
    }
    if (values.empty()) {
        throw std::runtime_error("Empty list for config key '" + key + "'");
    }
    return values;
}

void apply_common(const std::map<std::string, std::string> &values, RendererConfig &cfg, bool is_refiner) {
    if (const auto it = values.find("input_resize"); it != values.end()) {
        const auto vals = parse_float_list(it->second, "input_resize");
        if (vals.size() == 1) {
            cfg.input_width = static_cast<int>(vals[0]);
            cfg.input_height = static_cast<int>(vals[0]);
        } else if (vals.size() >= 2) {
            // Upstream TrainRefinerConfig documents input_resize as (W, H).
            cfg.input_width = static_cast<int>(vals[0]);
            cfg.input_height = static_cast<int>(vals[1]);
        }
    }
    if (const auto it = values.find("crop_ratio"); it != values.end()) {
        cfg.crop_ratio = parse_float(it->second, "crop_ratio");
    }
    if (const auto it = values.find("zfar"); it != values.end()) {
        cfg.zfar = parse_float(it->second, "zfar");
    }
    if (const auto it = values.find("normalize_xyz"); it != values.end()) {
        const bool val = parse_bool(it->second, "normalize_xyz");
        if (is_refiner) {
            static_cast<RefinerConfig &>(cfg).normalize_xyz = val;
        } else {
            static_cast<ScorerConfig &>(cfg).normalize_xyz = val;
        }
    }
    if (const auto it = values.find("use_normal"); it != values.end()) {
        if (parse_bool(it->second, "use_normal")) {
            throw std::runtime_error("Config requests 8-channel normal inputs (use_normal=true), "
                                     "but exported 6-channel ONNX models are required");
        }
    }
}

} // namespace

bool load_refiner_config_file(const std::filesystem::path &path, RefinerConfig &cfg) {
    if (path.empty() || !std::filesystem::exists(path)) {
        return false;
    }
    const auto values = parse_flat_yaml(path);
    apply_common(values, cfg, true);
    if (const auto it = values.find("trans_normalizer"); it != values.end()) {
        const auto vals = parse_float_list(it->second, "trans_normalizer");
        if (vals.size() == 1) {
            cfg.trans_normalizer = {vals[0], vals[0], vals[0]};
        } else {
            cfg.trans_normalizer = {vals[0], vals[1], vals[2]};
        }
    }
    if (const auto it = values.find("rot_normalizer"); it != values.end()) {
        cfg.rot_normalizer = parse_float(it->second, "rot_normalizer");
    }
    if (const auto it = values.find("trans_rep"); it != values.end()) {
        const std::string rep = unquote(it->second);
        if (rep != "tracknet") {
            throw std::runtime_error("Unsupported trans_rep in config: " + rep);
        }
    }
    if (const auto it = values.find("rot_rep"); it != values.end()) {
        const std::string rep = unquote(it->second);
        if (rep != "axis_angle") {
            throw std::runtime_error("Unsupported rot_rep in config: " + rep);
        }
    }
    return true;
}

bool load_scorer_config_file(const std::filesystem::path &path, ScorerConfig &cfg) {
    if (path.empty() || !std::filesystem::exists(path)) {
        return false;
    }
    const auto values = parse_flat_yaml(path);
    apply_common(values, cfg, false);
    return true;
}

} // namespace foundationpose
