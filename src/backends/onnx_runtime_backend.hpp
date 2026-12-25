#pragma once

#include <foundationpose/backends/inference_backend.hpp>

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace foundationpose::backend {

class OnnxRuntimeBackend final : public InferenceBackend {
  public:
    OnnxRuntimeBackend();
    ~OnnxRuntimeBackend() override = default;

    std::vector<int64_t> initialize(const std::filesystem::path &model_path,
                                    const std::vector<int64_t> &input_shape) override;

    void run_inference(std::span<const float> input_A, std::span<const float> input_B,
                       const std::vector<int64_t> &input_shape) override;

    [[nodiscard]] size_t get_output_count() const override;
    void get_output_data(size_t output_index, float *data, size_t size) override;
    [[nodiscard]] std::vector<int64_t> get_output_shape(size_t output_index) const override;
    [[nodiscard]] std::string get_backend_name() const override { return "ONNXRuntime"; }

  private:
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_;

    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<const char *> input_name_ptrs_;
    std::vector<const char *> output_name_ptrs_;
    std::vector<Ort::Value> output_tensors_;
};

} // namespace foundationpose::backend
