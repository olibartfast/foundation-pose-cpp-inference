#pragma once

#include <foundationpose/backends/inference_backend.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace foundationpose::backend {

class TensorRtBackend final : public InferenceBackend {
  public:
    TensorRtBackend();
    ~TensorRtBackend() override;

    std::vector<int64_t> initialize(const std::filesystem::path &model_path,
                                    const std::vector<int64_t> &input_shape) override;

    void run_inference(std::span<const float> input_A, std::span<const float> input_B,
                       const std::vector<int64_t> &input_shape) override;

    [[nodiscard]] size_t get_output_count() const override;
    void get_output_data(size_t output_index, float *data, size_t size) override;
    [[nodiscard]] std::vector<int64_t> get_output_shape(size_t output_index) const override;
    [[nodiscard]] std::string get_backend_name() const override { return "TensorRT"; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace foundationpose::backend
