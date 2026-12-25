#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace foundationpose::backend {

/**
 * Abstract inference backend (Strategy Pattern).
 * Implementations: OnnxRuntimeBackend, TensorRtBackend.
 */
class InferenceBackend {
  public:
    InferenceBackend() = default;
    virtual ~InferenceBackend() = default;
    InferenceBackend(const InferenceBackend &) = delete;
    InferenceBackend &operator=(const InferenceBackend &) = delete;
    InferenceBackend(InferenceBackend &&) = delete;
    InferenceBackend &operator=(InferenceBackend &&) = delete;

    /**
     * Load model and return the actual input shape [batch, channels, H, W].
     */
    virtual std::vector<int64_t> initialize(const std::filesystem::path &model_path,
                                            const std::vector<int64_t> &input_shape) = 0;

    /**
     * Run inference with two inputs (A and B image tensors).
     * Both are flattened NCHW float32 tensors of @input_shape.
     */
    virtual void run_inference(std::span<const float> input_A, std::span<const float> input_B,
                               const std::vector<int64_t> &input_shape) = 0;

    [[nodiscard]] virtual size_t get_output_count() const = 0;
    virtual void get_output_data(size_t output_index, float *data, size_t size) = 0;
    [[nodiscard]] virtual std::vector<int64_t> get_output_shape(size_t output_index) const = 0;
    [[nodiscard]] virtual std::string get_backend_name() const = 0;
};

/**
 * Factory: selects backend at compile time based on USE_ONNX_RUNTIME / USE_TENSORRT.
 */
std::unique_ptr<InferenceBackend> create_backend();

} // namespace foundationpose::backend
