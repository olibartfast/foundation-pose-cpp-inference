#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace foundationpose::backend {

/**
 * Describes one model tensor. Dimensions that are dynamic are reported as -1.
 */
struct TensorContract {
    std::string name;
    std::vector<int64_t> shape;
    bool is_float32{false};
};

/**
 * Complete input/output metadata exposed by a loaded model.
 */
struct ModelIOContract {
    std::vector<TensorContract> inputs;
    std::vector<TensorContract> outputs;
};

enum class ModelKind {
    Refiner, // inputs A, B -> outputs trans, rot
    Scorer,  // inputs A, B -> output score
};

/**
 * Validate a loaded model against the FoundationPose I/O contract:
 *   - inputs, in order: A and B, float32, shape (-1, 6, H, W), dynamic batch
 *   - RefineNet outputs, in order: trans and rot, float32, shape (-1, 3)
 *   - ScoreNet output: score, float32, shape (-1)
 * H and W must match input_shape[2] and input_shape[3].
 *
 * @returns the detected model kind.
 * @throws std::runtime_error with the observed metadata if the contract is violated.
 */
ModelKind validate_model_io(const ModelIOContract &io, const std::vector<int64_t> &input_shape,
                            std::string_view model_label = "model");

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
     * Load model, validate its I/O against the FoundationPose model contract,
     * and return the actual input shape [batch, channels, H, W].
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
    [[nodiscard]] virtual ModelIOContract get_io_contract() const = 0;
    [[nodiscard]] virtual std::string get_backend_name() const = 0;
};

/**
 * Factory: selects backend at compile time based on USE_ONNX_RUNTIME / USE_TENSORRT.
 */
std::unique_ptr<InferenceBackend> create_backend();

} // namespace foundationpose::backend
