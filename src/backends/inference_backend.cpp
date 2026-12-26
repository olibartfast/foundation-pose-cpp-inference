#include <array>
#include <foundationpose/backends/inference_backend.hpp>
#include <stdexcept>
#include <string>

namespace foundationpose::backend {

namespace {

std::string shape_to_string(const std::vector<int64_t> &shape) {
    std::string out = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

std::string tensor_to_string(const TensorContract &tensor) {
    return tensor.name + " " + (tensor.is_float32 ? "float32" : "non-float32") + shape_to_string(tensor.shape);
}

std::string io_to_string(const ModelIOContract &io) {
    std::string out = "inputs=[";
    for (size_t i = 0; i < io.inputs.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += tensor_to_string(io.inputs[i]);
    }
    out += "], outputs=[";
    for (size_t i = 0; i < io.outputs.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += tensor_to_string(io.outputs[i]);
    }
    out += "]";
    return out;
}

[[noreturn]] void contract_error(std::string_view model_label, const std::string &reason, const ModelIOContract &io) {
    throw std::runtime_error("Model I/O contract violation (" + std::string(model_label) + "): " + reason + "; got " +
                             io_to_string(io));
}

void require_input(const TensorContract &tensor, std::string_view expected_name, int64_t expected_height,
                   int64_t expected_width, const ModelIOContract &io, std::string_view model_label) {
    if (tensor.name != expected_name) {
        contract_error(model_label, "expected input named '" + std::string(expected_name) + "'", io);
    }
    if (!tensor.is_float32) {
        contract_error(model_label, "input '" + tensor.name + "' must be float32", io);
    }
    if (tensor.shape.size() != 4) {
        contract_error(model_label, "input '" + tensor.name + "' must have rank 4 (B, C, H, W)", io);
    }
    if (tensor.shape[0] != -1) {
        contract_error(model_label, "input '" + tensor.name + "' must have a dynamic batch dimension (-1)", io);
    }
    if (tensor.shape[1] != 6) {
        contract_error(model_label, "input '" + tensor.name + "' must have 6 channels (RGB + XYZ)", io);
    }
    if (tensor.shape[2] != expected_height || tensor.shape[3] != expected_width) {
        contract_error(model_label,
                       "input '" + tensor.name + "' spatial shape must be [" + std::to_string(expected_height) + ", " +
                           std::to_string(expected_width) + "]",
                       io);
    }
}

void require_output(const TensorContract &tensor, std::string_view expected_name, const std::vector<int64_t> &shape,
                    const ModelIOContract &io, std::string_view model_label) {
    if (tensor.name != expected_name) {
        contract_error(model_label, "expected output named '" + std::string(expected_name) + "'", io);
    }
    if (!tensor.is_float32) {
        contract_error(model_label, "output '" + tensor.name + "' must be float32", io);
    }
    if (tensor.shape != shape) {
        contract_error(model_label, "output '" + tensor.name + "' must have shape " + shape_to_string(shape), io);
    }
}

} // namespace

ModelKind validate_model_io(const ModelIOContract &io, const std::vector<int64_t> &input_shape,
                            std::string_view model_label) {
    if (input_shape.size() != 4 || input_shape[2] <= 0 || input_shape[3] <= 0) {
        throw std::invalid_argument("validate_model_io: input_shape must be a concrete {B, C, H, W}");
    }

    if (io.inputs.size() != 2) {
        contract_error(model_label, "expected exactly 2 inputs (A, B)", io);
    }
    static constexpr std::array<std::string_view, 2> kInputNames{"A", "B"};
    for (size_t i = 0; i < io.inputs.size(); ++i) {
        require_input(io.inputs[i], kInputNames[i], input_shape[2], input_shape[3], io, model_label);
    }

    if (io.outputs.size() == 2 && io.outputs[0].name == "trans" && io.outputs[1].name == "rot") {
        require_output(io.outputs[0], "trans", {-1, 3}, io, model_label);
        require_output(io.outputs[1], "rot", {-1, 3}, io, model_label);
        return ModelKind::Refiner;
    }
    if (io.outputs.size() == 1 && io.outputs[0].name == "score") {
        require_output(io.outputs[0], "score", {-1}, io, model_label);
        return ModelKind::Scorer;
    }

    contract_error(model_label,
                   "expected Refiner outputs [trans, rot] with shape (-1, 3) or Scorer output [score] with shape (-1)",
                   io);
}

std::unique_ptr<InferenceBackend> create_backend() {
#if defined(USE_ONNX_RUNTIME)
    // Forward declaration; definition in onnx_runtime_backend.cpp
    extern std::unique_ptr<InferenceBackend> create_onnx_backend();
    return create_onnx_backend();
#elif defined(USE_TENSORRT)
    extern std::unique_ptr<InferenceBackend> create_tensorrt_backend();
    return create_tensorrt_backend();
#else
    throw std::runtime_error("No inference backend compiled. Set USE_ONNX_RUNTIME or USE_TENSORRT.");
#endif
}

} // namespace foundationpose::backend
