#include <algorithm>
#include <array>
#include <backends/onnx_runtime_backend.hpp>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>

namespace foundationpose::backend {

namespace {

size_t tensor_elem_count(const std::vector<int64_t> &shape) {
    size_t count = 1;
    for (const int64_t dim : shape) {
        if (dim < 0) {
            throw std::runtime_error("OnnxRuntimeBackend: output has unresolved dynamic shape dimension");
        }
        count *= static_cast<size_t>(dim);
    }
    return count;
}

size_t expected_input_elems(const std::vector<int64_t> &input_shape) {
    if (input_shape.size() != 4) {
        throw std::invalid_argument("OnnxRuntimeBackend: input_shape must be {B,C,H,W}");
    }
    size_t count = 1;
    for (const int64_t dim : input_shape) {
        if (dim <= 0) {
            throw std::invalid_argument("OnnxRuntimeBackend: input_shape dimensions must be positive");
        }
        count *= static_cast<size_t>(dim);
    }
    return count;
}

} // namespace

OnnxRuntimeBackend::OnnxRuntimeBackend()
    : env_(ORT_LOGGING_LEVEL_WARNING, "FoundationPose"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    int threads = 0;
    if (const char *env_threads = std::getenv("FP_ORT_THREADS"); env_threads != nullptr) {
        try {
            threads = std::stoi(env_threads);
        } catch (const std::exception &) {
            threads = 0;
        }
    }
    if (threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        threads = hw > 0 ? static_cast<int>(hw) : 1;
    }
    session_options_.SetIntraOpNumThreads(threads);
    session_options_.SetInterOpNumThreads(1);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
}

std::vector<int64_t> OnnxRuntimeBackend::initialize(const std::filesystem::path &model_path,
                                                    const std::vector<int64_t> &input_shape) {
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);

    Ort::AllocatorWithDefaultOptions allocator;

    contract_ = {};
    input_names_.clear();
    input_name_ptrs_.clear();
    const size_t num_inputs = session_->GetInputCount();
    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = session_->GetInputNameAllocated(i, allocator);
        auto type_info = session_->GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        TensorContract input;
        input.name = name.get();
        input.shape = tensor_info.GetShape();
        input.is_float32 = tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        input_names_.push_back(input.name);
        contract_.inputs.push_back(std::move(input));
    }
    for (auto &n : input_names_) {
        input_name_ptrs_.push_back(n.c_str());
    }

    output_names_.clear();
    output_name_ptrs_.clear();
    const size_t num_outputs = session_->GetOutputCount();
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = session_->GetOutputNameAllocated(i, allocator);
        auto type_info = session_->GetOutputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        TensorContract output;
        output.name = name.get();
        output.shape = tensor_info.GetShape();
        output.is_float32 = tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        output_names_.push_back(output.name);
        contract_.outputs.push_back(std::move(output));
    }
    for (auto &n : output_names_) {
        output_name_ptrs_.push_back(n.c_str());
    }

    validate_model_io(contract_, input_shape, model_path.string());
    return contract_.inputs.front().shape;
}

void OnnxRuntimeBackend::run_inference(std::span<const float> input_A, std::span<const float> input_B,
                                       const std::vector<int64_t> &input_shape) {
    if (!session_) {
        throw std::runtime_error("OnnxRuntimeBackend: run_inference called before initialize");
    }
    const size_t expected = expected_input_elems(input_shape);
    if (input_A.size() != expected || input_B.size() != expected) {
        throw std::invalid_argument("OnnxRuntimeBackend: input tensor size does not match input_shape");
    }
    if (contract_.inputs.size() != 2 || input_shape[1] != contract_.inputs[0].shape[1] ||
        input_shape[2] != contract_.inputs[0].shape[2] || input_shape[3] != contract_.inputs[0].shape[3]) {
        throw std::invalid_argument("OnnxRuntimeBackend: input_shape does not match model contract");
    }

    auto tensor_A = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float *>(input_A.data()), input_A.size(),
                                                    input_shape.data(), input_shape.size());

    auto tensor_B = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float *>(input_B.data()), input_B.size(),
                                                    input_shape.data(), input_shape.size());

    std::array<Ort::Value, 2> inputs{std::move(tensor_A), std::move(tensor_B)};

    output_tensors_ = session_->Run(Ort::RunOptions{nullptr}, input_name_ptrs_.data(), inputs.data(), inputs.size(),
                                    output_name_ptrs_.data(), output_name_ptrs_.size());
    if (output_tensors_.size() != contract_.outputs.size()) {
        throw std::runtime_error("OnnxRuntimeBackend: unexpected output count after inference");
    }
}

size_t OnnxRuntimeBackend::get_output_count() const { return output_tensors_.size(); }

void OnnxRuntimeBackend::get_output_data(size_t output_index, float *data, size_t size) {
    if (output_index >= output_tensors_.size()) {
        throw std::out_of_range("OnnxRuntimeBackend: output index out of range");
    }
    const float *src = output_tensors_[output_index].GetTensorData<float>();
    const auto shape = output_tensors_[output_index].GetTensorTypeAndShapeInfo().GetShape();
    if (size > tensor_elem_count(shape)) {
        throw std::out_of_range("OnnxRuntimeBackend: requested output size exceeds tensor element count");
    }
    std::copy(src, src + size, data);
}

std::vector<int64_t> OnnxRuntimeBackend::get_output_shape(size_t output_index) const {
    return output_tensors_.at(output_index).GetTensorTypeAndShapeInfo().GetShape();
}

// Factory function called by create_backend()
std::unique_ptr<InferenceBackend> create_onnx_backend() { return std::make_unique<OnnxRuntimeBackend>(); }

} // namespace foundationpose::backend
