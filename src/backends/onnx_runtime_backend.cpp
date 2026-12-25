#include <backends/onnx_runtime_backend.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>

namespace foundationpose::backend {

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
                                                    const std::vector<int64_t> & /*input_shape*/) {
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);

    Ort::AllocatorWithDefaultOptions allocator;

    const size_t num_inputs = session_->GetInputCount();
    input_names_.clear();
    input_name_ptrs_.clear();
    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = session_->GetInputNameAllocated(i, allocator);
        input_names_.emplace_back(name.get());
    }
    for (auto &n : input_names_) {
        input_name_ptrs_.push_back(n.c_str());
    }

    const size_t num_outputs = session_->GetOutputCount();
    output_names_.clear();
    output_name_ptrs_.clear();
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = session_->GetOutputNameAllocated(i, allocator);
        output_names_.emplace_back(name.get());
    }
    for (auto &n : output_names_) {
        output_name_ptrs_.push_back(n.c_str());
    }

    // Return input shape from model metadata
    auto input_info = session_->GetInputTypeInfo(0);
    auto tensor_info = input_info.GetTensorTypeAndShapeInfo();
    return tensor_info.GetShape();
}

void OnnxRuntimeBackend::run_inference(std::span<const float> input_A, std::span<const float> input_B,
                                       const std::vector<int64_t> &input_shape) {
    // Both A and B share the same shape
    auto tensor_A = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float *>(input_A.data()), input_A.size(),
                                                    input_shape.data(), input_shape.size());

    auto tensor_B = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float *>(input_B.data()), input_B.size(),
                                                    input_shape.data(), input_shape.size());

    std::array<Ort::Value, 2> inputs{std::move(tensor_A), std::move(tensor_B)};

    output_tensors_ = session_->Run(Ort::RunOptions{nullptr}, input_name_ptrs_.data(), inputs.data(), inputs.size(),
                                    output_name_ptrs_.data(), output_name_ptrs_.size());
}

size_t OnnxRuntimeBackend::get_output_count() const { return output_tensors_.size(); }

void OnnxRuntimeBackend::get_output_data(size_t output_index, float *data, size_t size) {
    const float *src = output_tensors_.at(output_index).GetTensorData<float>();
    std::copy(src, src + size, data);
}

std::vector<int64_t> OnnxRuntimeBackend::get_output_shape(size_t output_index) const {
    return output_tensors_.at(output_index).GetTensorTypeAndShapeInfo().GetShape();
}

// Factory function called by create_backend()
std::unique_ptr<InferenceBackend> create_onnx_backend() { return std::make_unique<OnnxRuntimeBackend>(); }

} // namespace foundationpose::backend
