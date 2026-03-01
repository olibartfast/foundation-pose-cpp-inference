#include "tensorrt_backend.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace foundationpose::backend {

// TensorRT logger
class TRTLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char *msg) noexcept override
    {
        if (severity <= Severity::kWARNING) {
            // Use stderr to avoid including iostream in the header
            std::fprintf(stderr, "[TRT] %s\n", msg);
        }
    }
};

struct TensorRtBackend::Impl {
    TRTLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    std::vector<void *> device_buffers; // GPU buffers for all bindings
    std::vector<std::vector<float>> output_host; // host-side output copies
    std::vector<std::vector<int64_t>> output_shapes;

    size_t input_a_idx{0};
    size_t input_b_idx{1};
    std::vector<size_t> output_indices;
};

TensorRtBackend::TensorRtBackend() : impl_(std::make_unique<Impl>())
{
    impl_->runtime.reset(nvinfer1::createInferRuntime(impl_->logger));
}

TensorRtBackend::~TensorRtBackend()
{
    for (auto *ptr : impl_->device_buffers) {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
}

std::vector<int64_t> TensorRtBackend::initialize(const std::filesystem::path &model_path,
                                                   const std::vector<int64_t> & /*input_shape*/)
{
    // Load serialised engine or build from ONNX
    const std::filesystem::path engine_path = model_path.parent_path() /
                                              (model_path.stem().string() + ".trt");

    std::vector<char> engine_data;

    if (std::filesystem::exists(engine_path)) {
        std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
        engine_data.resize(static_cast<size_t>(f.tellg()));
        f.seekg(0);
        f.read(engine_data.data(), static_cast<std::streamsize>(engine_data.size()));
    }
    else {
        // Build from ONNX
        auto builder = std::unique_ptr<nvinfer1::IBuilder>(
            nvinfer1::createInferBuilder(impl_->logger));
        auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
            builder->createNetworkV2(
                1U << static_cast<int>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
        auto parser = std::unique_ptr<nvonnxparser::IParser>(
            nvonnxparser::createParser(*network, impl_->logger));

        if (!parser->parseFromFile(model_path.c_str(),
                                   static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
            throw std::runtime_error("TensorRT: failed to parse ONNX: " + model_path.string());
        }

        auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);

        auto serialized = std::unique_ptr<nvinfer1::IHostMemory>(
            builder->buildSerializedNetwork(*network, *config));
        if (serialized == nullptr) {
            throw std::runtime_error("TensorRT: failed to build engine");
        }

        // Cache engine to disk
        std::ofstream of(engine_path, std::ios::binary);
        of.write(static_cast<const char *>(serialized->data()),
                 static_cast<std::streamsize>(serialized->size()));

        engine_data.assign(static_cast<const char *>(serialized->data()),
                           static_cast<const char *>(serialized->data()) + serialized->size());
    }

    impl_->engine.reset(
        impl_->runtime->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (impl_->engine == nullptr) {
        throw std::runtime_error("TensorRT: failed to deserialise engine");
    }
    impl_->context.reset(impl_->engine->createExecutionContext());

    // Allocate device buffers
    const int n_bindings = impl_->engine->getNbIOTensors();
    impl_->device_buffers.resize(static_cast<size_t>(n_bindings), nullptr);
    impl_->output_indices.clear();

    for (int i = 0; i < n_bindings; ++i) {
        const char *name = impl_->engine->getIOTensorName(i);
        auto dims = impl_->engine->getTensorShape(name);
        size_t n = 1;
        for (int d = 0; d < dims.nbDims; ++d) {
            n *= static_cast<size_t>(dims.d[d]);
        }
        cudaMalloc(&impl_->device_buffers[static_cast<size_t>(i)], n * sizeof(float));

        if (impl_->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            impl_->output_indices.push_back(static_cast<size_t>(i));
            std::vector<int64_t> shape(dims.nbDims);
            for (int d = 0; d < dims.nbDims; ++d) {
                shape[static_cast<size_t>(d)] = dims.d[d];
            }
            impl_->output_shapes.push_back(shape);
            impl_->output_host.emplace_back(n, 0.f);
        }
    }

    // Return input shape from first input tensor
    const char *in0_name = impl_->engine->getIOTensorName(0);
    auto in_dims = impl_->engine->getTensorShape(in0_name);
    std::vector<int64_t> in_shape(in_dims.nbDims);
    for (int d = 0; d < in_dims.nbDims; ++d) {
        in_shape[static_cast<size_t>(d)] = in_dims.d[d];
    }
    return in_shape;
}

void TensorRtBackend::run_inference(std::span<const float> input_A,
                                     std::span<const float> input_B,
                                     const std::vector<int64_t> & /*input_shape*/)
{
    cudaMemcpy(impl_->device_buffers[impl_->input_a_idx], input_A.data(),
               input_A.size_bytes(), cudaMemcpyHostToDevice);
    cudaMemcpy(impl_->device_buffers[impl_->input_b_idx], input_B.data(),
               input_B.size_bytes(), cudaMemcpyHostToDevice);

    for (int i = 0; i < impl_->engine->getNbIOTensors(); ++i) {
        const char *name = impl_->engine->getIOTensorName(i);
        impl_->context->setTensorAddress(name, impl_->device_buffers[static_cast<size_t>(i)]);
    }
    impl_->context->executeV2(impl_->device_buffers.data());

    for (size_t oi = 0; oi < impl_->output_indices.size(); ++oi) {
        const size_t binding = impl_->output_indices[oi];
        cudaMemcpy(impl_->output_host[oi].data(),
                   impl_->device_buffers[binding],
                   impl_->output_host[oi].size() * sizeof(float),
                   cudaMemcpyDeviceToHost);
    }
}

size_t TensorRtBackend::get_output_count() const
{
    return impl_->output_host.size();
}

void TensorRtBackend::get_output_data(size_t output_index, float *data, size_t size)
{
    const auto &src = impl_->output_host.at(output_index);
    std::copy(src.begin(), src.begin() + static_cast<ptrdiff_t>(size), data);
}

std::vector<int64_t> TensorRtBackend::get_output_shape(size_t output_index) const
{
    return impl_->output_shapes.at(output_index);
}

std::unique_ptr<InferenceBackend> create_tensorrt_backend()
{
    return std::make_unique<TensorRtBackend>();
}

} // namespace foundationpose::backend
