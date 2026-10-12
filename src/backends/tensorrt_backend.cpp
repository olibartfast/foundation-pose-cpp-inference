#include "tensorrt_backend.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <cstdio>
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
    std::vector<std::string> binding_names; // parallel to device_buffers
    std::vector<std::vector<float>> output_host; // host-side output copies
    std::vector<std::vector<int64_t>> output_base_shapes; // -1 marks the batch dim
    std::vector<size_t> output_indices;

    std::string input_a_name;
    std::string input_b_name;
    int64_t last_batch{1};
};

// Dynamic-batch profile bounds (decision D-4, revised with evidence: a 6GB
// card cannot time tactics for batch 256 — tactic workspace asked for >1GB).
// max 64 covers all tested configs (E2E uses 12); full 240-pose defaults
// need a bigger card.
constexpr int64_t kTrtMinBatch = 1;
constexpr int64_t kTrtOptBatch = 16;
constexpr int64_t kTrtMaxBatch = 64;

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
            builder->createNetworkV2(0)); // TRT>=10: explicit batch is the only mode
        auto parser = std::unique_ptr<nvonnxparser::IParser>(
            nvonnxparser::createParser(*network, impl_->logger));

        if (!parser->parseFromFile(model_path.c_str(),
                                   static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
            throw std::runtime_error("TensorRT: failed to parse ONNX: " + model_path.string());
        }

        auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 2ULL << 30);

        // Dynamic batch dimension: the exported ONNX has batch -1 on inputs
        // A and B. Without a profile the build fails, so register min/opt/max.
        // The builder retains profile ownership (per NvInfer.h) — raw pointer.
        nvinfer1::IOptimizationProfile *profile = builder->createOptimizationProfile();
        const std::vector<std::pair<std::string, nvinfer1::Dims>> input_dims = [&] {
            std::vector<std::pair<std::string, nvinfer1::Dims>> dims;
            for (int i = 0; i < network->getNbInputs(); ++i) {
                const char *name = network->getInput(i)->getName();
                auto base = network->getInput(i)->getDimensions();
                dims.emplace_back(name, base);
            }
            return dims;
        }();
        if (input_dims.size() < 2) {
            throw std::runtime_error("TensorRT: expected at least 2 inputs (A, B)");
        }
        for (size_t k = 0; k < 2; ++k) {
            auto set_batch = [&](int64_t b, nvinfer1::OptProfileSelector sel) {
                nvinfer1::Dims d = input_dims[k].second;
                d.d[0] = static_cast<int32_t>(b);
                if (!profile->setDimensions(input_dims[k].first.c_str(), sel, d)) {
                    throw std::runtime_error("TensorRT: setDimensions failed for " +
                                             input_dims[k].first);
                }
            };
            set_batch(kTrtMinBatch, nvinfer1::OptProfileSelector::kMIN);
            set_batch(kTrtOptBatch, nvinfer1::OptProfileSelector::kOPT);
            set_batch(kTrtMaxBatch, nvinfer1::OptProfileSelector::kMAX);
        }
        config->addOptimizationProfile(profile);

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

    // Allocate device buffers sized for the MAX profile batch.
    // Engine dims still carry -1 on dynamic axes — substitute kTrtMaxBatch.
    const int n_bindings = impl_->engine->getNbIOTensors();
    impl_->device_buffers.resize(static_cast<size_t>(n_bindings), nullptr);
    impl_->binding_names.resize(static_cast<size_t>(n_bindings));
    impl_->output_indices.clear();
    impl_->output_base_shapes.clear();
    impl_->output_host.clear();

    auto max_elems = [](const nvinfer1::Dims &dims) {
        size_t n = 1;
        for (int d = 0; d < dims.nbDims; ++d) {
            const int64_t v = (dims.d[d] < 0) ? kTrtMaxBatch : dims.d[d];
            n *= static_cast<size_t>(v);
        }
        return n;
    };

    int input_seen = 0;
    for (int i = 0; i < n_bindings; ++i) {
        const char *name = impl_->engine->getIOTensorName(i);
        impl_->binding_names[static_cast<size_t>(i)] = name;
        auto dims = impl_->engine->getTensorShape(name);
        const size_t n = max_elems(dims);
        if (cudaMalloc(&impl_->device_buffers[static_cast<size_t>(i)], n * sizeof(float)) !=
            cudaSuccess) {
            throw std::runtime_error("TensorRT: cudaMalloc failed");
        }

        if (impl_->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            impl_->output_indices.push_back(static_cast<size_t>(i));
            std::vector<int64_t> shape(static_cast<size_t>(dims.nbDims));
            for (int d = 0; d < dims.nbDims; ++d) {
                shape[static_cast<size_t>(d)] = dims.d[d];
            }
            impl_->output_base_shapes.push_back(shape);
            impl_->output_host.emplace_back(n, 0.f);
        }
        else if (input_seen == 0) {
            impl_->input_a_name = name;
            ++input_seen;
        }
        else if (input_seen == 1) {
            impl_->input_b_name = name;
            ++input_seen;
        }
    }
    if (input_seen < 2) {
        throw std::runtime_error("TensorRT: expected at least 2 inputs (A, B)");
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
                                     const std::vector<int64_t> &input_shape)
{
    if (input_shape.size() != 4) {
        throw std::runtime_error("TensorRT: input_shape must be {B,C,H,W}");
    }
    const int64_t batch = input_shape[0];
    if (batch < kTrtMinBatch || batch > kTrtMaxBatch) {
        throw std::runtime_error("TensorRT: batch outside profile range");
    }

    nvinfer1::Dims dims;
    dims.nbDims = 4;
    for (int d = 0; d < 4; ++d) {
        dims.d[d] = static_cast<int32_t>(input_shape[static_cast<size_t>(d)]);
    }
    if (!impl_->context->setInputShape(impl_->input_a_name.c_str(), dims) ||
        !impl_->context->setInputShape(impl_->input_b_name.c_str(), dims)) {
        throw std::runtime_error("TensorRT: setInputShape failed");
    }
    impl_->last_batch = batch;

    size_t input_a_idx = 0;
    size_t input_b_idx = 0;
    for (size_t i = 0; i < impl_->binding_names.size(); ++i) {
        if (impl_->binding_names[i] == impl_->input_a_name) {
            input_a_idx = i;
        }
        if (impl_->binding_names[i] == impl_->input_b_name) {
            input_b_idx = i;
        }
    }
    if (cudaMemcpy(impl_->device_buffers[input_a_idx], input_A.data(),
                   input_A.size_bytes(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(impl_->device_buffers[input_b_idx], input_B.data(),
                   input_B.size_bytes(), cudaMemcpyHostToDevice) != cudaSuccess) {
        throw std::runtime_error("TensorRT: H2D copy failed");
    }

    for (size_t i = 0; i < impl_->binding_names.size(); ++i) {
        impl_->context->setTensorAddress(impl_->binding_names[i].c_str(),
                                         impl_->device_buffers[i]);
    }
    if (!impl_->context->executeV2(impl_->device_buffers.data())) {
        throw std::runtime_error("TensorRT: executeV2 failed");
    }

    for (size_t oi = 0; oi < impl_->output_indices.size(); ++oi) {
        const size_t binding = impl_->output_indices[oi];
        // Valid output elements for this batch (host buffer holds max).
        const auto shape = get_output_shape(oi);
        size_t n = 1;
        for (const auto v : shape) {
            n *= static_cast<size_t>(v);
        }
        if (cudaMemcpy(impl_->output_host[oi].data(),
                       impl_->device_buffers[binding],
                       n * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("TensorRT: D2H copy failed");
        }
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
    auto shape = impl_->output_base_shapes.at(output_index);
    for (auto &v : shape) {
        if (v < 0) {
            v = impl_->last_batch;
        }
    }
    return shape;
}

std::unique_ptr<InferenceBackend> create_tensorrt_backend()
{
    return std::make_unique<TensorRtBackend>();
}

} // namespace foundationpose::backend
