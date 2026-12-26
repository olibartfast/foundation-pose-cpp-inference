#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <algorithm>
#include <backends/tensorrt_backend.hpp>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace foundationpose::backend {

// TensorRT logger
class TRTLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char *msg) noexcept override {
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

    std::vector<void *> device_buffers;                   // GPU buffers for all bindings
    std::vector<std::string> binding_names;               // parallel to device_buffers
    std::vector<std::vector<float>> output_host;          // host-side output copies
    std::vector<std::vector<int64_t>> output_base_shapes; // -1 marks the batch dim
    std::vector<size_t> output_indices;
    ModelIOContract contract;

    std::string input_a_name;
    std::string input_b_name;
    int64_t last_batch{1};
    int64_t min_batch{1};
    int64_t opt_batch{16};
    int64_t max_batch{64};
};

// Dynamic-batch profile bounds. Default max=64 matches the validated 6 GB
// RTX 3060 profile (decision D-4); larger GPUs can build a profile that fits
// the full 40x6=240 registration grid by setting FP_TRT_MAX_BATCH=256 (and
// optionally FP_TRT_OPT_BATCH).
static int64_t env_positive_int(const char *name, int64_t fallback) {
    if (const char *raw = std::getenv(name); raw != nullptr) {
        try {
            const long long value = std::stoll(raw);
            if (value > 0) {
                return static_cast<int64_t>(value);
            }
        } catch (const std::exception &) {
            // fall through to fallback
        }
    }
    return fallback;
}

TensorRtBackend::TensorRtBackend() : impl_(std::make_unique<Impl>()) {
    impl_->min_batch = env_positive_int("FP_TRT_MIN_BATCH", 1);
    impl_->opt_batch = env_positive_int("FP_TRT_OPT_BATCH", 16);
    impl_->max_batch = env_positive_int("FP_TRT_MAX_BATCH", 64);
    if (impl_->opt_batch < impl_->min_batch) {
        impl_->opt_batch = impl_->min_batch;
    }
    if (impl_->max_batch < impl_->opt_batch) {
        impl_->max_batch = impl_->opt_batch;
    }
    impl_->runtime.reset(nvinfer1::createInferRuntime(impl_->logger));
}

TensorRtBackend::~TensorRtBackend() {
    for (auto *ptr : impl_->device_buffers) {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
}

std::vector<int64_t> TensorRtBackend::initialize(const std::filesystem::path &model_path,
                                                 const std::vector<int64_t> & /*input_shape*/) {
    // Load serialised engine or build from ONNX
    const std::filesystem::path engine_path = model_path.parent_path() / (model_path.stem().string() + ".trt");

    std::vector<char> engine_data;

    if (std::filesystem::exists(engine_path)) {
        std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
        engine_data.resize(static_cast<size_t>(f.tellg()));
        f.seekg(0);
        f.read(engine_data.data(), static_cast<std::streamsize>(engine_data.size()));
    } else {
        // Build from ONNX
        auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(impl_->logger));
        auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
            builder->createNetworkV2(0)); // TRT>=10: explicit batch is the only mode
        auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, impl_->logger));

        if (!parser->parseFromFile(model_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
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
                    throw std::runtime_error("TensorRT: setDimensions failed for " + input_dims[k].first);
                }
            };
            set_batch(impl_->min_batch, nvinfer1::OptProfileSelector::kMIN);
            set_batch(impl_->opt_batch, nvinfer1::OptProfileSelector::kOPT);
            set_batch(impl_->max_batch, nvinfer1::OptProfileSelector::kMAX);
        }
        config->addOptimizationProfile(profile);

        auto serialized = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
        if (serialized == nullptr) {
            throw std::runtime_error("TensorRT: failed to build engine");
        }

        // Cache engine to disk
        std::ofstream of(engine_path, std::ios::binary);
        of.write(static_cast<const char *>(serialized->data()), static_cast<std::streamsize>(serialized->size()));

        engine_data.assign(static_cast<const char *>(serialized->data()),
                           static_cast<const char *>(serialized->data()) + serialized->size());
    }

    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (impl_->engine == nullptr) {
        throw std::runtime_error("TensorRT: failed to deserialise engine");
    }
    impl_->context.reset(impl_->engine->createExecutionContext());

    // Inspect and validate engine I/O before allocating device buffers.
    const int n_bindings = impl_->engine->getNbIOTensors();
    impl_->device_buffers.assign(static_cast<size_t>(n_bindings), nullptr);
    impl_->binding_names.resize(static_cast<size_t>(n_bindings));
    impl_->output_indices.clear();
    impl_->output_base_shapes.clear();
    impl_->output_host.clear();
    impl_->contract = {};

    std::vector<nvinfer1::Dims> binding_dims(static_cast<size_t>(n_bindings));
    for (int i = 0; i < n_bindings; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const char *name = impl_->engine->getIOTensorName(i);
        impl_->binding_names[idx] = name;
        binding_dims[idx] = impl_->engine->getTensorShape(name);

        TensorContract tensor;
        tensor.name = name;
        tensor.is_float32 = impl_->engine->getTensorDataType(name) == nvinfer1::DataType::kFLOAT;
        tensor.shape.assign(binding_dims[idx].d, binding_dims[idx].d + binding_dims[idx].nbDims);

        if (impl_->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            impl_->contract.outputs.push_back(tensor);
            impl_->output_indices.push_back(idx);
            impl_->output_base_shapes.push_back(std::move(tensor.shape));
        } else {
            impl_->contract.inputs.push_back(std::move(tensor));
        }
    }
    validate_model_io(impl_->contract, input_shape, model_path.string());

    for (size_t i = 0; i < impl_->binding_names.size(); ++i) {
        if (impl_->binding_names[i] == "A") {
            impl_->input_a_name = impl_->binding_names[i];
        } else if (impl_->binding_names[i] == "B") {
            impl_->input_b_name = impl_->binding_names[i];
        }
    }
    if (impl_->input_a_name.empty() || impl_->input_b_name.empty()) {
        throw std::runtime_error("TensorRT: expected inputs named A and B");
    }

    // Allocate device buffers sized for the MAX profile batch.
    // Engine dims still carry -1 on dynamic axes — substitute max_batch.
    const int64_t max_batch = impl_->max_batch;
    auto max_elems = [max_batch](const nvinfer1::Dims &dims) {
        size_t n = 1;
        for (int d = 0; d < dims.nbDims; ++d) {
            const int64_t v = (dims.d[d] < 0) ? max_batch : dims.d[d];
            n *= static_cast<size_t>(v);
        }
        return n;
    };

    for (int i = 0; i < n_bindings; ++i) {
        const size_t n = max_elems(binding_dims[static_cast<size_t>(i)]);
        if (cudaMalloc(&impl_->device_buffers[static_cast<size_t>(i)], n * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("TensorRT: cudaMalloc failed");
        }
    }
    for (const size_t binding : impl_->output_indices) {
        impl_->output_host.emplace_back(max_elems(binding_dims[binding]), 0.f);
    }

    return impl_->contract.inputs.front().shape;
}

void TensorRtBackend::run_inference(std::span<const float> input_A, std::span<const float> input_B,
                                    const std::vector<int64_t> &input_shape) {
    if (!impl_->context || impl_->contract.inputs.size() != 2) {
        throw std::runtime_error("TensorRT: run_inference called before initialize");
    }
    if (input_shape.size() != 4) {
        throw std::runtime_error("TensorRT: input_shape must be {B,C,H,W}");
    }
    const int64_t batch = input_shape[0];
    if (batch < impl_->min_batch || batch > impl_->max_batch) {
        throw std::runtime_error("TensorRT: batch outside profile range");
    }
    const auto &model_input = impl_->contract.inputs.front().shape;
    if (input_shape[1] != model_input[1] || input_shape[2] != model_input[2] || input_shape[3] != model_input[3]) {
        throw std::invalid_argument("TensorRT: input_shape does not match model contract");
    }
    const size_t expected = static_cast<size_t>(batch) * static_cast<size_t>(input_shape[1]) *
                            static_cast<size_t>(input_shape[2]) * static_cast<size_t>(input_shape[3]);
    if (input_A.size() != expected || input_B.size() != expected) {
        throw std::invalid_argument("TensorRT: input tensor size does not match input_shape");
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

    size_t input_a_idx = impl_->binding_names.size();
    size_t input_b_idx = impl_->binding_names.size();
    for (size_t i = 0; i < impl_->binding_names.size(); ++i) {
        if (impl_->binding_names[i] == impl_->input_a_name) {
            input_a_idx = i;
        }
        if (impl_->binding_names[i] == impl_->input_b_name) {
            input_b_idx = i;
        }
    }
    if (input_a_idx == impl_->binding_names.size() || input_b_idx == impl_->binding_names.size()) {
        throw std::runtime_error("TensorRT: input bindings not found");
    }
    if (cudaMemcpy(impl_->device_buffers[input_a_idx], input_A.data(), input_A.size_bytes(), cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        cudaMemcpy(impl_->device_buffers[input_b_idx], input_B.data(), input_B.size_bytes(), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
        throw std::runtime_error("TensorRT: H2D copy failed");
    }

    for (size_t i = 0; i < impl_->binding_names.size(); ++i) {
        impl_->context->setTensorAddress(impl_->binding_names[i].c_str(), impl_->device_buffers[i]);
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
        if (n > impl_->output_host[oi].size()) {
            throw std::runtime_error("TensorRT: output exceeds allocated host buffer");
        }
        if (cudaMemcpy(impl_->output_host[oi].data(), impl_->device_buffers[binding], n * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("TensorRT: D2H copy failed");
        }
    }
}

size_t TensorRtBackend::get_output_count() const { return impl_->output_host.size(); }

void TensorRtBackend::get_output_data(size_t output_index, float *data, size_t size) {
    const auto shape = get_output_shape(output_index);
    size_t elems = 1;
    for (const int64_t dim : shape) {
        if (dim < 0) {
            throw std::runtime_error("TensorRT: output has unresolved dynamic shape dimension");
        }
        elems *= static_cast<size_t>(dim);
    }
    if (size > elems) {
        throw std::out_of_range("TensorRT: requested output size exceeds tensor element count");
    }
    const auto &src = impl_->output_host.at(output_index);
    std::copy(src.begin(), src.begin() + static_cast<ptrdiff_t>(size), data);
}

std::vector<int64_t> TensorRtBackend::get_output_shape(size_t output_index) const {
    auto shape = impl_->output_base_shapes.at(output_index);
    for (auto &v : shape) {
        if (v < 0) {
            v = impl_->last_batch;
        }
    }
    return shape;
}

ModelIOContract TensorRtBackend::get_io_contract() const { return impl_->contract; }

std::unique_ptr<InferenceBackend> create_tensorrt_backend() { return std::make_unique<TensorRtBackend>(); }

} // namespace foundationpose::backend
