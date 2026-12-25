#include <foundationpose/backends/inference_backend.hpp>
#include <stdexcept>

namespace foundationpose::backend {

std::unique_ptr<InferenceBackend> create_backend()
{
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
