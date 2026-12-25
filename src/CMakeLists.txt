# --- Library sources ---
set(FP_SOURCES
    core/config_io.cpp
    pose/processing_utils.cpp
    pose/rotation_grid.cpp
    geometry/mesh.cpp
    render/renderer.cpp
    models/pose_refiner.cpp
    models/pose_scorer.cpp
    core/foundation_pose_estimator.cpp
    backends/inference_backend.cpp
)

if(USE_ONNX_RUNTIME)
    list(APPEND FP_SOURCES backends/onnx_runtime_backend.cpp)
endif()
if(USE_TENSORRT)
    list(APPEND FP_SOURCES backends/tensorrt_backend.cpp)
endif()

# --- Library ---
add_library(fp_inference_lib STATIC ${FP_SOURCES})
add_library(foundationpose::inference ALIAS fp_inference_lib)

set_target_properties(fp_inference_lib PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

target_compile_options(fp_inference_lib PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(fp_inference_lib
    PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    PRIVATE "${PROJECT_SOURCE_DIR}/src"
)
target_include_directories(fp_inference_lib SYSTEM PUBLIC
    "${OpenCV_INCLUDE_DIRS}"
)
target_link_libraries(fp_inference_lib
    PUBLIC
        "${OpenCV_LIBS}"
        Eigen3::Eigen
    PRIVATE
        Threads::Threads
        OpenGL::GL
        OpenGL::EGL
        assimp::assimp
)

if(USE_ONNX_RUNTIME)
    target_include_directories(fp_inference_lib SYSTEM PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
    target_compile_definitions(fp_inference_lib PRIVATE USE_ONNX_RUNTIME)
    target_link_libraries(fp_inference_lib PRIVATE "${ONNXRUNTIME_LIBRARY}")
    add_custom_command(TARGET fp_inference_lib POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_LIBRARY}" "${CMAKE_BINARY_DIR}"
        COMMENT "Copying ONNX Runtime library")
endif()

if(USE_TENSORRT)
    target_include_directories(fp_inference_lib SYSTEM PRIVATE
        "${TENSORRT_INCLUDE_DIR}" "${CUDA_INCLUDE_DIR}")
    target_compile_definitions(fp_inference_lib PRIVATE USE_TENSORRT)
    target_link_libraries(fp_inference_lib PRIVATE
        "${TENSORRT_LIBRARY}" "${TENSORRT_ONNX_PARSER}" "${CUDA_RUNTIME_LIBRARY}")
    get_filename_component(TRT_LIB_DIR "${TENSORRT_LIBRARY}" DIRECTORY)
    set_target_properties(fp_inference_lib PROPERTIES
        BUILD_RPATH "${TRT_LIB_DIR}" INSTALL_RPATH "${TRT_LIB_DIR}")
endif()
