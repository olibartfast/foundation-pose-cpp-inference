cmake_minimum_required(VERSION 3.18)
project(foundation_pose_inference CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Compiler Warnings ---
set(PROJECT_WARNING_FLAGS
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast
    -Wcast-align -Wunused -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wnull-dereference -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
)

option(WERROR "Treat compiler warnings as errors" OFF)
if(WERROR)
    list(APPEND PROJECT_WARNING_FLAGS -Werror)
endif()

option(SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# --- Backend Selection ---
option(USE_ONNX_RUNTIME "Build with ONNX Runtime backend" ON)
option(USE_TENSORRT "Build with TensorRT backend" OFF)

if(NOT USE_ONNX_RUNTIME AND NOT USE_TENSORRT)
    message(FATAL_ERROR "At least one backend must be enabled: USE_ONNX_RUNTIME or USE_TENSORRT")
endif()

message(STATUS "Backend: ONNX Runtime=${USE_ONNX_RUNTIME}  TensorRT=${USE_TENSORRT}")

# --- ONNX Runtime ---
if(USE_ONNX_RUNTIME)
    set(ORT_VERSION "1.21.0")
    set(ORT_ARCHIVE_BASENAME "onnxruntime-linux-x64-${ORT_VERSION}")
    set(ORT_DEPS_DIR "${CMAKE_BINARY_DIR}/_deps")
    set(ORT_INSTALL_DIR "${ORT_DEPS_DIR}/${ORT_ARCHIVE_BASENAME}")

    if(NOT EXISTS "${ORT_INSTALL_DIR}/include/onnxruntime_cxx_api.h")
        set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_ARCHIVE_BASENAME}.tgz")
        set(ORT_DOWNLOAD_PATH "${ORT_DEPS_DIR}/${ORT_ARCHIVE_BASENAME}.tgz")
        file(MAKE_DIRECTORY "${ORT_DEPS_DIR}")
        if(NOT EXISTS "${ORT_DOWNLOAD_PATH}")
            message(STATUS "Downloading ONNX Runtime ${ORT_VERSION}...")
            file(DOWNLOAD ${ORT_URL} ${ORT_DOWNLOAD_PATH} SHOW_PROGRESS TIMEOUT 600 STATUS dl_status)
            list(GET dl_status 0 dl_code)
            if(NOT dl_code EQUAL 0)
                list(GET dl_status 1 dl_msg)
                message(FATAL_ERROR "Download failed: ${dl_msg}")
            endif()
        endif()
        execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf "${ORT_DOWNLOAD_PATH}"
                        WORKING_DIRECTORY "${ORT_DEPS_DIR}" RESULT_VARIABLE extract_result)
        if(NOT extract_result EQUAL 0)
            message(FATAL_ERROR "Extraction failed")
        endif()
    endif()

    set(ONNXRUNTIME_INCLUDE_DIR "${ORT_INSTALL_DIR}/include")
    set(ONNXRUNTIME_LIBRARY "${ORT_INSTALL_DIR}/lib/libonnxruntime.so.${ORT_VERSION}")
endif()

# --- TensorRT ---
if(USE_TENSORRT)
    set(TRT_MAJOR "10")
    set(TRT_MINOR ".13")
    set(TRT_PATCH ".3")
    set(TRT_BUILD ".9")
    set(TRT_VERSION "${TRT_MAJOR}${TRT_MINOR}${TRT_PATCH}${TRT_BUILD}")
    set(TRT_DEPS_DIR "${CMAKE_BINARY_DIR}/_deps")
    set(TRT_INSTALL_DIR "${TRT_DEPS_DIR}/TensorRT-${TRT_VERSION}")

    if(NOT EXISTS "${TRT_INSTALL_DIR}/include/NvInfer.h")
        set(TRT_URL "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/${TRT_MAJOR}${TRT_MINOR}${TRT_PATCH}/tars/TensorRT-${TRT_VERSION}.Linux.x86_64-gnu.cuda-13.0.tar.gz")
        set(TRT_DOWNLOAD_PATH "${TRT_DEPS_DIR}/TensorRT-${TRT_VERSION}.tar.gz")
        file(MAKE_DIRECTORY "${TRT_DEPS_DIR}")
        if(NOT EXISTS "${TRT_DOWNLOAD_PATH}")
            message(STATUS "Downloading TensorRT ${TRT_VERSION}...")
            file(DOWNLOAD ${TRT_URL} ${TRT_DOWNLOAD_PATH} SHOW_PROGRESS TIMEOUT 600 STATUS dl_status)
            list(GET dl_status 0 dl_code)
            if(NOT dl_code EQUAL 0)
                list(GET dl_status 1 dl_msg)
                message(FATAL_ERROR "Download failed: ${dl_msg}")
            endif()
        endif()
        execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf "${TRT_DOWNLOAD_PATH}"
                        WORKING_DIRECTORY "${TRT_DEPS_DIR}" RESULT_VARIABLE extract_result)
        if(NOT extract_result EQUAL 0)
            message(FATAL_ERROR "Extraction failed")
        endif()
    endif()

    set(TENSORRT_INCLUDE_DIR "${TRT_INSTALL_DIR}/include")
    set(TENSORRT_LIBRARY "${TRT_INSTALL_DIR}/lib/libnvinfer.so")
    set(TENSORRT_ONNX_PARSER "${TRT_INSTALL_DIR}/lib/libnvonnxparser.so")
    find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h
        HINTS /usr/local/cuda/include /usr/local/cuda-13/include
              /usr/include /usr/include/aarch64-linux-gnu)
    if(NOT CUDA_INCLUDE_DIR)
        message(FATAL_ERROR "CUDA headers not found (cuda_runtime_api.h)")
    endif()
    find_library(CUDA_RUNTIME_LIBRARY cudart
        HINTS /usr/local/cuda/lib64 /usr/local/cuda/targets/sbsa-linux/lib
              /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
    if(NOT CUDA_RUNTIME_LIBRARY)
        message(FATAL_ERROR "CUDA runtime not found")
    endif()
endif()

# --- System dependencies ---
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(Threads REQUIRED)
find_package(OpenGL REQUIRED COMPONENTS OpenGL EGL)

# --- Assimp (system install preferred; auto-download fallback) ---
find_package(assimp QUIET)
if(NOT assimp_FOUND)
    message(STATUS "assimp not found on system — fetching via FetchContent")
    include(FetchContent)
    FetchContent_Declare(assimp
        GIT_REPOSITORY https://github.com/assimp/assimp.git
        GIT_TAG        v5.3.1
        GIT_SHALLOW    TRUE
    )
    set(ASSIMP_BUILD_TESTS          OFF CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_ASSIMP_TOOLS   OFF CACHE BOOL "" FORCE)
    set(ASSIMP_INSTALL              OFF CACHE BOOL "" FORCE)
    set(ASSIMP_NO_EXPORT            ON  CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_STATIC_LIB     ON  CACHE BOOL "" FORCE)
    set(ASSIMP_BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(assimp)
endif()


# --- Eigen3 ---
include(FetchContent)
FetchContent_Declare(eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(eigen)

# --- GoogleTest ---
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG release-1.12.1
)
FetchContent_MakeAvailable(googletest)

# --- Google Benchmark (opt-in) ---
option(BENCHMARKS "Build benchmark targets" OFF)
if(BENCHMARKS)
    FetchContent_Declare(googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.1
    )
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googlebenchmark)
endif()

# --- Source files ---
set(SOURCE_DIR "${CMAKE_SOURCE_DIR}/src")
set(TEST_DIR "${CMAKE_SOURCE_DIR}/tests")

set(FP_SOURCES
    "${SOURCE_DIR}/config_io.cpp"
    "${SOURCE_DIR}/processing_utils.cpp"
    "${SOURCE_DIR}/rotation_grid.cpp"
    "${SOURCE_DIR}/mesh.cpp"
    "${SOURCE_DIR}/renderer.cpp"
    "${SOURCE_DIR}/pose_refiner.cpp"
    "${SOURCE_DIR}/pose_scorer.cpp"
    "${SOURCE_DIR}/foundation_pose_estimator.cpp"
    "${SOURCE_DIR}/backends/inference_backend.cpp"
)

if(USE_ONNX_RUNTIME)
    list(APPEND FP_SOURCES "${SOURCE_DIR}/backends/onnx_runtime_backend.cpp")
endif()
if(USE_TENSORRT)
    list(APPEND FP_SOURCES "${SOURCE_DIR}/backends/tensorrt_backend.cpp")
endif()

# --- Library ---
add_library(fp_inference_lib STATIC ${FP_SOURCES})
target_compile_options(fp_inference_lib PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(fp_inference_lib PUBLIC "${SOURCE_DIR}")
target_include_directories(fp_inference_lib SYSTEM PUBLIC
    "${OpenCV_INCLUDE_DIRS}"
)
target_link_libraries(fp_inference_lib PUBLIC
    "${OpenCV_LIBS}"
    Threads::Threads
    OpenGL::GL
    OpenGL::EGL
    assimp::assimp
    Eigen3::Eigen
)

if(USE_ONNX_RUNTIME)
    target_include_directories(fp_inference_lib SYSTEM PUBLIC "${ONNXRUNTIME_INCLUDE_DIR}")
    target_compile_definitions(fp_inference_lib PUBLIC USE_ONNX_RUNTIME)
    target_link_libraries(fp_inference_lib PUBLIC "${ONNXRUNTIME_LIBRARY}")
    add_custom_command(TARGET fp_inference_lib POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_LIBRARY}" "${CMAKE_BINARY_DIR}"
        COMMENT "Copying ONNX Runtime library")
endif()

if(USE_TENSORRT)
    target_include_directories(fp_inference_lib SYSTEM PUBLIC
        "${TENSORRT_INCLUDE_DIR}" "${CUDA_INCLUDE_DIR}")
    target_compile_definitions(fp_inference_lib PUBLIC USE_TENSORRT)
    target_link_libraries(fp_inference_lib PUBLIC
        "${TENSORRT_LIBRARY}" "${TENSORRT_ONNX_PARSER}" "${CUDA_RUNTIME_LIBRARY}")
    get_filename_component(TRT_LIB_DIR "${TENSORRT_LIBRARY}" DIRECTORY)
    set_target_properties(fp_inference_lib PROPERTIES
        BUILD_RPATH "${TRT_LIB_DIR}" INSTALL_RPATH "${TRT_LIB_DIR}")
endif()

# --- Main application ---
add_executable(inference_app "${SOURCE_DIR}/main.cpp")
target_compile_options(inference_app PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(inference_app PRIVATE fp_inference_lib)

# --- Sequence demo (upstream run_demo.py equivalent: register -> track -> overlay) ---
add_executable(demo_app "${SOURCE_DIR}/demo_app.cpp")
target_compile_options(demo_app PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(demo_app PRIVATE fp_inference_lib)

# --- Overlay demo (renderer exercise / pose-driven AR overlay) ---
add_executable(overlay_app "${SOURCE_DIR}/overlay_app.cpp")
target_compile_options(overlay_app PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(overlay_app PRIVATE fp_inference_lib)

# --- Unit tests ---
add_executable(unit_tests
    "${TEST_DIR}/unit/test_processing_utils.cpp"
    "${TEST_DIR}/unit/test_pipeline_parity.cpp"
)
target_compile_options(unit_tests PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(unit_tests PRIVATE fp_inference_lib gtest gtest_main gmock)

# --- Integration tests ---
add_executable(integration_tests "${TEST_DIR}/integration/integration_test_foundation_pose.cpp")
target_compile_options(integration_tests PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(integration_tests PRIVATE fp_inference_lib gtest gtest_main)

# --- Benchmarks ---
if(BENCHMARKS)
    add_executable(benchmarks "${TEST_DIR}/benchmark/bench_processing.cpp")
    target_compile_options(benchmarks PRIVATE ${PROJECT_WARNING_FLAGS})
    target_link_libraries(benchmarks PRIVATE fp_inference_lib benchmark::benchmark)
endif()

enable_testing()
add_test(NAME UnitTests COMMAND unit_tests)
add_test(NAME IntegrationTests COMMAND integration_tests WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS unit_tests integration_tests
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
