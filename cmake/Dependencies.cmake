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
if(DEFINED BUILD_TESTING)
    set(_FOUNDATIONPOSE_HAD_BUILD_TESTING ON)
    set(_FOUNDATIONPOSE_SAVED_BUILD_TESTING "${BUILD_TESTING}")
else()
    set(_FOUNDATIONPOSE_HAD_BUILD_TESTING OFF)
endif()
# Eigen uses BUILD_TESTING to decide whether to register its own test suite.
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(eigen)
if(_FOUNDATIONPOSE_HAD_BUILD_TESTING)
    set(BUILD_TESTING "${_FOUNDATIONPOSE_SAVED_BUILD_TESTING}" CACHE BOOL "" FORCE)
else()
    unset(BUILD_TESTING CACHE)
    unset(BUILD_TESTING)
endif()
unset(_FOUNDATIONPOSE_HAD_BUILD_TESTING)
unset(_FOUNDATIONPOSE_SAVED_BUILD_TESTING)

# --- GoogleTest (only when tests are enabled) ---
if(FOUNDATIONPOSE_BUILD_TESTS)
    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)
endif()

# --- Google Benchmark (opt-in, requires tests) ---
option(BENCHMARKS "Build benchmark targets" OFF)
if(BENCHMARKS AND NOT FOUNDATIONPOSE_BUILD_TESTS)
    message(STATUS "BENCHMARKS ignored because FOUNDATIONPOSE_BUILD_TESTS is OFF")
endif()
if(FOUNDATIONPOSE_BUILD_TESTS AND BENCHMARKS)
    FetchContent_Declare(googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.1
    )
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googlebenchmark)
endif()
