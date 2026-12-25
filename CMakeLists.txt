cmake_minimum_required(VERSION 3.18)
project(foundation_pose_inference CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(FOUNDATIONPOSE_IS_TOP_LEVEL ON)
else()
    set(FOUNDATIONPOSE_IS_TOP_LEVEL OFF)
endif()

option(FOUNDATIONPOSE_BUILD_APPS "Build foundationpose applications" ${FOUNDATIONPOSE_IS_TOP_LEVEL})
option(FOUNDATIONPOSE_BUILD_TESTS "Build foundationpose tests and benchmarks" ${FOUNDATIONPOSE_IS_TOP_LEVEL})

include(cmake/Dependencies.cmake)

if(FOUNDATIONPOSE_BUILD_TESTS)
    enable_testing()
endif()

add_subdirectory(src)
if(FOUNDATIONPOSE_BUILD_APPS)
    add_subdirectory(apps)
endif()
if(FOUNDATIONPOSE_BUILD_TESTS)
    add_subdirectory(tests)
endif()
