# --- Unit tests ---
add_executable(unit_tests
    unit/test_processing_utils.cpp
    unit/test_pipeline_parity.cpp
    unit/test_model_contract.cpp
)
set_target_properties(unit_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(unit_tests PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(unit_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(unit_tests PRIVATE fp_inference_lib gtest gtest_main gmock)

# --- Integration tests ---
add_executable(integration_tests integration/integration_test_foundation_pose.cpp)
set_target_properties(integration_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_options(integration_tests PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(integration_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
if(USE_ONNX_RUNTIME)
    target_compile_definitions(integration_tests PRIVATE USE_ONNX_RUNTIME)
    target_include_directories(integration_tests SYSTEM PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
endif()
target_link_libraries(integration_tests PRIVATE fp_inference_lib gtest gtest_main)

# --- Benchmarks ---
if(BENCHMARKS)
    add_executable(benchmarks benchmark/bench_processing.cpp)
    set_target_properties(benchmarks PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_compile_options(benchmarks PRIVATE ${PROJECT_WARNING_FLAGS})
    target_link_libraries(benchmarks PRIVATE fp_inference_lib benchmark::benchmark)
endif()

add_test(NAME UnitTests COMMAND unit_tests)
add_test(NAME IntegrationTests COMMAND integration_tests WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS unit_tests integration_tests
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
