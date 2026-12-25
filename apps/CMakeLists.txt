# --- Applications ---
# inference_app: single-frame / pair pose estimation CLI.
# demo_app: upstream run_demo.py equivalent (register -> track -> overlay).
# overlay_app: renderer exercise / pose-driven AR overlay.
foreach(app inference_app demo_app overlay_app)
    add_executable(${app} ${app}.cpp)
    set_target_properties(${app} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_compile_options(${app} PRIVATE ${PROJECT_WARNING_FLAGS})
    target_link_libraries(${app} PRIVATE fp_inference_lib)
endforeach()
