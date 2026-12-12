cmake_minimum_required(VERSION 3.16)
project(qwen3_5_35b_a3b_w4a8_target LANGUAGES CXX)
set(ENGINE_DIR "" CACHE PATH "Unmodified cann-local-lm engine source directory")
set(ENGINE_LIBRARY "" CACHE FILEPATH "Upstream libcann_lm_engine.so built for OpenHarmony")
add_executable(generate generate.cpp qwen3_5_35b_a3b_w4a8.cpp)
target_compile_features(generate PRIVATE cxx_std_17)
target_include_directories(generate PRIVATE "${ENGINE_DIR}" "${ENGINE_DIR}/backend/api")
target_link_libraries(generate PRIVATE "${ENGINE_LIBRARY}" m)

# Optional board checks use the same model adapter as the production command.
foreach(check IN ITEMS capture_padding_logits measure_target_latency measure_prefill_long measure_shared_weights)
    add_executable(${check} EXCLUDE_FROM_ALL
        ../tests/${check}.cpp qwen3_5_35b_a3b_w4a8.cpp)
    target_compile_features(${check} PRIVATE cxx_std_17)
    target_include_directories(${check} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}" "${ENGINE_DIR}" "${ENGINE_DIR}/backend/api")
    target_link_libraries(${check} PRIVATE "${ENGINE_LIBRARY}" m)
endforeach()
