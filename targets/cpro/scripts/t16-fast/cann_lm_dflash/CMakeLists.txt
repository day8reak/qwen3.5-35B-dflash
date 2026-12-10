cmake_minimum_required(VERSION 3.16)
project(dflash_cann_lm_bench LANGUAGES CXX)

set(ENGINE_DIR "" CACHE PATH "Unmodified cann-local-lm engine source directory")
set(ENGINE_LIBRARY "" CACHE FILEPATH "Upstream libcann_lm_engine.so built for OpenHarmony")

add_executable(dflash_cann_lm_bench dflash_cann_lm_bench.cpp)
target_compile_features(dflash_cann_lm_bench PRIVATE cxx_std_17)
target_compile_options(dflash_cann_lm_bench PRIVATE -O3 -march=armv8.2-a+fp16 -Wall -Wextra)
target_include_directories(dflash_cann_lm_bench PRIVATE
    "${ENGINE_DIR}"
    "${ENGINE_DIR}/backend/api"
)
target_link_libraries(dflash_cann_lm_bench PRIVATE "${ENGINE_LIBRARY}" pthread m)
