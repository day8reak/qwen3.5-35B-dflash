cmake_minimum_required(VERSION 3.16)
project(cpro_engine_bandwidth LANGUAGES C CXX)

set(CANN_ENGINE_ROOT "" CACHE PATH "Path to cann_local_lm/engine in the pinned engine source")
if(NOT EXISTS "${CANN_ENGINE_ROOT}/ohos/CMakeLists.txt")
    message(FATAL_ERROR "Pass -DCANN_ENGINE_ROOT pointing to cann_local_lm/engine")
endif()

add_subdirectory("${CANN_ENGINE_ROOT}/ohos" engine)
target_sources(cann_lm_engine PRIVATE x90_bandwidth.cpp)
target_link_options(cann_lm_engine PRIVATE
    "-Wl,--wrap=_ZN4hiai32HIAI_NDK_HiAIOptions_SetBandModeEP16OH_NNCompilation13HiAI_BandMode")
