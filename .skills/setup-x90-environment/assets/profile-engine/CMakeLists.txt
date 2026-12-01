cmake_minimum_required(VERSION 3.18)
project(x90_profile_engine LANGUAGES C CXX)
add_subdirectory("${CANN_ENGINE_ROOT}/ohos" engine)
target_sources(cann_lm_engine PRIVATE profile.cpp)
target_link_options(cann_lm_engine PRIVATE
    "-Wl,--wrap=_ZN4hiai28HIAI_NDK_NNCompilation_BuildEP16OH_NNCompilation")
