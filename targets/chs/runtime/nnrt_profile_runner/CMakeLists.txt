cmake_minimum_required(VERSION 3.16)
project(nnrt_profile_runner LANGUAGES CXX)

add_executable(nnrt_profile_runner
    ../nnrt_offline_runner.cpp
)

target_compile_features(nnrt_profile_runner PRIVATE cxx_std_17)
target_compile_options(nnrt_profile_runner PRIVATE
    -Wall
    -Wextra
    -Werror
    # The HarmonyOS Native SDK toolchain injects --gcc-toolchain for every
    # compile.  Clang 15 may diagnose it as unused even though it is part of
    # the SDK's target contract; keep source warnings fatal without turning
    # that toolchain-owned diagnostic into a build failure.
    -Wno-unused-command-line-argument
)
target_link_libraries(nnrt_profile_runner PRIVATE
    neural_network_runtime
    neural_network_core
    ${CMAKE_DL_LIBS}
)
