#include "backend/api/types.h"
#include "external_cann/hiai_foundation/hiai_options.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>

// Each selected engine build gets a separate trace directory. The runner creates
// these with hiaiserver write access before starting the instrumented process.
extern "C" hiai::Status BuildOriginal(OH_NNCompilation*)
    asm("__real__ZN4hiai28HIAI_NDK_NNCompilation_BuildEP16OH_NNCompilation");
extern "C" hiai::Status BuildWithProfile(OH_NNCompilation*)
    asm("__wrap__ZN4hiai28HIAI_NDK_NNCompilation_BuildEP16OH_NNCompilation");

hiai::Status BuildWithProfile(OH_NNCompilation* compilation)
{
    const char* root = std::getenv("X90_ENGINE_PROFILE_ROOT");
    if (root && *root) {
        static std::atomic<unsigned> count{0};
        const std::string dir = std::string(root) + "/graph_" + std::to_string(++count);
        void* lib = dlopen("/system/lib64/ndk/libhiai_foundation.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            std::fprintf(stderr, "HIAI profiling: %s\n", dlerror());
            return hiai::FAILURE;
        }
        auto enable = reinterpret_cast<decltype(&HMS_HiAIOptions_SetOmOptions)>(
            dlsym(lib, "HMS_HiAIOptions_SetOmOptions"));
        const auto rc = enable ? enable(compilation, HIAI_OM_TYPE_PROFILING, dir.c_str()) : OH_NN_FAILED;
        std::fprintf(stderr, "X90 profile directory %s rc=%d\n", dir.c_str(), static_cast<int>(rc));
        dlclose(lib);
        if (rc != OH_NN_SUCCESS) return hiai::FAILURE;
    }
    return BuildOriginal(compilation);
}
