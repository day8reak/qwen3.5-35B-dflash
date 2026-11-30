#include "backend/api/types.h"
#include "external_cann/hiai_foundation/hiai_options.h"

#include <cstdlib>
#include <cstring>

// GNU ld --wrap binds the call inside the pinned engine's static NDK backend.
// Keep the upstream C++ symbol signature for both the wrapper and its delegate.
extern "C" hiai::Status SetOriginalBandMode(OH_NNCompilation*, HiAI_BandMode)
    asm("__real__ZN4hiai32HIAI_NDK_HiAIOptions_SetBandModeEP16OH_NNCompilation13HiAI_BandMode");
extern "C" hiai::Status SetX90BandMode(OH_NNCompilation*, HiAI_BandMode)
    asm("__wrap__ZN4hiai32HIAI_NDK_HiAIOptions_SetBandModeEP16OH_NNCompilation13HiAI_BandMode");

hiai::Status SetX90BandMode(OH_NNCompilation* compilation, HiAI_BandMode mode)
{
    const char* enabled = std::getenv("CANN_LM_X90_DEFAULT_BAND");
    if (mode == HIAI_BANDMODE_HIGH && enabled && std::strcmp(enabled, "1") == 0) {
        mode = HIAI_BANDMODE_UNSET;
    }
    return SetOriginalBandMode(compilation, mode);
}
