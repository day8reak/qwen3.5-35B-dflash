#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(X90GqaLayout)
    TILING_DATA_FIELD_DEF(uint32_t, tokens);
    TILING_DATA_FIELD_DEF(uint32_t, columns);
    TILING_DATA_FIELD_DEF(uint32_t, head);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(X90PackGqa, X90GqaLayout)
REGISTER_TILING_DATA_CLASS(X90MergeGqa, X90GqaLayout)
REGISTER_TILING_DATA_CLASS(X90MergeGqaGateQuant, X90GqaLayout)
REGISTER_TILING_DATA_CLASS(X90WindowSoftmax, X90GqaLayout)
}
