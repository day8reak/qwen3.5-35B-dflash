#include "qwen35_gated_mlp_silu_mul_tiling.h"

#include "register/op_def_registry.h"

extern "C" __attribute__((visibility("default"))) int TbeLoadSoAndSaveToRegistry(const char *)
{
    return 0;
}

namespace {
constexpr int64_t kColumns = 9216;
constexpr uint32_t kTileElements = 1024;
constexpr uint32_t kTilesPerRow =
    static_cast<uint32_t>(kColumns) / kTileElements;

bool IsSupportedRows(int64_t rows)
{
    return rows == 1 || rows == 2 || rows == 4 || rows == 8 ||
        rows == 16 || rows == 32 || rows == 64 || rows == 128 ||
        rows == 256;
}

bool HasFullWidthShape(const gert::Shape &shape, int64_t rows)
{
    return shape.GetDimNum() == 2 && shape.GetDim(0) == rows &&
        shape.GetDim(1) == kColumns;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingQwen35GatedMlpSiluMul(
    gert::TilingContext *context)
{
    const gert::Shape gate = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape up = context->GetInputShape(1)->GetOriginShape();
    if (gate.GetDimNum() != 2 || !IsSupportedRows(gate.GetDim(0)) ||
        !HasFullWidthShape(gate, gate.GetDim(0)) ||
        !HasFullWidthShape(up, gate.GetDim(0))) {
        printf(
            "Qwen35GatedMlpSiluMul: gate and up must both be [T,9216] "
            "with T in {1,2,4,8,16,32,64,128,256}\n");
        return ge::GRAPH_FAILED;
    }
    const uint32_t rows = static_cast<uint32_t>(gate.GetDim(0));
    const uint32_t tileCount = rows * kTilesPerRow;

    Qwen35GatedMlpSiluMulTilingData tiling;
    tiling.set_rows(rows);
    tiling.set_columns(static_cast<uint32_t>(kColumns));
    tiling.set_tile_elements(kTileElements);
    tiling.set_tile_count(tileCount);
    context->SetBlockDim(1);
    tiling.SaveToBuffer(
        context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    printf(
        "Qwen35GatedMlpSiluMul: rows=%u columns=9216 tile=1024 "
        "count=%u blockDim=1\n",
        rows, tileCount);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *gate = context->GetInputShape(0);
    gert::Shape *output = context->GetOutputShape(0);
    *output = *gate;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Qwen35GatedMlpSiluMul : public OpDef {
public:
    explicit Qwen35GatedMlpSiluMul(const char *name) : OpDef(name)
    {
        this->Input("gate").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("up").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("output").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingQwen35GatedMlpSiluMul);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(Qwen35GatedMlpSiluMul);
}  // namespace ops
