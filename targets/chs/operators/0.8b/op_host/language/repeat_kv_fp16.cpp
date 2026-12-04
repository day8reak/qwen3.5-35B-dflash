#include <cstdint>
#include <cstdio>

#include "repeat_kv_fp16_tiling.h"
#include "register/op_def_registry.h"

namespace {
constexpr int64_t kKvHeads = 2;
constexpr int64_t kQHeads = 8;
constexpr int64_t kHeadDim = 256;

bool ShapeSupported(const gert::Shape &x)
{
    if (x.GetDimNum() != 4U || x.GetDim(0) != 1 ||
        x.GetDim(1) != kKvHeads || x.GetDim(3) != kHeadDim) {
        return false;
    }
    const int64_t sequence = x.GetDim(2);
    return sequence >= 16 && sequence <= 2080 && sequence % 16 == 0;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xStorage = context->GetInputShape(0);
    if (xStorage == nullptr || !ShapeSupported(xStorage->GetOriginShape())) {
        std::printf("[RepeatKvFp16] expected x=[1,2,S,256], "
                    "S=16..2080 and divisible by 16\n");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &x = xStorage->GetOriginShape();
    constexpr uint32_t blockDim = 4U;
    RepeatKvFp16TilingData tiling;
    tiling.set_sequence(static_cast<uint32_t>(x.GetDim(2)));
    tiling.set_headDim(static_cast<uint32_t>(kHeadDim));
    tiling.set_blockDim(blockDim);
    context->SetBlockDim(blockDim);
    if (context->SetTilingKey(1ULL) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x = context->GetInputShape(0);
    gert::Shape *y = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr || !ShapeSupported(*x)) {
        return GRAPH_FAILED;
    }
    y->SetDimNum(4);
    y->SetDim(0, 1);
    y->SetDim(1, kQHeads);
    y->SetDim(2, x->GetDim(2));
    y->SetDim(3, kHeadDim);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context->GetInputDataType(0) != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class RepeatKvFp16 : public OpDef {
public:
    explicit RepeatKvFp16(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};

OP_ADD(RepeatKvFp16);
}  // namespace ops
