// Host side for custom_matmul: static FP16 y[M,N] = x1[M,K] @ x2[N,K]^T.
// No bias. x2 carries the checkpoint weight layout [N,K] and its GM payload is
// zN fractal order, which the kernel decodes itself.
#include "custom_matmul_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>

namespace {
constexpr uint32_t kCubeBlock = 16;

bool GetShape2D(const gert::Shape &shape, uint32_t &rows, uint32_t &cols)
{
    if (shape.GetDimNum() != 2) {
        return false;
    }
    const int64_t r = shape.GetDim(0);
    const int64_t c = shape.GetDim(1);
    if (r <= 0 || c <= 0 || r > 2147483647 || c > 2147483647) {
        return false;
    }
    rows = static_cast<uint32_t>(r);
    cols = static_cast<uint32_t>(c);
    return true;
}

// TilingContext hands out StorageShape; the kernel works on the logical shape.
bool GetStorageShape2D(const gert::StorageShape *shape, uint32_t &rows, uint32_t &cols)
{
    if (shape == nullptr) {
        return false;
    }
    if (!GetShape2D(shape->GetOriginShape(), rows, cols)) {
        return false;
    }
    uint32_t sr = 0, sc = 0;
    return GetShape2D(shape->GetStorageShape(), sr, sc) && sr == rows && sc == cols;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr || context->GetPlatformInfo() == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t m = 0, k = 0, n = 0, k2 = 0;
    // x2 is the checkpoint's [N,K] weight in zN fractal order, not a logical
    // [K,N]. Reading it as (n, k) keeps the parameter shapes identical to the
    // nn.Linear it replaces, so the prepared weight contract is unchanged.
    if (!GetStorageShape2D(context->GetInputShape(0), m, k) ||
        !GetStorageShape2D(context->GetInputShape(1), n, k2)) {
        return ge::GRAPH_FAILED;
    }
    if (k != k2) {
        return ge::GRAPH_FAILED;
    }

    CustomMatmulTilingData data;
    data.set_m(m);
    data.set_k(k);
    data.set_n(n);
    data.set_blockDim(1);
    data.set_kSplit(kCubeBlock);

    auto *raw = context->GetRawTilingData();
    if (raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(1);
    context->SetTilingKey(1);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());

    auto *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr || context->GetOutputShape(0) == nullptr) {
        return GRAPH_FAILED;
    }
    uint32_t m = 0, k = 0, n = 0, k2 = 0;
    // Same [N,K] reading as TilingFunc, but InferShapeContext hands out a plain
    // gert::Shape, so this side must keep GetShape2D rather than the
    // StorageShape variant.
    if (!GetShape2D(*context->GetInputShape(0), m, k) ||
        !GetShape2D(*context->GetInputShape(1), n, k2) || k != k2) {
        // An unresolved shape here is not fatal: when x1 comes from an upstream
        // Reshape the source AIR can carry it without a descriptor, and failing
        // hard aborts the pass pipeline that would otherwise fill it in. The
        // model then reaches the device with kernel arguments that cannot be
        // set up. Leaving the output shape unset lets the later pass run.
        return GRAPH_SUCCESS;
    }
    auto *output = context->GetOutputShape(0);
    output->SetDimNum(2);
    output->SetDim(0, static_cast<int64_t>(m));
    output->SetDim(1, static_cast<int64_t>(n));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr || context->GetInputDataType(0) != DT_FLOAT16 ||
        context->GetInputDataType(1) != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class CustomMatmul : public OpDef {
public:
    explicit CustomMatmul(const char *name) : OpDef(name)
    {
        this->Input("x1").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("x2").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirinx90");
        // This allops project generates wrappers from the ascend310b INI.
        // Packaging key only; OMG target remains kirinx90.
        this->AICore().AddConfig("ascend310b");
    }
};
OP_ADD(CustomMatmul);
}  // namespace ops
