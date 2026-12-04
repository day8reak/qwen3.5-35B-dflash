#include <cstdint>
#include <cstdio>

#include "mat_mul_fp16_nz_top_k16_tiling.h"
#include "register/op_def_registry.h"

namespace {
constexpr int64_t kCarrierWidth = 32;

bool ExtractShape(const gert::Shape& x_shape, const gert::Shape& weight_shape,
                  uint64_t& m, uint64_t& k, uint64_t& n) {
  if (x_shape.GetDimNum() < 2U || weight_shape.GetDimNum() != 2U) {
    return false;
  }
  const int64_t x_k = x_shape.GetDim(x_shape.GetDimNum() - 1U);
  const int64_t weight_n = weight_shape.GetDim(0U);
  const int64_t weight_k = weight_shape.GetDim(1U);
  if (x_k != 1024 || weight_k != x_k || weight_n < 16 ||
      weight_n % 64 != 0) {
    return false;
  }
  m = 1U;
  for (size_t i = 0; i + 1U < x_shape.GetDimNum(); ++i) {
    const int64_t dim = x_shape.GetDim(i);
    if (dim <= 0) return false;
    m *= static_cast<uint64_t>(dim);
  }
  k = static_cast<uint64_t>(x_k);
  n = static_cast<uint64_t>(weight_n);
  return m >= 1U && m <= 64U;
}

bool SetOutputShape(const gert::Shape& x_shape, gert::Shape* output) {
  if (output == nullptr || x_shape.GetDimNum() < 2U) return false;
  int64_t rows = 1;
  for (size_t i = 0; i + 1U < x_shape.GetDimNum(); ++i) {
    rows *= x_shape.GetDim(i);
  }
  if (rows <= 0) return false;
  output->SetDimNum(1U);
  output->SetDim(0U, rows * kCarrierWidth);
  return true;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
  const auto* x_storage = context->GetInputShape(0);
  const auto* weight_storage = context->GetInputShape(1);
  if (x_storage == nullptr || weight_storage == nullptr) {
    return ge::GRAPH_FAILED;
  }
  uint64_t m = 0U;
  uint64_t k = 0U;
  uint64_t n = 0U;
  if (!ExtractShape(x_storage->GetOriginShape(),
                    weight_storage->GetOriginShape(), m, k, n)) {
    std::printf("[MatMulFp16NzTopK16] unsupported x/weight shape\n");
    return ge::GRAPH_FAILED;
  }
  MatMulFp16NzTopK16TilingData tiling;
  tiling.set_m(static_cast<uint32_t>(m));
  tiling.set_n(static_cast<uint32_t>(n));
  tiling.set_k(static_cast<uint32_t>(k));
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  context->SetBlockDim(1U);
  context->GetWorkspaceSizes(1)[0] = 0U;
  std::printf("[MatMulFp16NzTopK16] M=%llu K=%llu N=%llu\n",
              static_cast<unsigned long long>(m),
              static_cast<unsigned long long>(k),
              static_cast<unsigned long long>(n));
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context) {
  const gert::Shape* x_shape = context->GetInputShape(0);
  const gert::Shape* weight_shape = context->GetInputShape(1);
  gert::Shape* carrier_shape = context->GetOutputShape(0);
  if (x_shape == nullptr || weight_shape == nullptr ||
      x_shape->GetDimNum() < 2U || weight_shape->GetDimNum() != 2U ||
      x_shape->GetDim(x_shape->GetDimNum() - 1U) != weight_shape->GetDim(1U) ||
      !SetOutputShape(*x_shape, carrier_shape)) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context) {
  if (context->GetInputDataType(0) != DT_FLOAT16 ||
      context->GetInputDataType(1) != DT_FLOAT16) {
    return GRAPH_FAILED;
  }
  context->SetOutputDataType(0, DT_INT32);
  return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class MatMulFp16NzTopK16 : public OpDef {
 public:
  explicit MatMulFp16NzTopK16(const char* name) : OpDef(name) {
    this->Input("x").ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Input("weight").ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Output("candidate_carrier").ParamType(REQUIRED)
        .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    this->Attr("top_k").Int(16);
    this->SetInferShape(ge::InferShape);
    this->SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("kirin9030");
  }
};

OP_ADD(MatMulFp16NzTopK16);
}  // namespace ops
