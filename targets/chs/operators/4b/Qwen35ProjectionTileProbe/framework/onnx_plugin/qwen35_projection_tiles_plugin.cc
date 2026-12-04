#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35ProjectionTile(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("MatMulFp16AccFp32")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16AccFp32")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionWideW4Group32ResidualCarrier")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionWideW4Group32ResidualCarrier")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionWideW4Group128ResidualCarrier")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionWideW4Group128ResidualCarrier")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW4Group128ResidualCarrierL1Resident")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW4Group128ResidualCarrierL1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionWideW4A16Group128Carrier")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionWideW4A16Group128Carrier")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW4A16Group128CompactScaleCarrier")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW4A16Group128CompactScaleCarrier")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionWideW8Group128Carrier")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionWideW8Group128Carrier")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionWideW8Group128CarrierRow0")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionWideW8Group128CarrierRow0")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW8Group128CarrierN8192L1Resident")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW8Group128CarrierN8192L1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1Resident")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW8Group128CarrierN8192PanelPackedL1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW8Group128CarrierK2560L1Resident")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW8Group128CarrierK2560L1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW8Group128CarrierK2560L1MCompletionEvent")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW8Group128CarrierN2560L1Resident")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW8Group128CarrierN2560L1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1Resident")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionWideW8Group128CarrierN2560PanelPackedL1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionWideM64W8Group128Carrier")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionWideM64W8Group128Carrier")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedW8Group128Carrier")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedW8Group128Carrier")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedW8Group128")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedW8Group128")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePacked")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePacked")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedK4096")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedK4096")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64K4096")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64K4096")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedK9216")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedK9216")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64K9216")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64K9216")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN32")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN32")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN32Pair")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN32Pair")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN32PairPrepared")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN32PairPrepared")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN1024")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN1024")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionSourceFp16N1024")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionSourceFp16N1024")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64N1024")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64N1024")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64N32")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64N32")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedK4096N2560")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedK4096N2560")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedK4096N2560L1Resident")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedK4096N2560L1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64K4096N2560")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64K4096N2560")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedK9216N2560")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedK9216N2560")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64K9216N2560")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64K9216N2560")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM128K20480N2560")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM128K20480N2560")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCube")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35DFlashProjectionTilePackedM128K20480N2560NativeCube")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCube")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35DFlashProjectionTilePackedM16K20480N2560NativeCube")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN4096")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN4096")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionSourceFp16N4096")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionSourceFp16N4096")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN4096L1Resident")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN4096L1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN4096L1ResidentRow0")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN4096L1ResidentRow0")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64N4096")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64N4096")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN8192")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN8192")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN8192L1Resident")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN8192L1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP(
    "Qwen35ProjectionTilePackedN8192PanelPackedL1Resident")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35ProjectionTilePackedN8192PanelPackedL1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN8192PairL1Resident")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN8192PairL1Resident")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN8192L1ResidentRow0")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN8192L1ResidentRow0")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64N8192")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64N8192")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedN9216")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedN9216")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTilePackedM64N9216")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTilePackedM64N9216")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);

REGISTER_CUSTOM_OP("Qwen35ProjectionTileOutIn")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35ProjectionTileOutIn")
    .ParseParamsByOperatorFn(ParseQwen35ProjectionTile);
}  // namespace domi
