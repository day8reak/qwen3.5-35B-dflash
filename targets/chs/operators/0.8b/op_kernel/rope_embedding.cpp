#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMaxSeqLen = 64;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kRotaryDim = 64;
constexpr uint32_t kHalfRotaryDim = 32;
constexpr uint32_t kMaxQHeads = 16;
constexpr uint32_t kMaxKHeads = 4;
constexpr uint32_t kMaxTileRows = 64;
constexpr uint32_t kBufferCount = 2;

__aicore__ inline void RotateTile(
    __ubuf__ half *data, __ubuf__ half *cosTable,
    __ubuf__ half *sinTable, uint32_t firstToken,
    uint16_t rows, uint32_t tableRowStride)
{
    __VEC_SCOPE__ {
        uint32_t rotaryHalfCount = kHalfRotaryDim;
        MicroAPI::MaskReg rotaryHalf =
            MicroAPI::UpdateMask<half>(rotaryHalfCount);
        for (uint16_t row = 0; row < rows; ++row) {
            __ubuf__ half *dataRow = data + row * kHeadDim;
            __ubuf__ half *cosRow =
                cosTable + (firstToken + row * tableRowStride) * kRotaryDim;
            __ubuf__ half *sinRow =
                sinTable + (firstToken + row * tableRowStride) * kRotaryDim;

            MicroAPI::RegTensor<half> xFirst;
            MicroAPI::RegTensor<half> xSecond;
            MicroAPI::RegTensor<half> cosFirst;
            MicroAPI::RegTensor<half> cosSecond;
            MicroAPI::RegTensor<half> sinFirst;
            MicroAPI::RegTensor<half> sinSecond;
            MicroAPI::RegTensor<half> outFirst;
            MicroAPI::RegTensor<half> outSecond;
            MicroAPI::RegTensor<half> product;
            MicroAPI::DataCopy(xFirst, dataRow);
            MicroAPI::DataCopy(xSecond, dataRow + kHalfRotaryDim);
            MicroAPI::DataCopy(cosFirst, cosRow);
            MicroAPI::DataCopy(cosSecond, cosRow + kHalfRotaryDim);
            MicroAPI::DataCopy(sinFirst, sinRow);
            MicroAPI::DataCopy(sinSecond, sinRow + kHalfRotaryDim);

            MicroAPI::Mul(outFirst, xFirst, cosFirst, rotaryHalf);
            MicroAPI::Mul(product, xSecond, sinFirst, rotaryHalf);
            MicroAPI::Sub(outFirst, outFirst, product, rotaryHalf);
            MicroAPI::Mul(outSecond, xSecond, cosSecond, rotaryHalf);
            MicroAPI::Mul(product, xFirst, sinSecond, rotaryHalf);
            MicroAPI::Add(outSecond, outSecond, product, rotaryHalf);
            MicroAPI::DataCopy(dataRow, outFirst, rotaryHalf);
            MicroAPI::DataCopy(
                dataRow + kHalfRotaryDim, outSecond, rotaryHalf);
        }
    }
}

__aicore__ inline void ResolveUnit(
    uint32_t unit, uint32_t seqTiles, uint32_t qUnits,
    uint32_t qHeads, uint32_t kHeads,
    uint32_t seqLen, uint32_t tileRows,
    __gm__ half *qGm, __gm__ half *kGm,
    __gm__ half *qOutGm, __gm__ half *kOutGm,
    __gm__ half *&input, __gm__ half *&output,
    uint32_t &firstToken, uint32_t &inputHeads)
{
    const bool isQ = unit < qUnits;
    const uint32_t localUnit = isQ ? unit : unit - qUnits;
    const uint32_t head = localUnit / seqTiles;
    const uint32_t tile = localUnit % seqTiles;
    firstToken = tile * tileRows;
    inputHeads = isQ ? qHeads : kHeads;
    const uint64_t inputOffset =
        (static_cast<uint64_t>(firstToken) * inputHeads + head) * kHeadDim;
    const uint64_t outputOffset =
        (static_cast<uint64_t>(head) * seqLen + firstToken) * kHeadDim;
    input = (isQ ? qGm : kGm) + inputOffset;
    output = (isQ ? qOutGm : kOutGm) + outputOffset;
}

__aicore__ inline void RopeEmbeddingDirect(
    GM_ADDR q, GM_ADDR k, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR qOut, GM_ADDR kOut, uint32_t seqLen,
    uint32_t qHeads, uint32_t kHeads, uint32_t tileRows,
    uint32_t blockIdx, uint32_t blockDim)
{
    // UB map in half elements: cos[4096], sin[4096], then two 64x256 tiles.
    __ubuf__ half *cosUb = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *sinUb = cosUb + kMaxSeqLen * kRotaryDim;
    __ubuf__ half *tileBase = sinUb + kMaxSeqLen * kRotaryDim;
    __gm__ half *qGm = reinterpret_cast<__gm__ half *>(q);
    __gm__ half *kGm = reinterpret_cast<__gm__ half *>(k);
    __gm__ half *cosGm = reinterpret_cast<__gm__ half *>(cos);
    __gm__ half *sinGm = reinterpret_cast<__gm__ half *>(sin);
    __gm__ half *qOutGm = reinterpret_cast<__gm__ half *>(qOut);
    __gm__ half *kOutGm = reinterpret_cast<__gm__ half *>(kOut);

    const uint16_t tableBlocks =
        static_cast<uint16_t>(seqLen * kRotaryDim / 16U);
    const uint16_t tileBlocks =
        static_cast<uint16_t>(tileRows * kHeadDim / 16U);
    const uint32_t seqTiles = seqLen / tileRows;
    const uint32_t qUnits = qHeads * seqTiles;
    const uint32_t totalUnits = (qHeads + kHeads) * seqTiles;
    if (blockIdx >= totalUnits) {
        return;
    }
    const uint32_t localUnits =
        (totalUnits - blockIdx + blockDim - 1U) / blockDim;
    copy_gm_to_ubuf(cosUb, cosGm, 0, 1, tableBlocks, 0, 0);
    copy_gm_to_ubuf(sinUb, sinGm, 0, 1, tableBlocks, 0, 0);

    __gm__ half *firstInput = nullptr;
    __gm__ half *firstOutput = nullptr;
    uint32_t firstToken = 0;
    uint32_t firstInputHeads = 0;
    ResolveUnit(blockIdx, seqTiles, qUnits, qHeads, kHeads, seqLen, tileRows,
        qGm, kGm, qOutGm, kOutGm,
        firstInput, firstOutput, firstToken, firstInputHeads);
    constexpr uint16_t rowBlocks = kHeadDim / 16U;
    copy_gm_to_ubuf(tileBase, firstInput, 0, (uint16_t)tileRows,
        rowBlocks, (uint16_t)((firstInputHeads - 1U) * rowBlocks), 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    for (uint32_t localUnit = 0; localUnit < localUnits; ++localUnit) {
        const uint32_t unit = blockIdx + localUnit * blockDim;
        const uint32_t slot = localUnit & 1U;
        const uint32_t nextLocalUnit = localUnit + 1U;
        if (nextLocalUnit < localUnits) {
            const uint32_t nextUnit = blockIdx + nextLocalUnit * blockDim;
            const uint32_t nextSlot = nextLocalUnit & 1U;
            if (localUnit > 0U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2,
                    static_cast<event_t>(nextSlot));
            }
            __gm__ half *nextInput = nullptr;
            __gm__ half *nextOutput = nullptr;
            uint32_t nextToken = 0;
            uint32_t nextInputHeads = 0;
            ResolveUnit(nextUnit, seqTiles, qUnits, qHeads, kHeads,
                seqLen, tileRows,
                qGm, kGm, qOutGm, kOutGm,
                nextInput, nextOutput, nextToken, nextInputHeads);
            copy_gm_to_ubuf(
                tileBase + nextSlot * kMaxTileRows * kHeadDim,
                nextInput, 0, (uint16_t)tileRows, rowBlocks,
                (uint16_t)((nextInputHeads - 1U) * rowBlocks), 0);
            set_flag(PIPE_MTE2, PIPE_V,
                static_cast<event_t>(nextSlot));
        }

        wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
        __gm__ half *currentInput = nullptr;
        __gm__ half *currentOutput = nullptr;
        uint32_t currentToken = 0;
        uint32_t currentInputHeads = 0;
        ResolveUnit(unit, seqTiles, qUnits, qHeads, kHeads, seqLen, tileRows,
            qGm, kGm, qOutGm, kOutGm,
            currentInput, currentOutput, currentToken, currentInputHeads);
        __ubuf__ half *tile =
            tileBase + slot * kMaxTileRows * kHeadDim;
        RotateTile(tile, cosUb, sinUb, currentToken,
            static_cast<uint16_t>(tileRows), 1U);

        const bool slotWillBeReused =
            localUnit + kBufferCount < localUnits;
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(slot));
        copy_ubuf_to_gm(
            currentOutput, tile, 0, 1, tileBlocks, 0, 0);
        if (slotWillBeReused) {
            set_flag(PIPE_MTE3, PIPE_MTE2,
                static_cast<event_t>(slot));
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}

__aicore__ inline void RopeEmbeddingDecode(
    GM_ADDR q, GM_ADDR k, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR qOut, GM_ADDR kOut, uint32_t qHeads, uint32_t kHeads)
{
    // Decode stages all heads so Q and K each need one GM transfer.
    __ubuf__ half *cosUb = reinterpret_cast<__ubuf__ half *>(get_imm(0));
    __ubuf__ half *sinUb = cosUb + kMaxSeqLen * kRotaryDim;
    __ubuf__ half *qUb = sinUb + kMaxSeqLen * kRotaryDim;
    __ubuf__ half *kUb = qUb + kMaxQHeads * kHeadDim;
    __gm__ half *qGm = reinterpret_cast<__gm__ half *>(q);
    __gm__ half *kGm = reinterpret_cast<__gm__ half *>(k);
    __gm__ half *cosGm = reinterpret_cast<__gm__ half *>(cos);
    __gm__ half *sinGm = reinterpret_cast<__gm__ half *>(sin);
    __gm__ half *qOutGm = reinterpret_cast<__gm__ half *>(qOut);
    __gm__ half *kOutGm = reinterpret_cast<__gm__ half *>(kOut);

    copy_gm_to_ubuf(cosUb, cosGm, 0, 1, kRotaryDim / 16U, 0, 0);
    copy_gm_to_ubuf(sinUb, sinGm, 0, 1, kRotaryDim / 16U, 0, 0);
    copy_gm_to_ubuf(qUb, qGm, 0, 1, qHeads * kHeadDim / 16U, 0, 0);
    copy_gm_to_ubuf(kUb, kGm, 0, 1, kHeads * kHeadDim / 16U, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));

    RotateTile(qUb, cosUb, sinUb, 0U,
        static_cast<uint16_t>(qHeads), 0U);
    RotateTile(kUb, cosUb, sinUb, 0U,
        static_cast<uint16_t>(kHeads), 0U);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    copy_ubuf_to_gm(qOutGm, qUb, 0, 1,
        qHeads * kHeadDim / 16U, 0, 0);
    copy_ubuf_to_gm(kOutGm, kUb, 0, 1,
        kHeads * kHeadDim / 16U, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
}
}  // namespace

#ifndef QWEN35_FULL_LAYER_INCLUDE_IMPL
extern "C" __global__ __aicore__ void rope_embedding(
    GM_ADDR q, GM_ADDR k, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR qOut, GM_ADDR kOut, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(2)) {
        RopeEmbeddingDecode(q, k, cos, sin, qOut, kOut,
            tilingData.qHeads, tilingData.kHeads);
    } else if (tilingData.headDim == kHeadDim &&
               tilingData.rotaryDim == kRotaryDim) {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        RopeEmbeddingDirect(q, k, cos, sin, qOut, kOut,
            tilingData.seqLen, tilingData.qHeads,
            tilingData.kHeads, tilingData.tileRows,
            blockIdx, tilingData.blockDim);
    }
}
#endif
