#include "kernel_operator.h"
using namespace AscendC;

__aicore__ inline void FetchGdnGateTile(uint32_t tIdx, uint32_t slot, uint32_t totalRows,
                                        uint32_t tileRows, uint32_t channels,
                                        LocalTensor<half> (&values)[2], LocalTensor<half> (&gates)[2],
                                        GlobalTensor<half> coreGM, GlobalTensor<half> gateGM) {
    const uint32_t start = tIdx * tileRows;
    const uint32_t rows = totalRows - start < tileRows ? totalRows - start : tileRows;
    const uint32_t offset = start * channels;
    WaitFlag<HardEvent::V_MTE2>(slot);
    DataCopy(values[slot], coreGM[offset], rows * channels);
    DataCopy(gates[slot], gateGM[offset], rows * channels);
    SetFlag<HardEvent::MTE2_V>(slot);
}

extern "C" __global__ __aicore__ void target_gdn_gate(
    GM_ADDR core, GM_ADDR gamma, GM_ADDR gate, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    constexpr uint32_t channels = 128;
    constexpr uint32_t tileRows = 64;
    constexpr uint32_t tileElements = channels * tileRows;
    GlobalTensor<half> coreGM, gammaGM, gateGM, outputGM;
    coreGM.SetGlobalBuffer((__gm__ half*)core);
    gammaGM.SetGlobalBuffer((__gm__ half*)gamma);
    gateGM.SetGlobalBuffer((__gm__ half*)gate);
    outputGM.SetGlobalBuffer((__gm__ half*)output);

    TPipe pipe;
    TBuf<TPosition::VECCALC> work;
    // Double-buffered UB (~96.5 KiB <= 128 KiB): 2*values(32K) + 2*gates(32K) + 2*out(32K) + weights(256B) + scales(256B).
    pipe.InitBuffer(work, (6 * tileElements + channels) * sizeof(half) + tileRows * sizeof(float));
    auto base = work.Get<half>();
    LocalTensor<half> values[2] = {base[0], base[tileElements]};
    LocalTensor<half> gates[2] = {base[2 * tileElements], base[3 * tileElements]};
    LocalTensor<half> outBuf[2] = {base[4 * tileElements], base[5 * tileElements]};
    auto weights = base[6 * tileElements];
    auto rowScales = weights[channels].ReinterpretCast<float>();
    DataCopy(weights, gammaGM, channels);
    SetFlag<HardEvent::MTE2_V>(2);
    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    const uint32_t numTiles = (data.rows + tileRows - 1) / tileRows;
    if (numTiles > 0) FetchGdnGateTile(0, 0, data.rows, tileRows, channels, values, gates, coreGM, gateGM);
    WaitFlag<HardEvent::MTE2_V>(2);
    for (uint32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
        const uint32_t start = tIdx * tileRows;
        const uint32_t rows = data.rows - start < tileRows ? data.rows - start : tileRows;
        const uint32_t offset = start * channels;
        const uint32_t slot = tIdx & 1;
        if (tIdx + 1 < numTiles) {
            FetchGdnGateTile(tIdx + 1, (tIdx + 1) & 1, data.rows, tileRows, channels, values, gates, coreGM, gateGM);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE3_V>(slot);
        auto x = (__ubuf__ half*)values[slot].GetPhyAddr();
        auto z = (__ubuf__ half*)gates[slot].GetPhyAddr();
        auto y = (__ubuf__ half*)outBuf[slot].GetPhyAddr();
        auto w = (__ubuf__ half*)weights.GetPhyAddr();
        auto scales = (__ubuf__ float*)rowScales.GetPhyAddr();
        const uint16_t rows16 = static_cast<uint16_t>(rows);
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait promote = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            auto all = Reg::CreateMask<float,Reg::MaskPattern::ALL>();
            uint32_t two = 2;
            auto pair = Reg::UpdateMask<float>(two);
            Reg::RegTensor<half> halfValue;
            Reg::RegTensor<float> value, square, sumLow, sumHigh, even, odd;
            for (uint16_t row = 0; row < rows16; ++row) {
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(halfValue, x + row*channels);
                Reg::Cast<float,half,promote>(value, halfValue, all);
                Reg::Mul(square, value, value, all);
                Reg::ReduceSum(sumLow, square, all);
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(halfValue, x + row*channels + 64);
                Reg::Cast<float,half,promote>(value, halfValue, all);
                Reg::Mul(square, value, value, all);
                Reg::ReduceSum(sumHigh, square, all);
                Reg::Interleave(even, odd, sumLow, sumHigh);
                Reg::ReduceSum(sumLow, even, pair);
                Reg::DataCopy<float,Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scales + row, sumLow, all);
            }
        }
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            uint32_t valid = rows;
            auto mask = Reg::UpdateMask<float>(valid);
            Reg::RegTensor<float> inverse, one;
            Reg::Duplicate(one, 1.0f, mask);
            Reg::DataCopy(inverse, scales);
            Reg::Muls(inverse, inverse, 1.0f/channels, mask);
            Reg::Adds(inverse, inverse, 1e-6f, mask);
            Reg::Sqrt(inverse, inverse, mask);
            Reg::Div(inverse, one, inverse, mask);
            Reg::DataCopy(scales, inverse, mask);
        }
        PipeBarrier<PIPE_V>();
        __VEC_SCOPE__ {
            static constexpr Reg::CastTrait up = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr Reg::CastTrait down = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::RegTensor<half> packed;
            Reg::RegTensor<float> gainLow, gainHigh, valueLow, valueHigh;
            Reg::RegTensor<float> inverse, activation, minus, denominator, negative;
            Reg::RegTensor<float> zero;
            Reg::MaskReg positive;
            Reg::Duplicate(zero, 0.0f, all);
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(packed, w);
            Reg::Cast<float,half,up>(gainLow, packed, all);
            Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(packed, w + 64);
            Reg::Cast<float,half,up>(gainHigh, packed, all);
            for (uint16_t row = 0; row < rows16; ++row) {
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(packed, x + row*channels);
                Reg::Cast<float,half,up>(valueLow, packed, all);
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(packed, x + row*channels + 64);
                Reg::Cast<float,half,up>(valueHigh, packed, all);
                Reg::DataCopy<float,Reg::LoadDist::DIST_BRC_B32>(inverse, scales + row);
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(packed, z + row*channels);
                Reg::Cast<float,half,up>(activation, packed, all);
                Reg::Abs(minus, activation, all);
                Reg::Muls(minus, minus, -1.0f, all);
                Reg::Exp(minus, minus, all);
                Reg::Adds(denominator, minus, 1.0f, all);
                Reg::Compare<float,CMPMODE::GE>(positive, activation, zero, all);
                Reg::Div(activation, activation, denominator, all);
                Reg::Mul(negative, activation, minus, all);
                Reg::Select(activation, activation, negative, positive);
                Reg::Mul(valueLow, valueLow, inverse, all);
                Reg::Mul(valueLow, valueLow, gainLow, all);
                Reg::Mul(valueLow, valueLow, activation, all);
                Reg::Cast<half,float,down>(packed, valueLow, all);
                Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(y + row*channels, packed, all);
                Reg::DataCopy<half,Reg::LoadDist::DIST_UNPACK_B16>(packed, z + row*channels + 64);
                Reg::Cast<float,half,up>(activation, packed, all);
                Reg::Abs(minus, activation, all);
                Reg::Muls(minus, minus, -1.0f, all);
                Reg::Exp(minus, minus, all);
                Reg::Adds(denominator, minus, 1.0f, all);
                Reg::Compare<float,CMPMODE::GE>(positive, activation, zero, all);
                Reg::Div(activation, activation, denominator, all);
                Reg::Mul(negative, activation, minus, all);
                Reg::Select(activation, activation, negative, positive);
                Reg::Mul(valueHigh, valueHigh, inverse, all);
                Reg::Mul(valueHigh, valueHigh, gainHigh, all);
                Reg::Mul(valueHigh, valueHigh, activation, all);
                Reg::Cast<half,float,down>(packed, valueHigh, all);
                Reg::DataCopy<half,Reg::StoreDist::DIST_PACK_B32>(y + row*channels + 64, packed, all);
            }
        }
        SetFlag<HardEvent::V_MTE2>(slot);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(outputGM[offset], outBuf[slot], rows * channels);
        SetFlag<HardEvent::MTE3_V>(slot);
    }
    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}
