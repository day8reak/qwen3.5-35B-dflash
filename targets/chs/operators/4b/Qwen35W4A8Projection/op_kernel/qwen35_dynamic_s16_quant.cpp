#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kM = 16U;
constexpr uint32_t kK = 2560U;
constexpr uint32_t kGroup = 128U;
constexpr uint32_t kGroups = kK / kGroup;
constexpr uint32_t kVectorLanes = 64U;
constexpr uint32_t kScaleCarrier = 16U;
constexpr float kQMax = 32767.0f;

constexpr uint32_t kInputOffset = 0U;
constexpr uint32_t kInputBytes = kGroup * sizeof(half);
constexpr uint32_t kInputFloatOffset = kInputOffset + kInputBytes;
constexpr uint32_t kInputFloatBytes = kGroup * sizeof(float);
constexpr uint32_t kQuantOffset = kInputFloatOffset + kInputFloatBytes;
constexpr uint32_t kQuantBytes = kGroup * sizeof(int16_t);
constexpr uint32_t kMaximumOffset = kQuantOffset + kQuantBytes;
constexpr uint32_t kMaximumBytes = kVectorLanes * sizeof(float);
constexpr uint32_t kScaleFloatOffset = kMaximumOffset + kMaximumBytes;
constexpr uint32_t kScaleFloatBytes = kVectorLanes * sizeof(float);
constexpr uint32_t kScaleHalfOffset = kScaleFloatOffset + kScaleFloatBytes;
constexpr uint32_t kScaleHalfBytes = kScaleCarrier * sizeof(half);
constexpr uint32_t kScaleRowOffset = kScaleHalfOffset + kScaleHalfBytes;
constexpr uint32_t kScaleRowBytes = 32U * sizeof(half);
constexpr uint32_t kUbBytes = kScaleRowOffset + kScaleRowBytes;

static_assert(kGroups == 20U);
static_assert(kUbBytes <= 8U * 1024U);

constexpr MicroAPI::CastTrait kF16ToF32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr MicroAPI::CastTrait kF32ToF16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
}  // namespace

class KernelQwen35DynamicS16Quant {
public:
    __aicore__ inline KernelQwen35DynamicS16Quant() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR qCarrier, GM_ADDR scale)
    {
        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(x), kM * kK);
        qGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(qCarrier), kM * kK);
        scaleGm_ = reinterpret_cast<__gm__ uint16_t *>(scale);
        pipe_.InitBuffer(work_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t row = 0U; row < kM; ++row) {
            Duplicate(ScaleRow(), static_cast<half>(0.0f), 32U);
            FenceAll();
            for (uint32_t group = 0U; group < kGroups; ++group) {
                CopyInput(row, group);
                ReduceAndExpand();
                const float exactScale = ReadExactScale();
                MaterializeUpwardScale(exactScale);
                ScaleRow().SetValue(group, ScaleHalf().GetValue(0));
                Quantize();
                CopyQuant(row, group);
            }
            CopyScaleRow(row);
        }
        FenceAll();
    }

private:
    __aicore__ inline void CopyInput(uint32_t row, uint32_t group)
    {
        SyncEvent<HardEvent::V_MTE2>();
        SyncEvent<HardEvent::MTE3_MTE2>();
        DataCopy(
            Input(),
            xGm_[row * kK + group * kGroup],
            kGroup);
        SyncEvent<HardEvent::MTE2_V>();
        SyncEvent<HardEvent::MTE2_MTE3>();
    }

    __aicore__ inline void ReduceAndExpand()
    {
        __ubuf__ half *input =
            reinterpret_cast<__ubuf__ half *>(Input().GetPhyAddr());
        __ubuf__ float *expanded =
            reinterpret_cast<__ubuf__ float *>(InputFloat().GetPhyAddr());
        __ubuf__ float *maximum =
            reinterpret_cast<__ubuf__ float *>(Maximum().GetPhyAddr());
        __VEC_SCOPE__ {
            MicroAPI::MaskReg all =
                MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg one =
                MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MicroAPI::RegTensor<float> rowMaximum;
            MicroAPI::Duplicate(rowMaximum, 0.0f, all);
            for (uint16_t chunk = 0U; chunk < 2U; ++chunk) {
                MicroAPI::RegTensor<half> packed;
                MicroAPI::RegTensor<float> value;
                MicroAPI::RegTensor<float> absolute;
                MicroAPI::RegTensor<float> chunkMaximum;
                MicroAPI::DataCopy<
                    half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                        packed, input + chunk * kVectorLanes);
                MicroAPI::Cast<float, half, kF16ToF32>(
                    value, packed, all);
                MicroAPI::DataCopy(
                    expanded + chunk * kVectorLanes, value, all);
                MicroAPI::Abs(absolute, value, all);
                MicroAPI::ReduceMax(chunkMaximum, absolute, all);
                MicroAPI::Max(
                    rowMaximum, rowMaximum, chunkMaximum, one);
            }
            MicroAPI::DataCopy(maximum, rowMaximum, one);
        }
        FenceAll();
        SyncEvent<HardEvent::V_S>();
    }

    __aicore__ inline float ReadExactScale()
    {
        const float maximum = Maximum().GetValue(0);
        return maximum == 0.0f ? 1.0f : maximum / kQMax;
    }

    __aicore__ inline float MaterializeUpwardScale(float exactScale)
    {
        __ubuf__ float *scaleFloat =
            reinterpret_cast<__ubuf__ float *>(ScaleFloat().GetPhyAddr());
        __ubuf__ half *scaleHalf =
            reinterpret_cast<__ubuf__ half *>(ScaleHalf().GetPhyAddr());
        __VEC_SCOPE__ {
            MicroAPI::MaskReg all =
                MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            uint32_t scaleCount = kScaleCarrier;
            MicroAPI::MaskReg scaleMask =
                MicroAPI::UpdateMask<float>(scaleCount);
            MicroAPI::RegTensor<float> source;
            MicroAPI::RegTensor<half> rounded;
            MicroAPI::Duplicate(source, exactScale, all);
            MicroAPI::DataCopy(scaleFloat, source, all);
            MicroAPI::Cast<half, float, kF32ToF16>(
                rounded, source, scaleMask);
            MicroAPI::DataCopy<
                half, MicroAPI::StoreDist::DIST_PACK_B32>(
                    scaleHalf, rounded, scaleMask);
        }
        FenceAll();
        SyncEvent<HardEvent::V_S>();

        if (exactScale == 1.0f &&
            Maximum().GetValue(0) == 0.0f) {
            ScaleHalf().SetValue(0, static_cast<half>(1.0f));
            return 1.0f;
        }
        const half roundedHalf = ScaleHalf().GetValue(0);
        const float roundedFloat = static_cast<float>(roundedHalf);
        if (roundedFloat < exactScale) {
            LocalTensor<uint16_t> bits =
                ScaleHalf().ReinterpretCast<uint16_t>();
            bits.SetValue(
                0, static_cast<uint16_t>(bits.GetValue(0) + 1U));
        }
        return static_cast<float>(ScaleHalf().GetValue(0));
    }

    __aicore__ inline void Quantize()
    {
        // Both operands are FP16 binary rationals. DAV-l311 implements both
        // vector and scalar FP32 division with the same visible ~2^-10
        // quotient bias, so form their exact ratio with integer mantissas and
        // exponents, then apply ties-to-even and the symmetric S16 clamp.
        const uint16_t scaleBits =
            ScaleHalf().ReinterpretCast<uint16_t>().GetValue(0);
        for (uint32_t element = 0U; element < kGroup; ++element) {
            const uint16_t activationBits =
                Input().ReinterpretCast<uint16_t>().GetValue(element);
            Quant().SetValue(
                element, DivideHalfBitsRoundClampS16(
                    activationBits, scaleBits));
        }
    }

    __aicore__ inline int16_t DivideHalfBitsRoundClampS16(
        uint16_t activationBits, uint16_t scaleBits)
    {
        const bool negative = (activationBits & 0x8000U) != 0U;
        const uint16_t activationMagnitude =
            static_cast<uint16_t>(activationBits & 0x7FFFU);
        const uint16_t scaleMagnitude =
            static_cast<uint16_t>(scaleBits & 0x7FFFU);
        if (activationMagnitude == 0U || scaleMagnitude == 0U) {
            return 0;
        }

        const uint32_t activationExponentField =
            (activationMagnitude >> 10U) & 0x1FU;
        const uint32_t scaleExponentField =
            (scaleMagnitude >> 10U) & 0x1FU;
        const uint64_t activationMantissa =
            activationExponentField == 0U
                ? static_cast<uint64_t>(activationMagnitude & 0x03FFU)
                : static_cast<uint64_t>(
                    1024U + (activationMagnitude & 0x03FFU));
        const uint64_t scaleMantissa =
            scaleExponentField == 0U
                ? static_cast<uint64_t>(scaleMagnitude & 0x03FFU)
                : static_cast<uint64_t>(
                    1024U + (scaleMagnitude & 0x03FFU));
        const int32_t activationExponent =
            activationExponentField == 0U
                ? -24
                : static_cast<int32_t>(activationExponentField) - 25;
        const int32_t scaleExponent =
            scaleExponentField == 0U
                ? -24
                : static_cast<int32_t>(scaleExponentField) - 25;
        const int32_t exponentDelta =
            activationExponent - scaleExponent;

        uint64_t numerator = activationMantissa;
        uint64_t denominator = scaleMantissa;
        if (exponentDelta >= 0) {
            numerator <<= static_cast<uint32_t>(exponentDelta);
        } else {
            denominator <<= static_cast<uint32_t>(-exponentDelta);
        }

        const uint64_t floorMagnitude = numerator / denominator;
        uint64_t magnitude = floorMagnitude;
        const uint64_t remainder = numerator % denominator;
        const uint64_t twiceRemainder = remainder << 1U;
        if (twiceRemainder > denominator ||
            (twiceRemainder == denominator &&
             (magnitude & 1U) != 0U)) {
            ++magnitude;
        }

        // The approved host formula first rounds the exact binary ratio to
        // FP32 and only then rounds that FP32 value to an integer. Exact
        // rational RNE can differ by one only when FP32 rounds the ratio to
        // the exactly representable half-integer floorMagnitude + 0.5.
        //
        // For every relevant half-integer h=(2*q+1)/2 below 32767.5, h's
        // FP32 significand is even. Its rounding interval on the side that
        // can change integer RNE has half-width 2^(e-24), where
        // e=floor(log2(h)). With numerator=q*denominator+remainder, the
        // integer-only test becomes:
        //
        //   abs(2*remainder-denominator) * 2^(23-e) <= denominator.
        //
        // If the exact ratio is on the side opposite h's integer tie choice,
        // replace exact-rational RNE with the FP32 half-integer tie result.
        if (floorMagnitude <= 32766U) {
            const bool oppositeTieSide =
                (((floorMagnitude & 1U) == 0U) &&
                 twiceRemainder > denominator) ||
                (((floorMagnitude & 1U) != 0U) &&
                 twiceRemainder < denominator);
            if (oppositeTieSide) {
                const uint64_t distance =
                    twiceRemainder > denominator
                        ? twiceRemainder - denominator
                        : denominator - twiceRemainder;
                const uint32_t oddHalf =
                    static_cast<uint32_t>(
                        (floorMagnitude << 1U) + 1U);
                uint32_t highestBit = 0U;
                uint32_t bits = oddHalf;
                while (bits > 1U) {
                    bits >>= 1U;
                    ++highestBit;
                }
                const uint32_t intervalShift =
                    24U - highestBit;
                if (distance <=
                    (denominator >> intervalShift)) {
                    magnitude =
                        floorMagnitude +
                        (floorMagnitude & 1U);
                }
            }
        }
        if (magnitude > 32767U) {
            magnitude = 32767U;
        }
        const int32_t signedValue = negative
            ? -static_cast<int32_t>(magnitude)
            : static_cast<int32_t>(magnitude);
        return static_cast<int16_t>(signedValue);
    }

    __aicore__ inline void CopyQuant(uint32_t row, uint32_t group)
    {
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::S_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
        DataCopy(
            qGm_[row * kK + group * kGroup],
            Quant().ReinterpretCast<half>(),
            kGroup);
        SyncEvent<HardEvent::MTE3_MTE2>();
        SyncEvent<HardEvent::MTE3_V>();
    }

    __aicore__ inline void CopyScaleRow(uint32_t row)
    {
        SyncEvent<HardEvent::S_MTE3>();
        copy_ubuf_to_gm_align_v2(
            scaleGm_ + row * kGroups,
            reinterpret_cast<__ubuf__ uint16_t *>(
                ScaleRow().GetPhyAddr()),
            static_cast<uint8_t>(0), 1,
            kGroups * sizeof(half),
            kGroups * sizeof(half),
            kGroups * sizeof(half));
        SyncEvent<HardEvent::MTE3_S>();
    }

    __aicore__ inline void FenceAll()
    {
        PipeBarrier<PIPE_ALL>();
    }

    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t id =
            static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

    template <typename T>
    __aicore__ inline LocalTensor<T> Local(
        uint32_t count, uint32_t offset)
    {
        return work_.GetWithOffset<T>(count, offset);
    }

    __aicore__ inline LocalTensor<half> Input()
    {
        return Local<half>(kGroup, kInputOffset);
    }

    __aicore__ inline LocalTensor<float> InputFloat()
    {
        return Local<float>(kGroup, kInputFloatOffset);
    }

    __aicore__ inline LocalTensor<int16_t> Quant()
    {
        return Local<int16_t>(kGroup, kQuantOffset);
    }

    __aicore__ inline LocalTensor<float> Maximum()
    {
        return Local<float>(kVectorLanes, kMaximumOffset);
    }

    __aicore__ inline LocalTensor<float> ScaleFloat()
    {
        return Local<float>(kVectorLanes, kScaleFloatOffset);
    }

    __aicore__ inline LocalTensor<half> ScaleHalf()
    {
        return Local<half>(kScaleCarrier, kScaleHalfOffset);
    }

    __aicore__ inline LocalTensor<half> ScaleRow()
    {
        return Local<half>(32U, kScaleRowOffset);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> work_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> qGm_;
    __gm__ uint16_t *scaleGm_;
};

extern "C" __global__ __aicore__ void qwen35_dynamic_s16_quant(
    GM_ADDR x, GM_ADDR qCarrier, GM_ADDR scale,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    KernelQwen35DynamicS16Quant op;
    op.Init(x, qCarrier, scale);
    op.Process();
}
