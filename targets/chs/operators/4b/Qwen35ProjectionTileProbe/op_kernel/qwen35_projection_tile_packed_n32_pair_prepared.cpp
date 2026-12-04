#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint16_t kM = 16;
constexpr uint16_t kK = 2560;
constexpr uint16_t kPhysicalN = 64;
constexpr uint16_t kLogicalN = 32;
constexpr uint16_t kPairN = 2 * kLogicalN;
constexpr uint16_t kTileK = 256;
constexpr uint16_t kSplitCount = kK / kTileK;
constexpr uint16_t kCubeBlock = 16;
constexpr uint32_t kL1BOffset = kM * kTileK;
constexpr uint32_t kL1BPanelElements = kTileK * kLogicalN;
constexpr uint32_t kResultCount = kM * kPairN;
constexpr uint32_t kResultBytes = kResultCount * sizeof(half);
constexpr uint32_t kAOffset = kResultBytes;
constexpr uint32_t kBOffset = kAOffset + kLogicalN * sizeof(float);
constexpr uint32_t kDtOffset = kBOffset + kLogicalN * sizeof(float);
constexpr uint32_t kALogScaleOffset = kDtOffset + kLogicalN * sizeof(float);
constexpr uint32_t kDecayOffset =
    kALogScaleOffset + kLogicalN * sizeof(float);
constexpr uint32_t kBetaOffset = kDecayOffset + kLogicalN * sizeof(float);
constexpr uint32_t kTmpOffset = kBetaOffset + kLogicalN * sizeof(float);
constexpr uint32_t kDtHalfOffset = kTmpOffset + kLogicalN * sizeof(float);
constexpr uint32_t kUbBytes = 8192;
constexpr uint32_t kL1Bytes =
    (kM * kTileK + kTileK * kPairN) * sizeof(half);
constexpr uint32_t kL0ABytes = kM * kTileK * sizeof(half);
constexpr uint32_t kL0BBytes = kTileK * kPairN * sizeof(half);
constexpr uint32_t kL0CBytes = kM * kPairN * sizeof(float);

static_assert(kSplitCount == 10, "K2560 must use ten K256 slices");
static_assert(kDtHalfOffset + kLogicalN * sizeof(half) <= kUbBytes,
              "prepared N32 pair UB layout overflow");
static_assert(kL1Bytes == 40960 && kL1Bytes <= 512 * 1024,
              "prepared N32 pair L1 footprint overflow");
static_assert(kL0ABytes <= 32 * 1024 &&
              kL0BBytes <= 32 * 1024 &&
              kL0CBytes <= 64 * 1024,
              "prepared N32 pair Cube footprint overflow");

__aicore__ inline void StageCompactUbToNzL1(
    __cbuf__ half *destination,
    __ubuf__ half *source)
{
    for (uint32_t columnBlock = 0;
         columnBlock < kTileK / kCubeBlock;
         ++columnBlock) {
        copy_ubuf_to_cbuf(
            destination + columnBlock * kM * kCubeBlock,
            source + columnBlock * kCubeBlock,
            0, kM, 1,
            static_cast<uint16_t>((kTileK / kCubeBlock) - 1), 0);
    }
}

__aicore__ inline void StagePhysicalWeightLogicalN32(
    __cbuf__ half *destination,
    __gm__ half *physicalWeight,
    uint32_t split)
{
    const uint32_t offset = split * kTileK * kPhysicalN;
    const uint64_t nzParameter =
        (static_cast<uint64_t>(kTileK) << 32) |
        (static_cast<uint64_t>(1) << 16) | 1;
    set_mte2_nz_para(nzParameter);
    copy_gm_to_cbuf_multi_nd2nz(
        destination, physicalWeight + offset, static_cast<uint8_t>(0),
        static_cast<uint64_t>(kPhysicalN * sizeof(half)),
        kTileK, kLogicalN, static_cast<uint64_t>(0), false, false);
}

__aicore__ inline void StageLoadAndMadPair(
    __gm__ half *activation,
    __gm__ half *physicalWeightA,
    __gm__ half *physicalWeightB,
    __ubuf__ half *compactA,
    __cbuf__ half *l1A,
    __cbuf__ half *l1B,
    uint32_t split,
    bool initializeC)
{
    const uint32_t activationOffset = split * kTileK;
    copy_gm_to_ubuf_align_v2(
        compactA, activation + activationOffset, static_cast<uint8_t>(0),
        kM, static_cast<uint32_t>(kTileK * sizeof(half)),
        0, 0, false,
        static_cast<uint64_t>(kK * sizeof(half)),
        static_cast<uint32_t>(kTileK * sizeof(half)));
    StagePhysicalWeightLogicalN32(l1B, physicalWeightA, split);
    StagePhysicalWeightLogicalN32(
        l1B + kL1BPanelElements, physicalWeightB, split);
    pipe_barrier(PIPE_ALL);
    StageCompactUbToNzL1(l1A, compactA);
    load_cbuf_to_ca(
        reinterpret_cast<__ca__ half *>(0), l1A,
        0, 0,
        static_cast<uint8_t>(kM / kCubeBlock),
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<int16_t>(kM / kCubeBlock),
        static_cast<uint16_t>(kM / kCubeBlock), false);
    load_cbuf_to_cb(
        reinterpret_cast<__cb__ half *>(0), l1B,
        0, 0,
        static_cast<uint8_t>(kTileK / kCubeBlock),
        static_cast<uint8_t>(kPairN / kCubeBlock),
        static_cast<int16_t>(kTileK / kCubeBlock),
        static_cast<uint16_t>(kPairN / kCubeBlock), true);
    pipe_barrier(PIPE_ALL);
    mad(reinterpret_cast<__cc__ half *>(0),
        reinterpret_cast<__ca__ half *>(0),
        reinterpret_cast<__cb__ half *>(0),
        kM, kTileK, kPairN, 0, false, false, initializeC);
    pipe_barrier(PIPE_ALL);
}

class PreparedPairEpilogue {
public:
    __aicore__ inline PreparedPairEpilogue() {}

    __aicore__ inline void Init(
        GM_ADDR aLog,
        GM_ADDR dtBias)
    {
        aLogGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float *>(aLog), kLogicalN);
        dtBiasGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(dtBias), kLogicalN);
        pipe_.InitBuffer(work_, kUbBytes);
    }

    __aicore__ inline __ubuf__ half *RawResult()
    {
        return reinterpret_cast<__ubuf__ half *>(
            Result().GetPhyAddr());
    }

    __aicore__ inline void Prepare()
    {
        DataCopy(DtHalf(), dtBiasGm_, kLogicalN);
        DataCopy(ALogScale(), aLogGm_, kLogicalN);
        PipeBarrier<PIPE_ALL>();
        Cast(Dt(), DtHalf(), RoundMode::CAST_NONE, kLogicalN);
        Exp(ALogScale(), ALogScale(), kLogicalN);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Run()
    {
        for (uint32_t row = 0; row < kM; ++row) {
            const uint32_t base = row * kPairN;
            Cast(A(), Result()[base], RoundMode::CAST_NONE, kLogicalN);
            Cast(
                B(), Result()[base + kLogicalN],
                RoundMode::CAST_NONE, kLogicalN);
            PipeBarrier<PIPE_ALL>();

            Add(Tmp(), A(), Dt(), kLogicalN);
            Exp(Tmp(), Tmp(), kLogicalN);
            Adds(Tmp(), Tmp(), 1.0f, kLogicalN);
            Ln(Tmp(), Tmp(), kLogicalN);
            Mul(Decay(), ALogScale(), Tmp(), kLogicalN);
            Muls(Decay(), Decay(), -1.0f, kLogicalN);
            Exp(Decay(), Decay(), kLogicalN);

            Muls(Beta(), B(), -1.0f, kLogicalN);
            Exp(Beta(), Beta(), kLogicalN);
            Adds(Beta(), Beta(), 1.0f, kLogicalN);
            Reciprocal(Beta(), Beta(), kLogicalN);
            Cast(
                Result()[base], Decay(),
                RoundMode::CAST_RINT, kLogicalN);
            Cast(
                Result()[base + kLogicalN], Beta(),
                RoundMode::CAST_RINT, kLogicalN);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    template <typename T>
    __aicore__ inline LocalTensor<T> Local(
        uint32_t count,
        uint32_t byteOffset)
    {
        return work_.GetWithOffset<T>(count, byteOffset);
    }

    __aicore__ inline LocalTensor<half> Result()
    {
        return Local<half>(kResultCount, 0);
    }
    __aicore__ inline LocalTensor<float> A()
    {
        return Local<float>(kLogicalN, kAOffset);
    }
    __aicore__ inline LocalTensor<float> B()
    {
        return Local<float>(kLogicalN, kBOffset);
    }
    __aicore__ inline LocalTensor<float> Dt()
    {
        return Local<float>(kLogicalN, kDtOffset);
    }
    __aicore__ inline LocalTensor<float> ALogScale()
    {
        return Local<float>(kLogicalN, kALogScaleOffset);
    }
    __aicore__ inline LocalTensor<float> Decay()
    {
        return Local<float>(kLogicalN, kDecayOffset);
    }
    __aicore__ inline LocalTensor<float> Beta()
    {
        return Local<float>(kLogicalN, kBetaOffset);
    }
    __aicore__ inline LocalTensor<float> Tmp()
    {
        return Local<float>(kLogicalN, kTmpOffset);
    }
    __aicore__ inline LocalTensor<half> DtHalf()
    {
        return Local<half>(kLogicalN, kDtHalfOffset);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> work_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<half> dtBiasGm_;
};

__aicore__ inline void StorePair(
    __gm__ half *outputA,
    __gm__ half *outputB,
    __ubuf__ half *result)
{
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(outputA),
        reinterpret_cast<__ubuf__ uint16_t *>(result),
        0, kM,
        static_cast<uint16_t>(kLogicalN * sizeof(half)),
        static_cast<uint64_t>(kLogicalN * sizeof(half)),
        static_cast<uint32_t>(kPairN * sizeof(half)));
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint16_t *>(outputB),
        reinterpret_cast<__ubuf__ uint16_t *>(result + kLogicalN),
        0, kM,
        static_cast<uint16_t>(kLogicalN * sizeof(half)),
        static_cast<uint64_t>(kLogicalN * sizeof(half)),
        static_cast<uint32_t>(kPairN * sizeof(half)));
    pipe_barrier(PIPE_ALL);
}
}  // namespace

// Fuses the exact paired A/B projection with the scalar boundary used by
// Qwen35GdnDecode mode 11.  Outputs are FP16 decay and beta [16,32].
extern "C" __global__ __aicore__ void
qwen35_projection_tile_packed_n32_pair_prepared(
    GM_ADDR activation,
    GM_ADDR physicalWeightA,
    GM_ADDR physicalWeightB,
    GM_ADDR aLog,
    GM_ADDR dtBias,
    GM_ADDR outputDecay,
    GM_ADDR outputBeta,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    (void)tilingData;
    __gm__ half *activationGm =
        reinterpret_cast<__gm__ half *>(activation);
    __gm__ half *weightAGm =
        reinterpret_cast<__gm__ half *>(physicalWeightA);
    __gm__ half *weightBGm =
        reinterpret_cast<__gm__ half *>(physicalWeightB);
    __gm__ half *decayGm =
        reinterpret_cast<__gm__ half *>(outputDecay);
    __gm__ half *betaGm =
        reinterpret_cast<__gm__ half *>(outputBeta);
    __cbuf__ half *l1A = reinterpret_cast<__cbuf__ half *>(0);
    __cbuf__ half *l1B = l1A + kL1BOffset;

    PreparedPairEpilogue epilogue;
    epilogue.Init(aLog, dtBias);
    __ubuf__ half *compactA = epilogue.RawResult();
    StageLoadAndMadPair(
        activationGm, weightAGm, weightBGm,
        compactA, l1A, l1B, 0, true);
    for (uint32_t split = 1; split < kSplitCount; ++split) {
        StageLoadAndMadPair(
            activationGm, weightAGm, weightBGm,
            compactA, l1A, l1B, split, false);
    }
    set_loop3_para(static_cast<uint64_t>(1));
    copy_matrix_cc_to_ub(
        compactA, reinterpret_cast<__cc__ half *>(0), 0,
        kPairN, kM, kPairN, kM,
        0, 0, NoQuant, 0, false, true, false);
    pipe_barrier(PIPE_ALL);
    epilogue.Prepare();
    epilogue.Run();
    StorePair(decayGm, betaGm, compactA);
}
