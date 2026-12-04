#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kQueryHeads = 32;
constexpr uint32_t kKvHeads = 8;
constexpr uint32_t kGqaGroup = 4;
constexpr uint32_t kQueryRows = 16;
constexpr uint32_t kBootstrapKvRows = 144;
constexpr uint32_t kMaxKvRows = 272;
constexpr uint32_t kMaxKvTileRows = 128;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kCubeBlock = 16;
constexpr uint32_t kMaxScoreElements = kQueryRows * kMaxKvRows;
constexpr uint32_t kReduceResultElements = 64;
constexpr float kQkScale = 0.0883883461356163f;
constexpr float kMaskedTailThreshold = -60000.0f;

// One explicit UB allocation. The fixed WorkHalf region preserves the
// approved map and carries one PV context tile. MaskHalf remains resident
// across the four Q heads. Four fixed-stride FP16 banks first receive the
// complete stitched QK score rows and then carry the published probabilities
// across the K and V L1 lifetimes.
// MaskWorkF carries the FP32 mask, then becomes the row-reduction result/work
// region after the mask add.
constexpr uint32_t kWorkHalfOffset = 0;
constexpr uint32_t kWorkHalfBytes =
    kMaxScoreElements * sizeof(half);
constexpr uint32_t kMaskHalfOffset =
    kWorkHalfOffset + kWorkHalfBytes;
constexpr uint32_t kMaskHalfBytes = kMaxScoreElements * sizeof(half);
constexpr uint32_t kProbabilityBanksHalfOffset =
    kMaskHalfOffset + kMaskHalfBytes;
constexpr uint32_t kProbabilityBankHalfBytes =
    kMaxScoreElements * sizeof(half);
constexpr uint32_t kProbabilityBanksHalfBytes =
    kGqaGroup * kProbabilityBankHalfBytes;
constexpr uint32_t kScoreOrProbabilityFOffset =
    kProbabilityBanksHalfOffset + kProbabilityBanksHalfBytes;
constexpr uint32_t kScoreOrProbabilityFBytes =
    kMaxScoreElements * sizeof(float);
constexpr uint32_t kMaskWorkFOffset =
    kScoreOrProbabilityFOffset + kScoreOrProbabilityFBytes;
constexpr uint32_t kMaskWorkFBytes = kMaxScoreElements * sizeof(float);
constexpr uint32_t kUbBytes = kMaskWorkFOffset + kMaskWorkFBytes;

// L1 first carries one K head for all four QK operations. After all four FP16
// probability banks are safe in UB, a full fence permits V to overwrite K for
// all four PV operations. The second region overlays Q before QK with the
// selected UB probability bank before PV. Offsets are in FP16 elements.
constexpr uint32_t kL1KeyOrValueOffset = 0;
constexpr uint32_t kL1KeyOrValueElements = kMaxKvRows * kHeadDim;
constexpr uint32_t kL1QueryOrProbabilityOffset =
    kL1KeyOrValueOffset + kL1KeyOrValueElements;
constexpr uint32_t kL1QueryOrProbabilityElements = kMaxScoreElements;
constexpr uint32_t kL1Elements =
    kL1QueryOrProbabilityOffset + kL1QueryOrProbabilityElements;
constexpr uint32_t kDavL311L1CapacityBytes = 128U * 1024U;
constexpr uint32_t kDavL311L0ACapacityBytes = 32U * 1024U;
constexpr uint32_t kDavL311L0BCapacityBytes = 32U * 1024U;
constexpr uint32_t kDavL311L0CCapacityBytes = 64U * 1024U;
constexpr uint32_t kQkL0AMaxBytes =
    kQueryRows * kHeadDim * sizeof(half);
constexpr uint32_t kQkL0BMaxBytes =
    kMaxKvTileRows * kHeadDim * sizeof(half);
constexpr uint32_t kQkL0CMaxBytes =
    kQueryRows * kMaxKvTileRows * sizeof(float);
constexpr uint32_t kPvL0AMaxBytes =
    kQueryRows * kMaxKvTileRows * sizeof(half);
constexpr uint32_t kPvL0BMaxBytes =
    kMaxKvTileRows * kHeadDim * sizeof(half);
constexpr uint32_t kPvL0CBytes =
    kQueryRows * kHeadDim * sizeof(float);

static_assert(kQueryHeads / kKvHeads == kGqaGroup, "GQA geometry changed");
static_assert(kBootstrapKvRows % kCubeBlock == 0U,
              "bootstrap K must be Cube aligned");
static_assert(kMaxKvRows % kCubeBlock == 0U,
              "maximum K must be Cube aligned");
static_assert(kMaxKvTileRows % kCubeBlock == 0U,
              "KV tile must be Cube aligned");
static_assert(kBootstrapKvRows == kMaxKvTileRows + kCubeBlock,
              "K144 tiling must be [128,16]");
static_assert(kMaxKvRows == 2U * kMaxKvTileRows + kCubeBlock,
              "K272 tiling must be [128,128,16]");
static_assert(kHeadDim % kCubeBlock == 0U,
              "head dimension must be Cube aligned");
static_assert(kUbBytes == 87040U, "unexpected DFlash Cube UB map");
static_assert(kUbBytes <= 120U * 1024U,
              "DFlash Cube attention exceeds usable UB");
static_assert(kL1Elements * sizeof(half) == 78336U,
              "unexpected DFlash Cube L1 map");
static_assert(kL1Elements * sizeof(half) <= kDavL311L1CapacityBytes,
              "DFlash Cube attention exceeds DAV-L311 L1");
static_assert(kQkL0AMaxBytes <= kDavL311L0ACapacityBytes,
              "QK tile exceeds DAV-L311 L0A");
static_assert(kQkL0BMaxBytes <= kDavL311L0BCapacityBytes,
              "QK tile exceeds DAV-L311 L0B");
static_assert(kQkL0CMaxBytes <= kDavL311L0CCapacityBytes,
              "QK tile exceeds DAV-L311 L0C");
static_assert(kPvL0AMaxBytes <= kDavL311L0ACapacityBytes,
              "PV tile exceeds DAV-L311 L0A");
static_assert(kPvL0BMaxBytes <= kDavL311L0BCapacityBytes,
              "PV tile exceeds DAV-L311 L0B");
static_assert(kPvL0CBytes <= kDavL311L0CCapacityBytes,
              "PV accumulator exceeds DAV-L311 L0C");
static_assert(
    (kWorkHalfOffset % 32U) == 0U &&
        (kMaskHalfOffset % 32U) == 0U &&
        (kProbabilityBanksHalfOffset % 32U) == 0U &&
        (kScoreOrProbabilityFOffset % 32U) == 0U &&
        (kMaskWorkFOffset % 32U) == 0U,
    "DFlash Cube UB offsets must be 32-byte aligned");
}  // namespace

class KernelQwen35DFlashAttentionCore {
public:
    __aicore__ inline KernelQwen35DFlashAttentionCore() {}

    __aicore__ inline void Init(
        GM_ADDR query,
        GM_ADDR key,
        GM_ADDR value,
        GM_ADDR additiveMask,
        GM_ADDR context,
        uint32_t kvRows)
    {
        kvRows_ = kvRows;
        scoreElements_ = kQueryRows * kvRows_;
        queryGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(query),
            kQueryHeads * kQueryRows * kHeadDim);
        keyGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(key),
            kKvHeads * kvRows_ * kHeadDim);
        valueGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(value),
            kKvHeads * kvRows_ * kHeadDim);
        maskGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(additiveMask),
            scoreElements_);
        contextGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half *>(context),
            kQueryRows * kQueryHeads * kHeadDim);
        pipe_.InitBuffer(workBuf_, kUbBytes);
    }

    __aicore__ inline void Process()
    {
        const uint32_t kvHead = AscendC::GetBlockIdx();
        if (kvHead >= kKvHeads) {
            return;
        }
        StageMask();
        StageKey(kvHead);
        for (uint32_t groupIndex = 0; groupIndex < kGqaGroup;
             ++groupIndex) {
            const uint32_t queryHead = kvHead * kGqaGroup + groupIndex;
            CubeQk(queryHead, groupIndex);
            RunRowLocalSoftmax(groupIndex);
        }
        // All QK consumers have drained K and all four probability banks are
        // resident in UB before V overwrites the shared L1 carrier.
        FenceAll();
        StageValue(kvHead);
        for (uint32_t groupIndex = 0; groupIndex < kGqaGroup;
             ++groupIndex) {
            const uint32_t queryHead = kvHead * kGqaGroup + groupIndex;
            CubePv(groupIndex);
            PublishContext(queryHead);
        }
        FenceAll();
    }

private:
    template <HardEvent event>
    __aicore__ inline void SyncEvent()
    {
        const event_t eventId =
            static_cast<event_t>(pipe_.FetchEventID<event>());
        SetFlag<event>(eventId);
        WaitFlag<event>(eventId);
    }

    __aicore__ inline void FenceAll()
    {
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PrepareCopyIn()
    {
        SyncEvent<HardEvent::V_MTE2>();
        SyncEvent<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void FinishCopyIn()
    {
        SyncEvent<HardEvent::MTE2_V>();
        SyncEvent<HardEvent::MTE2_MTE3>();
    }

    __aicore__ inline void PrepareCopyOut()
    {
        SyncEvent<HardEvent::V_MTE3>();
        SyncEvent<HardEvent::MTE2_MTE3>();
    }

    __aicore__ inline void FinishCopyOut()
    {
        SyncEvent<HardEvent::MTE3_MTE2>();
        SyncEvent<HardEvent::MTE3_V>();
    }

    template <typename T>
    __aicore__ inline LocalTensor<T> Local(uint32_t count, uint32_t offset)
    {
        return workBuf_.GetWithOffset<T>(count, offset);
    }

    __aicore__ inline LocalTensor<half> MaskHalf()
    {
        return Local<half>(kMaxScoreElements, kMaskHalfOffset);
    }

    __aicore__ inline LocalTensor<half> ProbabilityBank(
        uint32_t groupIndex)
    {
        return Local<half>(
            kMaxScoreElements,
            kProbabilityBanksHalfOffset +
                groupIndex * kProbabilityBankHalfBytes);
    }

    __aicore__ inline LocalTensor<half> ContextHalf()
    {
        return Local<half>(kQueryRows * kHeadDim, kWorkHalfOffset);
    }

    __aicore__ inline LocalTensor<float> ScoreOrProbabilityF()
    {
        return Local<float>(kMaxScoreElements,
                            kScoreOrProbabilityFOffset);
    }

    __aicore__ inline LocalTensor<float> MaskWorkF()
    {
        return Local<float>(kMaxScoreElements, kMaskWorkFOffset);
    }

    __aicore__ inline LocalTensor<float> ReduceResult()
    {
        return Local<float>(kReduceResultElements, kMaskWorkFOffset);
    }

    __aicore__ inline LocalTensor<float> ReduceWork()
    {
        return Local<float>(
            kMaxScoreElements - kReduceResultElements,
            kMaskWorkFOffset + kReduceResultElements * sizeof(float));
    }

    __aicore__ inline __ubuf__ half *UbHalf(LocalTensor<half> tensor)
    {
        return reinterpret_cast<__ubuf__ half *>(tensor.GetPhyAddr());
    }

    __aicore__ inline void StageGm(
        __cbuf__ half *destination,
        __gm__ half *source,
        uint32_t rows,
        uint32_t columns)
    {
        const uint64_t nzPara = (static_cast<uint64_t>(rows) << 32) |
            (static_cast<uint64_t>(1) << 16) | 1;
        set_mte2_nz_para(nzPara);
        copy_gm_to_cbuf_multi_nd2nz(
            destination, source, 0,
            static_cast<uint64_t>(columns * sizeof(half)),
            rows, columns, static_cast<uint64_t>(0), false, false);
    }

    __aicore__ inline void StageUb(
        __cbuf__ half *destination,
        __ubuf__ half *source,
        uint32_t rows,
        uint32_t columns)
    {
        for (uint32_t columnBlock = 0;
             columnBlock < columns / kCubeBlock;
             ++columnBlock) {
            copy_ubuf_to_cbuf(
                destination + columnBlock * rows * kCubeBlock,
                source + columnBlock * kCubeBlock,
                0, static_cast<uint16_t>(rows), 1,
                static_cast<uint16_t>((columns / kCubeBlock) - 1U), 0);
        }
    }

    template <bool transpose>
    __aicore__ inline void LoadA(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceColumns,
        uint32_t logicalM)
    {
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half *>(0), source,
            0, 0,
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(sourceColumns / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalM / kCubeBlock), transpose);
    }

    __aicore__ inline void LoadAColumns(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t columnStart,
        uint32_t columnCount,
        uint32_t logicalM)
    {
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half *>(0), source,
            0, static_cast<uint16_t>(columnStart / kCubeBlock),
            static_cast<uint8_t>(sourceRows / kCubeBlock),
            static_cast<uint8_t>(columnCount / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalM / kCubeBlock), false);
    }

    template <bool hardwareTranspose>
    __aicore__ inline void LoadBRows(
        __cbuf__ half *source,
        uint32_t sourceRows,
        uint32_t sourceColumns,
        uint32_t rowStart,
        uint32_t rowCount,
        uint32_t logicalN)
    {
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ half *>(0), source,
            static_cast<uint16_t>(rowStart / kCubeBlock), 0,
            static_cast<uint8_t>(rowCount / kCubeBlock),
            static_cast<uint8_t>(sourceColumns / kCubeBlock),
            static_cast<int16_t>(sourceRows / kCubeBlock),
            static_cast<uint16_t>(logicalN / kCubeBlock),
            hardwareTranspose);
    }

    __aicore__ inline void Mad(
        uint32_t m,
        uint32_t k,
        uint32_t n,
        bool initializeL0c)
    {
        mad(reinterpret_cast<__cc__ half *>(0),
            reinterpret_cast<__ca__ half *>(0),
            reinterpret_cast<__cb__ half *>(0),
            m, k, n, 0, false, false, initializeL0c);
    }

    __aicore__ inline void Fix(
        LocalTensor<half> output,
        uint32_t m,
        uint32_t n,
        uint32_t destinationStride)
    {
        set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
        set_loop3_para(static_cast<uint64_t>(1));
        copy_matrix_cc_to_ub(
            UbHalf(output), reinterpret_cast<__cc__ half *>(0), 0,
            n, m, destinationStride, m,
            0, 0, NoQuant, 0, false, true, false);
        set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(0));
        FenceAll();
    }

    __aicore__ inline void MadFix(
        LocalTensor<half> output,
        uint32_t m,
        uint32_t k,
        uint32_t n,
        uint32_t destinationStride)
    {
        Mad(m, k, n, true);
        Fix(output, m, n, destinationStride);
    }

    __aicore__ inline void StageMask()
    {
        PrepareCopyIn();
        DataCopy(MaskHalf(), maskGm_, scoreElements_);
        FinishCopyIn();
    }

    __aicore__ inline void StageKey(uint32_t kvHead)
    {
        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        __gm__ half *keySource =
            const_cast<__gm__ half *>(keyGm_.GetPhyAddr()) +
            kvHead * kvRows_ * kHeadDim;
        FenceAll();
        StageGm(l1Base + kL1KeyOrValueOffset,
                keySource, kvRows_, kHeadDim);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    }

    __aicore__ inline void StageValue(uint32_t kvHead)
    {
        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        __gm__ half *valueSource =
            const_cast<__gm__ half *>(valueGm_.GetPhyAddr()) +
            kvHead * kvRows_ * kHeadDim;
        FenceAll();
        StageGm(l1Base + kL1KeyOrValueOffset,
                valueSource, kvRows_, kHeadDim);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    }

    __aicore__ inline void CubeQk(
        uint32_t queryHead,
        uint32_t groupIndex)
    {
        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1Query =
            l1Base + kL1QueryOrProbabilityOffset;
        __gm__ half *querySource =
            const_cast<__gm__ half *>(queryGm_.GetPhyAddr()) +
            queryHead * kQueryRows * kHeadDim;
        FenceAll();
        StageGm(l1Query, querySource, kQueryRows, kHeadDim);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
        LoadA<false>(l1Query, kQueryRows, kHeadDim, kQueryRows);
        for (uint32_t tileStart = 0; tileStart < kvRows_;
             tileStart += kMaxKvTileRows) {
            const uint32_t remaining = kvRows_ - tileStart;
            const uint32_t tileRows =
                remaining > kMaxKvTileRows ? kMaxKvTileRows : remaining;
            // K is physically [N,K]; false consumes each row window as B^T
            // on DAV-L311. FIX writes the score slice directly into its
            // full-K bank using kvRows_ as the destination row stride.
            LoadBRows<false>(l1Base + kL1KeyOrValueOffset,
                             kvRows_, kHeadDim,
                             tileStart, tileRows, tileRows);
            set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
            wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
            MadFix(ProbabilityBank(groupIndex)[tileStart],
                   kQueryRows, kHeadDim, tileRows, kvRows_);
        }
    }

    __aicore__ inline uint32_t ValidPrefix(uint32_t row)
    {
        uint32_t valid = kvRows_;
        const uint32_t rowBase = row * kvRows_;
        while (valid > 0U) {
            const float value = static_cast<float>(
                maskGm_.GetValue(rowBase + valid - 1U));
            if (value > kMaskedTailThreshold) {
                break;
            }
            --valid;
        }
        return valid;
    }

    __aicore__ inline void RunRowLocalSoftmax(uint32_t groupIndex)
    {
        // Every QK tile has already been stitched into the full score bank.
        // The only softmax for this query head starts after that complete
        // score publication.
        Cast(ScoreOrProbabilityF(), ProbabilityBank(groupIndex),
             RoundMode::CAST_NONE, scoreElements_);
        Cast(MaskWorkF(), MaskHalf(),
             RoundMode::CAST_NONE, scoreElements_);
        FenceAll();
        Muls(ScoreOrProbabilityF(), ScoreOrProbabilityF(),
             kQkScale, scoreElements_);
        Add(ScoreOrProbabilityF(), ScoreOrProbabilityF(),
            MaskWorkF(), scoreElements_);
        FenceAll();

        // Initialize every logical tail in this query head's persistent bank
        // to zero before valid-prefix probability publication.
        Duplicate(ProbabilityBank(groupIndex), static_cast<half>(0.0f),
                  scoreElements_);
        FenceAll();
        for (uint32_t row = 0; row < kQueryRows; ++row) {
            const uint32_t valid = ValidPrefix(row);
            if (valid == 0U) {
                continue;
            }
            const uint32_t rowBase = row * kvRows_;
            ReduceMax(
                ReduceResult(), ScoreOrProbabilityF()[rowBase],
                ReduceWork(), static_cast<int32_t>(valid));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float maximum = ReduceResult().GetValue(0);
            Adds(ScoreOrProbabilityF()[rowBase],
                 ScoreOrProbabilityF()[rowBase], -maximum, valid);
            Exp(ScoreOrProbabilityF()[rowBase],
                ScoreOrProbabilityF()[rowBase], valid);
            ReduceSum(
                ReduceResult(), ScoreOrProbabilityF()[rowBase],
                ReduceWork(), static_cast<int32_t>(valid));
            FenceAll();
            SyncEvent<HardEvent::V_S>();
            const float inverseSum = 1.0f / ReduceResult().GetValue(0);
            Muls(ScoreOrProbabilityF()[rowBase],
                 ScoreOrProbabilityF()[rowBase], inverseSum, valid);
            Cast(ProbabilityBank(groupIndex)[rowBase],
                 ScoreOrProbabilityF()[rowBase],
                 RoundMode::CAST_RINT, valid);
            FenceAll();
        }
    }

    __aicore__ inline void CubePv(uint32_t groupIndex)
    {
        __cbuf__ half *l1Base = reinterpret_cast<__cbuf__ half *>(0);
        __cbuf__ half *l1Probability =
            l1Base + kL1QueryOrProbabilityOffset;
        FenceAll();
        StageUb(l1Probability, UbHalf(ProbabilityBank(groupIndex)),
                kQueryRows, kvRows_);
        set_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        wait_flag(PIPE_MTE3, PIPE_MTE1, static_cast<event_t>(0));
        for (uint32_t tileStart = 0; tileStart < kvRows_;
             tileStart += kMaxKvTileRows) {
            const uint32_t remaining = kvRows_ - tileStart;
            const uint32_t tileRows =
                remaining > kMaxKvTileRows ? kMaxKvTileRows : remaining;
            LoadAColumns(l1Probability, kQueryRows,
                         tileStart, tileRows, kQueryRows);
            // V is ordinary [K,N]; true is the validated DAV-L311 B-load
            // bit. Only one <=128-row K window enters L0B at a time.
            LoadBRows<true>(l1Base + kL1KeyOrValueOffset,
                            kvRows_, kHeadDim,
                            tileStart, tileRows, kHeadDim);
            set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
            wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(0));
            const bool initializeL0c = tileStart == 0U;
            Mad(kQueryRows, tileRows, kHeadDim, initializeL0c);
            if (tileStart + tileRows < kvRows_) {
                set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
                wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
            }
        }
        // All split-K MADs have accumulated in L0C. Publish once only.
        Fix(ContextHalf(), kQueryRows, kHeadDim, kHeadDim);
    }

    __aicore__ inline void PublishContext(uint32_t queryHead)
    {
        for (uint32_t row = 0; row < kQueryRows; ++row) {
            PrepareCopyOut();
            DataCopy(
                contextGm_[(row * kQueryHeads + queryHead) * kHeadDim],
                ContextHalf()[row * kHeadDim], kHeadDim);
            FinishCopyOut();
        }
    }

private:
    uint32_t kvRows_ = 0;
    uint32_t scoreElements_ = 0;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> workBuf_;
    GlobalTensor<half> queryGm_;
    GlobalTensor<half> keyGm_;
    GlobalTensor<half> valueGm_;
    GlobalTensor<half> maskGm_;
    GlobalTensor<half> contextGm_;
};

extern "C" __global__ __aicore__ void qwen35_d_flash_attention_core(
    GM_ADDR query,
    GM_ADDR key,
    GM_ADDR value,
    GM_ADDR additiveMask,
    GM_ADDR context,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    (void)workspace;
    KernelQwen35DFlashAttentionCore op;
    op.Init(query, key, value, additiveMask, context, tilingData.kvRows);
    op.Process();
}
