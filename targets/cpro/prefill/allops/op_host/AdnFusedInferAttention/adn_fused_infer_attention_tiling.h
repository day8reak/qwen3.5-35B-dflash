
#ifndef OP_HOST_ADNFUSEDINFERATTENTION_TILING_H
#define OP_HOST_ADNFUSEDINFERATTENTION_TILING_H
#include "register/tilingdata_base.h"

#include <cstdint>
#include <string>
#include <vector>
#include <queue>
#include <map>
#include <set>
#include "register/tilingdata_base.h"
#include "lib/tiling_api.h"
#include "tiling/data_copy_transpose_tiling.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "adn_fused_infer_attention_tiling_mla.h"

constexpr uint32_t DEAL_BN2_NUM = 2;
const uint32_t MAX_CORE_NUM = 50;
const uint32_t MAX_CORE_NUM_REGBASE = 66;
const uint32_t MAX_SIZE_BATCH = 256U;
#ifdef ASCENDC_OP_TEST
#define IFA_EXTERN_C extern "C"
#else
#define IFA_EXTERN_C
#endif
namespace optiling {

BEGIN_TILING_DATA_DEF(IncreFlashAttentionInitOutputParams)
TILING_DATA_FIELD_DEF(uint32_t, isPerChnOut)
TILING_DATA_FIELD_DEF(uint32_t, isOutQuantTypeBf16)
TILING_DATA_FIELD_DEF(uint32_t, singleCoreSize)
TILING_DATA_FIELD_DEF(uint32_t, singleCoreLseSize)
TILING_DATA_FIELD_DEF(int64_t, totalOutputSize)
TILING_DATA_FIELD_DEF(int64_t, totalLseOutputSize)
TILING_DATA_FIELD_DEF(uint32_t, needInit)
TILING_DATA_FIELD_DEF(uint32_t, isBSNDOut)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionInitOutputParamsOp, IncreFlashAttentionInitOutputParams)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionBaseParams)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, seqSize)
TILING_DATA_FIELD_DEF(uint32_t, qSeqSize)
TILING_DATA_FIELD_DEF(uint32_t, headSize)
TILING_DATA_FIELD_DEF(uint32_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerSeq)
TILING_DATA_FIELD_DEF(float, scaleValue)
TILING_DATA_FIELD_DEF(uint32_t, kvHeadNum)
TILING_DATA_FIELD_DEF(uint32_t, headNumRatio)
TILING_DATA_FIELD_DEF(uint32_t, qHeadNum)
TILING_DATA_FIELD_DEF(uint32_t, nNumOfQInOneGroup)
TILING_DATA_FIELD_DEF(uint32_t, batchContinuousFlag)
TILING_DATA_FIELD_DEF(uint32_t, pseShiftFlag)
TILING_DATA_FIELD_DEF(uint32_t, pseShiftB)
TILING_DATA_FIELD_DEF(uint32_t, pseShiftS)
TILING_DATA_FIELD_DEF(uint32_t, pseShiftS0)
TILING_DATA_FIELD_DEF(uint32_t, selectWithByteMaskTmpMinSize)
TILING_DATA_FIELD_DEF(uint32_t, actualLenQDims)
TILING_DATA_FIELD_DEF(uint32_t, actualLenDims)
TILING_DATA_FIELD_DEF(uint32_t, qPaddingFlag)
TILING_DATA_FIELD_DEF(uint32_t, kvPaddingFlag)
TILING_DATA_FIELD_DEF(uint32_t, msdIterNum)
TILING_DATA_FIELD_DEF(uint32_t, l2CacheOffFlag)
TILING_DATA_FIELD_DEF(uint32_t, antiquantPerTensorFlag)
TILING_DATA_FIELD_DEF(uint32_t, antiquantPerHeadFlag)
TILING_DATA_FIELD_DEF(uint32_t, antiquantParamsInPagedAttentionFlag)
TILING_DATA_FIELD_DEF(uint32_t, attenMaskFlag)
TILING_DATA_FIELD_DEF(uint32_t, attenMaskBatch)
TILING_DATA_FIELD_DEF(uint32_t, attenMaskQSize)
TILING_DATA_FIELD_DEF(uint32_t, attenMaskSize)
TILING_DATA_FIELD_DEF(uint32_t, softmaxLseFlag)
TILING_DATA_FIELD_DEF(uint32_t, totalBlockNum)
TILING_DATA_FIELD_DEF(uint32_t, paKvShapeType)
TILING_DATA_FIELD_DEF(uint32_t, antiqSeqSize)
TILING_DATA_FIELD_DEF(int32_t, preToken)
TILING_DATA_FIELD_DEF(int32_t, nextToken)
TILING_DATA_FIELD_DEF(uint32_t, isRowInvalid)
TILING_DATA_FIELD_DEF(uint32_t, sparseMode)
TILING_DATA_FIELD_DEF(uint32_t, querySeqStep)
TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsQ)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionBaseParamsOp, IncreFlashAttentionBaseParams)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionCoreParams)
TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, coreSidxEnd); // 50:MAX_CORE_NUM of 910b coreSidxEnd数组首地址要保证8字节对齐
// TILING_DATA_FIELD_DEF_ARR(uint32_t, 66, coreSidxEndRegbase); // 66:MAX_CORE_NUM of 910_95
// TILING_DATA_FIELD_DEF_ARR(uint32_t, 66, coreSposStartRegbase); // 66:MAX_CORE_NUM of 910_95
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionCoreParamsOp, IncreFlashAttentionCoreParams);

BEGIN_TILING_DATA_DEF(IncreFlashAttentionSplitCoreParams)
TILING_DATA_FIELD_DEF(uint32_t, headSplit)
TILING_DATA_FIELD_DEF(uint32_t, maskHeadStride)
TILING_DATA_FIELD_DEF(uint32_t, maskBatchStride)
TILING_DATA_FIELD_DEF(uint32_t, qTokens)
TILING_DATA_FIELD_DEF(uint32_t, isTriu)
TILING_DATA_FIELD_DEF(uint32_t, maxSeqlen)
TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, startBlk); 
TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, endBlk); 
TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, startBatch); 
TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, endBatch);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionSplitCoreParamsOp, IncreFlashAttentionSplitCoreParams);

BEGIN_TILING_DATA_DEF(IncreFlashAttentionSingleCoreParams)
TILING_DATA_FIELD_DEF(uint32_t, sInnerLoopTimes);
TILING_DATA_FIELD_DEF(uint32_t, singleProcessSInnerSize);
TILING_DATA_FIELD_DEF(uint32_t, singleProcessSInnerSizeTail);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, formerCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, blockSplitBn2Range);
TILING_DATA_FIELD_DEF(uint32_t, tailSplitedBatchRange);
TILING_DATA_FIELD_DEF(uint32_t, groupSplitSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionSingleCoreParamsOp, IncreFlashAttentionSingleCoreParams)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionSingleCoreTensorSize)
TILING_DATA_FIELD_DEF(uint32_t, mmResUbSize);
TILING_DATA_FIELD_DEF(uint32_t, bmm2ResUbSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionSingleCoreTensorSizeOp, IncreFlashAttentionSingleCoreTensorSize)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionSplitKVParams)
TILING_DATA_FIELD_DEF(uint32_t, s2)
TILING_DATA_FIELD_DEF(uint32_t, sInnerLoopSize)
TILING_DATA_FIELD_DEF(uint32_t, accumOutSize)
TILING_DATA_FIELD_DEF(uint32_t, logSumExpSize)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionSplitKVParamsOp, IncreFlashAttentionSplitKVParams)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionTilingData)
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm1TilingData);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm2TilingData);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionBaseParams, baseParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionSplitKVParams, splitKVParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionCoreParams, increFlashAttentionCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionSingleCoreParams, increFlashAttentionSingleCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionSingleCoreTensorSize, increFlashAttentionSingleCoreTensorSize);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxFlashTilingData);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionInitOutputParams, outputParams);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(IncreFlashAttentionTilingDataOp, IncreFlashAttentionTilingData)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionTilingDataV2)
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionTilingData, tilingBase);
END_TILING_DATA_DEF
// REGISTER_TILING_DATA_CLASS(AdnFusedInferAttention, IncreFlashAttentionTilingDataV2)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionTilingAtbDataV2)
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionBaseParams, tilingBase);
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionSplitCoreParams, tilingPerCore);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(AdnFusedInferAttention, IncreFlashAttentionTilingAtbDataV2)

BEGIN_TILING_DATA_DEF(IncreFlashAttentionEmptyInputTilingData)
TILING_DATA_FIELD_DEF_STRUCT(IncreFlashAttentionInitOutputParams, outputParams);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(AdnFusedInferAttention_13, IncreFlashAttentionEmptyInputTilingData)
REGISTER_TILING_DATA_CLASS(AdnFusedInferAttention_14, IncreFlashAttentionEmptyInputTilingData)
REGISTER_TILING_DATA_CLASS(AdnFusedInferAttention_27, IncreFlashAttentionEmptyInputTilingData)
REGISTER_TILING_DATA_CLASS(AdnFusedInferAttention_30, IncreFlashAttentionEmptyInputTilingData)

struct IncreFlashAttentionCompileInfo {
    int64_t core_num;
};

struct RequiredParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::StorageShape *shape;
};

struct OptionalParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::Tensor *tensor;
};

struct IncreFlashAttentionContext {
    const char *opName;
    fe::PlatFormInfos *platformInfo;
    RequiredParaInfo query;
    RequiredParaInfo key;
    RequiredParaInfo value;
    OptionalParaInfo pseShift;
    OptionalParaInfo attenMask;
    OptionalParaInfo actualSeqLengthsQ;
    OptionalParaInfo actualSeqLengths;
    OptionalParaInfo deqScale1;
    OptionalParaInfo quantScale1;
    OptionalParaInfo deqScale2;
    OptionalParaInfo quantScale2;
    OptionalParaInfo quantOffset2;
    OptionalParaInfo antiquantScale;
    OptionalParaInfo antiquantOffset;
    OptionalParaInfo blockTable;
    OptionalParaInfo queryPaddingSize;
    OptionalParaInfo kvPaddingSize;
    OptionalParaInfo keyAntiquantScale;
    OptionalParaInfo keyAntiquantOffset;
    OptionalParaInfo valueAntiquantScale;
    OptionalParaInfo valueAntiquantOffset;
    OptionalParaInfo keySharedPrefix;
    OptionalParaInfo valueSharedPrefix;
    OptionalParaInfo actualSharedPrefixLen;
    OptionalParaInfo queryRope;
    OptionalParaInfo keyRope;
    OptionalParaInfo keyRopeAntiquantScale;

    RequiredParaInfo attenOut;
    RequiredParaInfo lseOut;
    const uint32_t *numHeads;
    const int64_t *preToken;
    const int64_t *nextToken;
    const float *scaleValue;
    const uint32_t *kvHeadNums;
    const char *layOut;
    const uint32_t *blockSize;
    const uint32_t *innerPrecise;
    const int64_t *antiquantMode;
    const bool *softmaxLseFlag;
    const int64_t *keyAntiquantMode;
    const int64_t *valueAntiquantMode;
    const uint32_t *sparseMode;

    size_t *workSpaces;
    std::vector<gert::StorageShape *> kCache;
    std::vector<gert::StorageShape *> vCache;
    uint64_t tilingKey;
    uint32_t blockDim;
};

enum kvCacheLayout : uint32_t {
    KV_CACHE_BSH = 0,
    KV_CACHE_BNSD = 1,
};

enum class TilingInOutMode : uint32_t {
    IO_INVALID = 0,
    INT8_INT8 = 1,
    FP16_INT8 = 2,
    INT8_FP16 = 3,
    FP16_FP16 = 4,
    BF16_BF16 = 5,
    FP32_FP32 = 6,
    FP16_FP16_SPLITKV = 7,
    BF16_INT8 = 8,
    INT8_BF16 = 9,
};

enum class IfaPerfMode : uint32_t {
    NORMAL = 0,
    BMM_ALL_BY_VEC, // 1
    C1_V1, // 2
    CUBE_VIEW_MM, // 3
    CUBE_VIEW_MM_FULL_LOAD, // 4
    CUBE_VIEW_MM_MLA  // 5
};

enum IfaSocVersion : uint32_t {
  SOC_ASCEND_910B = 0,
  SOC_ASCEND_310P = 1,
  SOC_ASCEND_910_95 = 2,
  SOC_ASCEND_910_55 = 3,
};


enum IfaLayout : uint32_t {
    BSH_BSND = 0,
    BNSD = 1,
    NZ = 2,
    TND = 3,
    NBSD = 4,
    NTD = 5
};

enum IfaAmlaMode : uint32_t {
    DISABLE_AMLA = 0, // 不使能AMLA
    AMLA = 1,
    AMLA_3BUF = 2
};

enum IfaMaskType : uint32_t {
    NO_MASK = 0,
    MASK_NORM = 1,
    MASK_SWA_NORM = 2,
    MASK_SWA_COMPRESS = 3,
};

constexpr uint32_t BYTE_BLOCK = 32;
constexpr uint32_t KVINT4_BYTE_BLOCK = 64;
constexpr uint32_t NUM_BYTES_FLOAT = 4;
constexpr uint32_t NUM_BYTES_FLOAT16 = 2;
constexpr uint32_t NUM_BYTES_BF16 = 2;
constexpr uint32_t NUM_BYTES_BOOL = 1;
constexpr uint32_t NUM_BYTES_INT8 = 1;
constexpr uint32_t MAX_MATMUL_BASE = 512;
constexpr uint32_t MATMUL_BASE_N = 256;
constexpr uint32_t MAX_MATMUL_BASE_M = 128;
constexpr uint32_t MAX_SPLIT_SIZE = 8192;
constexpr uint32_t L0B_SIZE = 64 * 1024;
constexpr uint32_t L0C_SIZE = 128 * 1024;
constexpr uint32_t DIM_BNSD = 4;
constexpr uint32_t DIM_BNSD_OR_BNSD = 4;
constexpr uint32_t DIM_BSH = 3;
constexpr uint32_t DIM_TND = 3;
constexpr uint32_t DIM_PER_TOKEN_KvSplit = 2;
constexpr uint32_t DIM_PER_TOKEN = 3;
constexpr uint32_t PER_CHANNEL_MODE = 0;
constexpr uint32_t PER_TOKEN_MODE = 1;
constexpr uint32_t PER_CHANNEL_TOKEN_MODE = 2;
constexpr uint32_t DEQUANT_PER_CHANNEL_MODE = 0; // 下面的0~4代表用户输入的数值，与上面的PER_CHANNEL_MODE、PER_TOKEN_MODE含义不同
constexpr uint32_t DEQUANT_PER_TOKEN_MODE = 1;
constexpr uint32_t DEQUANT_PER_TENSOR_HEAD_MODE = 2;
constexpr uint32_t DEQUANT_PER_TOKEN_HEAD_MODE = 3;
constexpr uint32_t DEQUANT_PER_TOKEN_PA_MODE = 4;
constexpr uint32_t DEQUANT_PER_TOKEN_HEAD_PA_MODE = 5;
constexpr uint32_t DIM_PER_CHANNEL_BNSD = 4;
constexpr uint32_t DIM_PER_CHANNEL_BSND = 3;
constexpr uint32_t DIM_PER_CHANNEL_BSH = 2;
constexpr uint32_t DIM_PER_TENSOR = 1;
constexpr uint32_t BLOCK_SIZE = 16;
constexpr uint32_t PER_TOKEN_N = 0;
constexpr uint32_t PER_TOKEN_B = 1;
constexpr uint32_t PER_TOKEN_S = 2;
constexpr uint32_t FIA_BALANCE_SG_BASIC_SIZE = 128;   // 均衡分核格式，cube M轴的tiling大小


class IFATiling {
public:
    IFATiling() = default;
    ~IFATiling() = default;

    ge::graphStatus DoTiling(gert::TilingContext &context);
    ge::graphStatus RunBigKernelTiling(IncreFlashAttentionContext &context, IncreFlashAttentionTilingDataV2 &tilingData,
                                       bool isWorkspace = false);
    ge::graphStatus IncreFlashAttentionSetTilingData(gert::TilingContext &context,
                                                     IncreFlashAttentionTilingDataV2 &tilingData);
    static ge::graphStatus ConvertContext(gert::TilingContext &context, IncreFlashAttentionContext &ifaContext);
    bool NeedRollBack()
    {
        return passToOldTiling_;
    }

    bool TilingDataBack()
    {
        return !atbRunFlag_;
    }
    uint32_t GetAntiquantSeqLength();
    bool IsBalanceSplitCore();

private:
    ge::graphStatus GetNpuInfo();
    ge::graphStatus PreProcess();
    ge::graphStatus ProcessBaseInputs();
    ge::graphStatus ProcessOptionalTensors();
    ge::graphStatus ProcessQuant2();
    ge::graphStatus ProcessDequant1();
    ge::graphStatus ProcessDequant2();
    ge::graphStatus ProcessAntiQuant();
    ge::graphStatus ProcessKVPaddingSize();
    ge::graphStatus ProcessSharedPrefixLen();
    ge::graphStatus ProcessCheckAtbFormat();
    ge::graphStatus AtbTilingProcess();
    ge::graphStatus AtbTilingCheck();
    ge::graphStatus AtbParamSet();
    ge::graphStatus AtbParamGet();
    ge::graphStatus AtbSplitBlock();
    ge::graphStatus AtbCheckMask();
    ge::graphStatus AtbCheckFlag();
    void SetupPerfMode();
    bool EnableAllVec();
    bool EnableCubeViewMM();
    bool EnableCubeViewMMFullLoad();
    bool EnableC1V1();
    void UpdatePerfMode();
    void SetCoreNum();
    void SetDealBN2Num();
    uint32_t GetTotalQTaskNum();

    ge::graphStatus InitInOutMode();
    ge::graphStatus CheckBaseInputsNull();
    ge::graphStatus CheckKVShape(const size_t &size, const gert::StorageShape *keyTensorInList, const gert::StorageShape *valueTensorInList);
    ge::graphStatus ZeroTensorProcess();
    ge::graphStatus SharedPrefixTiling();
    ge::graphStatus SharedPrefixCheckBasic();
    ge::graphStatus SharedPrefixCheckShapes(const gert::Shape &keyShape, const gert::Shape &valueShape);

    ge::graphStatus CheckUbSpace();
    ge::graphStatus CheckPABlockSize();
    ge::graphStatus SetQuantFlag();

    ge::graphStatus CheckQuant2Shape(const gert::Shape &inputParaShape);
    ge::graphStatus ProcessQuant2Dtype();
    ge::graphStatus CheckKVAntiQuantMode();
    ge::graphStatus CheckKVAntiQuantPerToken(const gert::Shape &inputParaShape);
    ge::graphStatus CheckKVAntiQuantPerHead(const gert::Shape &inputParaShape);
    ge::graphStatus CheckKVAntiQuantParamsInPagedAttention();
    ge::graphStatus CheckKVAntiQuantParamsShapeInPagedAttention(const gert::Shape &inputParaShape);
    ge::graphStatus CheckKVAntiQuantPerChannel(const gert::Shape &inputParaShape);
    ge::graphStatus CheckKVAntiQuantParaShapeLegal(const gert::Shape &inputParaShape);
    ge::graphStatus CheckAntiQuantParam(const gert::Tensor *antiquantScaleTensor,
                                        const gert::Tensor *antiquantOffsetTensor,
                                        const gert::CompileTimeTensorDesc *antiquantScaleDesc,
                                        const gert::CompileTimeTensorDesc *antiquantOffsetDesc);
    ge::graphStatus CheckAntiQuantParamKeyType(const gert::Tensor *antiquantOffsetTensor,
                                               const gert::CompileTimeTensorDesc *antiquantScaleDesc,
                                               const gert::CompileTimeTensorDesc *antiquantOffsetDesc);
    ge::graphStatus CheckAntiQuantParamValueType(const gert::Tensor *antiquantOffsetTensor,
                                                 const gert::CompileTimeTensorDesc *antiquantScaleDesc,
                                                 const gert::CompileTimeTensorDesc *antiquantOffsetDesc);
    ge::graphStatus CheckSupportKVLeftPadding();
    ge::graphStatus CheckInputFormatAndLimits();
    ge::graphStatus CheckInputParameterFormat();
    ge::graphStatus CheckInputAntiquantFormat();
    ge::graphStatus ProcessCheckATBInput();
    bool IsSupportFormat(const ge::Format format);
    uint32_t GetTypeSize(ge::DataType dtype);

    ge::graphStatus CheckMlaKeyRope();
    ge::graphStatus CheckMlaMisc();
    ge::graphStatus CheckMlaAttrs();

    bool CalcUbBmm();
    bool CalcUbSoftMax();
    bool CalcUbAttenMask();
    bool CalcUbQuant();
    bool CalcUbDeQuant();
    bool CalcUbAntiQuant();
    bool CalcUbPageAttention();
    bool CalcUbKvSplit();

    bool CheckIfRollBack();
    bool CanChangeToNew();
    void AdjustPABmm1Tiling(uint32_t &bmm1BaseN);
    bool ShapeEqual(const gert::Shape &aShape, const gert::Shape &bShape);

    ge::graphStatus SplitUnbalanced();
    ge::graphStatus CalcInnerSize(uint32_t seqSize);
    ge::graphStatus SplitBN();

    std::vector<int64_t> InitSparseValidArray(const int64_t *actualLens);

    bool IsFlashDecode(uint32_t coreNum, IfaPerfMode perfMode);
    bool DealSameSeqEachBatch();
    bool HasZeroSeqBatch();

    ge::graphStatus SplitBNS();

    bool CheckWorkSpace();
    bool GetMatmulType(ge::DataType getype, matmul_tiling::DataType *mmType);

    ge::graphStatus CalcBlockDim();
    ge::graphStatus GenTilingKey();

    ge::graphStatus FillTiling();
    void FillTilingBaseParams();
    void FillTilingSplitKV();
    void FillTilingCoreParams();
    void FillTilingSingleCoreParams();
    void FillTilingSingleCoreTensorSize();
    void FillTilingSoftmax();
    void FillTilingSoftmaxFlashTiling();
    void FillTilingTranspose();
    void FillTilingOutputParams();
    bool GetBmm1Tiling(const matmul_tiling::DataType &qType, const matmul_tiling::DataType &kvType, const uint32_t M);
    bool GetBmm2Tiling(const matmul_tiling::DataType &qType, const matmul_tiling::DataType &kvType, const uint32_t M);
    bool FillTilingBmm(); // may fail

    ge::graphStatus FillTilingMla();
    void FillTilingBaseParamsMla();
    void FillTilingSplitKVMla();
    void FillTilingCoreParamsMla();
    void FillTilingSingleCoreParamsMla();
    void FillTilingSingleCoreTensorSizeMla();

    ge::graphStatus CalcSysPrefixWorkSpace();
    ge::graphStatus CalcSysPrefixBlockDim();
    ge::graphStatus SplitForLseCombine();

    void CalcFDWorkSpace(const uint32_t actCoreNum);
    void NormalCalcFDWorkSpace(const uint32_t actCoreNum);
    void MLACalcFDWorkSpace(const uint32_t actCoreNum);

    uint32_t CalcBalanceFDParamNums(const uint32_t actCoreNum);
    uint32_t CalcUnbalanceFDParamNums();

private:
    bool passToOldTiling_ = false;
    uint32_t numHeads_ = 0;
    float scaleValue_ = 0;
    uint32_t numKvHeads_ = 0;
    uint32_t qTokens_ = 0;
    uint32_t blockSize_ = 0;
    uint32_t innerPrecise_ = 0;
    uint32_t nNumOfQInOneGroup_ = 1;
    uint32_t msdIterNum_ = 1;
    uint32_t antiquantMode_ = 0;
    uint32_t antiquantPerTensorFlag_ = 0;
    uint32_t antiquantPerHeadFlag_ = 0;
    uint32_t antiquantParamsInPagedAttentionFlag_ = 0;
    uint32_t antiquantNum_ = 2;
    uint32_t maskHeadStride_ = 0;
    uint32_t maskBatchStride_ = 0;
    uint32_t headSplit_ = 0;

    uint32_t headDimRope_ = 64;
    uint32_t headDim_ = 0;
    uint32_t seqSize_ = 0;
    uint32_t batchSize_ = 0;
    IfaLayout inputLayout_ = IfaLayout::BSH_BSND;
    IfaLayout inputKvLayout_ = IfaLayout::BSH_BSND;
    IfaLayout outputLayout_ = IfaLayout::BSH_BSND;
    uint32_t sMax_ = 0;
    uint32_t tSeqSize_ = 1; // TND格式T轴长度
    uint32_t qSeqSize_ = 1; // 默认S1 = 1
    uint32_t blockTypeSize_ = 0; // 计算中间量大小
    uint32_t kvSplitPart_ = 1;

    uint32_t sMaxPrefix_ = 0;
    uint32_t maxActualPrefixLen_ = 0;

    ge::DataType inputQType_ = ge::DT_FLOAT16;
    ge::DataType inputKvType_ = ge::DT_FLOAT16;
    ge::DataType outputType_ = ge::DT_FLOAT16;

    size_t ubSize_ = 0;
    size_t l1Size_ = 0;
    size_t l0cSize_ = 0;
    size_t l0bSize_ = 0;
    uint32_t coreNum_ = 0;
    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    IfaSocVersion socVersion_ = IfaSocVersion::SOC_ASCEND_910B;
    size_t libapiSize_ = 0;

    size_t mmResUbSize_ = 0;
    size_t bmm2ResUbSize_ = 0;
    size_t qPreSizeMla_= 0;

    size_t softmaxFlashTmpSize_ = 0;
    size_t softmaxTmpSize_ = 0;
    size_t softMaxSize_ = 0;

    size_t selectWithByteMaskTmpMinSize_ = 0;

    bool pseShiftFlag_ = false;
    uint32_t pseShiftTypeSize_ = NUM_BYTES_FLOAT16;
    uint32_t pseShiftBatch_ = 0U;
    uint32_t pseShiftS1_ = 0U;

    bool attenMaskFlag_ = false;
    uint32_t attenMaskSize_ = 0;
    uint32_t attenMaskTypeSize_ = 0;

    bool antiQuantFlag_ = false;
    size_t antiquantUb_ = 0;
    bool kvAntiParamSplitFlag_ = false;

    bool pageAttentionFlag_ = false;
    uint32_t maxBlockNumPerBatch_ = 0;
    size_t kvPageResUbSize_ = 0;
    uint32_t totalBlockNum_ = 0;

    bool batchContinuousFlag_ = true;
    std::vector<int64_t> kvListSeqLens_;

    bool actualSeqLenFlag_ = false;
    bool kvPaddingSizeFlag_ = false;

    bool quantFlag_ = false;
    size_t quantUbSize_ = 0;

    bool isOutQuantPerChnOut_ = false;
    bool isOutQuantTypeBf16_ = false;

    uint32_t actualLenQDims_ = 0;
    uint32_t actualLenDims_ = 0;
    uint32_t maxActualseq_ = 0;
    bool isSameActualseq_ = true;
    bool isSameSeqAllKVTensor_ = true;
    bool hasZeroActualseq_ = false;
    bool hasZeroSeqKVTensor_ = false;
    uint32_t dealBN2Num_ = DEAL_BN2_NUM;
    uint32_t seqStepQ_ = 0;

    // flash config
    uint32_t sInnerLoopTimes_ = 0;
    uint32_t sInnerSize_ = 0; // flash attention
    uint32_t sInnerSizeTail_ = 0;
    uint32_t sInnerSizeAlign_ = 0;
    uint32_t headDimAlign_ = 0;
    // uint32_t sOuterSize_;  // flash decode s2

    bool isSplitBPolicy_ = false;
    bool splitKVFlag_ = false;
    uint32_t kvSplit_ = 0;
    bool splitKVFlagPrefix_ = false;
    uint32_t antiqSeqSize_ = 0;

    IfaPerfMode perfMode_ = IfaPerfMode::NORMAL;
    TilingInOutMode inOutMode_ = TilingInOutMode::FP16_FP16;
    IfaAmlaMode amlaMode_ = IfaAmlaMode::DISABLE_AMLA;
    size_t workspaceSize_ = 0;

    uint32_t taskRation_ = 0;
    uint32_t usedCoreNum_ = 0;

    uint32_t startIdxEachCore_[MAX_CORE_NUM] = {};
    IncreFlashAttentionContext *context_ = nullptr;
    IncreFlashAttentionTilingData *tilingData_ = nullptr;
    IncreFlashAttentionBaseParams *tilingDataBase_ = nullptr;
    IncreFlashAttentionSplitCoreParams *tilingDataCore_ = nullptr;
    bool isWorkspace_ = false;

    uint32_t formerCoreNum_ = 0;
    uint32_t blockSplitBn2Range_ = 0;
    uint32_t tailSplitedBatchRange_ = 0;
    uint32_t groupSplitSize_ = 0;
    uint32_t s1SplitSize_ = 0;
    uint32_t gOuter_ = 1;
    uint32_t s1Outer_ = 1;
    uint32_t sparseMode_ = 0;  // modify
    uint32_t gMax_ = 128;

    uint32_t l2CacheOffFlag_ = 0;
    // softmaxLse
    bool softmaxLseFlag_ = false;

    bool ropeFlag_ = false;

    bool sysPrefixFlag_ = false;
    bool isSysPrefixTiling_ = false;
    uint32_t batchSizeQ_ = 1;
    uint32_t actualLenDimsPrefix_ = 0;
    bool atbRunFlag_ = false;

    uint64_t prefixAttenOutOffset_ = 0;
    uint64_t userPromptAttenOutOffset_ = 0;
    uint64_t tmpLseOffset_ = 0;

    uint32_t formerCoreNumSp_ = 0;
    uint32_t blockSplitBn2RangeSp_ = 0;
    uint32_t tailSplitedBatchRangeSp_ = 0;
    uint32_t combinUsedCore_ = 0;

    IncreFlashAttentionTilingAtbDataV2 ifaTilingAtbData;
    IncreFlashAttentionTilingDataMla tilingDataMla_;

    bool balanceModeFlag_ = false;
};

std::string DataTypeToSerialString(ge::DataType type);

ge::graphStatus TilingPrepareForIncreFlashAttention(gert::TilingParseContext *context);
ge::graphStatus TilingIncreFlashAttentionAdapter(gert::TilingContext *context, IncreFlashAttentionContext &ifaContext,
                                                 IncreFlashAttentionTilingDataV2 &ifaTilingData);

IFA_EXTERN_C ge::graphStatus TilingIncreFlashAttention(gert::TilingContext *context);
} // namespace optiling
#endif // OP_HOST_ADNFUSEDINFERATTENTION_TILING_H
