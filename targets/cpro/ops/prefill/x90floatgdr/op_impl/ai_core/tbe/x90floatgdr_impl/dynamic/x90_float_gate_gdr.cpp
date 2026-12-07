#include "kernel_operator.h"

#define UB_SIZE 131072
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define ceil_div(a, b) ((a)+(b)-1)/(b)

namespace AscendC {
namespace Qwen3Next {

enum GatedDeltaRuleMode { CHUNK, RECURRENT };

template <GatedDeltaRuleMode Mode>
class ChunkGatedDeltaRuleKernel {
public:
    __aicore__ inline ChunkGatedDeltaRuleKernel(){};    
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR beta, GM_ADDR initial_state, GM_ADDR effective_length, GM_ADDR core_attn, GM_ADDR yz, GM_ADDR workspace, const X90FloatGateGdrTilingData &tilingIn, TPipe *pipeIn);
    __aicore__ inline void InitWorkSpace(GM_ADDR workspace);
    __aicore__ inline void InitUB();
    __aicore__ inline void Process();
    __aicore__ inline void ProcessSequentialFP32();
    __aicore__ inline void GCumsumFloat();
    __aicore__ inline void L2normDim128Float(LocalTensor<half> src, uint32_t head_num, LocalTensor<float> ub_temp2, LocalTensor<float> ub_temp4, LocalTensor<float> ub_temp6);
    __aicore__ inline void L2normDim128Half(LocalTensor<half> src, uint32_t head_num, LocalTensor<float> ub_temp2, LocalTensor<float> ub_temp4, LocalTensor<float> ub_temp6);
    __aicore__ inline void TransposeBetaHalf(GlobalTensor<half> bGlobal, GlobalTensor<half> btransGlobal, LocalTensor<half> ub_temp_half_1, LocalTensor<half> ub_temp_half_2);
    __aicore__ inline void Transpose_64_128(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> tmp1, LocalTensor<float> tmp2);
    __aicore__ inline void LoadQKVHalf(LocalTensor<half> dst, GlobalTensor<half> src, uint32_t block_count);
    __aicore__ inline void LoadQKVHalfWithTail(LocalTensor<half> dst, GlobalTensor<half> src, uint32_t chunk_index);
    __aicore__ inline void StoreAttnHalf(GlobalTensor<half> dst, LocalTensor<half> src, uint32_t block_count);
    __aicore__ inline void StoreAttnHalfWithTail(GlobalTensor<half> dst, LocalTensor<half> src, uint32_t chunk_index);

    __aicore__ inline void UB2L1_ND2ZZ(LocalTensor<half> dst, LocalTensor<half> src, LocalTensor<half> tmp, LocalTensor<half> tmp1, uint16_t row, uint16_t column, bool istranspose);
    __aicore__ inline void UB2L1_ND2ZN(LocalTensor<half> dst, LocalTensor<half> src, LocalTensor<half> tmp, LocalTensor<half> tmp1, uint16_t row, uint16_t column, bool istranspose);
    __aicore__ inline void UB2L1_ND2NZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void L12L0A_ZZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void L12L0B_ZN(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void L12UB_NZ2ND(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void MatMul(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, uint16_t m, uint16_t n, uint16_t k);
    __aicore__ inline void MatMul_tril_64x64(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB);
    __aicore__ inline void UB2L1_ZZ2ZN(LocalTensor<half> dst, LocalTensor<half> src,  LocalTensor<half> tmp, uint16_t row, uint16_t column);
    __aicore__ inline void UB_ZZ2ND(LocalTensor<half> dst, LocalTensor<half> src,  LocalTensor<half> tmp, uint16_t row, uint16_t column);
    __aicore__ inline void UB_ND2ZZ(LocalTensor<half> dst, LocalTensor<half> src, LocalTensor<half> tmp, LocalTensor<half> tmp1, uint16_t row, uint16_t column);

    __aicore__ inline void UB_ND2NZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void UB_NZ2ND(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void L12L0BNZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void L12L0AZZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void CopySubById(LocalTensor<half> dst, LocalTensor<half> src, uint32_t chunk_id, uint32_t chunk_size, bool isIn);
    __aicore__ inline void MatMul_B_L1NZ(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, uint16_t m, uint16_t n, uint16_t k);
    __aicore__ inline void ComputeBlockRecursiveInverse(LocalTensor<half> src, LocalTensor<half> ub_temp_half, LocalTensor<half> ub_temp_half1, LocalTensor<half> ub_temp_half2, LocalTensor<half> l1_tmp_half, uint32_t chunk_size);
    __aicore__ inline void ComputeBlockRecursiveInverse32(LocalTensor<half> src, LocalTensor<half> ub_temp_half, LocalTensor<half> ub_temp_half1, LocalTensor<half> ub_temp_half2, LocalTensor<half> l1_tmp_half, uint32_t chunk_size);
    __aicore__ inline void ComputeBlockRecursiveInverse16(LocalTensor<half> src, LocalTensor<half> ub_temp_half, LocalTensor<half> ub_temp_half1, LocalTensor<half> ub_temp_half2, LocalTensor<half> l1_tmp_half, uint32_t chunk_size);


    __aicore__ inline void MatMul_A_Trans_B_L1NZ(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, uint16_t m, uint16_t n, uint16_t k);
    __aicore__ inline void L12L0AZZTrans(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column);
    __aicore__ inline void MatMul_A_B_Trans_L1NZ(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, uint16_t m, uint16_t n, uint16_t k);

    uint32_t batchSize;
    uint32_t seqLen;
    uint32_t numHead;
    uint32_t headDimQK;
    uint32_t headDimV;
    uint32_t chunkSize;
    bool useQKL2normInKernel;
    bool outputFinalState;
    uint32_t seqLenPaded;
    uint32_t tailSeqLen;

    float headDimQKfp32;

    TBuf<TPosition::VECCALC> UbBuf;

    TBuf<TPosition::A2> L0ABuf;
    TBuf<TPosition::B2> L0BBuf;
    TBuf<TPosition::A1> L1Buf;
    TBuf<TPosition::CO1> L0CBuf;

    GlobalTensor<half> qGlobal;
    GlobalTensor<half> kGlobal;
    GlobalTensor<half> vGlobal;
    GlobalTensor<half> gGlobal;
    GlobalTensor<float> gFloatGlobal;
    GlobalTensor<half> bGlobal;
    GlobalTensor<half> isGlobal;
    GlobalTensor<int16_t> effectiveGlobal;

    GlobalTensor<half> attnGlobal;
    GlobalTensor<half> lsGlobal;
    
    GlobalTensor<half> gtransGlobal;
    GlobalTensor<float> gCumsumGlobal;
    GlobalTensor<half> btransGlobal;
    
    LocalTensor<half> l1_temp0;
    LocalTensor<half> l0a_temp0;
    LocalTensor<half> l0b_temp0;
    LocalTensor<half> l0c_temp0;

    LocalTensor<half> kchunkHalfGlobal;
    LocalTensor<half> kchunkHalfTransposeGlobal;
    LocalTensor<half> kbetaHalfGlobal;
    LocalTensor<half> kbetaktransHalfGlobal;
    LocalTensor<half> qchunkHalfGlobal;
    LocalTensor<half> qchunkktransHalfGlobal;
    LocalTensor<half> qchunkgexpHalfGlobal;
    LocalTensor<half> lsHalfGlobal;
    LocalTensor<half> attnInterHalfGlobal;
    LocalTensor<half> attntmpbetagexpHalfGlobal;
    LocalTensor<half> kcumdecayHalfGlobal;
    LocalTensor<half> vprimeHalfGlobal;
    LocalTensor<half> attntmpbetaHalfGlobal;
    LocalTensor<half> vchunkHalfGlobal;
    LocalTensor<half> attntmpvchunkHalfGlobal;
    LocalTensor<half> vnewHalfGlobal;
    LocalTensor<half> attnHalfGlobal;
    LocalTensor<half> attnvnewHalfGlobal;
    LocalTensor<half> ktransdecaymaskHalfGlobal;
    LocalTensor<half> kdecaymaskvnewHalfGlobal;
    LocalTensor<half> lsgexpHalfGlobal;
    LocalTensor<half> identityMatrix2;
    LocalTensor<half> identityMatrix;
    LocalTensor<float> tempVar;
    LocalTensor<float> identityMatrixFloat;
    LocalTensor<half> tempVarHalf;

    LocalTensor<float> lsgexpGlobal;
    LocalTensor<float> SLowerTriangularFloat;
    // LocalTensor<float> kL1Float;
    // LocalTensor<float> qL1Float;
    // LocalTensor<float> vL1Float;
    
    LocalTensor<float> ub_temp0;
    LocalTensor<float> ub_temp1;
    LocalTensor<float> ub_temp2;
    LocalTensor<float> ub_temp3;
    LocalTensor<float> ub_temp4;
    LocalTensor<float> ub_temp5;
    LocalTensor<float> ub_temp6;
    LocalTensor<float> ub_temp7;

    LocalTensor<half> ub_temp_half_0;
    LocalTensor<half> ub_temp_half_1;
    LocalTensor<half> ub_temp_half_2;
    LocalTensor<half> ub_temp_half_3;
    LocalTensor<half> ub_temp_half_4;
    LocalTensor<half> ub_temp_half_5;
    LocalTensor<half> ub_temp_half_6;
    LocalTensor<half> ub_temp_half_7;

    TPipe *pipe;
};

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::InitUB() {
    pipe->InitBuffer(UbBuf, UB_SIZE);
    ub_temp0 = UbBuf.Get<float>();
    ub_temp1 = ub_temp0[64 * 64]; //1
    ub_temp2 = ub_temp1[64 * 64]; //2
    ub_temp3 = ub_temp2[64 * 64]; //3
    ub_temp4 = ub_temp3[64 * 64]; //4
    ub_temp5 = ub_temp4[64 * 64]; //5
    ub_temp6 = ub_temp5[64 * 64]; //6
    ub_temp7 = ub_temp6[64 * 64]; //7

    ub_temp_half_0 = ub_temp0.ReinterpretCast<half>();
    ub_temp_half_1 = ub_temp1.ReinterpretCast<half>();
    ub_temp_half_2 = ub_temp2.ReinterpretCast<half>();
    ub_temp_half_3 = ub_temp3.ReinterpretCast<half>();
    ub_temp_half_4 = ub_temp4.ReinterpretCast<half>();
    ub_temp_half_5 = ub_temp5.ReinterpretCast<half>();
    ub_temp_half_6 = ub_temp6.ReinterpretCast<half>();
    ub_temp_half_7 = ub_temp7.ReinterpretCast<half>();

    pipe->InitBuffer(L1Buf, 1024*1024);
    l1_temp0 = L1Buf.Get<half>();
    kchunkHalfGlobal = l1_temp0[128 * 1024];
    kchunkHalfTransposeGlobal = kchunkHalfGlobal[chunkSize * headDimQK];
    kbetaHalfGlobal = kchunkHalfTransposeGlobal[chunkSize * headDimQK];
    kbetaktransHalfGlobal = kbetaHalfGlobal[chunkSize * headDimQK];
    qchunkHalfGlobal = kbetaktransHalfGlobal[chunkSize * chunkSize];
    qchunkktransHalfGlobal = qchunkHalfGlobal[chunkSize * headDimQK];
    qchunkgexpHalfGlobal = qchunkktransHalfGlobal[chunkSize * chunkSize];
    lsHalfGlobal = qchunkgexpHalfGlobal[chunkSize * headDimQK];
    attnInterHalfGlobal = lsHalfGlobal[headDimQK * headDimV];
    attntmpbetagexpHalfGlobal = attnInterHalfGlobal[chunkSize * headDimV];
    kcumdecayHalfGlobal = attntmpbetagexpHalfGlobal[chunkSize * chunkSize];
    vprimeHalfGlobal = kcumdecayHalfGlobal[chunkSize * headDimV];
    attntmpbetaHalfGlobal = vprimeHalfGlobal[chunkSize * headDimV];
    vchunkHalfGlobal = attntmpbetaHalfGlobal[chunkSize * chunkSize];
    attntmpvchunkHalfGlobal = vchunkHalfGlobal[chunkSize * headDimV];
    vnewHalfGlobal = attntmpvchunkHalfGlobal[chunkSize * headDimV];
    attnHalfGlobal = vnewHalfGlobal[chunkSize * headDimV];
    attnvnewHalfGlobal = attnHalfGlobal[chunkSize * chunkSize];
    ktransdecaymaskHalfGlobal = attnvnewHalfGlobal[chunkSize * headDimV];
    kdecaymaskvnewHalfGlobal = ktransdecaymaskHalfGlobal[chunkSize * headDimQK];
    lsgexpHalfGlobal = kdecaymaskvnewHalfGlobal[headDimQK * headDimV];
    identityMatrix2 = lsgexpHalfGlobal[headDimQK * headDimV];
    identityMatrix = identityMatrix2[chunkSize * chunkSize]; //ZZ
    // tempVarHalf = identityMatrix[chunkSize * chunkSize];
    SLowerTriangularFloat = identityMatrix[chunkSize * chunkSize].ReinterpretCast<float>();


    tempVar = l1_temp0[128*128*4].ReinterpretCast<float>(); //ZZ
    identityMatrixFloat = tempVar[chunkSize * headDimQK];
    lsgexpGlobal = identityMatrixFloat[chunkSize * chunkSize];

    // kL1Float = l1_temp0.ReinterpretCast<float>();
    // qL1Float = kL1Float[numHead * headDimQK];
    // vL1Float = qL1Float[numHead * headDimQK]; 

    pipe->InitBuffer(L0ABuf, 1024*64);
    l0a_temp0 = L0ABuf.Get<half>();

    pipe->InitBuffer(L0BBuf, 1024*64);
    l0b_temp0 = L0BBuf.Get<half>();

    pipe->InitBuffer(L0CBuf, 1024*128);
    l0c_temp0 = L0CBuf.Get<half>();
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::InitWorkSpace(GM_ADDR workspace) {
    
    int baseSize = batchSize * seqLenPaded * numHead;
    int blockSizeV = chunkSize * headDimV;
    int blockSizeQK = chunkSize * headDimQK;
    int blockSizeChunk = chunkSize * chunkSize;
    int lsSize = headDimV * headDimQK;
    btransGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(workspace), baseSize);
    gtransGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(workspace) + baseSize, baseSize);
    gCumsumGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(workspace) + baseSize * 4  + blockSizeQK * 28, baseSize);
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::StoreAttnHalfWithTail(GlobalTensor<half> dst, LocalTensor<half> src, uint32_t chunk_index)
{   
    // 尾块分类讨论，如果尾块可以被chunkSize整除，则正常搬运，否则搬运tailSeqLen长度
    if ( (chunk_index == ((seqLenPaded/chunkSize) - 1)) && (tailSeqLen != 0) ){   
        StoreAttnHalf(dst, src, tailSeqLen);
    }
    else{
        StoreAttnHalf(dst, src, chunkSize);
    }
}


template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::StoreAttnHalf(GlobalTensor<half> dst, LocalTensor<half> src, uint32_t block_count)
{   
    DataCopyParams repeatParams_half_attn;
    repeatParams_half_attn.blockLen = headDimV * 2 / 32;
    repeatParams_half_attn.srcStride = 0;
    repeatParams_half_attn.dstStride = headDimV * (numHead - 1) * 2 / 32;
    repeatParams_half_attn.blockCount = block_count;
    DataCopy<half>(dst, src, repeatParams_half_attn);
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::LoadQKVHalfWithTail( LocalTensor<half> dst, GlobalTensor<half> src, uint32_t chunk_index)
{   
    // 尾块分类讨论，如果尾块可以被chunkSize整除，则正常搬运，否则搬运tailSeqLen长度
    if ( (chunk_index == ((seqLenPaded/chunkSize) - 1)) && (tailSeqLen != 0) ){
        Duplicate<half>(dst, (half)0, chunkSize * headDimQK);
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        // PipeBarrier<PIPE_ALL>();
        LoadQKVHalf(dst, src, tailSeqLen);
    }
    else{
        LoadQKVHalf(dst, src, chunkSize);
    }
}


template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::LoadQKVHalf( LocalTensor<half> dst, GlobalTensor<half> src, uint32_t block_count)
{   
    DataCopyParams repeatParams_half_qkv;
    repeatParams_half_qkv.blockLen = headDimQK * 2 / 32;
    repeatParams_half_qkv.srcStride = headDimQK * (numHead - 1) * 2 / 32;
    repeatParams_half_qkv.dstStride = 0;
    repeatParams_half_qkv.blockCount = block_count;
    DataCopy<half>(dst, src, repeatParams_half_qkv);
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::Transpose_64_128(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> tmp1, LocalTensor<float> tmp2) 
{
    DataCopyParams repeatParams;
    repeatParams.blockLen = 1;
    repeatParams.srcStride = 15;
    repeatParams.dstStride = 0;
    repeatParams.blockCount = 64;
    PipeBarrier<PIPE_ALL>();

    for (int i = 0; i < 16; i++) {
        DataCopy<float>(tmp1[64 * 8 * i], src[8 * i], repeatParams);
    }

    PipeBarrier<PIPE_ALL>();
    uint64_t inputPtr[16];
    uint64_t outputPtr[16];
    inputPtr[0] = reinterpret_cast<uint64_t>(tmp1.GetPhyAddr());
    for (int i = 1; i < 16; i++) {
        inputPtr[i] = inputPtr[i - 1] + 32;
    }
    outputPtr[0] = reinterpret_cast<uint64_t>(tmp2.GetPhyAddr());
    outputPtr[1] = outputPtr[0] + 32;
    for (int i = 2; i < 16; i++) {
        outputPtr[i] = outputPtr[i - 2] + 128 * 64 / 8 * 4;
    }
    TransDataTo5HDParams nchwconvParams;
    nchwconvParams.repeatTimes = 128 * 64 / 16 / 8;
    nchwconvParams.dstRepStride = 2;
    nchwconvParams.srcRepStride = 16;

    PipeBarrier<PIPE_ALL>();
    TransDataTo5HD<float>(outputPtr, inputPtr, nchwconvParams);

    PipeBarrier<PIPE_ALL>();

    repeatParams.blockLen = 8;
    repeatParams.srcStride = 120;
    repeatParams.dstStride = 0;
    repeatParams.blockCount = 8;
    // DataCopy(ubSec4, ubSec3, repeatParams);
    for (int i = 0; i < 16; i++) {
        DataCopy<float>(dst[64 * 8 * i], tmp2[64 * i], repeatParams);
    }
    PipeBarrier<PIPE_ALL>();
}


template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::TransposeBetaHalf(GlobalTensor<half> bGlobal, GlobalTensor<half> btransGlobal, LocalTensor<half> ub_temp_half_1, LocalTensor<half> ub_temp_half_2)
{
   
    int blockLen = 16;
    int headGroupNum = numHead / blockLen;
    int seqLenGroupNum = seqLenPaded / blockLen;
    int blockTailSeqLen = seqLen % blockLen;
    int fullBlockGroupNum = ceil_div(seqLen, blockLen);
    
    DataCopyParams repeatParams_in;
    repeatParams_in.blockLen = blockLen * 2 / 32;
    repeatParams_in.srcStride = blockLen * (headGroupNum - 1) * 2 / 32;
    repeatParams_in.dstStride = 0;
    repeatParams_in.blockCount = blockLen;

    DataCopyParams repeatParams_in_tail;
    repeatParams_in_tail.blockLen = blockLen * 2 / 32;
    repeatParams_in_tail.srcStride = blockLen * (headGroupNum - 1) * 2 / 32;
    repeatParams_in_tail.dstStride = 0;
    repeatParams_in_tail.blockCount = blockTailSeqLen;

    DataCopyParams  repeatParams_out;
    repeatParams_out.blockLen = blockLen * 2 / 32;
    repeatParams_out.srcStride = 0;
    repeatParams_out.dstStride = blockLen * (seqLenGroupNum - 1) * 2 / 32;
    repeatParams_out.blockCount = blockLen;

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    // transDataParams.repeatTimes = headGroupNum * seqLenGroupNum;
    transDataParams.repeatTimes = seqLenGroupNum;
    transDataParams.dstRepStride = blockLen;
    transDataParams.srcRepStride = blockLen;

    // LocalTensor<half> ub_temp_half_1 = ub_temp0.ReinterpretCast<half>();
    // LocalTensor<half> ub_temp_half_2 = ub_temp7.ReinterpretCast<half>();

    uint64_t dstLocalList[16];
    for (int b = 0; b < 16; b++) {
        dstLocalList[b] = (uint64_t)(ub_temp_half_2[blockLen * b].GetPhyAddr());
    }
    uint64_t srcLocalList[16];
    for (int b = 0; b < 16; b++) {
        srcLocalList[b] = (uint64_t)(ub_temp_half_1[blockLen * b].GetPhyAddr());
    }

    for (int i = 0; i < batchSize; i++){
        ///////////////////////////////  beta //////////////////////////////
        // for(int r=0; r < (headGroupNum*seqLenGroupNum); r++){
        for(int j_index=0; j_index<headGroupNum; j_index++){
            for (int k_index=0; k_index<seqLenGroupNum; k_index++){
                if (k_index < fullBlockGroupNum){
                    int src_index = i * numHead * seqLen + k_index * numHead * blockLen + j_index * blockLen;
                    if (k_index == (fullBlockGroupNum - 1)){
                        // 最后一个块分类执行, 如果余数不为0, 则搬移剩下的块; 余数为0, 说明可以整除, 则搬运全部数据
                        if (blockTailSeqLen != 0){
                            Duplicate(ub_temp_half_1[k_index*blockLen*blockLen], (half)0, blockLen*blockLen);
                            SetFlag<HardEvent::V_MTE2>(0);
                            WaitFlag<HardEvent::V_MTE2>(0);
                            DataCopy<half>(ub_temp_half_1[k_index*blockLen*blockLen], bGlobal[src_index], repeatParams_in_tail);
                        }
                        else{
                            DataCopy<half>(ub_temp_half_1[k_index*blockLen*blockLen], bGlobal[src_index], repeatParams_in);
                        }
                    }
                    else{
                        // 其他块正常搬移
                        DataCopy<half>(ub_temp_half_1[k_index*blockLen*blockLen], bGlobal[src_index], repeatParams_in);
                    }
                    
                }
                else{
                    // padding块搬移全0
                    Duplicate(ub_temp_half_1[k_index*blockLen*blockLen], (half)0, blockLen*blockLen);
                }
                
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            
            TransDataTo5HD<half>(dstLocalList, srcLocalList, transDataParams);

            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);

            // for(int r=0; r < (headGroupNum*seqLenGroupNum); r++){
            for (int k_index=0; k_index<seqLenGroupNum; k_index++){
                // int j_index = r / seqLenGroupNum;
                // int k_index = r % seqLenGroupNum;
                int dst_index = i * numHead * seqLenPaded  + j_index * seqLenPaded * blockLen + k_index * blockLen;
                DataCopy<half>(btransGlobal[dst_index], ub_temp_half_2[k_index*blockLen*blockLen ], repeatParams_out);
            }
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            
        }
    }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L2normDim128Float(LocalTensor<half> src, uint32_t head_num, LocalTensor<float> ub_temp2, LocalTensor<float> ub_temp4, LocalTensor<float> ub_temp6)
{
    // 输入为fp16, 使用fp32实现L2norm
    // L2norm 函数使用 ub_temp2-3(32KB), ub_temp4-5(32KB), 以及 ub_temp6(16KB) 来暂存L2norm产生的中间变量, 
    // fp32浮点数结果会被存储在ub_temp4-5, fp16浮点数结果会进行原位替换。
    uint32_t headDimQK = 128;

    LocalTensor<uint8_t> stackBuffer = ub_temp6.ReinterpretCast<uint8_t>();
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    TransposeParamsExt transposeParamsIn; 
    transposeParamsIn.nSize = 1; 
    transposeParamsIn.cSize = head_num; 
    transposeParamsIn.hSize = 1; 
    transposeParamsIn.wSize = headDimQK; 
    transposeParamsIn.transposeType = TransposeType::TRANSPOSE_NCHW2NHWC;

    Transpose<half>(ub_temp2.ReinterpretCast<half>(), src, stackBuffer, transposeParamsIn);
    
    DataCopy<half>(src, ub_temp2.ReinterpretCast<half>(), head_num * headDimQK);

    Cast(ub_temp2, src, RoundMode::CAST_NONE, head_num *  headDimQK );
    // DataCopy<float>(ub_temp4, ub_temp2, head_num *  headDimQK); // vector
    Mul<float>(ub_temp4, ub_temp2, ub_temp2, head_num *  headDimQK);
    
    // 精度为fp32，128个数分两次计算，第一次每64个数进行累加，第二次每两个数进行累加
    // for (int hn=0; hn<head_num;hn++){
    //     Add<float>(ub_temp6, ub_temp4[hn*headDimQK], ub_temp4[hn*headDimQK + 64], 64);
    //     Add<float>(ub_temp6, ub_temp6, ub_temp6[32], 32);
    //     Add<float>(ub_temp6, ub_temp6, ub_temp6[16], 16);
    //     Add<float>(ub_temp6, ub_temp6, ub_temp6[8], 8);
    //     SetFlag<HardEvent::V_S>(0);
    //     WaitFlag<HardEvent::V_S>(0);
    //     float reduce_temp = 0;
    //     for (int acc=0; acc < 8; acc++){
    //         float temp = ub_temp6.GetValue(acc);
    //         reduce_temp = reduce_temp + temp;
    //     }
    //     ub_temp4.SetValue(hn, reduce_temp);
    // } 
    for (uint32_t step = headDimQK >> 1; step > 0; step >>= 1) {
        Add<float>(ub_temp4, ub_temp4, ub_temp4[step * head_num], step * head_num);
    }
    // SetFlag<HardEvent::S_V>(0);
    // WaitFlag<HardEvent::S_V>(0);

    Adds<float>(ub_temp6, ub_temp4, (float)0.000001, head_num);

    // Rsqrt精度较低，使用div + sqrt提升精度
    Sqrt<float>(ub_temp6, ub_temp6, head_num);
    // SetFlag<HardEvent::V_S>(0);
    // WaitFlag<HardEvent::V_S>(0);
    // for (int i=0; i<head_num; i++){
    //     float temp = ub_temp4.GetValue(i);
    //     temp = ((float)1.0) / temp;
    //     ub_temp4.SetValue(i, temp);
    // }
    Duplicate<float>(ub_temp4, (float) 1, head_num);
    Div(ub_temp4, ub_temp4, ub_temp6, head_num);
    Mul<float>(ub_temp6, ub_temp2, ub_temp4, 16, headDimQK, {1, 1, 1, 2, 2, 0});

    TransposeParamsExt transposeParamsOut; 
    transposeParamsOut.nSize = 1; 
    transposeParamsOut.cSize = headDimQK; 
    transposeParamsOut.hSize = 1; 
    transposeParamsOut.wSize = head_num; 
    transposeParamsOut.transposeType = TransposeType::TRANSPOSE_NCHW2NHWC;

    Transpose(ub_temp4, ub_temp6, stackBuffer, transposeParamsOut); 

    // for (int k = 0; k<head_num; k++){
    //     float temp = ub_temp4.GetValue(k); // scalar
    //     SetFlag<HardEvent::S_V>(0);
    //     WaitFlag<HardEvent::S_V>(0);
    //     Muls<float>(ub_temp2[k*headDimQK], ub_temp2[k*headDimQK], temp, headDimQK);
    // }
    Cast(src, ub_temp4, RoundMode::CAST_ODD, head_num * headDimQK); // [headDimQK, numHead]
    
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L2normDim128Half(LocalTensor<half> src, uint32_t head_num, LocalTensor<float> ub_temp2, LocalTensor<float> ub_temp4, LocalTensor<float> ub_temp6)
{
    // 输入为fp16, 使用fp32实现L2norm
    // L2norm 函数使用 ub_temp1(16KB), ub_temp2-3(32KB), ub_temp4-5(32KB), 以及 ub_temp6(16KB) 来暂存L2norm产生的中间变量, 
    // fp32浮点数结果会被存储在ub_temp2-3, fp16浮点数结果会进行原位替换。

    LocalTensor<uint8_t> stackBuffer = ub_temp6.ReinterpretCast<uint8_t>();

    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    TransposeParamsExt transposeParamsIn; 
    transposeParamsIn.nSize = 1; 
    transposeParamsIn.cSize = head_num; 
    transposeParamsIn.hSize = 1; 
    transposeParamsIn.wSize = headDimQK; 
    transposeParamsIn.transposeType = TransposeType::TRANSPOSE_NCHW2NHWC;


    Transpose<half>(ub_temp_half_5, src, stackBuffer, transposeParamsIn);
    
    head_num = 64; // 强制指定chunkSize为64
    Mul<half>(ub_temp_half_4, ub_temp_half_5, ub_temp_half_5, head_num *  headDimQK);
    
    for (uint32_t step = headDimQK >> 1; step > 0; step >>= 1){
        Add<half>(ub_temp_half_4, ub_temp_half_4, ub_temp_half_4[step * head_num], step * head_num);
    }
    // ub_temp4[(headDimQK-1)*head_num] -> 累加和
    Cast(ub_temp6, ub_temp_half_4, RoundMode::CAST_NONE, head_num);
    Adds<float>(ub_temp4, ub_temp6, (float) 0.000001, head_num);
    // Rsqrt精度较低，使用div + sqrt提升精度
    Sqrt<float>(ub_temp4, ub_temp4, head_num);
    Duplicate<float>(ub_temp6, (float) 1, head_num);
    Div(ub_temp6, ub_temp6, ub_temp4, head_num);
    
    // 输入
    Cast(ub_temp2, ub_temp_half_5, RoundMode::CAST_NONE, head_num * headDimQK);
    Mul<float>(ub_temp4, ub_temp2, ub_temp6, 64, headDimQK, {1, 1, 1, 8, 8, 0});
    SetFlag<HardEvent::V_MTE3>(0);

    Cast(src, ub_temp4, RoundMode::CAST_ODD, head_num * headDimQK);

    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy<float>(tempVar, ub_temp4, head_num * headDimQK); // 存放k_trans
    
}


template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::GCumsumFloat(){
    
    LocalTensor<uint8_t> stackBuffer = ub_temp7.ReinterpretCast<uint8_t>(); 

    uint32_t totalChunk = batchSize * numHead * (seqLenPaded / chunkSize);
    uint32_t chunkBatch = 128;
    uint32_t chunkRepeat = ceil_div(totalChunk, chunkBatch);
    uint32_t chunkTail = totalChunk % chunkBatch;
    uint32_t dataLength;
    uint32_t ub_temp_size = 64 * 64 * 4; // 地址指向ub_temp4
    uint32_t numChunk;
    uint32_t g_index = 0;
    for (int r=0; r<chunkRepeat; r++){
        if ((r == (chunkRepeat -1)) && (chunkTail != 0)){
            numChunk = chunkTail;
        }
        else{
            numChunk = chunkBatch;
        }
        
        dataLength = numChunk * chunkSize;
        
        TransposeParamsExt transposeParamsIn; 
        transposeParamsIn.nSize = 1; 
        transposeParamsIn.cSize = numChunk; 
        transposeParamsIn.hSize = 1; 
        transposeParamsIn.wSize = chunkSize; 
        transposeParamsIn.transposeType = TransposeType::TRANSPOSE_NCHW2NHWC;
        
        TransposeParamsExt transposeParamsOut; 
        transposeParamsOut.nSize = 1; 
        transposeParamsOut.cSize = chunkSize; 
        transposeParamsOut.hSize = 1; 
        transposeParamsOut.wSize = numChunk; 
        transposeParamsOut.transposeType = TransposeType::TRANSPOSE_NCHW2NHWC;
        
        DataCopy<half>(ub_temp4.ReinterpretCast<half>(), gtransGlobal[g_index], dataLength);
        
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        Cast(ub_temp0, ub_temp4.ReinterpretCast<half>(), RoundMode::CAST_NONE, dataLength);

        Transpose(ub_temp4, ub_temp0, stackBuffer, transposeParamsIn);

        Duplicate<float>(ub_temp3, (float)0, chunkSize * chunkSize);

        for (int i = 0; i < 6; i++) {
            
            if (dataLength >= 2048){
                uint32_t repeatTimes = ceil_div(dataLength, 2048);
                for (int j = 0; j < repeatTimes; j++){
                    Add(ub_temp0[j*2048], ub_temp0[ub_temp_size + j * 2048], ub_temp0[ub_temp_size + j * 2048 - (1 << i) * numChunk], 2048);
                }
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                DataCopy<float>(ub_temp0[ub_temp_size], ub_temp0, dataLength);
            }
            else{
                Add(ub_temp0[ub_temp_size], ub_temp0[ub_temp_size], ub_temp0[ub_temp_size - (1 << i) * numChunk], dataLength);
            }
            
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);

        Transpose(ub_temp0, ub_temp4, stackBuffer, transposeParamsOut); 

        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);

        DataCopy<float>(gCumsumGlobal[g_index], ub_temp0, dataLength);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        g_index  = g_index + dataLength;

    }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB2L1_ND2NZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    DataCopyParams repeatParams_nz;
    repeatParams_nz.blockLen = 1;
    repeatParams_nz.srcStride = (column / 16) -1;
    repeatParams_nz.dstStride = 0;
    repeatParams_nz.blockCount = row;

    for (int i = 0; i < column / 16; i++) {
        DataCopy(dst[16 * row * i], src[16 * i], repeatParams_nz);
    }

    // void copy_ubuf_to_cbuf(__cbuf__ void *dst, __ubuf__ void *src, uint8_t sid, uint16_t nBurst, uint16_t lenBurst, uint16_t srcStride, uint16_t dstStride);
    // // -> /* #1214 */ copy_ubuf_to_cbuf(dst, src, ((sid & 0xf) << 0 | (dstStride & 0xffff) << 48 | (srcStride & 0xffff) << 32 | (lenBurst & 0xffff) << 16 | (nBurst & 0xfff) << 4))
    // // Support target(s): dav-m300|dav-l300|dav-t300|dav-m310|dav-l310|dav-l311|dav-l510
    // // Pipe: PIPE_MTE3
    // sid:            ？？？
    // nBurst:         搬运多少个 burst/块
    // lenBurst:       搬运的size = lenBurst*32B
    // srcGap:         相邻两个 burst 的尾->头间隔， 单位为32B
    // dstGap:         写入的相邻两个 burst 之间的尾->头间隔，单位为32B

    // uint16_t nBurst = row;
    // uint16_t lenBurst = 1;
    // uint16_t srcGap = (column / 16) -1;
    // uint16_t dstGap = 0;
    // for (int i = 0; i < column / 16; i++) {
    //     copy_ubuf_to_cbuf((__cbuf__ half *)(dst[16*row*i].GetPhyAddr()), (__ubuf__ half *)(src[16*i].GetPhyAddr()), 0, nBurst, lenBurst, srcGap, dstGap);
    // } 

}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB2L1_ND2ZZ(LocalTensor<half> dst, LocalTensor<half> src, LocalTensor<half> tmp, LocalTensor<half> tmp1,
                                                                     uint16_t row, uint16_t column, bool istranspose) {
    DataCopyParams repeatParams_nz;
    repeatParams_nz.blockLen = 1;
    repeatParams_nz.srcStride = (column / 16) -1;
    repeatParams_nz.dstStride = 0;
    repeatParams_nz.blockCount = row;

    for (int i = 0; i < column / 16; i++) {
        DataCopy(tmp[16 * row * i], src[16 * i], repeatParams_nz);
    }
    // PipeBarrier<PIPE_ALL>();
    if (istranspose){
        TransDataTo5HDParams transDataParams;
        transDataParams.dstHighHalf = false;
        transDataParams.srcHighHalf = false;
        transDataParams.repeatTimes = (row * column) / (16 * 16);
        transDataParams.dstRepStride = 16;
        transDataParams.srcRepStride = 16;
        
        uint64_t dstLocalList[16];
        for (int b = 0; b < 16; b++) {
            dstLocalList[b] = (uint64_t)(tmp1[16 * b].GetPhyAddr());
        }
        uint64_t srcLocalList[16];
        for (int b = 0; b < 16; b++) {
            srcLocalList[b] = (uint64_t)(tmp[16 * b].GetPhyAddr());
        }
        
        TransDataTo5HD<half>(dstLocalList, srcLocalList, transDataParams);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::V_MTE3>(0);

        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(dst, tmp1, row * column);

    }
    else{
        DataCopyParams repeatParams_zz;
        repeatParams_zz.blockLen = 16;
        repeatParams_zz.srcStride = 0;
        repeatParams_zz.dstStride = (column / 16 - 1) * 16;
        repeatParams_zz.blockCount = row / 16;

        for (int i = 0; i < column / 16; i++) {
            DataCopy(tmp1[16 * 16 * i], tmp[16 * row * i], repeatParams_zz);
        }
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::V_MTE3>(0);

        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(dst, tmp1, row * column);
    }
    
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB2L1_ND2ZN(LocalTensor<half> dst, LocalTensor<half> src, LocalTensor<half> tmp, LocalTensor<half> tmp1,
                                                                    uint16_t row, uint16_t column, bool istranspose) {
    DataCopyParams repeatParams_nz;
    repeatParams_nz.blockLen = 1;
    repeatParams_nz.srcStride = (column / 16) -1;
    repeatParams_nz.dstStride = 0;
    repeatParams_nz.blockCount = row;

    for (int i = 0; i < column / 16; i++) {
        DataCopy(tmp[16 * row * i], src[16 * i], repeatParams_nz);
    }
    // PipeBarrier<PIPE_ALL>();

    if (istranspose){
        SetFlag<HardEvent::V_MTE3>(0);

        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(dst, tmp, row * column);
    }
    else{
        DataCopyParams repeatParams_zz;
        repeatParams_zz.blockLen = 16;
        repeatParams_zz.srcStride = 0;
        repeatParams_zz.dstStride = ((column / 16) - 1) * 16;
        repeatParams_zz.blockCount = row / 16;

        for (int i = 0; i < column / 16; i++) {
            DataCopy(tmp1[16 * 16 * i], tmp[16 * row * i], repeatParams_zz);
        }

        // PipeBarrier<PIPE_ALL>();
        TransDataTo5HDParams transDataParams;
        transDataParams.dstHighHalf = false;
        transDataParams.srcHighHalf = false;
        transDataParams.repeatTimes = (row * column) / (16 * 16);
        transDataParams.dstRepStride = 16;
        transDataParams.srcRepStride = 16;
        
        uint64_t dstLocalList[16];
        for (int b = 0; b < 16; b++) {
            dstLocalList[b] = (uint64_t)(tmp[16 * b].GetPhyAddr());
        }
        uint64_t srcLocalList[16];
        for (int b = 0; b < 16; b++) {
            srcLocalList[b] = (uint64_t)(tmp1[16 * b].GetPhyAddr());
        }
        
        TransDataTo5HD<half>(dstLocalList, srcLocalList, transDataParams);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::V_MTE3>(0);

        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(dst, tmp, row * column);
    }
    
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L12L0A_ZZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    uint16_t repeatTimes = (row * column) / (16 * 16);
    uint16_t srcStride = 1;
    uint16_t dstStride = 0;
    // if (transpose){
    //     load_cbuf_to_ca((__ca__ half *)(dst.GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), 0, repeatTimes, srcStride, dstStride, true, inc);
    // }
    // else{
    load_cbuf_to_ca((__ca__ half *)(dst.GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), 0, repeatTimes, srcStride, dstStride, false, inc);
    // }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L12L0B_ZN(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    uint16_t repeatTimes = (row * column) / (16 * 16);
    uint16_t srcStride = 1;
    uint16_t dstStride = 0;
    // if (transpose){|   |<->stride|    |
    //     load_cbuf_to_cb((__cb__ half *)(dst.GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), 0, repeatTimes, srcStride, dstStride, true, inc);
    // }
    // else{
    load_cbuf_to_cb((__cb__ half *)(dst.GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), 0, repeatTimes, srcStride, dstStride, false, inc);
    // }
    
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L12UB_NZ2ND(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    // const uint8_t sid = 0;
    // uint16_t NSize = column;
    // uint16_t MSize = row ;
    // uint32_t dstStride_dst_D = row * 16;
    // uint16_t srcStride = row;
    // copy_matrix_cc_to_cbuf((__cbuf__ half *)(tmp.GetPhyAddr()), (__cc__ half *)(src.GetPhyAddr()), 0, column, row, dstStride_dst_D, srcStride, 
    //                         0, 0, 0, 0, 0, 0, 0);
    // 0, 0, NoQuant, 0, 0, 0, NoConv, 0, 0, 0, 0, 0, 0, 0, 0);
    
    // PipeBarrier<PIPE_ALL>();
    DataCopyParams repeatParams;
    repeatParams.blockLen = 1;
    repeatParams.srcStride = 0;
    repeatParams.dstStride = (column / 16) - 1;
    repeatParams.blockCount = row;
    for (int i=0; i< (column / 16); i++){
        DataCopy<half>(dst[16*i], src[16*row*i], repeatParams);
    }

}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB2L1_ZZ2ZN(LocalTensor<half> dst, LocalTensor<half> src,  LocalTensor<half> tmp, uint16_t row, uint16_t column) {
    
    // PipeBarrier<PIPE_ALL>();
    // ZZ2ZN
    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    transDataParams.repeatTimes = (row * column) / (16 * 16);
    transDataParams.dstRepStride = 16;
    transDataParams.srcRepStride = 16;
    
    uint64_t dstLocalList[16];
    for (int b = 0; b < 16; b++) {
        dstLocalList[b] = (uint64_t)(tmp[16 * b].GetPhyAddr());
    }
    uint64_t srcLocalList[16];
    for (int b = 0; b < 16; b++) {
        srcLocalList[b] = (uint64_t)(src[16 * b].GetPhyAddr());
    }
    
    TransDataTo5HD<half>(dstLocalList, srcLocalList, transDataParams);
    SetFlag<HardEvent::V_MTE3>(0);

    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy<half>(dst, tmp, row * column);

}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB_ZZ2ND(LocalTensor<half> dst, LocalTensor<half> src,  LocalTensor<half> tmp, uint16_t row, uint16_t column) {
    
    // PipeBarrier<PIPE_ALL>();
    // ZZ2NZ
    DataCopyParams repeatParams;
    repeatParams.blockLen = 16;
    repeatParams.srcStride = 0;
    repeatParams.dstStride = ((row / 16) - 1) * 16;
    repeatParams.blockCount = column / 16;
    for (int i=0; i< (row / 16); i++){
        DataCopy<half>(tmp[16*16*i], src[16*column*i], repeatParams);
    }
    // NZ2ND
    repeatParams.blockLen = 1;
    repeatParams.srcStride = 0;
    repeatParams.dstStride = (column / 16) - 1;
    repeatParams.blockCount = row;
    for (int i=0; i< (column / 16); i++){
        DataCopy<half>(dst[16*i], tmp[16*row*i], repeatParams);
    }

}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB_ND2ZZ(LocalTensor<half> dst, LocalTensor<half> src, LocalTensor<half> tmp, LocalTensor<half> tmp1,
                                                                     uint16_t row, uint16_t column) {
    DataCopyParams repeatParams_nz;
    repeatParams_nz.blockLen = 1;
    repeatParams_nz.srcStride = (column / 16) -1;
    repeatParams_nz.dstStride = 0;
    repeatParams_nz.blockCount = row;

    for (int i = 0; i < column / 16; i++) {
        DataCopy<half>(tmp[16 * row * i], src[16 * i], repeatParams_nz);
    }
   
    DataCopyParams repeatParams_zz;
    repeatParams_zz.blockLen = 16;
    repeatParams_zz.srcStride = 0;
    repeatParams_zz.dstStride = (column / 16 - 1) * 16;
    repeatParams_zz.blockCount = row / 16;

    for (int i = 0; i < column / 16; i++) {
        DataCopy<half>(tmp1[16 * 16 * i], tmp[16 * row * i], repeatParams_zz);
    }

    DataCopy<half>(dst, tmp1, row * column);
    
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::MatMul(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, 
                                                               uint16_t m, uint16_t n, uint16_t k) {

    L12L0A_ZZ(l0a_temp0, srcA, m, k);
    // PipeBarrier<PIPE_ALL>();
    L12L0B_ZN(l0b_temp0, srcB, k, n);
    // PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::MTE1_M>(0);
    mad((__cc__ half *)(l0c_temp0.GetPhyAddr()), (__ca__ half *)(l0a_temp0.GetPhyAddr()), (__cb__ half *)(l0b_temp0.GetPhyAddr()), m, k, n, 0, false, false, true);
    // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);
    // PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::M_FIX>(0);

    WaitFlag<HardEvent::M_FIX>(0);
    const uint8_t sid = 0;
    uint16_t NSize = n;
    uint16_t MSize = m;
    uint32_t dstStride_dst_D = m * 16;
    uint16_t srcStride = m;
    copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst.GetPhyAddr()), (__cc__ half *)(l0c_temp0.GetPhyAddr()), 0, n, m, dstStride_dst_D, srcStride, 
                            0, 0, 0, 0, 0, 0, 0);
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::MatMul_tril_64x64(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB) {
    {
        L12L0A_ZZ(l0a_temp0, srcA, 16, 16);
        // PipeBarrier<PIPE_ALL>();
        L12L0B_ZN(l0b_temp0, srcB, 16, 16);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::MTE1_M>(0);

        L12L0A_ZZ(l0a_temp0[16*16], srcA[16*16*4], 16, 32);
        // PipeBarrier<PIPE_ALL>();
        L12L0B_ZN(l0b_temp0[16*16], srcB, 16, 32);
        L12L0B_ZN(l0b_temp0[16*16+32*16], srcB[16*16*4], 16, 32);
        SetFlag<HardEvent::MTE1_M>(1);

        L12L0A_ZZ(l0a_temp0[16*16*3], srcA[16*16*8], 16, 48);
        // PipeBarrier<PIPE_ALL>();
        L12L0B_ZN(l0b_temp0[16*16*5], srcB, 16, 48);
        L12L0B_ZN(l0b_temp0[16*16*5+48*16], srcB[16*16*4], 16, 48);
        L12L0B_ZN(l0b_temp0[16*16*5+48*16*2], srcB[16*16*8], 16, 48);
        SetFlag<HardEvent::MTE1_M>(2);

        L12L0A_ZZ(l0a_temp0[16*16*6], srcA[16*16*12], 16, 64);
        // PipeBarrier<PIPE_ALL>();
        L12L0B_ZN(l0b_temp0[16*16*14], srcB, 64, 64);
        SetFlag<HardEvent::MTE1_M>(3);


        WaitFlag<HardEvent::MTE1_M>(0);
        mad((__cc__ half *)(l0c_temp0.GetPhyAddr()), (__ca__ half *)(l0a_temp0.GetPhyAddr()), (__cb__ half *)(l0b_temp0.GetPhyAddr()), 16, 16, 16, 0, false, false, true);
        // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::M_FIX>(0);

        WaitFlag<HardEvent::MTE1_M>(1);
        mad((__cc__ half *)(l0c_temp0[64*64].GetPhyAddr()), (__ca__ half *)(l0a_temp0[16*16].GetPhyAddr()), (__cb__ half *)(l0b_temp0[16*16].GetPhyAddr()), 16, 32, 32, 0, false, false, true);
        // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::M_FIX>(1);


        WaitFlag<HardEvent::MTE1_M>(2);
        mad((__cc__ half *)(l0c_temp0[64*64*2].GetPhyAddr()), (__ca__ half *)(l0a_temp0[16*16*3].GetPhyAddr()), (__cb__ half *)(l0b_temp0[16*16*5].GetPhyAddr()), 16, 48, 48, 0, false, false, true);
        // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::M_FIX>(2);

        WaitFlag<HardEvent::MTE1_M>(3);
        mad((__cc__ half *)(l0c_temp0[64*64*3].GetPhyAddr()), (__ca__ half *)(l0a_temp0[16*16*6].GetPhyAddr()), (__cb__ half *)(l0b_temp0[16*16*14].GetPhyAddr()), 16, 64, 64, 0, false, false, true);
        // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);
        // PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::M_FIX>(3);

        WaitFlag<HardEvent::M_FIX>(0);
        const uint8_t sid = 0;
        uint16_t NSize = 16;
        uint16_t MSize = 16;
        uint32_t dstStride_dst_D = 16 * 16;
        uint16_t srcStride = 16;
        copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst.GetPhyAddr()), (__cc__ half *)(l0c_temp0.GetPhyAddr()), 0, 16, 16, dstStride_dst_D, srcStride, 
                                0, 0, 0, 0, 0, 0, 0);
        
        WaitFlag<HardEvent::M_FIX>(1);
        // const uint8_t sid = 0;
        NSize = 32;
        MSize = 16;
        dstStride_dst_D = 16 * 16;
        srcStride = 16;
        copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst[16*16*4].GetPhyAddr()), (__cc__ half *)(l0c_temp0[64*64].GetPhyAddr()), 0, 32, 16, dstStride_dst_D, srcStride, 
                                0, 0, 0, 0, 0, 0, 0);

        WaitFlag<HardEvent::M_FIX>(2);
        // const uint8_t sid = 0;
        NSize = 48;
        MSize = 16;
        dstStride_dst_D = 16 * 16;
        srcStride = 16;
        copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst[16*16*8].GetPhyAddr()), (__cc__ half *)(l0c_temp0[64*64*2].GetPhyAddr()), 0, 48, 16, dstStride_dst_D, srcStride, 
                                0, 0, 0, 0, 0, 0, 0);
        
        WaitFlag<HardEvent::M_FIX>(3);
        // const uint8_t sid = 0;
        NSize = 64;
        MSize = 16;
        dstStride_dst_D = 16 * 16;
        srcStride = 16;
        copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst[16*16*12].GetPhyAddr()), (__cc__ half *)(l0c_temp0[64*64*3].GetPhyAddr()), 0, 64, 16, dstStride_dst_D, srcStride, 
                                0, 0, 0, 0, 0, 0, 0);
    }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB_ND2NZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {

    DataCopyParams repeatParams_nz;
    repeatParams_nz.blockLen = 1;
    repeatParams_nz.srcStride = (column / 16) -1;
    repeatParams_nz.dstStride = 0;
    repeatParams_nz.blockCount = row;

    for (int i = 0; i < column / 16; i++) {
        DataCopy<half>(dst[16 * row * i], src[16 * i], repeatParams_nz);
    }
    
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::UB_NZ2ND(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    DataCopyParams repeatParams;
    repeatParams.blockLen = 1;
    repeatParams.srcStride = 0;
    repeatParams.dstStride = (column / 16) - 1;
    repeatParams.blockCount = row;
    for (int i=0; i< (column / 16); i++){
        DataCopy<half>(dst[16*i], src[16*row*i], repeatParams);
    }

}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L12L0BNZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    uint16_t mStep = 1;
    uint16_t kStep = column / 16;
    uint16_t srcStride = row / 16;
    uint16_t dstStride = 0;

    for (uint16_t i = 0; i < row / 16; i++) {
        // load_cbuf_to_cb((__cb__ half *)(dst[i * 16 * column].GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), i, 0, mStep, kStep, srcStride, dstStride, 1);
        load_cbuf_to_cb((__cb__ half *)(dst[i * 16 * column].GetPhyAddr()), (__cbuf__ half *)(src[16*16*i].GetPhyAddr()), 0, kStep, srcStride, dstStride, true, inc);
    }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L12L0AZZ(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    // uint16_t repeatTimes = (row * column) / (16 * 16);
    // uint16_t srcStride = 1;
    // uint16_t dstStride = 1;
    // // void load_cbuf_to_ca(__ca__ half *dst, __cbuf__ half *src, uint16_t mStartPosition, uint16_t kStartPosition, uint8_t mStep, uint8_t kStep, int16_t srcStride, uint16_t dstStride, bool transpose);
    // // // -> /* #2119 */ load_cbuf_to_ca(dst, src, ((mStartPosition & 0xffff) << 0 | (kStartPosition & 0xffff) << 16 | (mStep & 0xff) << 32 | (kStep & 0xff) << 40), ((srcStride & 0xffff) << 0 | (dstStride & 0xffff) << 16), transpose)
    // // // Support target(s): dav-c310|dav-c310-cube|dav-m310|dav-l310|dav-l310-eff|dav-l311|dav-510r2|dav-920r1|dav-920r1-cube
    // // // Pipe: PIPE_MTE1
    // load_cbuf_to_ca((__ca__ half *)(dst.GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), 0, 0, 1, repeatTimes, srcStride, dstStride, 0);

    uint16_t mStep = 1;
    uint16_t kStep = column / 16;
    uint16_t srcStride = row / 16;
    uint16_t dstStride = 0;

    for (uint16_t i = 0; i < row / 16; i++) {
        // load_cbuf_to_ca((__ca__ half *)(dst[i * 16 * column].GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), i, 0, mStep, kStep, srcStride, dstStride, 0);
        load_cbuf_to_ca((__ca__ half *)(dst[i * 16 * column].GetPhyAddr()), (__cbuf__ half *)(src[16*16*i].GetPhyAddr()), 0, kStep, srcStride, dstStride, false, inc);
    }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::L12L0AZZTrans(LocalTensor<half> dst, LocalTensor<half> src, uint16_t row, uint16_t column) {
    // uint16_t mStep = 1;
    // uint16_t kStep = column / 16;
    // uint16_t srcStride = row / 16;
    // uint16_t dstStride = 1;

    // for (uint16_t i = 0; i < row / 16; i++) {
    //     load_cbuf_to_ca((__ca__ half *)(dst[i * 16 * column].GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), i, 0, mStep, kStep, srcStride, dstStride, 1);
    // }

    uint16_t repeatTimes = (row * column) / (16 * 16);
    uint16_t srcStride = 1;
    uint16_t dstStride = 0;
    // void load_cbuf_to_ca(__ca__ half *dst, __cbuf__ half *src, uint16_t mStartPosition, uint16_t kStartPosition, uint8_t mStep, uint8_t kStep, int16_t srcStride, uint16_t dstStride, bool transpose);
    // // -> /* #2119 */ load_cbuf_to_ca(dst, src, ((mStartPosition & 0xffff) << 0 | (kStartPosition & 0xffff) << 16 | (mStep & 0xff) << 32 | (kStep & 0xff) << 40), ((srcStride & 0xffff) << 0 | (dstStride & 0xffff) << 16), transpose)
    // // Support target(s): dav-c310|dav-c310-cube|dav-m310|dav-l310|dav-l310-eff|dav-l311|dav-510r2|dav-920r1|dav-920r1-cube
    // // Pipe: PIPE_MTE1
    load_cbuf_to_ca((__ca__ half *)(dst.GetPhyAddr()), (__cbuf__ half *)(src.GetPhyAddr()), 0, repeatTimes, srcStride, dstStride, true, inc);

}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::CopySubById(LocalTensor<half> dst, LocalTensor<half> src, uint32_t chunk_id, uint32_t chunk_size, bool isIn) {
    //  0  2
    //  1  3
    uint32_t sub_size = chunk_size >> 1;
    if (isIn) {
        DataCopyParams repeatParams;
        repeatParams.blockLen = sub_size * 16 / 16;
        repeatParams.srcStride = sub_size * 16 / 16;
        repeatParams.dstStride = 0;
        repeatParams.blockCount = sub_size / 16;
        DataCopy<half>(dst, src[(chunk_id / 2) * sub_size * chunk_size + (chunk_id % 2) * sub_size * 16], repeatParams);
    } else {
        DataCopyParams repeatParams;
        repeatParams.blockLen = sub_size * 16 / 16;
        repeatParams.srcStride = 0;
        repeatParams.dstStride = sub_size * 16 / 16;
        repeatParams.blockCount = sub_size / 16;
        DataCopy<half>(dst[(chunk_id / 2) * sub_size * chunk_size + (chunk_id % 2) * sub_size * 16], src, repeatParams);
    }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::MatMul_A_Trans_B_L1NZ(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, 
                                                               uint16_t m, uint16_t n, uint16_t k) {

    L12L0AZZTrans(l0a_temp0, srcA, k, m);
    // PipeBarrier<PIPE_ALL>();
    L12L0BNZ(l0b_temp0, srcB, k, n);
    // PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::MTE1_M>(0);
    mad((__cc__ half *)(l0c_temp0.GetPhyAddr()), (__ca__ half *)(l0a_temp0.GetPhyAddr()), (__cb__ half *)(l0b_temp0.GetPhyAddr()), m, k, n, 3, false, false, true);
    // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);
    // PipeBarrier<PIPE_ALL>();

    // SetFlag<HardEvent::M_FIX>(0);

    // WaitFlag<HardEvent::M_FIX>(0);
    const uint8_t sid = 0;
    uint16_t NSize = n;
    uint16_t MSize = m;
    uint32_t dstStride_dst_D = m * 16;
    uint16_t srcStride = m;
    copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst.GetPhyAddr()), (__cc__ half *)(l0c_temp0.GetPhyAddr()), 0, n, m, dstStride_dst_D, srcStride, 
                            0, 3, 0, 0, 0, 0, 0);
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::MatMul_A_B_Trans_L1NZ(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, 
                                                               uint16_t m, uint16_t n, uint16_t k) {

    L12L0AZZ(l0a_temp0, srcA, m, k);
    L12L0B_ZN(l0b_temp0, srcB, k, n);
    // PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::MTE1_M>(0);
    mad((__cc__ half *)(l0c_temp0.GetPhyAddr()), (__ca__ half *)(l0a_temp0.GetPhyAddr()), (__cb__ half *)(l0b_temp0.GetPhyAddr()), m, k, n, 3, false, false, true);
    // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);
    // PipeBarrier<PIPE_ALL>();

    // SetFlag<HardEvent::M_FIX>(0);

    // WaitFlag<HardEvent::M_FIX>(0);
    const uint8_t sid = 0;
    uint16_t NSize = n;
    uint16_t MSize = m;
    uint32_t dstStride_dst_D = m * 16;
    uint16_t srcStride = m;
    copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst.GetPhyAddr()), (__cc__ half *)(l0c_temp0.GetPhyAddr()), 0, n, m, dstStride_dst_D, srcStride, 
                            0, 3, 0, 0, 0, 0, 0);
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::MatMul_B_L1NZ(LocalTensor<half> dst, LocalTensor<half> srcA, LocalTensor<half> srcB, 
                                                               uint16_t m, uint16_t n, uint16_t k) {

    L12L0AZZ(l0a_temp0, srcA, m, k);
    // PipeBarrier<PIPE_ALL>();
    L12L0BNZ(l0b_temp0, srcB, k, n);
    // PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::MTE1_M>(0);

    WaitFlag<HardEvent::MTE1_M>(0);
    mad((__cc__ half *)(l0c_temp0.GetPhyAddr()), (__ca__ half *)(l0a_temp0.GetPhyAddr()), (__cb__ half *)(l0b_temp0.GetPhyAddr()), m, k, n, 3, false, false, true);
    // mad(((__cc__ int32_t *)(l0cOut[pingpong])), ((__ca__ int8_t *)(l0aIn[pingpong])), ((__cb__ void *)(l0bIn[pingpong])), L1M_round * 2, l1k, L1N, 0, 0, 0, 1);

    // PipeBarrier<PIPE_ALL>();
    // SetFlag<HardEvent::M_FIX>(0);

    // WaitFlag<HardEvent::M_FIX>(0);
    const uint8_t sid = 0;
    uint16_t NSize = n;
    uint16_t MSize = m;
    uint32_t dstStride_dst_D = m * 16;
    uint16_t srcStride = m;
    copy_matrix_cc_to_cbuf((__cbuf__ half *)(dst.GetPhyAddr()), (__cc__ half *)(l0c_temp0.GetPhyAddr()), 0, n, m, dstStride_dst_D, srcStride, 
                            0, 3, 0, 0, 0, 0, 0);
    
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::ComputeBlockRecursiveInverse(LocalTensor<half> src, LocalTensor<half> ub_temp_half, LocalTensor<half> ub_temp_half1, LocalTensor<half> ub_temp_half2, LocalTensor<half> l1_tmp_half, uint32_t chunk_size) {

    uint32_t sub_size = chunk_size >> 1;
    uint32_t offset_0 = 0;
    uint32_t offset_1 = sub_size * sub_size;
    uint32_t offset_2 = sub_size * sub_size * 2;
    uint32_t offset_3 = sub_size * sub_size * 3;
    uint32_t offset_rec_0 = sub_size * sub_size * 4;
    uint32_t offset_rec_1 = sub_size * sub_size * 6;
    uint32_t offset_rec_2 = sub_size * sub_size * 8;
    // 拷出子矩阵A B C
    CopySubById(ub_temp_half[offset_0], src, 0, chunk_size, 1); // A
    CopySubById(ub_temp_half[offset_1], src, 1, chunk_size, 1); // B
    CopySubById(ub_temp_half[offset_3], src, 3, chunk_size, 1); // C
    // 递归二分求逆
    ComputeBlockRecursiveInverse32(ub_temp_half[offset_0], ub_temp_half[offset_rec_0], ub_temp_half1[offset_rec_0], ub_temp_half2[offset_rec_0], l1_tmp_half[offset_rec_0], sub_size); // A逆
    ComputeBlockRecursiveInverse32(ub_temp_half[offset_3], ub_temp_half[offset_rec_1], ub_temp_half1[offset_rec_1], ub_temp_half2[offset_rec_1], l1_tmp_half[offset_rec_2], sub_size); // C逆
    // 拷回A逆 C逆
    CopySubById(src, ub_temp_half[offset_3], 3, chunk_size, 0); // C逆
    CopySubById(src, ub_temp_half[offset_0], 0, chunk_size, 0); // A逆
    // 计算-C逆 @ B @ A逆
    Muls<half>(ub_temp_half[offset_3], ub_temp_half[offset_3], (half) -1, sub_size * sub_size); // -C逆
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy<half>(l1_tmp_half[offset_3], ub_temp_half[offset_3], sub_size * sub_size); // -C逆 NZ
    SetFlag<HardEvent::MTE3_MTE1>(0);
    // UB2L1_NZ2ZN(l1_tmp_half[offset_1], ub_temp_half[offset_1], ub_temp_half1[offset_1], ub_temp_half2[offset_1], sub_size, sub_size); // B ZN
    DataCopy<half>(l1_tmp_half[offset_1], ub_temp_half[offset_1], sub_size * sub_size);
    SetFlag<HardEvent::MTE3_MTE1>(1);
    // UB2L1_NZ2ZN(l1_tmp_half[offset_0], ub_temp_half[offset_0], ub_temp_half1[offset_0], ub_temp_half2[offset_0], sub_size, sub_size); // A逆 ZN
    DataCopy<half>(l1_tmp_half[offset_0], ub_temp_half[offset_0], sub_size * sub_size);
    SetFlag<HardEvent::MTE3_MTE1>(2);
    WaitFlag<HardEvent::MTE3_MTE1>(0);
    WaitFlag<HardEvent::MTE3_MTE1>(1);
    MatMul_B_L1NZ(l1_tmp_half[offset_3], l1_tmp_half[offset_3], l1_tmp_half[offset_1], sub_size, sub_size, sub_size); // -C逆 @ B
    SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::MTE3_MTE1>(2);
    MatMul_B_L1NZ(l1_tmp_half[offset_0], l1_tmp_half[offset_3], l1_tmp_half[offset_0], sub_size, sub_size, sub_size); // -C逆 @ B @ A逆
    SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    DataCopy<half>(ub_temp_half[offset_2], l1_tmp_half[offset_0], sub_size * sub_size);
    // 拷回-C逆 @ B @ A逆
    SetFlag<HardEvent::MTE1_V>(0);
    WaitFlag<HardEvent::MTE1_V>(0);
    CopySubById(src, ub_temp_half[offset_2], 1, chunk_size, 0);
    
}
template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::ComputeBlockRecursiveInverse32(LocalTensor<half> src, LocalTensor<half> ub_temp_half, LocalTensor<half> ub_temp_half1, LocalTensor<half> ub_temp_half2, LocalTensor<half> l1_tmp_half, uint32_t chunk_size) {
    uint32_t sub_size = chunk_size >> 1;
    uint32_t offset_0 = 0;
    uint32_t offset_1 = sub_size * sub_size;
    uint32_t offset_2 = sub_size * sub_size * 2;
    uint32_t offset_3 = sub_size * sub_size * 3;
    uint32_t offset_rec_0 = sub_size * sub_size * 4;
    uint32_t offset_rec_1 = sub_size * sub_size * 6;
    uint32_t offset_rec_2 = sub_size * sub_size * 8;
    // 拷出子矩阵A B C
    CopySubById(ub_temp_half[offset_0], src, 0, chunk_size, 1); // A
    CopySubById(ub_temp_half[offset_1], src, 1, chunk_size, 1); // B
    CopySubById(ub_temp_half[offset_3], src, 3, chunk_size, 1); // C
    // 递归二分求逆
    SetFlag<HardEvent::V_MTE1>(0);
    WaitFlag<HardEvent::V_MTE1>(0);
    ComputeBlockRecursiveInverse16(ub_temp_half[offset_0], ub_temp_half[offset_rec_0], ub_temp_half1[offset_rec_0], ub_temp_half2[offset_rec_0], l1_tmp_half[offset_rec_0], sub_size); // A逆
    ComputeBlockRecursiveInverse16(ub_temp_half[offset_3], ub_temp_half[offset_rec_1], ub_temp_half1[offset_rec_1], ub_temp_half2[offset_rec_1], l1_tmp_half[offset_rec_2], sub_size); // C逆
    SetFlag<HardEvent::MTE1_V>(0);
    WaitFlag<HardEvent::MTE1_V>(0);
    // 拷回A逆 C逆
    CopySubById(src, ub_temp_half[offset_3], 3, chunk_size, 0); // C逆
    CopySubById(src, ub_temp_half[offset_0], 0, chunk_size, 0); // A逆
    // 计算-C逆 @ B @ A逆
    Muls<half>(ub_temp_half[offset_3], ub_temp_half[offset_3], (half) -1, sub_size * sub_size); // -C逆
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy<half>(l1_tmp_half[offset_3], ub_temp_half[offset_3], sub_size * sub_size); // -C逆 NZ
    SetFlag<HardEvent::MTE3_MTE1>(0);
    // UB2L1_NZ2ZN(l1_tmp_half[offset_1], ub_temp_half[offset_1], ub_temp_half1[offset_1], ub_temp_half2[offset_1], sub_size, sub_size); // B ZN
    DataCopy<half>(l1_tmp_half[offset_1], ub_temp_half[offset_1], sub_size * sub_size);
    SetFlag<HardEvent::MTE3_MTE1>(1);
    // UB2L1_NZ2ZN(l1_tmp_half[offset_0], ub_temp_half[offset_0], ub_temp_half1[offset_0], ub_temp_half2[offset_0], sub_size, sub_size); // A逆 ZN
    DataCopy<half>(l1_tmp_half[offset_0], ub_temp_half[offset_0], sub_size * sub_size);
    SetFlag<HardEvent::MTE3_MTE1>(2);
    WaitFlag<HardEvent::MTE3_MTE1>(0);
    WaitFlag<HardEvent::MTE3_MTE1>(1);
    MatMul_B_L1NZ(l1_tmp_half[offset_3], l1_tmp_half[offset_3], l1_tmp_half[offset_1], sub_size, sub_size, sub_size); // -C逆 @ B
    SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::MTE3_MTE1>(2);
    MatMul_B_L1NZ(l1_tmp_half[offset_0], l1_tmp_half[offset_3], l1_tmp_half[offset_0], sub_size, sub_size, sub_size); // -C逆 @ B @ A逆
    SetFlag<HardEvent::FIX_MTE1>(0);
    WaitFlag<HardEvent::FIX_MTE1>(0);
    DataCopy<half>(ub_temp_half[offset_2], l1_tmp_half[offset_0], sub_size * sub_size);
    // 拷回-C逆 @ B @ A逆
    SetFlag<HardEvent::MTE1_V>(0);
    WaitFlag<HardEvent::MTE1_V>(0);
    CopySubById(src, ub_temp_half[offset_2], 1, chunk_size, 0);
}
template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::ComputeBlockRecursiveInverse16(LocalTensor<half> src, LocalTensor<half> ub_temp_half, LocalTensor<half> ub_temp_half1, LocalTensor<half> ub_temp_half2, LocalTensor<half> l1_tmp_half, uint32_t chunk_size) {
    //======================牛顿迭代 求逆=======================
    DataCopy<half>(ub_temp_half, identityMatrix, 16 * 16); // I
    DataCopy<half>(ub_temp_half[16*16], identityMatrix2, 16 * 16); // 2I
    SetFlag<HardEvent::MTE1_V>(0);
    WaitFlag<HardEvent::MTE1_V>(0);
    Add<half>(ub_temp_half1, src, ub_temp_half, 16 * 16); // I + A
    // Muls<half>(src, ub_temp_half, (half)0.5, 16 * 16); // 0.5I 格式
    Sub<half>(src, ub_temp_half, src, 16 * 16); // inv = I - A
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy<half>(l1_tmp_half, ub_temp_half1, 16 * 16); // attn_tmp_i LEFT
    SetFlag<HardEvent::MTE1_MTE3>(1);
    for (int i = 0; i < 3; i++){
        WaitFlag<HardEvent::MTE1_MTE3>(1);
        DataCopy<half>(l1_tmp_half[16*32], src, 16 * 16); // inv NZ
        SetFlag<HardEvent::MTE3_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);
        MatMul_B_L1NZ(l1_tmp_half[16*16], l1_tmp_half, l1_tmp_half[16*32], 16, 16, 16); // temp_1 = attn_tmp_i @ inv
        SetFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        DataCopy<half>(ub_temp_half, l1_tmp_half[16*16], 16 * 16);
        SetFlag<HardEvent::MTE1_V>(0);
        WaitFlag<HardEvent::MTE1_V>(0);
        Sub<half>(ub_temp_half, ub_temp_half[16*16], ub_temp_half, 16 * 16); // temp_2 = 2I - temp_1
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy<half>(l1_tmp_half[16*16], ub_temp_half, 16 * 16); // temp_2
        SetFlag<HardEvent::MTE3_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);
        MatMul_B_L1NZ(l1_tmp_half[16*16], l1_tmp_half[16*32], l1_tmp_half[16*16], 16, 16, 16); // inv = inv @ temp_2
        SetFlag<HardEvent::FIX_MTE1>(0);
        WaitFlag<HardEvent::FIX_MTE1>(0);
        DataCopy<half>(src, l1_tmp_half[16*16], 16 * 16);
        SetFlag<HardEvent::MTE1_MTE3>(1);
    }
    WaitFlag<HardEvent::MTE1_MTE3>(1);
    //======================牛顿迭代 求逆=======================

}

// IEEE FP32 ties-to-even quotient for finite numerator, positive normal denominator
// and an available hardware estimate. The geometry here keeps all nonzero normalized
// Q/K values normal and the quotient within one neighboring float.
union GdrFloatBits { float f; uint32_t i; };
__aicore__ inline float GdrCorrectQuotient(float input, float den, float guess) {
    GdrFloatBits x, b, y;
    x.f=input; b.f=den; y.f=guess;
    uint32_t absolute=x.i & 0x7fffffffu;
    if (absolute==0) return input;
    uint32_t mantX=(absolute&0x7fffffu)|0x800000u;
    uint32_t mantB=(b.i&0x7fffffu)|0x800000u;
    const uint32_t smaller=static_cast<uint32_t>(mantX<mantB);
    int expOut=static_cast<int>(absolute>>23)-static_cast<int>(b.i>>23)+127-static_cast<int>(smaller);
    if(expOut<1 || expOut>254) return guess;
    uint32_t absY=y.i&0x7fffffffu;
    uint64_t cand=(absY&0x7fffffu)|0x800000u;
    int expGuess=static_cast<int>(absY>>23);
    if(expGuess>expOut) cand<<=1;
    else if(expGuess<expOut) cand>>=1;
    uint64_t target=static_cast<uint64_t>(mantX)<<(23u+smaller);
    const uint64_t product=cand*static_cast<uint64_t>(mantB);
    if(product>target) {
        const uint64_t twice=(product-target)*2u;
        if(twice>mantB || (twice==mantB && (cand&1u))) --cand;
    } else {
        const uint64_t twice=(target-product)*2u;
        if(twice>mantB || (twice==mantB && (cand&1u))) ++cand;
    }
    y.i=(x.i&0x80000000u) | (static_cast<uint32_t>(expOut-1)*0x800000u+static_cast<uint32_t>(cand));
    return y.f;
}
__aicore__ inline float GdrCorrectSqrt(float input) {
    GdrFloatBits x,y;x.f=input;y.f=__builtin_cce_sqrtf(input);
    uint32_t ex=x.i>>23, ey=y.i>>23;
    uint64_t mx=(x.i&0x7fffffu)|0x800000u,my=(y.i&0x7fffffu)|0x800000u;
    const int shift=static_cast<int>(ex)+152-2*static_cast<int>(ey);
    if(shift<0 || shift>34) return y.f;
    const uint64_t scaled=mx<<shift;
    const uint64_t above=2*my+1;
    const uint64_t below=2*my-1;
    if(scaled>above*above || (scaled==above*above && (my&1u))) ++y.i;
    else if(my==0x800000u) {
        const uint64_t midpoint=4*my-1;
        if(4*scaled<midpoint*midpoint) --y.i;
    } else if(scaled<below*below || (scaled==below*below && (my&1u))) --y.i;
    return y.f;
}
__aicore__ inline float GdrBinaryScale(float x,int n) {
    GdrFloatBits u;u.f=x;
    int ex=static_cast<int>(u.i>>23)+n;
    if(ex>254){u.i=0x7f800000;return u.f;}
    if(ex>0){u.i=(static_cast<uint32_t>(ex)<<23)|(u.i&0x7fffffu);return u.f;}
    uint32_t shift=static_cast<uint32_t>(1-ex);
    if(shift>=25)return 0.0f;
    uint32_t mant=(u.i&0x7fffffu)|0x800000u;
    uint32_t cut=(1u<<shift)-1u,rest=mant&cut,rounded=mant>>shift,mid=1u<<(shift-1);
    if(rest>mid||(rest==mid&&(rounded&1u))) ++rounded;
    u.i=rounded;return u.f;
}
// Coefficients and operation order from NumPy's AVX2 float32 exp, NumPy BSD license.
// Bits around FP16 downstream ties depend on this particular reference implementation.
// Finite binary32 FMA, using the exact 48-bit significand product and a single rounding.
// Range reduction and polynomial evaluation here have normal intermediates.
__aicore__ inline int GdrTopBit(uint64_t value) {
    int bit=0;
    if(value>>32){value>>=32;bit+=32;} if(value>>16){value>>=16;bit+=16;}
    if(value>>8){value>>=8;bit+=8;} if(value>>4){value>>=4;bit+=4;}
    if(value>>2){value>>=2;bit+=2;} return bit+static_cast<int>(value>>1);
}
__aicore__ inline uint64_t GdrAlignSignificand(uint64_t value,int offset) {
    if(offset>=0) return value<<offset;
    int shift=-offset;
    if(shift>=64) return static_cast<uint64_t>(value!=0);
    uint64_t rest=value&((uint64_t(1)<<shift)-1);
    return (value>>shift)|static_cast<uint64_t>(rest!=0);
}
__aicore__ inline uint64_t GdrRoundRight(uint64_t value,int shift) {
    if(shift<=0) return value<<(-shift);
    if(shift>=64) return 0;
    uint64_t mid=uint64_t(1)<<(shift-1),rest=value&((mid<<1)-1),main=value>>shift;
    return main+static_cast<uint64_t>(rest>mid||(rest==mid&&(main&1)));
}
__aicore__ inline float GdrFma(float a,float b,float c) {
    GdrFloatBits aa,bb,cc,res;aa.f=a;bb.f=b;cc.f=c;
    uint32_t ab=aa.i&0x7fffffffu,bc=bb.i&0x7fffffffu,cd=cc.i&0x7fffffffu;
    if(ab==0 || bc==0)return c;
    uint64_t ma=(ab&0x7fffffu) | ((ab>>23)?0x800000u:0u);
    uint64_t mb=(bc&0x7fffffu) | ((bc>>23)?0x800000u:0u);
    uint64_t mc=(cd&0x7fffffu) | ((cd>>23)?0x800000u:0u);
    int ea=static_cast<int>(ab>>23),eb=static_cast<int>(bc>>23),ec=static_cast<int>(cd>>23);
    int ep=(ea?ea:1)+(eb?eb:1)-300,ez=(ec?ec:1)-150;
    uint64_t mp=ma*mb;int tp=ep+GdrTopBit(mp),tc=mc?ez+GdrTopBit(mc):-512;
    int unit=(tp>tc?tp:tc)-60;
    uint64_t pp=GdrAlignSignificand(mp,ep-unit);
    uint64_t zz=mc?GdrAlignSignificand(mc,ez-unit):0;
    bool np=((aa.i^bb.i)>>31)!=0,nz=(cc.i>>31)!=0;
    uint64_t mag;bool sign;
    if(np==nz){mag=pp+zz;sign=np;}
    else if(pp>=zz){mag=pp-zz;sign=np;}else{mag=zz-pp;sign=nz;}
    if(!mag)return 0.0f;
    int top=GdrTopBit(mag),destExp=top+unit+127;
    uint64_t m=GdrRoundRight(mag,destExp>0?top-23:-149-unit);
    uint32_t bits=destExp<=0?static_cast<uint32_t>(m):static_cast<uint32_t>((destExp-1)*0x800000u)+static_cast<uint32_t>(m);
    res.i=(static_cast<uint32_t>(sign)<<31)|bits;return res.f;
}

__aicore__ inline float GdrReferenceDecay(LocalTensor<float> x,LocalTensor<float> scratch,uint32_t head) {
    constexpr uint32_t H=32;
    LocalTensor<float> quad=scratch[12*128],numerator=scratch[13*128],denominator=scratch[14*128],approx=scratch[15*128];
    float input=x.GetValue(head);
    if(input<=-103.97208404541015625f) return 0.0f;
    if(input>=88.72283935546875f){GdrFloatBits inf;inf.i=0x7f800000;return inf.f;}
    Muls(quad,x,1.4426950408889634074f,H);PipeBarrier<PIPE_V>();
    Adds(quad,quad,12582912.0f,H);PipeBarrier<PIPE_V>();
    Adds(quad,quad,-12582912.0f,H);PipeBarrier<PIPE_ALL>();
    float power=quad.GetValue(head);
    float r=GdrFma(power,-6.93145752e-1f,input);
    r=GdrFma(power,-1.42860677e-6f,r);
    float num=GdrFma(5.082762527590693718096e-04f,r,6.757896990527504603057e-03f);
    num=GdrFma(num,r,5.114512081637298353406e-02f);
    num=GdrFma(num,r,2.473615434895520810817e-01f);
    num=GdrFma(num,r,7.257664613233124478488e-01f);
    num=GdrFma(num,r,9.999999999980870924916e-01f);
    float den=GdrFma(2.159509375685829852307e-02f,r,-2.742335390411667452936e-01f);
    den=GdrFma(den,r,1.0f);
    Duplicate(numerator,num,H);Duplicate(denominator,den,H);PipeBarrier<PIPE_V>();
    Div(approx,numerator,denominator,H);PipeBarrier<PIPE_ALL>();
    float ratio=GdrCorrectQuotient(num,den,approx.GetValue(0));
    return GdrBinaryScale(ratio,static_cast<int>(power));
}

// Target-specific reference path. All 128-by-128 state elements stay in FP32
// until the last visible state write. Every output row uses the updated state.
template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::ProcessSequentialFP32() {
    constexpr uint32_t D = 128;
    constexpr uint32_t H = 32;
    constexpr uint32_t stateSize = D * D;
    LocalTensor<float> state = ub_temp0;
    LocalTensor<half> halfState = ub_temp_half_4;
    LocalTensor<float> scratch = ub_temp6;
    LocalTensor<float> q = scratch[0];
    LocalTensor<float> k = scratch[D];
    LocalTensor<float> v = scratch[2*D];
    LocalTensor<float> qSquares = scratch[3*D];
    LocalTensor<float> kSquares = scratch[4*D];
    LocalTensor<float> qDen = scratch[5*D];
    LocalTensor<float> kDen = scratch[6*D];
    LocalTensor<float> residual = scratch[7*D];
    LocalTensor<float> core = scratch[8*D];
    LocalTensor<float> temporary = scratch[9*D];
    LocalTensor<float> decayHeads = scratch[10*D];
    LocalTensor<float> betaHeads = scratch[11*D];
    LocalTensor<half> inputHalf = ub_temp_half_7;
    for (uint32_t head = 0; head < H; ++head) {
        uint32_t stateOffset = head * stateSize;
        DataCopy(halfState, isGlobal[stateOffset], stateSize);
        PipeBarrier<PIPE_ALL>();
        Cast(state, halfState, RoundMode::CAST_NONE, stateSize);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t token = 0; token < seqLen; ++token) {
            uint32_t at = (token * H + head) * D;
            DataCopy(inputHalf, qGlobal[at], D);
            DataCopy(inputHalf[D], kGlobal[at], D);
            DataCopy(inputHalf[2*D], vGlobal[at], D);
            DataCopy(decayHeads, gFloatGlobal[token*H], H);
            DataCopy(inputHalf[4*D], bGlobal[token*H], H);
            PipeBarrier<PIPE_ALL>();
            Cast(q, inputHalf, RoundMode::CAST_NONE, D);
            Cast(k, inputHalf[D], RoundMode::CAST_NONE, D);
            Cast(v, inputHalf[2*D], RoundMode::CAST_NONE, D);

            Cast(betaHeads, inputHalf[4*D], RoundMode::CAST_NONE, H);
            PipeBarrier<PIPE_V>();

            Mul(qSquares, q, q, D);
            Mul(kSquares, k, k, D);
            PipeBarrier<PIPE_ALL>();
            // NumPy pairwise_sum uses 8 interleaved partials on a contiguous 128-float row.
            float qPartial[8], kPartial[8];
            for (uint32_t lane=0; lane<8; ++lane) {
                qPartial[lane]=qSquares.GetValue(lane);
                kPartial[lane]=kSquares.GetValue(lane);
            }
            for (uint32_t i=8; i<D; i+=8) {
                for (uint32_t lane=0; lane<8; ++lane) {
                    qPartial[lane] += qSquares.GetValue(i+lane);
                    kPartial[lane] += kSquares.GetValue(i+lane);
                }
            }
            float qNorm = ((qPartial[0]+qPartial[1])+(qPartial[2]+qPartial[3]))
                        + ((qPartial[4]+qPartial[5])+(qPartial[6]+qPartial[7]));
            float kNorm = ((kPartial[0]+kPartial[1])+(kPartial[2]+kPartial[3]))
                        + ((kPartial[4]+kPartial[5])+(kPartial[6]+kPartial[7]));
            float decay = GdrReferenceDecay(decayHeads,scratch,head);
            float beta = betaHeads.GetValue(head);
            float qRoot=GdrCorrectSqrt(qNorm+1.e-6f); Duplicate(qDen,qRoot,D);
            float kRoot=GdrCorrectSqrt(kNorm+1.e-6f); Duplicate(kDen,kRoot,D);
            PipeBarrier<PIPE_V>();
            Div(q,q,qDen,D);
            Div(k,k,kDen,D);
            PipeBarrier<PIPE_V>();
            PipeBarrier<PIPE_ALL>();
            for(uint32_t i=0;i<D;++i){
                float qExact=GdrCorrectQuotient(static_cast<float>(inputHalf.GetValue(i)),qRoot,q.GetValue(i));
                float kExact=GdrCorrectQuotient(static_cast<float>(inputHalf.GetValue(D+i)),kRoot,k.GetValue(i));
                q.SetValue(i,qExact); k.SetValue(i,kExact);
            }
            PipeBarrier<PIPE_ALL>();
            Muls(q,q,0.08838834613561630249f,D);
            Muls(state,state,decay,stateSize);
            Duplicate(residual,0.0f,D);
            Duplicate(core,0.0f,D);
            PipeBarrier<PIPE_ALL>();
            // The CPU reduces over K in ascending order. The 128 output columns form one vector row.
            for (uint32_t i=0; i<D; ++i) {
                Muls(temporary,state[i*D],k.GetValue(i),D);
                PipeBarrier<PIPE_V>();
                Add(residual,residual,temporary,D);
                PipeBarrier<PIPE_V>();
            }
            Sub(residual,v,residual,D);
            PipeBarrier<PIPE_V>();
            Muls(residual,residual,beta,D);
            PipeBarrier<PIPE_V>();
            for (uint32_t i=0; i<D; ++i) {
                LocalTensor<float> row = state[i*D];
                Muls(temporary,residual,k.GetValue(i),D);
                PipeBarrier<PIPE_V>();
                Add(row,row,temporary,D);
                PipeBarrier<PIPE_V>();
                Muls(temporary,row,q.GetValue(i),D);
                PipeBarrier<PIPE_V>();
                Add(core,core,temporary,D);
                PipeBarrier<PIPE_V>();
            }
            Cast(inputHalf,core,RoundMode::CAST_RINT,D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(attnGlobal[at],inputHalf,D);
            PipeBarrier<PIPE_ALL>();
        }
        Cast(halfState,state,RoundMode::CAST_RINT,stateSize);
        PipeBarrier<PIPE_ALL>();
        DataCopy(lsGlobal[stateOffset],halfState,stateSize);
        PipeBarrier<PIPE_ALL>();
    }
}

template <>
__aicore__ inline void ChunkGatedDeltaRuleKernel<GatedDeltaRuleMode::CHUNK>::Process() {
    // transpose g and beta

    TransposeBetaHalf(bGlobal, btransGlobal, ub_temp_half_0, ub_temp_half_4);
    PipeBarrier<PIPE_ALL>();
    TransposeBetaHalf(gGlobal, gtransGlobal, ub_temp_half_0, ub_temp_half_4);
    PipeBarrier<PIPE_ALL>();
    GCumsumFloat();
    PipeBarrier<PIPE_ALL>();

    float q_scale = ((float)1.0) / __builtin_cce_sqrtf(headDimQKfp32);
    const half q_scale_half = (half)q_scale;
    const half debug_vscale = (half)1024.0;
    const half debug_vscale_div = (half)0.0009765625;
    
    uint64_t inputPtr2[16];
    uint64_t outputPtr2[16];

    inputPtr2[0] = reinterpret_cast<uint64_t>(ub_temp7.GetPhyAddr());
    inputPtr2[8] = reinterpret_cast<uint64_t>(ub_temp7[32].GetPhyAddr());
    for (int i = 1; i < 8; i++) {
        inputPtr2[i] = inputPtr2[0];
        inputPtr2[i + 8] = inputPtr2[8];
    }
    outputPtr2[0] = reinterpret_cast<uint64_t>(ub_temp6.GetPhyAddr());
    outputPtr2[1] = outputPtr2[0] + 32 * 8 * 4;
    for (int i = 2; i < 16; i++) {
        outputPtr2[i] = outputPtr2[i - 2] + 32;
    }
    
    // 创建单位阵ub_temp7[64*32], 16 * 16
    Duplicate<half>(ub_temp_half_7, 0, chunkSize * chunkSize); 
    Duplicate<float>(ub_temp1, 0, chunkSize * chunkSize);
    // 创建严格下三角矩阵
    Duplicate<float>(ub_temp3, 0, chunkSize * chunkSize);

    SetFlag<HardEvent::V_MTE3>(0);

    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy<half>(l1_temp0[128 * 128 * 2], ub_temp_half_7, chunkSize * chunkSize);
    
    SetFlag<HardEvent::V_S>(0);

    WaitFlag<HardEvent::V_S>(0);
    for (int i = 0; i < chunkSize; i++) {
        ub_temp1[chunkSize * i].SetValue(i, (float)1.0);
        Duplicate<float>(ub_temp3[i*chunkSize], 1, i);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy<float>(identityMatrixFloat, ub_temp1, chunkSize * chunkSize);// ZZ格式的identitymatrix
    DataCopy<float>(SLowerTriangularFloat, ub_temp3, chunkSize * chunkSize);
    PipeBarrier<PIPE_ALL>();

    for (int i = 0; i < 16; i++) {
        ub_temp_half_7[16 * i].SetValue(i, (half)1.0);
    }
    SetFlag<HardEvent::S_V>(0);

    WaitFlag<HardEvent::S_V>(0);
    Muls<half>(ub_temp_half_0, ub_temp_half_7, (half) 2, 16 * 16);

    // ZZ格式的2I
    Duplicate<half>(ub_temp_half_5, 0, chunkSize * chunkSize);
    Duplicate<half>(ub_temp_half_6, 0, chunkSize * chunkSize);
    for (int i = 0; i < 4; i++) {
        DataCopy<half>(ub_temp_half_5[16*16*5*i], ub_temp_half_0, 16*16);
        DataCopy<half>(ub_temp_half_6[16*16*5*i], ub_temp_half_7, 16*16);
    }
    
    PipeBarrier<PIPE_ALL>();
    DataCopy<half>(identityMatrix2, ub_temp_half_5, chunkSize * chunkSize);// ZZ格式的2 * identitymatrix
    DataCopy<half>(identityMatrix, ub_temp_half_6, chunkSize * chunkSize);// ZZ格式的identitymatrix
    
    PipeBarrier<PIPE_ALL>();
    

    for (int bs=0; bs<batchSize; bs++){
        for (int nh=0; nh< numHead; nh++){
            int head_index = nh;
            for (int nc=0; nc<(seqLenPaded / chunkSize); nc ++){
                // PipeBarrier<PIPE_ALL>();
                // [BS, SEQ_LEN, NUM_HEAD, QK_HEAD_DIM/V_HEAD_DIM] ---> [BS, NUM_HEAD, SEQ_LEN (NUM_CHUNK, CHUNK_SIZE), QK_HEAD_DIM/V_HEAD_DIM]
                int qk_index = (bs * numHead * seqLen  + nc * numHead * chunkSize + head_index) * headDimQK;
                int v_index =  (bs * numHead * seqLen  + nc * numHead * chunkSize + head_index) * headDimV;
                int gbeta_index = bs * numHead * seqLenPaded + head_index * seqLenPaded + nc * chunkSize;
                int ls_index = (bs * numHead + head_index) *  headDimV * headDimQK;
                int attn_index = (bs * numHead * seqLen + nc * numHead * chunkSize + head_index) * headDimV;

                // int temp_index = (bs * numHead * seqLenPaded + head_index * seqLenPaded + nc * chunkSize) * headDimQK;
                Duplicate<half>(ub_temp_half_0, (half)0, chunkSize * headDimQK);
                SetFlag<HardEvent::V_MTE2>(0);

                WaitFlag<HardEvent::V_MTE2>(0);
                LoadQKVHalfWithTail(ub_temp_half_0, kGlobal[qk_index], nc);
                
                // ub_temp2-3 key [64 * 128]
                if (useQKL2normInKernel){
                    // L2norm 函数使用 ub_temp2-3(32KB), ub_temp4-5(32KB), 以及 ub_temp6(16KB) 来暂存L2norm产生的中间变量, 
                    // // fp32浮点数结果（转置格式）会被存储在ub_temp4-5, fp16浮点数结果会进行原位替换。
                    SetFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE2_V>(0);
                    L2normDim128Half(ub_temp_half_0, chunkSize, ub_temp2, ub_temp4, ub_temp6); // transpose 格式
                    SetFlag<HardEvent::MTE3_MTE1>(1);
                }
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                UB2L1_ND2NZ(kchunkHalfGlobal, ub_temp_half_0, headDimQK, chunkSize); // trans Zn
                UB2L1_ND2NZ(kchunkHalfTransposeGlobal, ub_temp_half_0, headDimQK, chunkSize);
                SetFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE1>(2);
                
                // load beta: ub_temp7[64-128]
                DataCopy<half>(ub_temp_half_7, btransGlobal[gbeta_index], chunkSize);
                SetFlag<HardEvent::MTE2_V>(0);

                WaitFlag<HardEvent::MTE2_V>(0);
                Cast(ub_temp7[chunkSize], ub_temp_half_7, RoundMode::CAST_NONE, chunkSize);
                SetFlag<HardEvent::V_MTE2>(0);

                WaitFlag<HardEvent::MTE3_V>(0);
                Mul<float>(ub_temp0, ub_temp4, ub_temp7[chunkSize], 64, headDimQK, {1, 1, 1, 8, 8, 0});
                
                //  ub_temp0: k_beta; ub_temp2: k_i; ub_temp7: beta
                Cast(ub_temp_half_4, ub_temp0, RoundMode::CAST_ODD, chunkSize * headDimQK);
                SetFlag<HardEvent::V_MTE3>(0);
                SetFlag<HardEvent::V_MTE1>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                UB2L1_ND2NZ(kbetaHalfGlobal, ub_temp_half_4, headDimQK, chunkSize);
                SetFlag<HardEvent::MTE3_MTE1>(0);

                {
                    // Duplicate<float>(ub_temp0, 0, chunkSize * chunkSize); // 流水提前，
                    WaitFlag<HardEvent::V_MTE1>(0);
                    DataCopy<float>(ub_temp0, SLowerTriangularFloat, chunkSize * chunkSize);
                    SetFlag<HardEvent::MTE1_V>(0);
                }

                // ub_temp2: k_i; ub_temp7[0-64]: g; ub_temp7[64-128]: beta;
                WaitFlag<HardEvent::MTE3_MTE1>(0);
                WaitFlag<HardEvent::MTE3_MTE1>(2);
                MatMul_A_Trans_B_L1NZ(kbetaktransHalfGlobal, kbetaHalfGlobal, kchunkHalfTransposeGlobal, 64, 64, 128);

                SetFlag<HardEvent::FIX_MTE1>(0);
                
                WaitFlag<HardEvent::V_MTE2>(0); 
                DataCopy<float>(ub_temp7, gCumsumGlobal[gbeta_index], chunkSize);
                SetFlag<HardEvent::MTE2_V>(0);

                WaitFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE1_V>(0);

                TransDataTo5HDParams nchwconvParams;
                nchwconvParams.repeatTimes = 4;
                nchwconvParams.dstRepStride = 8;
                nchwconvParams.srcRepStride = 1;

                TransDataTo5HD<float>(outputPtr2, inputPtr2, nchwconvParams);
                
                Sub<float>(ub_temp4, ub_temp6, ub_temp7, 64, 64, {1, 0, 1, 8, 1, 0});
                // for (int l = 0; l < chunkSize; l++) {
                //     Exp<float>(ub_temp0[l * chunkSize], ub_temp4[l * chunkSize], l); // 保证对角线及以上元素为0
                // }
                
                Exp<float>(ub_temp4, ub_temp4, chunkSize * chunkSize);
                Mul<float>(ub_temp0, ub_temp0, ub_temp4, chunkSize * chunkSize);

                WaitFlag<HardEvent::MTE3_MTE1>(1);
                {
                    DataCopy<float>(ub_temp2, tempVar, chunkSize * headDimQK); // 流水提前
                    SetFlag<HardEvent::MTE1_V>(0);
                }

                // ub_temp7[0-64]: g_exp; ub_temp7[64-128]: beta; ub_temp[128-192]: beta_i_g_exp_i; 
                Exp<float>(ub_temp7, ub_temp7, chunkSize); // g_exp
                Mul<float>(ub_temp7[chunkSize*2], ub_temp7, ub_temp7[chunkSize], chunkSize); // beta_i_g_exp_i
                
                // k_trans_i_decay_mask = k_trans_i * decay_mask_i[-1] ; ub_temp2-3: k_i
                
                WaitFlag<HardEvent::MTE1_V>(0);
                Mul<float>(ub_temp2, ub_temp2, ub_temp0[(chunkSize-1)* chunkSize], 63, headDimQK, {1, 1, 1, 8, 8, 0});
                
                Cast(ub_temp_half_4, ub_temp2, RoundMode::CAST_ODD, chunkSize * headDimQK);
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                UB2L1_ND2NZ(ktransdecaymaskHalfGlobal, ub_temp_half_4, headDimQK, chunkSize);
                SetFlag<HardEvent::MTE3_MTE1>(0);

                WaitFlag<HardEvent::MTE3_MTE1>(0);
                //// attn_tmp_i = (k_beta_k_trans * decay_mask_i).masked_fill(mask, 0)
                WaitFlag<HardEvent::FIX_MTE1>(0);
                L12UB_NZ2ND(ub_temp_half_4, kbetaktransHalfGlobal, 64, 64);
                SetFlag<HardEvent::MTE1_V>(0);

                WaitFlag<HardEvent::MTE1_V>(0);
                Cast(ub_temp5, ub_temp_half_4, RoundMode::CAST_NONE, chunkSize * chunkSize);
                SetFlag<HardEvent::V_MTE1>(0);
                
                Mul<float>(ub_temp5, ub_temp0, ub_temp5, chunkSize * chunkSize);
                
                //////////////////////////////////// inverse 64 * 64 ///////////////////////////////////
                Cast(ub_temp_half_2, ub_temp5, RoundMode::CAST_ODD, chunkSize * chunkSize);
                UB_ND2NZ(ub_temp_half_3, ub_temp_half_2, chunkSize, chunkSize);
                ComputeBlockRecursiveInverse(ub_temp_half_3, ub_temp_half_2, ub_temp_half_5, ub_temp_half_6, l1_temp0, chunkSize);
                {
                    WaitFlag<HardEvent::V_MTE1>(0);
                    DataCopy<float>(ub_temp4, identityMatrixFloat, chunkSize * chunkSize); // 流水提前
                    SetFlag<HardEvent::MTE1_V>(0);
                }
                UB_NZ2ND(ub_temp_half_2, ub_temp_half_3, chunkSize, chunkSize);
                Cast(ub_temp5, ub_temp_half_2, RoundMode::CAST_NONE, chunkSize * chunkSize);
                ///////////////////////////////////////////////////////////////////////////////////////

                Mul<float>(ub_temp1, ub_temp5, ub_temp7[chunkSize], 64, chunkSize, {1, 1, 1, 8, 8, 0});

                Cast(ub_temp_half_3, ub_temp1, RoundMode::CAST_ODD, chunkSize * chunkSize);
                {
                    Duplicate<half>(ub_temp_half_1, (half) 0, chunkSize * headDimQK); // 流水提前
                    SetFlag<HardEvent::V_MTE2>(0);

                    WaitFlag<HardEvent::V_MTE2>(0);
                    LoadQKVHalfWithTail(ub_temp_half_1, qGlobal[qk_index], nc); // 流水提前
                    SetFlag<HardEvent::MTE2_V>(0);
                }
                
                Mul<float>(ub_temp2, ub_temp5, ub_temp7[chunkSize * 2], 64, chunkSize, {1, 1, 1, 8, 8, 0});

                Cast(ub_temp_half_3[chunkSize * chunkSize], ub_temp2, RoundMode::CAST_ODD, chunkSize * chunkSize);
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                UB2L1_ND2NZ(attntmpbetaHalfGlobal, ub_temp_half_3, chunkSize, chunkSize);
                UB2L1_ND2NZ(attntmpbetagexpHalfGlobal, ub_temp_half_3[chunkSize * chunkSize], chunkSize, chunkSize);
                
                // decay_mask_i 对角线补1
                WaitFlag<HardEvent::MTE1_V>(0);
                Add<float>(ub_temp0, ub_temp0, ub_temp4, chunkSize * chunkSize); 

                // ub_temp7[0-64]: g_exp; ub_temp7[64-128]: beta; ub_temp[128-192]: beta_i_g_exp_i; 
                // ub_temp0[64*64]: decay_mask_i;
                // 
                // WaitFlag<HardEvent::V_MTE2>(0);
                // LoadQKVHalfWithTail(ub_temp_half_1, qGlobal[qk_index], nc);
                // ub_temp2-3 key [64 * 128]
                if (useQKL2normInKernel){
                    // L2norm 函数使用 ub_temp2-3(32KB), ub_temp4-5(32KB), 以及 ub_temp6(16KB) 来暂存L2norm产生的中间变量, 
                    // fp32浮点数结果（转置格式）会被存储在ub_temp4-5, fp16浮点数结果会进行原位替换。
                    WaitFlag<HardEvent::MTE2_V>(0);
                    L2normDim128Half(ub_temp_half_1, chunkSize, ub_temp2, ub_temp4, ub_temp6);
                }
                //========================q_scale move============================
                // Muls<float>(ub_temp2, ub_temp4, q_scale, chunkSize * headDimQK);
                Muls<float>(ub_temp2, ub_temp4, (float)1.0, chunkSize * headDimQK);
                //========================q_scale move============================
                Cast(ub_temp_half_1, ub_temp4, RoundMode::CAST_ODD, chunkSize * headDimQK);
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                UB2L1_ND2NZ(qchunkHalfGlobal, ub_temp_half_1, headDimQK, chunkSize);
                SetFlag<HardEvent::MTE3_MTE1>(0);
                
                WaitFlag<HardEvent::MTE3_MTE1>(0);
                MatMul_A_Trans_B_L1NZ(qchunkktransHalfGlobal, qchunkHalfGlobal, kchunkHalfTransposeGlobal, 64, 64, 128);
                SetFlag<HardEvent::FIX_MTE1>(0);
                
                Mul(ub_temp2, ub_temp2, ub_temp7, chunkSize, headDimQK, {1, 1, 1, 8, 8, 0}); 

                Cast(ub_temp_half_5, ub_temp7[48], RoundMode::CAST_ODD, 16);
                SetFlag<HardEvent::V_S>(0);

                WaitFlag<HardEvent::V_S>(0);
                // half g_exp_temp_half = ub_temp_half_5.GetValue(15);
                float g_exp_temp = ub_temp7[48].GetValue(15);
                SetFlag<HardEvent::S_V>(4);

                Cast(ub_temp_half_1, ub_temp2, RoundMode::CAST_ODD, chunkSize * headDimQK);
                // UB2L1_ND2ZZ(qchunkgexpHalfGlobal, ub_temp_half_1, ub_temp_half_5, ub_temp_half_6, headDimQK, chunkSize, true);
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                UB2L1_ND2NZ(qchunkgexpHalfGlobal, ub_temp_half_1, headDimQK, chunkSize);
                SetFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE1>(2);

                WaitFlag<HardEvent::FIX_MTE1>(0);
                L12UB_NZ2ND(ub_temp_half_4, qchunkktransHalfGlobal, chunkSize, chunkSize);
                SetFlag<HardEvent::MTE1_V>(0);

                WaitFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE1_V>(0);
                Cast(ub_temp2, ub_temp_half_4, RoundMode::CAST_NONE, chunkSize * chunkSize);
                Mul(ub_temp2, ub_temp2, ub_temp0, chunkSize * chunkSize);
                Cast(ub_temp_half_1, ub_temp2, RoundMode::CAST_ODD, chunkSize * chunkSize );
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                UB2L1_ND2NZ(attnHalfGlobal, ub_temp_half_1, chunkSize, chunkSize);

                // UB2L1_ND2ZZ(attnHalfGlobal, ub_temp_half_1, ub_temp_half_5, ub_temp_half_6, chunkSize, chunkSize, false);
                SetFlag<HardEvent::V_MTE2>(0);

                WaitFlag<HardEvent::V_MTE2>(0);
                //// ub_temp7[0-64]: g_exp; ub_temp7[64-128]: beta; ub_temp[128-192]: beta_i_g_exp_i; 
                if (nc == 0){
                    DataCopy<half>(ub_temp_half_0, isGlobal[ls_index], headDimQK * headDimV);
                }
                else{
                    DataCopy<half>(ub_temp_half_0, lsGlobal[ls_index], headDimQK * headDimV);
                }
                SetFlag<HardEvent::MTE2_V>(0);
                SetFlag<HardEvent::MTE2_MTE3>(0);

                WaitFlag<HardEvent::MTE2_MTE3>(0);
                UB2L1_ND2NZ(lsHalfGlobal, ub_temp_half_0, headDimQK, headDimV); // NZ
                SetFlag<HardEvent::MTE3_MTE1>(0);
                // SetFlag<HardEvent::V_MTE1>(0);
                SetFlag<HardEvent::MTE3_V>(1);
                SetFlag<HardEvent::MTE3_MTE2>(0);

                {
                    WaitFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::S_V>(4);
                    // 提升ls计算的精度
                    Cast(ub_temp4, ub_temp_half_0, RoundMode::CAST_NONE, headDimV * headDimQK);
                    Muls<float>(ub_temp4, ub_temp4, g_exp_temp, headDimQK * headDimV);
                    SetFlag<HardEvent::V_MTE3>(0);

                    WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy<float>(lsgexpGlobal, ub_temp4, headDimQK * headDimV);
                    SetFlag<HardEvent::MTE3_MTE1>(6);
                }
                
                WaitFlag<HardEvent::MTE3_V>(1);
                {
                    Duplicate<half>(ub_temp_half_6, (half) 0, chunkSize * headDimV); // 流水提前
                    SetFlag<HardEvent::V_MTE2>(0);
                }
                
                // attn_inter = (q_i_g_exp_i.to(torch.float16) @ last_recurrent_state[k, j])
                WaitFlag<HardEvent::MTE3_MTE1>(0);
                WaitFlag<HardEvent::MTE3_MTE1>(2);
                MatMul_A_Trans_B_L1NZ(attnInterHalfGlobal, qchunkgexpHalfGlobal, lsHalfGlobal, 64, 128, 128);
                SetFlag<HardEvent::FIX_MTE1>(0);

                WaitFlag<HardEvent::FIX_MTE1>(0);
                MatMul_A_B_Trans_L1NZ(kcumdecayHalfGlobal, attntmpbetagexpHalfGlobal, kchunkHalfGlobal, 64, 128, 64);
                SetFlag<HardEvent::FIX_MTE1>(0);

                {
                    // load vchunk
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::V_MTE2>(0);
                    LoadQKVHalfWithTail(ub_temp_half_6, vGlobal[v_index], nc);
                    // SetFlag<HardEvent::MTE2_MTE3>(0);

                    // WaitFlag<HardEvent::MTE2_MTE3>(0);
                    // =================vscale====================
                    SetFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE2_V>(0);
                    Muls<half>(ub_temp_half_6, ub_temp_half_6, debug_vscale, chunkSize * headDimV);
                    // PipeBarrier<PIPE_ALL>();
                    SetFlag<HardEvent::V_MTE3>(0);

                    WaitFlag<HardEvent::V_MTE3>(0);
                    // =================vscale====================
                    UB2L1_ND2NZ(vchunkHalfGlobal, ub_temp_half_6, 64, 128);
                    SetFlag<HardEvent::MTE3_MTE1>(2);
                }

                WaitFlag<HardEvent::FIX_MTE1>(0);
                MatMul_B_L1NZ(vprimeHalfGlobal, kcumdecayHalfGlobal, lsHalfGlobal, 64, 128, 128);
                SetFlag<HardEvent::FIX_MTE1>(0);

                WaitFlag<HardEvent::FIX_MTE1>(0);
                {
                    DataCopy<half>(ub_temp_half_1, vprimeHalfGlobal, chunkSize * headDimV); // Nz
                }
                WaitFlag<HardEvent::MTE3_MTE1>(2);       
                MatMul_B_L1NZ(attntmpvchunkHalfGlobal, attntmpbetaHalfGlobal, vchunkHalfGlobal, 64, 128, 64);
                SetFlag<HardEvent::FIX_MTE1>(0);

                WaitFlag<HardEvent::FIX_MTE1>(0);
                DataCopy<half>(ub_temp_half_0, attntmpvchunkHalfGlobal, chunkSize * headDimV); //Nz
                SetFlag<HardEvent::MTE1_V>(0);

                WaitFlag<HardEvent::MTE1_V>(0);
                // =================vscale====================
                Muls<half>(ub_temp_half_1, ub_temp_half_1, debug_vscale, chunkSize * headDimV);
                // =================vscale====================
                Sub<half>(ub_temp_half_0, ub_temp_half_0, ub_temp_half_1, chunkSize * headDimV);
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy<half>(vnewHalfGlobal, ub_temp_half_0, chunkSize * headDimV); //Nz
                SetFlag<HardEvent::MTE3_MTE1>(0);

                WaitFlag<HardEvent::MTE3_MTE1>(0);
                MatMul_B_L1NZ(attnvnewHalfGlobal, attnHalfGlobal, vnewHalfGlobal, 64, 128, 64);
                SetFlag<HardEvent::FIX_MTE1>(0);

                WaitFlag<HardEvent::FIX_MTE1>(0);
                {
                    L12UB_NZ2ND(ub_temp_half_6, attnInterHalfGlobal, chunkSize, headDimV);
                    L12UB_NZ2ND(ub_temp_half_5, attnvnewHalfGlobal, chunkSize, headDimV);
                    SetFlag<HardEvent::MTE1_V>(0);    
                }

                MatMul_B_L1NZ(kdecaymaskvnewHalfGlobal, ktransdecaymaskHalfGlobal, vnewHalfGlobal, 128, 128, 64);
                SetFlag<HardEvent::FIX_MTE1>(0);

                WaitFlag<HardEvent::MTE1_V>(0);
                // =================vscale====================
                Muls<half>(ub_temp_half_5, ub_temp_half_5, debug_vscale_div, chunkSize * headDimQK);
                // =================vscale====================
                Add<half>(ub_temp_half_0, ub_temp_half_6, ub_temp_half_5, chunkSize * headDimV);
                //========================q_scale move============================
                Muls<half>(ub_temp_half_0, ub_temp_half_0, q_scale_half, chunkSize * headDimQK);
                //========================q_scale move============================
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                StoreAttnHalfWithTail(attnGlobal[attn_index], ub_temp_half_0, nc);
                // The FP32 state tile reuses the same UB storage as the pending FP16 core store.
                SetFlag<HardEvent::MTE3_MTE1>(0);

                WaitFlag<HardEvent::FIX_MTE1>(0);
                L12UB_NZ2ND(ub_temp_half_2, kdecaymaskvnewHalfGlobal, headDimQK, headDimV);
                SetFlag<HardEvent::MTE1_V>(0);

                WaitFlag<HardEvent::MTE1_V>(0);
                // =================vscale====================
                Muls<half>(ub_temp_half_2, ub_temp_half_2, debug_vscale_div, headDimV * headDimQK);
                // =================vscale====================
                Cast(ub_temp4, ub_temp_half_2, RoundMode::CAST_NONE, headDimV * headDimQK);
                SetFlag<HardEvent::V_MTE1>(0);

                WaitFlag<HardEvent::V_MTE1>(0);
                WaitFlag<HardEvent::MTE3_MTE1>(6);
                
                WaitFlag<HardEvent::MTE3_MTE1>(0);
                DataCopy<float>(ub_temp0, lsgexpGlobal, headDimQK * headDimV);
                SetFlag<HardEvent::MTE1_V>(0);

                WaitFlag<HardEvent::MTE1_V>(0);
                Add<float>(ub_temp0, ub_temp0, ub_temp4, headDimQK * headDimV);
                Cast(ub_temp_half_4, ub_temp0, RoundMode::CAST_ODD, headDimV * headDimQK);
                SetFlag<HardEvent::V_MTE3>(0);

                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy<half>(lsGlobal[ls_index], ub_temp_half_4, headDimQK * headDimV);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                SetFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(0);
                SetFlag<HardEvent::MTE3_MTE1>(0);
                WaitFlag<HardEvent::MTE3_MTE1>(0);

                // /////////////////////////////////// DEBUG //////////////////////////
                // PipeBarrier<PIPE_ALL>();
                // // L12UB_NZ2ND(ub_temp_half_0, vnewHalfGlobal, 64, 128);
                // // PipeBarrier<PIPE_ALL>();
                // int temp_index = (bs * numHead * seqLenPaded + head_index * seqLenPaded + nc * chunkSize) * headDimQK;
                // DataCopy<half>(attnGlobal[temp_index], ub_temp_half_0, chunkSize * headDimQK);
                // PipeBarrier<PIPE_ALL>();
                // /////////////////////////////////// DEBUG //////////////////////////
                
            }
        }
    }
}

template <GatedDeltaRuleMode Mode>
__aicore__ inline void ChunkGatedDeltaRuleKernel<Mode>::Init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR beta, GM_ADDR initial_state, GM_ADDR effective_length, GM_ADDR core_attn,
                                                       GM_ADDR last_recurrent_state, GM_ADDR workspace, const X90FloatGateGdrTilingData &tiling_data, TPipe *pipeIn) 
{
    batchSize = tiling_data.batchSize;
    seqLen = tiling_data.seqLen;
    numHead = tiling_data.numHead;
    headDimQK = tiling_data.headDimQK;
    headDimV = tiling_data.headDimV;
    chunkSize = tiling_data.chunkSize;

    useQKL2normInKernel = tiling_data.useQKL2normInKernel == 1 ? true : false;
    outputFinalState = tiling_data.outputFinalState == 1 ? true : false;

    pipe = pipeIn;

    // tiling_1 = tiling_data.matmulTiling;
    // matmulObj_1.SetSubBlockIdx(0);
    // matmulObj_1.Init(&tiling_data.matmulTiling_1, pipe);

    // matmulObj_2.SetSubBlockIdx(0);
    // matmulObj_2.Init(&tiling_data.matmulTiling_2, pipe);

    // matmulObj_3.SetSubBlockIdx(0);
    // matmulObj_3.Init(&tiling_data.matmulTiling_3, pipe);

    // matmulObj_4.SetSubBlockIdx(0);
    // matmulObj_4.Init(&tiling_data.matmulTiling_4, pipe);

    uint64_t sizeQK = batchSize * seqLen * numHead * headDimQK;
    uint64_t sizeV = batchSize * seqLen * numHead * headDimV;
    qGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(query), sizeQK);
    kGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(key), sizeQK);
    vGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(value), sizeV);
    uint64_t sizeGBeta = batchSize * seqLen * numHead;
    gGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(g), sizeGBeta);
    gFloatGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g), sizeGBeta);
    bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(beta), sizeGBeta);
    uint64_t sizeState = batchSize * numHead * headDimQK * headDimV;
    isGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(initial_state), sizeState);
    attnGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(core_attn), sizeV);
    if (outputFinalState) {
        lsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(last_recurrent_state), sizeState);
    }

    effectiveGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(effective_length), 1);
    int16_t effective_len = effectiveGlobal.GetValue(0);
    seqLen = effective_len;

    seqLenPaded = ceil_div(seqLen, chunkSize) * chunkSize;
    // seqLenPaded = 64;
    tailSeqLen = seqLen % chunkSize;
    // tailSeqLen = seqLen;
    
    InitWorkSpace(workspace);
    InitUB();
    // Effective length controls the recurrence. The physical core output is consumed for every row.
    // Define padding even when GE reuses a nonzero GM workspace for this edge.
    if (effective_len >= 0 && static_cast<uint32_t>(effective_len) < tiling_data.seqLen) {
        const uint32_t physicalWords = tiling_data.seqLen * numHead * headDimV;
        const uint32_t validWords = static_cast<uint32_t>(effective_len) * numHead * headDimV;
        const uint32_t blockWords = 2048;
        Duplicate(ub_temp_half_0, static_cast<half>(0), blockWords);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t bs = 0; bs < batchSize; ++bs) {
            for (uint32_t offset = validWords; offset < physicalWords; offset += blockWords) {
                const uint32_t left = physicalWords - offset;
                const uint32_t count = left < blockWords ? left : blockWords;
                DataCopy(attnGlobal[bs * physicalWords + offset], ub_temp_half_0, count);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 
    LocalTensor<int32_t> ub_temp0_int32_t = ub_temp0.ReinterpretCast<int32_t>();
    PipeBarrier<PIPE_ALL>();
    ub_temp0_int32_t.SetValue(0, headDimQK);
    PipeBarrier<PIPE_ALL>();
    Cast(ub_temp1, ub_temp0_int32_t, RoundMode::CAST_NONE, 8);
    PipeBarrier<PIPE_ALL>();
    headDimQKfp32 = ub_temp1.GetValue(0);
}

// template <>
// __aicore__ inline void ChunkGatedDeltaRuleKernel<GatedDeltaRuleMode::RECURRENT>::Process() {

//     int head_batch = 2;
//     int singleBatchNumHead = 16;
//     float scale = ((float)1.0) / __builtin_cce_sqrtf(headDimQKfp32);
//     for (int bs=0; bs<batchSize; bs++){
//         for (int nc=0; nc < seqLen; nc ++){

//             // load g, beta
//             int gbeta_index = bs * numHead * seqLen + nc * numHead;
//             LocalTensor<float> &g_value = ub_temp0; // g
//             DataCopy<half>(ub_temp0[numHead * 2].ReinterpretCast<half>(), gGlobal[gbeta_index], numHead); // g
//             // LocalTensor<half> ub_temp_half_1 = ub_temp1.ReinterpretCast<half>(); // beta
//             DataCopy<half>(ub_temp0[numHead * 3].ReinterpretCast<half>(), bGlobal[gbeta_index], numHead); // ub_temp0 beta
//             SetFlag<HardEvent::MTE2_V>(0);
//             WaitFlag<HardEvent::MTE2_V>(0);
            
//             LocalTensor<float> beta_value = ub_temp0[numHead]; // beta
//             Cast(beta_value, ub_temp0[numHead * 3].ReinterpretCast<half>(), RoundMode::CAST_NONE, numHead);
//             // g exp
//             Cast(g_value, ub_temp0[numHead * 2].ReinterpretCast<half>(), RoundMode::CAST_NONE, numHead);
//             Exp<float>(g_value, g_value, numHead);

//             for (int h_id=0; h_id<head_batch; h_id ++){
//                 int block_id = h_id;
//                 // load q,k,v
//                 int qk_index = (bs * numHead * seqLen  + nc * numHead + block_id * singleBatchNumHead) * headDimQK;
//                 int v_index =  (bs * numHead * seqLen  + nc * numHead + block_id * singleBatchNumHead) * headDimV;
//                 DataCopy<half>(ub_temp_half_1[numHead * 2], kGlobal[qk_index], singleBatchNumHead * headDimQK);
//                 DataCopy<half>(ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], qGlobal[qk_index], singleBatchNumHead * headDimQK);
//                 DataCopy<half>(ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK * 2], vGlobal[v_index], singleBatchNumHead * headDimV);
//                 SetFlag<HardEvent::MTE2_V>(0);
//                 WaitFlag<HardEvent::MTE2_V>(0);
//                 // cast k,q to fp32
//                 LocalTensor<float> k_value = ub_temp0[numHead * 4]; // k
//                 LocalTensor<float> &q_value = ub_temp7; // q
//                 LocalTensor<float> v_value = ub_temp7[singleBatchNumHead * headDimQK]; // v
//                 if (useQKL2normInKernel){
//                     // L2norm 函数使用 ub_temp2-3(32KB), ub_temp4-5(32KB), 以及 ub_temp6(16KB) 来暂存L2norm产生的中间变量, 
//                     // fp32浮点数结果会被存储在ub_temp2-3, fp16浮点数结果会进行原位替换。
//                     L2normDim128Float(ub_temp_half_1[numHead * 2], singleBatchNumHead, ub_temp3, ub_temp4, ub_temp6); // k l2norm
//                     DataCopy<float>(k_value, ub_temp4, singleBatchNumHead * headDimQK); // vector
//                     L2normDim128Float(ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], singleBatchNumHead, ub_temp3, ub_temp5, ub_temp6); // q l2norm
//                     DataCopy<float>(q_value, ub_temp5, singleBatchNumHead * headDimQK); // vector
//                 }
//                 else{
//                     Cast(k_value, ub_temp_half_1[numHead * 2], RoundMode::CAST_NONE, singleBatchNumHead * headDimQK);
//                     Cast(q_value, ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], RoundMode::CAST_NONE, singleBatchNumHead * headDimQK);
//                 }
//                 Cast(v_value, ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK * 2], RoundMode::CAST_NONE, singleBatchNumHead * headDimV);
//                 Muls<float>(q_value, q_value, scale, singleBatchNumHead * headDimQK);

//                 SetFlag<HardEvent::V_MTE2>(0);

//                 WaitFlag<HardEvent::V_MTE2>(0);
//                 for (int nh=0; nh < singleBatchNumHead; nh++){
//                     int head_index = nh + block_id * singleBatchNumHead;
//                     int ls_index = (bs * numHead + head_index) *  headDimV * headDimQK;
//                     int attn_index = (bs * numHead * seqLen + nc * numHead + head_index) * headDimV;

//                     // load last recurrent ubtemp1-4 
//                     if (nc == 0) {
//                         DataCopy<half>(ub_temp5.ReinterpretCast<half>(), isGlobal[ls_index], headDimV * headDimQK);
//                     } else {
//                         DataCopy<half>(ub_temp5.ReinterpretCast<half>(), lsGlobal[ls_index], headDimV * headDimQK);
//                     }
//                     SetFlag<HardEvent::MTE2_V>(0);

//                     WaitFlag<HardEvent::MTE2_V>(0);
//                     Cast(ub_temp1, ub_temp5.ReinterpretCast<half>(), RoundMode::CAST_NONE, headDimV * headDimQK);

//                     // last recurrent * g_exp
//                     float g_temp = g_value.GetValue(head_index);
//                     Muls<float>(ub_temp1, ub_temp1, g_temp, headDimV * headDimQK);
                    
//                     // kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2) ubtemp5
//                     Duplicate(ub_temp5, (float)0, headDimV);
//                     for (int i = 0; i < headDimQK; i++) {
//                         float k_val = k_value.GetValue(nh * headDimQK + i);
//                         Muls<float>(ub_temp6, ub_temp1[i*headDimQK], k_val, headDimV);
//                         Add<float>(ub_temp5, ub_temp5, ub_temp6, headDimV);
//                     }

//                     // delta = (v_t - kv_mem) * beta_t 
//                     Sub<float>(ub_temp5, v_value[nh * headDimV], ub_temp5, headDimV);
//                     float beta_temp = beta_value.GetValue(head_index);
//                     Muls<float>(ub_temp5, ub_temp5, beta_temp, headDimV);
                    
//                     // last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2) ub_temp11-12
//                     for (int i = 0; i < headDimQK; i++) {
//                         float k_val = k_value.GetValue(nh * headDimQK + i);
//                         Muls<float>(ub_temp6, ub_temp5, k_val, headDimV);
//                         Add<float>(ub_temp1[i * headDimV], ub_temp1[i * headDimV], ub_temp6, headDimV);
//                     }
//                     SetFlag<HardEvent::S_V>(0);
                    
//                     WaitFlag<HardEvent::S_V>(0);
//                     Cast(ub_temp5.ReinterpretCast<half>(), ub_temp1, RoundMode::CAST_ODD, headDimV * headDimQK);
//                     SetFlag<HardEvent::V_MTE3>(0);
//                     WaitFlag<HardEvent::V_MTE3>(0);

//                     DataCopy<half>(lsGlobal[ls_index], ub_temp5.ReinterpretCast<half>(), headDimV * headDimQK);

//                     SetFlag<HardEvent::MTE3_V>(0);
//                     WaitFlag<HardEvent::MTE3_V>(0);

//                     // core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
//                     Duplicate(ub_temp5, (float)0, headDimV);
//                     for (int i = 0; i < headDimQK; i++) {
//                         float q_val = q_value.GetValue(nh * headDimQK + i);
//                         Muls<float>(ub_temp6, ub_temp1[i*headDimQK], q_val, headDimV);
//                         Add<float>(ub_temp5, ub_temp5, ub_temp6, headDimV);
//                     }
//                     Cast(ub_temp6.ReinterpretCast<half>(), ub_temp5, RoundMode::CAST_ODD, headDimV);
//                     SetFlag<HardEvent::V_MTE3>(0);
//                     WaitFlag<HardEvent::V_MTE3>(0);
//                     DataCopy<half>(attnGlobal[attn_index], ub_temp6.ReinterpretCast<half>(), headDimV);
//                     SetFlag<HardEvent::MTE3_V>(0);
//                     WaitFlag<HardEvent::MTE3_V>(0);
//                     SetFlag<HardEvent::MTE3_MTE2>(0);
//                     WaitFlag<HardEvent::MTE3_MTE2>(0);

//                     // ////////////////////////// DEBUG //////////////////////
//                     // PipeBarrier<PIPE_ALL>();
//                     // Cast(ub_temp_half_0, k_value, RoundMode::CAST_ODD, singleBatchNumHead * headDimQK);
//                     // PipeBarrier<PIPE_ALL>();
//                     // DataCopy<half>(lsGlobal[qk_index], ub_temp_half_0, singleBatchNumHead * headDimQK);
//                     // PipeBarrier<PIPE_ALL>();
//                     // /////////////////////////

//                 }
//             }
//         }
//     }
// }


// fp16 version
template <>
__aicore__ inline void ChunkGatedDeltaRuleKernel<GatedDeltaRuleMode::RECURRENT>::Process() {

    int head_batch = 2;
    int singleBatchNumHead = 16;
    float scale = ((float)1.0) / __builtin_cce_sqrtf(headDimQKfp32);

    half scale_half = ScalarCast<float, half, RoundMode::CAST_ODD>(scale);

    LocalTensor<float> &g_value = ub_temp0; // g
    LocalTensor<half> g_half_value = ub_temp_half_0[numHead * 2];
    LocalTensor<half> beta_half_value = ub_temp_half_0[numHead * 4];


    LocalTensor<half> k_half_value = ub_temp_half_0[numHead * 6]; // k
    LocalTensor<half> &q_half_value = ub_temp_half_7; // q
    LocalTensor<half> v_half_value = ub_temp_half_7[singleBatchNumHead * headDimQK]; // v

    LocalTensor<float> q_value = ub_temp7[singleBatchNumHead * headDimQK];

    LocalTensor<half> &ls_half = ub_temp_half_5;
    for (int bs=0; bs<batchSize; bs++){
        for (int nc=0; nc < seqLen; nc ++){

            // load g, beta
            int gbeta_index = bs * numHead * seqLen + nc * numHead;
            
            DataCopy<half>(g_half_value, gGlobal[gbeta_index], numHead); // g
            // LocalTensor<half> ub_temp_half_1 = ub_temp1.ReinterpretCast<half>(); // beta
            DataCopy<half>(beta_half_value, bGlobal[gbeta_index], numHead); // ub_temp0 beta

            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            
            // Cast(beta_value, ub_temp0[numHead * 3].ReinterpretCast<half>(), RoundMode::CAST_NONE, numHead);
            // g exp
            Cast(g_value, g_half_value, RoundMode::CAST_NONE, numHead);
            Exp<float>(g_value, g_value, numHead);

            Cast(g_half_value, g_value, RoundMode::CAST_ODD, numHead);

            for (int h_id=0; h_id<head_batch; h_id ++){
                int block_id = h_id;
                // load q,k,v
                int qk_index = (bs * numHead * seqLen  + nc * numHead + block_id * singleBatchNumHead) * headDimQK;
                int v_index =  (bs * numHead * seqLen  + nc * numHead + block_id * singleBatchNumHead) * headDimV;
                DataCopy<half>(ub_temp_half_1[numHead * 2], kGlobal[qk_index], singleBatchNumHead * headDimQK);
                DataCopy<half>(ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], qGlobal[qk_index], singleBatchNumHead * headDimQK);
                DataCopy<half>(ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK * 2], vGlobal[v_index], singleBatchNumHead * headDimV);
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                // cast k,q to fp32
                
                if (useQKL2normInKernel){
                    // L2norm 函数使用 ub_temp2-3(32KB), ub_temp4-5(32KB), 以及 ub_temp6(16KB) 来暂存L2norm产生的中间变量, 
                    // fp32浮点数结果会被存储在ub_temp2-3, fp16浮点数结果会进行原位替换。
                    L2normDim128Float(ub_temp_half_1[numHead * 2], singleBatchNumHead, ub_temp3, ub_temp4, ub_temp6); // k l2norm
                    DataCopy<half>(k_half_value, ub_temp_half_1[numHead * 2], singleBatchNumHead * headDimQK); // vector
                    L2normDim128Float(ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], singleBatchNumHead, ub_temp3, ub_temp5, ub_temp6); // q l2norm
                    // DataCopy<half>(q_half_value, ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], singleBatchNumHead * headDimQK); // vector
                    DataCopy<float>(q_value, ub_temp5, singleBatchNumHead * headDimQK); // vector
                }
                else{
                    DataCopy<half>(k_half_value, ub_temp_half_1[numHead * 2], singleBatchNumHead * headDimQK); // vector
                    // DataCopy<half>(q_half_value, ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], singleBatchNumHead * headDimQK); // vector
                    // Cast(k_value, ub_temp_half_1[numHead * 2], RoundMode::CAST_NONE, singleBatchNumHead * headDimQK);
                    Cast(q_value, ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK], RoundMode::CAST_NONE, singleBatchNumHead * headDimQK);
                }
                DataCopy<half>(v_half_value, ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK * 2], singleBatchNumHead * headDimQK); // vector
                // Cast(v_value, ub_temp_half_1[numHead * 2 + singleBatchNumHead * headDimQK * 2], RoundMode::CAST_NONE, singleBatchNumHead * headDimV);

                // Muls<half>(q_half_value, q_half_value, scale_half, singleBatchNumHead * headDimQK);
                Muls<float>(q_value, q_value, scale, singleBatchNumHead * headDimQK);
                Cast(q_half_value, q_value, RoundMode::CAST_ODD, singleBatchNumHead * headDimQK);

                SetFlag<HardEvent::V_MTE2>(0);
                SetFlag<HardEvent::MTE3_MTE2>(0);
                SetFlag<HardEvent::MTE3_V>(0);
                for (int nh=0; nh < singleBatchNumHead; nh++){
                    int head_index = nh + block_id * singleBatchNumHead;
                    int ls_index = (bs * numHead + head_index) *  headDimV * headDimQK;
                    int attn_index = (bs * numHead * seqLen + nc * numHead + head_index) * headDimV;

                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::V_MTE2>(0);
                    // load last recurrent ubtemp1-4 
                    if (nc == 0) {
                        DataCopy<half>(ls_half, isGlobal[ls_index], headDimV * headDimQK);
                    } else {
                        DataCopy<half>(ls_half, lsGlobal[ls_index], headDimV * headDimQK);
                    }
                    SetFlag<HardEvent::MTE2_V>(0);

                    WaitFlag<HardEvent::MTE2_V>(0);
                    // Cast(ub_temp1, ub_temp5.ReinterpretCast<half>(), RoundMode::CAST_NONE, headDimV * headDimQK);

                    // last recurrent * g_exp
                    half g_half_temp = g_half_value.GetValue(head_index);
                    Muls<half>(ls_half, ls_half, g_half_temp, headDimV * headDimQK);
                    
                    // kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2) ubtemp5
                    WaitFlag<HardEvent::MTE3_V>(0);
                    Duplicate(ub_temp_half_1, (half)0, headDimV);
                    for (int i = 0; i < headDimQK; i++) {
                        half k_val = k_half_value.GetValue(nh * headDimQK + i);
                        Muls<half>(ub_temp_half_2, ls_half[i*headDimQK], k_val, headDimV);
                        Add<half>(ub_temp_half_1, ub_temp_half_1, ub_temp_half_2, headDimV);
                    }

                    // delta = (v_t - kv_mem) * beta_t 
                    Sub<half>(ub_temp_half_1, v_half_value[nh * headDimV], ub_temp_half_1, headDimV);
                    half beta_temp = beta_half_value.GetValue(head_index);
                    Muls<half>(ub_temp_half_1, ub_temp_half_1, beta_temp, headDimV);
                    
                    // last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2) ub_temp11-12
                    for (int i = 0; i < headDimQK; i++) {
                        half k_val = k_half_value.GetValue(nh * headDimQK + i);
                        Muls<half>(ub_temp_half_2, ub_temp_half_1, k_val, headDimV);
                        Add<half>(ls_half[i * headDimV], ls_half[i * headDimV], ub_temp_half_2, headDimV);
                    }
                    // SetFlag<HardEvent::S_V>(0);
                    
                    // WaitFlag<HardEvent::S_V>(0);
                    // Cast(ub_temp5.ReinterpretCast<half>(), ub_temp1, RoundMode::CAST_ODD, headDimV * headDimQK);
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);

                    DataCopy<half>(lsGlobal[ls_index], ls_half, headDimV * headDimQK);
                    SetFlag<HardEvent::MTE3_MTE2>(0);

                    // SetFlag<HardEvent::MTE3_V>(0);
                    // WaitFlag<HardEvent::MTE3_V>(0);

                    // core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
                    Duplicate(ub_temp_half_1, (half)0, headDimV);
                    for (int i = 0; i < headDimQK; i++) {
                        half q_val = q_half_value.GetValue(nh * headDimQK + i);
                        Muls<half>(ub_temp_half_2, ls_half[i*headDimQK], q_val, headDimV);
                        Add<half>(ub_temp_half_1, ub_temp_half_1, ub_temp_half_2, headDimV);
                    }
                    
                    SetFlag<HardEvent::V_MTE2>(0);
                    // Cast(ub_temp6.ReinterpretCast<half>(), ub_temp5, RoundMode::CAST_ODD, headDimV);
                    SetFlag<HardEvent::V_MTE3>(0);

                    WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy<half>(attnGlobal[attn_index], ub_temp_half_1, headDimV);
                    SetFlag<HardEvent::MTE3_V>(0);
                    
                    // ////////////////////////// DEBUG //////////////////////
                    // PipeBarrier<PIPE_ALL>();
                    // Cast(ub_temp_half_0, k_value, RoundMode::CAST_ODD, singleBatchNumHead * headDimQK);
                    // PipeBarrier<PIPE_ALL>();
                    // DataCopy<half>(lsGlobal[qk_index], ub_temp_half_0, singleBatchNumHead * headDimQK);
                    // PipeBarrier<PIPE_ALL>();
                    // /////////////////////////
                }
                WaitFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }
        }
    }
}

}
}

extern "C" __global__ __aicore__ void x90_float_gate_gdr(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR g, GM_ADDR beta, GM_ADDR state,
    GM_ADDR length, GM_ADDR core, GM_ADDR finalState, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    AscendC::TPipe pipe;
    AscendC::Qwen3Next::ChunkGatedDeltaRuleKernel<AscendC::Qwen3Next::GatedDeltaRuleMode::CHUNK> kernel;
    kernel.Init(query, key, value, g, beta, state, length, core, finalState, workspace, tiling_data, &pipe);
    kernel.ProcessSequentialFP32();
    AscendC::PipeBarrier<PIPE_ALL>();
}
