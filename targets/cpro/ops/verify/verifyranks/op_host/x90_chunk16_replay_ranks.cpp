#include "x90_chunk16_replay_ranks_tiling.h"
#include "register/op_def_registry.h"
#include <initializer_list>
using namespace ge;
namespace {
bool matches(const gert::Shape &s, std::initializer_list<int64_t> dims) {
    if (s.GetDimNum() != dims.size()) return false;
    size_t i=0;
    for (auto dim : dims) if(s.GetDim(i++) != dim) return false;
    return true;
}
graphStatus infer(gert::InferShapeContext *ctx) {
    auto *out=ctx->GetOutputShape(0);
    if(!out) return GRAPH_FAILED;
    out->SetDimNum(3);
    out->SetDim(0,32);
    out->SetDim(1,128);
    out->SetDim(2,128);
    return GRAPH_SUCCESS;
}
graphStatus types(gert::InferDataTypeContext *ctx) {
    ctx->SetOutputDataType(0,DT_FLOAT16);
    return GRAPH_SUCCESS;
}
graphStatus tile(gert::TilingContext *ctx) {
    const auto *key=ctx->GetInputShape(0);
    if(!key || !matches(key->GetOriginShape(),{16,16,128}) || !matches(key->GetStorageShape(),{16,16,128})) return GRAPH_FAILED;
    const auto *value=ctx->GetInputShape(1);
    if(!value || !matches(value->GetOriginShape(),{16,32,128}) || !matches(value->GetStorageShape(),{16,32,128})) return GRAPH_FAILED;
    const auto *log_decay=ctx->GetInputShape(2);
    if(!log_decay || !matches(log_decay->GetOriginShape(),{16,32}) || !matches(log_decay->GetStorageShape(),{16,32})) return GRAPH_FAILED;
    const auto *beta=ctx->GetInputShape(3);
    if(!beta || !matches(beta->GetOriginShape(),{16,32}) || !matches(beta->GetStorageShape(),{16,32})) return GRAPH_FAILED;
    const auto *initial=ctx->GetInputShape(4);
    if(!initial || !matches(initial->GetOriginShape(),{32,128,128}) || !matches(initial->GetStorageShape(),{32,128,128})) return GRAPH_FAILED;
    const auto *count=ctx->GetInputShape(5);
    if(!count || !matches(count->GetOriginShape(),{1}) || !matches(count->GetStorageShape(),{1})) return GRAPH_FAILED;
    const auto* ranks=ctx->GetInputShape(6);
    if(!ranks || !matches(ranks->GetOriginShape(),{32,16,128}) || !matches(ranks->GetStorageShape(),{32,16,128})) return GRAPH_FAILED;
    optiling::X90Chunk16ReplayRanksTiling data;
    data.set_headsPerCore(2);
    auto *raw=ctx->GetRawTilingData();
    auto *ws=ctx->GetWorkspaceSizes(1);
    if(!ws || !raw || !raw->GetData() || raw->GetCapacity()<data.GetDataSize()) return GRAPH_FAILED;
    data.SaveToBuffer(raw->GetData(),raw->GetCapacity()); raw->SetDataSize(data.GetDataSize());
    ctx->SetBlockDim(8); ctx->SetTilingKey(1); ws[0]=0;
    return GRAPH_SUCCESS;
}
}
namespace ops {
class X90Chunk16ReplayRanks : public OpDef {
public:
    explicit X90Chunk16ReplayRanks(const char *name): OpDef(name) {
        Input("key").ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        Input("value").ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        Input("log_decay").ParamType(REQUIRED).DataType({DT_FLOAT}).Format({FORMAT_ND});
        Input("beta").ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        Input("initial").ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        Input("count").ParamType(REQUIRED).DataType({DT_INT32}).Format({FORMAT_ND});
        Input("ranks").ParamType(REQUIRED).DataType({DT_FLOAT}).Format({FORMAT_ND});
        Output("state").ParamType(REQUIRED).DataType({DT_FLOAT16}).Format({FORMAT_ND});
        SetInferShape(infer); SetInferDataType(types);
        AICore().SetTiling(tile); AICore().AddConfig("kirinx90");
    }
};
OP_ADD(X90Chunk16ReplayRanks);
}
