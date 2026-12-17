/* Correctness-first LayerNormV3 tiling. One core avoids scalar GM cache-line races. */
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/layer_norm_v3_tiling_data.h"
#include "../op_kernel/layer_norm_v3_tiling_key.h"
#include <cstdint>
#include <climits>

namespace optiling {
namespace {
// Reproduce samples/reference.py broadcasting: if parameter rank is smaller
// than number of normalized dimensions, append trailing 1s, then left-pad 1s.
bool FillBroadcast(const gert::Shape &p, const gert::Shape &x, int64_t axis,
                   int64_t strides[LN_MAX_RANK], int64_t &num)
{
    const int64_t rank = static_cast<int64_t>(x.GetDimNum());
    const int64_t pr = static_cast<int64_t>(p.GetDimNum());
    const int64_t nr = rank - axis;
    const int64_t effRank = pr > nr ? pr : nr;
    if (effRank > rank) return false;
    int64_t dims[LN_MAX_RANK] = {};
    for (int64_t i = 0; i < rank; ++i) dims[i] = 1;
    const int64_t start = rank - effRank;
    for (int64_t i = 0; i < pr; ++i) dims[start + i] = p.GetDim(i);
    num = 1;
    for (int64_t i = 0; i < pr; ++i) {
        const int64_t d = p.GetDim(i);
        if (d < 0 || (d && num > INT64_MAX / d)) return false;
        num *= d;
    }
    int64_t stride = 1;
    for (int64_t i = rank - 1; i >= 0; --i) {
        const int64_t d = dims[i];
        const int64_t xd = x.GetDim(i);
        if (d != 1 && d != xd) return false;
        strides[i] = d == 1 ? 0 : stride;
        if (d && stride > INT64_MAX / d) return false;
        stride *= d;
    }
    return true;
}
}
static ge::graphStatus LayerNormV3TilingFunc(gert::TilingContext *ctx)
{
    auto *xStorage = ctx->GetInputShape(0);
    auto *gStorage = ctx->GetInputShape(1);
    auto *bStorage = ctx->GetInputShape(2);
    const auto *xDesc = ctx->GetInputDesc(0);
    const auto *attrs = ctx->GetAttrs();
    auto *td = ctx->GetTilingData<LayerNormV3TilingData>();
    if (!xStorage || !gStorage || !bStorage || !xDesc || !attrs || !td) return ge::GRAPH_FAILED;
    const auto &x = xStorage->GetStorageShape();
    const auto &g = gStorage->GetStorageShape();
    const auto &b = bStorage->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(x.GetDimNum());
    if (rank < 1 || rank > LN_MAX_RANK) return ge::GRAPH_FAILED;
    const int64_t *normAttr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t *paramAttr = attrs->GetAttrPointer<int64_t>(1);
    const float *epsAttr = attrs->GetAttrPointer<float>(2);
    if (!normAttr || !paramAttr) return ge::GRAPH_FAILED;
    int64_t axis = *normAttr;
    int64_t paramAxis = *paramAttr;
    if (axis < 0) axis += rank;
    if (paramAxis < 0) paramAxis += rank;
    if (axis < 0 || axis >= rank || paramAxis < 0 || paramAxis >= rank) return ge::GRAPH_FAILED;
    td->epsilon = epsAttr ? *epsAttr : 1e-5f;
    if (td->epsilon < 0.0f) return ge::GRAPH_FAILED;
    td->rank = rank;
    td->totalNum = 1;
    td->outerNum = 1;
    td->normNum = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t d = x.GetDim(i);
        if (d < 0 || (d != 0 && td->totalNum > INT64_MAX / d)) return ge::GRAPH_FAILED;
        td->xDims[i] = d;
        td->totalNum *= d;
        if (i < axis) {
            if (d && td->outerNum > INT64_MAX / d) return ge::GRAPH_FAILED;
            td->outerNum *= d;
        } else {
            if (d && td->normNum > INT64_MAX / d) return ge::GRAPH_FAILED;
            td->normNum *= d;
        }
    }
    if (td->normNum < 1) return ge::GRAPH_FAILED;
    if (!FillBroadcast(g, x, axis, td->gammaStrides, td->gammaNum) ||
        !FillBroadcast(b, x, axis, td->betaStrides, td->betaNum)) return ge::GRAPH_FAILED;
    switch (xDesc->GetDataType()) {
        case ge::DT_FLOAT: td->dtypeCode = 0; break;
        case ge::DT_FLOAT16: td->dtypeCode = 1; break;
        case ge::DT_BF16: td->dtypeCode = 2; break;
        default: return ge::GRAPH_FAILED;
    }
    for (int i = 1; i <= 2; ++i) {
        const auto *d = ctx->GetInputDesc(i);
        if (!d) return ge::GRAPH_FAILED;
        int64_t code = -1;
        switch (d->GetDataType()) {
            case ge::DT_FLOAT: code = 0; break;
            case ge::DT_FLOAT16: code = 1; break;
            case ge::DT_BF16: code = 2; break;
            default: return ge::GRAPH_FAILED;
        }
        if (i == 1) td->gammaDtypeCode = code;
        else td->betaDtypeCode = code;
    }
    auto *ws = ctx->GetWorkspaceSizes(1);
    if (!ws) return ge::GRAPH_FAILED;
    ws[0] = 0;
    ctx->SetBlockDim(1);
    ctx->SetTilingKey(td->dtypeCode == 0
        ? GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_1)
        : GET_TPL_TILING_KEY(LAYERNORMV3_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext *) {return ge::GRAPH_SUCCESS;}
struct LayerNormV3CompileInfo {};
IMPL_OP_OPTILING(LayerNormV3).Tiling(LayerNormV3TilingFunc)
  .TilingParse<LayerNormV3CompileInfo>(Parse);
} // namespace optiling
