/* Correctness-first one-core tiling; output-centric gather avoids GM scatter races. */
#include "register/op_def_registry.h"
#include "../op_kernel/pad_v3_grad_tiling_data.h"
#include "../op_kernel/pad_v3_grad_tiling_key.h"
#include <cstdint>
#include <climits>
#include <cstring>
namespace optiling {
static ge::graphStatus PadV3GradTilingFunc(gert::TilingContext *ctx)
{
    const auto *xStore = ctx->GetInputShape(0);
    const auto *yStore = ctx->GetOutputShape(0);
    const auto *pxStore = ctx->GetInputShape(1);
    const auto *xType = ctx->GetInputDesc(0);
    const auto *pType = ctx->GetInputDesc(1);
    const auto *attrs = ctx->GetAttrs();
    auto *td = ctx->GetTilingData<PadV3GradTilingData>();
    if (!xStore || !yStore || !pxStore || !xType || !pType || !attrs || !td) return ge::GRAPH_FAILED;
    const auto &x = xStore->GetStorageShape();
    const auto &y = yStore->GetStorageShape();
    const auto &p = pxStore->GetStorageShape();
    const size_t rank = x.GetDimNum();
    if (rank == 0 || rank > PAD_V3_MAX_RANK || y.GetDimNum() != rank) return ge::GRAPH_FAILED;
    int64_t padCount = 1;
    for (size_t i = 0; i < p.GetDimNum(); ++i) {
        const int64_t dim = p.GetDim(i);
        if (dim < 0 || (dim > 0 && padCount > INT64_MAX/dim)) return ge::GRAPH_FAILED;
        padCount *= dim;
    }
    if (padCount != 2 * static_cast<int64_t>(rank)) return ge::GRAPH_FAILED;
    td->rank = static_cast<uint32_t>(rank);
    td->xNum = 1;
    td->outputNum = 1;
    int64_t stride = 1;
    for (int64_t i = static_cast<int64_t>(rank) - 1; i >= 0; --i) {
        const int64_t xi = x.GetDim(i), yi = y.GetDim(i);
        if (xi <= 0 || yi <= 0 || td->xNum > INT64_MAX / xi ||
            td->outputNum > INT64_MAX / yi || stride > INT64_MAX / xi) return ge::GRAPH_FAILED;
        td->xDims[i] = xi;
        td->yDims[i] = yi;
        td->xStrides[i] = stride;
        td->xNum *= xi;
        td->outputNum *= yi;
        stride *= xi;
    }
    const char *mode = attrs->GetStr(0);
    if (!mode || std::strcmp(mode, "reflect") == 0) td->mode = 0;
    else if (std::strcmp(mode, "replicate") == 0 || std::strcmp(mode, "edge") == 0) td->mode = 1;
    else if (std::strcmp(mode, "symmetric") == 0) td->mode = 2;
    else if (std::strcmp(mode, "circular") == 0) td->mode = 3;
    else if (std::strcmp(mode, "constant") == 0) td->mode = 4;
    else return ge::GRAPH_FAILED;
    const bool *contig = attrs->GetBool(1);
    td->contiguous = (contig == nullptr || *contig) ? 1u : 0u;
    if (pType->GetDataType() == ge::DT_INT64) td->padIs64 = 1;
    else if (pType->GetDataType() == ge::DT_INT32) td->padIs64 = 0;
    else return ge::GRAPH_FAILED;
    if (xType->GetDataType() == ge::DT_FLOAT16) {
        ctx->SetTilingKey(GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_0));
    } else if (xType->GetDataType() == ge::DT_FLOAT) {
        ctx->SetTilingKey(GET_TPL_TILING_KEY(PADV3GRAD_TPL_SCH_MODE_1));
    } else return ge::GRAPH_FAILED;
    size_t *ws = ctx->GetWorkspaceSizes(1);
    if (!ws) return ge::GRAPH_FAILED;
    ws[0] = 0;
    ctx->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext *) {return ge::GRAPH_SUCCESS;}
struct PadV3GradCompileInfo {};
IMPL_OP_OPTILING(PadV3Grad).Tiling(PadV3GradTilingFunc)
    .TilingParse<PadV3GradCompileInfo>(Parse);
} // namespace optiling
