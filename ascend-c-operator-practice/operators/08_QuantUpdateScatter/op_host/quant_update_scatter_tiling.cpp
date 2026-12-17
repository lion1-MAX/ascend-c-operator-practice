// Host-only source. CANNJudge compiles Host files without -I op_kernel.
#include <cstdint>
#include <climits>
#include <cstring>
#include "register/op_def_registry.h"
#include "ascendc/host_api/tiling/template_argument.h"

struct QuantUpdateScatterTilingData {
    int64_t varNum = 0;
    int64_t batch = 0;
    int64_t updateBatch = 0;
    int64_t outer = 0;
    int64_t varRows = 0;
    int64_t updateRows = 0;
    int64_t width = 0;
    int64_t indexIs64 = 0;
    int64_t scaleIsBF16 = 0;
    int64_t zeroIsBF16 = 0;
    int64_t hasZero = 0;
    int64_t reciprocalScale = 0;
};
static_assert(sizeof(QuantUpdateScatterTilingData) == 12 * sizeof(int64_t), "tiling struct size mismatch");

#define QUANTUPDATESCATTER_TPL_SCH_MODE_0 0
#define QUANTUPDATESCATTER_TPL_SCH_MODE_1 1
ASCENDC_TPL_ARGS_DECL(
    QuantUpdateScatter,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        QUANTUPDATESCATTER_TPL_SCH_MODE_0, QUANTUPDATESCATTER_TPL_SCH_MODE_1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        QUANTUPDATESCATTER_TPL_SCH_MODE_0, QUANTUPDATESCATTER_TPL_SCH_MODE_1)));

namespace optiling {
static ge::graphStatus QuantUpdateScatterTilingFunc(gert::TilingContext *ctx)
{
    const auto *vs = ctx->GetInputShape(0);
    const auto *is = ctx->GetInputShape(1);
    const auto *us = ctx->GetInputShape(2);
    const auto *ss = ctx->GetInputShape(3);
    const auto *vd = ctx->GetInputDesc(0);
    const auto *id = ctx->GetInputDesc(1);
    const auto *ud = ctx->GetInputDesc(2);
    const auto *sd = ctx->GetInputDesc(3);
    const auto *zd = ctx->GetInputDesc(4); // optional
    auto *td = ctx->GetTilingData<QuantUpdateScatterTilingData>();
    auto *ws = ctx->GetWorkspaceSizes(1);
    if (!vs || !is || !us || !ss || !vd || !id || !ud || !sd || !td || !ws) {
        return ge::GRAPH_FAILED;
    }
    const auto &v = vs->GetStorageShape();
    const auto &idx = is->GetStorageShape();
    const auto &u = us->GetStorageShape();
    const auto &scale = ss->GetStorageShape();
    const size_t rank = v.GetDimNum();
    if (rank < 3 || rank > 8 || u.GetDimNum() != rank ||
        idx.GetDimNum() != 1 || vd->GetDataType() != ge::DT_INT8) return ge::GRAPH_FAILED;
    if (id->GetDataType() != ge::DT_INT32 && id->GetDataType() != ge::DT_INT64)
        return ge::GRAPH_FAILED;
    if (ud->GetDataType() != ge::DT_FLOAT16 && ud->GetDataType() != ge::DT_BF16)
        return ge::GRAPH_FAILED;
    if (sd->GetDataType() != ge::DT_FLOAT && sd->GetDataType() != ge::DT_BF16)
        return ge::GRAPH_FAILED;
    if (zd && zd->GetDataType() != ge::DT_INT32 && zd->GetDataType() != ge::DT_BF16)
        return ge::GRAPH_FAILED;
    const auto *attrs = ctx->GetAttrs();
    if (attrs) {
        const char *reduce = attrs->GetStr(0);
        if (reduce && std::strcmp(reduce, "update") != 0) return ge::GRAPH_FAILED;
        const int64_t *axis = attrs->GetInt(1);
        if (axis && *axis != -2 && *axis != static_cast<int64_t>(rank)-2) return ge::GRAPH_FAILED;
        const int64_t *qaxis = attrs->GetInt(2);
        if (qaxis && *qaxis != -1 && *qaxis != static_cast<int64_t>(rank)-1) return ge::GRAPH_FAILED;
        const bool *recip = attrs->GetBool(3);
        td->reciprocalScale = (recip && *recip) ? 1 : 0;
    }
    td->batch = v.GetDim(0);
    td->updateBatch = u.GetDim(0);
    td->varRows = v.GetDim(rank - 2);
    td->updateRows = u.GetDim(rank - 2);
    td->width = v.GetDim(rank - 1);
    if (td->batch <= 0 || td->updateBatch < 0 || td->updateBatch > td->batch ||
        td->width <= 0 || td->varRows <= 0 || td->updateRows <= 0 ||
        td->updateRows > td->varRows || idx.GetDim(0) != td->updateBatch ||
        u.GetDim(rank - 1) != td->width) return ge::GRAPH_FAILED;
    td->outer = 1;
    for (size_t d = 1; d + 2 < rank; ++d) {
        const int64_t dim = v.GetDim(d);
        if (dim <= 0 || u.GetDim(d) != dim || td->outer > INT64_MAX / dim)
            return ge::GRAPH_FAILED;
        td->outer *= dim;
    }
    if (td->varRows > INT64_MAX/td->width ||
        td->outer > INT64_MAX/(td->varRows * td->width) ||
        td->batch > INT64_MAX/(td->outer * td->varRows * td->width))
        return ge::GRAPH_FAILED;
    td->varNum = td->batch * td->outer * td->varRows * td->width;
    int64_t count=1;
    for (size_t d=0; d < scale.GetDimNum(); ++d) {
        if (scale.GetDim(d) <= 0 || count > INT64_MAX/scale.GetDim(d))
            return ge::GRAPH_FAILED;
        count *= scale.GetDim(d);
    }
    if (count != td->width) return ge::GRAPH_FAILED;
    td->indexIs64 = (id->GetDataType()==ge::DT_INT64);
    td->scaleIsBF16 = (sd->GetDataType()==ge::DT_BF16);
    td->hasZero = zd != nullptr;
    td->zeroIsBF16 = (zd && zd->GetDataType()==ge::DT_BF16);
    ws[0]=0;
    ctx->SetBlockDim(1); // single writer, avoids GM DCache cross-core hazards
    ctx->SetTilingKey(ud->GetDataType() == ge::DT_BF16 ?
        GET_TPL_TILING_KEY(QUANTUPDATESCATTER_TPL_SCH_MODE_1) :
        GET_TPL_TILING_KEY(QUANTUPDATESCATTER_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
struct QuantUpdateScatterCompileInfo {};
IMPL_OP_OPTILING(QuantUpdateScatter).Tiling(QuantUpdateScatterTilingFunc)
    .TilingParse<QuantUpdateScatterCompileInfo>(Parse);
} // namespace optiling
