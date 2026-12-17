/* Correctness-oriented tiling: one AIV core for coherent scalar GM writes. */
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/multilabel_margin_loss_tiling_data.h"
#include "../op_kernel/multilabel_margin_loss_tiling_key.h"
#include <cstdint>
#include <climits>
#include <cstring>
namespace optiling {
static ge::graphStatus MultilabelMarginLossTilingFunc(gert::TilingContext *ctx)
{
    auto *storageX = ctx->GetInputShape(0);
    auto *storageTarget = ctx->GetInputShape(1);
    auto *inputDesc = ctx->GetInputDesc(0);
    auto *targetDesc = ctx->GetInputDesc(1);
    auto *td = ctx->GetTilingData<MultilabelMarginLossTilingData>();
    if (!storageX || !storageTarget || !inputDesc || !targetDesc || !td) return ge::GRAPH_FAILED;
    const auto &xs = storageX->GetStorageShape();
    const auto &ts = storageTarget->GetStorageShape();
    if (xs.GetDimNum() != 2 || ts.GetDimNum() != 2) return ge::GRAPH_FAILED;
    td->batch = xs.GetDim(0);
    td->classes = xs.GetDim(1);
    td->targetWidth = ts.GetDim(1);
    if (td->batch < 0 || td->classes < 1 || td->targetWidth < 0 ||
        ts.GetDim(0) != td->batch || targetDesc->GetDataType() != ge::DT_INT32)
        return ge::GRAPH_FAILED;
    switch (inputDesc->GetDataType()) {
        case ge::DT_FLOAT: td->dtype = 0; break;
        case ge::DT_FLOAT16: td->dtype = 1; break;
        case ge::DT_BF16: td->dtype = 2; break;
        default: return ge::GRAPH_FAILED;
    }
    const auto *attrs = ctx->GetAttrs();
    const char *reduction = attrs ? attrs->GetAttrPointer<char>(0) : nullptr;
    if (!reduction || std::strcmp(reduction, "mean") == 0) td->reduction = 1;
    else if (std::strcmp(reduction, "none") == 0) td->reduction = 0;
    else if (std::strcmp(reduction, "sum") == 0) td->reduction = 2;
    else return ge::GRAPH_FAILED;
    if (td->batch > 0 && td->classes > INT64_MAX / td->batch) return ge::GRAPH_FAILED;
    auto *ws = ctx->GetWorkspaceSizes(1);
    if (!ws) return ge::GRAPH_FAILED;
    ws[0] = 0;
    ctx->SetBlockDim(1);
    // All three UB buffers are C*sizeof(float) rounded up to 32-byte boundary.
    td->useUb = 0;
    td->ubBytes = 32;
    const auto *info = ctx->GetPlatformInfo();
    if (info && td->classes <= (INT64_MAX / 4) - 8) {
        auto plat = platform_ascendc::PlatformAscendC(const_cast<fe::PlatFormInfos*>(info));
        uint64_t ubSize = 0;
        plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        const uint64_t bytes = ((static_cast<uint64_t>(td->classes) * 4U + 31U) / 32U) * 32U;
        if (bytes >= 32 && bytes <= static_cast<uint64_t>(INT64_MAX) &&
            bytes <= (ubSize > 8192 ? (ubSize - 8192U) / 3U : 0U)) {
            td->useUb = 1;
            td->ubBytes = static_cast<int64_t>(bytes);
        }
    }
    ctx->SetTilingKey(td->dtype == 0
        ? GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_1)
        : GET_TPL_TILING_KEY(MULTILABELMARGINLOSS_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
struct MultilabelMarginLossCompileInfo {};
IMPL_OP_OPTILING(MultilabelMarginLoss).Tiling(MultilabelMarginLossTilingFunc)
    .TilingParse<MultilabelMarginLossCompileInfo>(Parse);
} // namespace optiling
