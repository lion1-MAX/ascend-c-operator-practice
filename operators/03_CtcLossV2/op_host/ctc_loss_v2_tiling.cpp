#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/ctc_loss_v2_tiling_data.h"
#include "../op_kernel/ctc_loss_v2_tiling_key.h"

namespace optiling {
static ge::graphStatus CtcLossV2TilingFunc(gert::TilingContext *ctx)
{
    auto *shape = ctx->GetInputShape(0);
    auto *tgShape = ctx->GetInputShape(1);
    if (shape == nullptr || tgShape == nullptr) return ge::GRAPH_FAILED;
    const auto &logShape = shape->GetStorageShape();
    const auto &targetShape = tgShape->GetStorageShape();
    if (logShape.GetDimNum() != 3 || (targetShape.GetDimNum() != 1 && targetShape.GetDimNum() != 2)) {
        return ge::GRAPH_FAILED;
    }
    auto *td = ctx->GetTilingData<CtcLossV2TilingData>();
    if (td == nullptr) return ge::GRAPH_FAILED;
    td->T = logShape.GetDim(0);
    td->N = logShape.GetDim(1);
    td->C = logShape.GetDim(2);
    td->targetIs1D = targetShape.GetDimNum() == 1 ? 1 : 0;
    td->maxTargetSize = td->targetIs1D ? targetShape.GetDim(0) : targetShape.GetDim(1);
    // Use the output shape already resolved by InferShape. This avoids a
    // second host-side dereference of the target_lengths input tensor.
    // When the output shape is not yet known, retain the v1 fallback.
    int64_t expectedU = 2 * td->maxTargetSize + 1;
    const auto *alphaShape = ctx->GetOutputShape(1);
    if (alphaShape != nullptr) {
        const auto &out = alphaShape->GetStorageShape();
        if (out.GetDimNum() == 3 && out.GetDim(0) == td->N && out.GetDim(1) == td->T &&
            out.GetDim(2) > 0 && (out.GetDim(2) & 1) == 1) {
            expectedU = out.GetDim(2);
        }
    }
    td->U = expectedU;
    td->alignedU = ((td->U + 7) / 8) * 8;
    if (td->T < 1 || td->N < 1 || td->C < 1 || td->U < 1) return ge::GRAPH_FAILED;
    for (int i = 1; i <= 3; i++) {
        auto *desc = ctx->GetInputDesc(i);
        if (desc == nullptr || (desc->GetDataType() != ge::DT_INT32 && desc->GetDataType() != ge::DT_INT64)) {
            return ge::GRAPH_FAILED;
        }
    }
    td->targetIs64 = ctx->GetInputDesc(1)->GetDataType() == ge::DT_INT64;
    td->inputLengthIs64 = ctx->GetInputDesc(2)->GetDataType() == ge::DT_INT64;
    td->targetLengthIs64 = ctx->GetInputDesc(3)->GetDataType() == ge::DT_INT64;
    td->blank = 0;
    td->zeroInfinity = 0;
    const auto *attrs = ctx->GetAttrs();
    if (attrs != nullptr) {
        const int64_t *blank = attrs->GetAttrPointer<int64_t>(0);
        const bool *zeroInfinity = attrs->GetAttrPointer<bool>(2);
        if (blank != nullptr) td->blank = *blank;
        if (zeroInfinity != nullptr) td->zeroInfinity = *zeroInfinity ? 1 : 0;
    }
    if (td->blank < 0 || td->blank >= td->C) return ge::GRAPH_FAILED;
    const auto *platformInfo = ctx->GetPlatformInfo();
    if (platformInfo == nullptr) return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(const_cast<fe::PlatFormInfos*>(platformInfo));
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // Two rows, three incoming states, maximum, emission, and two trace arrays.
    const uint64_t used = static_cast<uint64_t>(td->alignedU) * sizeof(float) * 9;
    if (used > ubSize || used > 190000U) return ge::GRAPH_FAILED;
    size_t *ws = ctx->GetWorkspaceSizes(1);
    if (ws == nullptr) return ge::GRAPH_FAILED;
    ws[0] = 0;
    ctx->SetBlockDim(1);
    ctx->SetTilingKey(GET_TPL_TILING_KEY(CTCLOSSV2_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
struct CtcLossV2CompileInfo {};
IMPL_OP_OPTILING(CtcLossV2).Tiling(CtcLossV2TilingFunc).TilingParse<CtcLossV2CompileInfo>(Parse);
}  // namespace optiling
