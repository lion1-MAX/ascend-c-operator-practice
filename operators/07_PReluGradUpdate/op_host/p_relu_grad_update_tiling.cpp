/* Channel-aware tiling for PReluGradUpdate, single AI core correctness baseline. */
#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "ascendc/host_api/tiling/template_argument.h"

// Host-side copy of the exact POD layout used by op_kernel/p_relu_grad_update_tiling_data.h.
// CANNJudge compiles Host .cpp files independently without adding op_kernel to -I.
struct PReluGradUpdateTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    int64_t channels = 0;
    int64_t channelStride = 1;
    int64_t dtypeFlag = 0;
};
static_assert(sizeof(PReluGradUpdateTilingData) == 6 * sizeof(int64_t),
              "Host/Kernel tiling structure layout mismatch");

#define PRELUGRADUPDATE_TPL_SCH_MODE_0 0
#define PRELUGRADUPDATE_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    PReluGradUpdate,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        PRELUGRADUPDATE_TPL_SCH_MODE_0, PRELUGRADUPDATE_TPL_SCH_MODE_1));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        PRELUGRADUPDATE_TPL_SCH_MODE_0, PRELUGRADUPDATE_TPL_SCH_MODE_1)));


namespace optiling {
static ge::graphStatus PReluGradUpdateTilingFunc(gert::TilingContext *ctx)
{
    auto gradShape = ctx->GetInputShape(0);
    auto featureShape = ctx->GetInputShape(1);
    auto weightShape = ctx->GetInputShape(2);
    auto gradDesc = ctx->GetInputDesc(0);
    auto featureDesc = ctx->GetInputDesc(1);
    auto weightDesc = ctx->GetInputDesc(2);
    auto tiling = ctx->GetTilingData<PReluGradUpdateTilingData>();
    auto workspace = ctx->GetWorkspaceSizes(1);
    if (!gradShape || !featureShape || !weightShape || !gradDesc || !featureDesc ||
        !weightDesc || !tiling || !workspace) return ge::GRAPH_FAILED;

    const auto &f = featureShape->GetStorageShape();
    const auto &g = gradShape->GetStorageShape();
    const auto &w = weightShape->GetStorageShape();
    const size_t rank = f.GetDimNum();
    if (rank < 2 || g.GetDimNum() != rank || w.GetDimNum() != 1) return ge::GRAPH_FAILED;

    int64_t total = 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t d = f.GetDim(i);
        if (d < 0 || g.GetDim(i) != d) return ge::GRAPH_FAILED;
        total *= d;
    }
    const int64_t channels = f.GetDim(1);
    if (channels <= 0 || w.GetDim(0) != channels) return ge::GRAPH_FAILED;
    int64_t channelStride = 1;
    for (size_t i = 2; i < rank; ++i) channelStride *= f.GetDim(i);
    if (channelStride <= 0 && total != 0) return ge::GRAPH_FAILED;

    const auto dtype = featureDesc->GetDataType();
    if (gradDesc->GetDataType() != dtype || weightDesc->GetDataType() != dtype) {
        return ge::GRAPH_FAILED;
    }
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = total;
    tiling->blockFactor = total;
    tiling->ubFactor = 0;
    tiling->channels = channels;
    tiling->channelStride = channelStride;
    tiling->dtypeFlag = dtype == ge::DT_BF16 ? 2 : (dtype == ge::DT_FLOAT16 ? 1 : 0);

    workspace[0] = 0;
    ctx->SetBlockDim(1);  // Prevent DataCache cross-core write hazards.
    ctx->SetTilingKey(dtype == ge::DT_FLOAT ?
        GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_1) :
        GET_TPL_TILING_KEY(PRELUGRADUPDATE_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus PReluGradUpdateTilingParse(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
struct PReluGradUpdateCompileInfo {};
IMPL_OP_OPTILING(PReluGradUpdate)
    .Tiling(PReluGradUpdateTilingFunc)
    .TilingParse<PReluGradUpdateCompileInfo>(PReluGradUpdateTilingParse);
} // namespace optiling
