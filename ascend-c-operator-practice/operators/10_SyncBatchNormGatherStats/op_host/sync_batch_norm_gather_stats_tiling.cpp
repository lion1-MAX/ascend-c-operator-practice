#include "register/op_def_registry.h"
#include "ascendc/host_api/tiling/template_argument.h"
#include <cstdint>

// The CANN opbuild utility copies Host translation units into a generated
// build directory. Keep this declaration self-contained; relative includes
// into ../op_kernel would break there. Layout must match the kernel header.
struct SyncBatchNormGatherStatsTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    float momentum = 0.1f;
    float eps = 1.0e-5f;
    uint32_t countIsInt64 = 0;
};
#define SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0 0
#define SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1 1

// IMPORTANT: opbuild compiles a relocated copy of this Host translation unit.
// Including ../op_kernel/..._tiling_key.h would not be reliable there.
// Keep the template key declarations here synchronized with the original
// op_kernel/sync_batch_norm_gather_stats_tiling_key.h.
ASCENDC_TPL_ARGS_DECL(
    SyncBatchNormGatherStats,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0, SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0, SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1)));

namespace optiling {
static ge::graphStatus SyncBatchNormGatherStatsTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* meanShape = context->GetInputShape(3);
    if (meanShape == nullptr) return ge::GRAPH_FAILED;
    const int64_t channels = meanShape->GetStorageShape().GetShapeSize();
    if (channels < 0) return ge::GRAPH_FAILED;

    auto* data = context->GetTilingData<SyncBatchNormGatherStatsTilingData>();
    if (data == nullptr) return ge::GRAPH_FAILED;
    data->totalNum = channels;
    data->blockFactor = channels;
    data->ubFactor = channels;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* momentum = attrs->GetAttrPointer<float>(0);
        const float* eps = attrs->GetAttrPointer<float>(1);
        if (momentum != nullptr) data->momentum = *momentum;
        if (eps != nullptr) data->eps = *eps;
    }

    const auto* sumDesc = context->GetInputDesc(0);
    const auto* countDesc = context->GetInputDesc(2);
    if (sumDesc == nullptr || countDesc == nullptr) return ge::GRAPH_FAILED;
    data->countIsInt64 = (countDesc->GetDataType() == ge::DT_INT64) ? 1U : 0U;

    auto* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    context->SetBlockDim(1);  // One core: avoid partial-line GM scalar write races.
    const uint64_t key = (sumDesc->GetDataType() == ge::DT_FLOAT16)
        ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_TPL_SCH_MODE_1);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SyncBatchNormGatherStatsTilingParse([[maybe_unused]] gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
struct SyncBatchNormGatherStatsCompileInfo {};
IMPL_OP_OPTILING(SyncBatchNormGatherStats)
    .Tiling(SyncBatchNormGatherStatsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsCompileInfo>(SyncBatchNormGatherStatsTilingParse);
} // namespace optiling
