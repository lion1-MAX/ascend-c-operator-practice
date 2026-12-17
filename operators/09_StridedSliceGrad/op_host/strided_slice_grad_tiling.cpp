#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "../op_kernel/strided_slice_grad_tiling_data.h"
#include "../op_kernel/strided_slice_grad_tiling_key.h"

namespace optiling {
static ge::graphStatus StridedSliceGradTilingFunc(gert::TilingContext *context) {
    const auto *shapeOfShape = context->GetInputShape(0);
    const auto *beginShape = context->GetInputShape(1);
    const auto *out = context->GetOutputShape(0);
    const auto *dyShape = context->GetInputShape(4);
    const auto *dyDesc = context->GetInputDesc(4);
    const auto *indexDesc = context->GetInputDesc(0);
    const auto *beginDesc = context->GetInputDesc(1);
    const auto *endDesc = context->GetInputDesc(2);
    const auto *stridesDesc = context->GetInputDesc(3);
    auto *td = context->GetTilingData<StridedSliceGradTilingData>();
    if (!shapeOfShape || !beginShape || !out || !dyDesc || !indexDesc || !beginDesc || !endDesc || !stridesDesc || !dyShape || !td)
        return ge::GRAPH_FAILED;
    if (shapeOfShape->GetStorageShape().GetDimNum() != 1 || beginShape->GetStorageShape().GetDimNum() != 1)
        return ge::GRAPH_FAILED;
    td->rank = shapeOfShape->GetStorageShape().GetDim(0);
    td->specCount = beginShape->GetStorageShape().GetDim(0);
    if (td->rank < 0 || td->rank > 16 || td->specCount < 0 || td->specCount > 16)
        return ge::GRAPH_FAILED;
    td->totalNum = out->GetStorageShape().GetShapeSize();
    if (td->totalNum < 0) return ge::GRAPH_FAILED;
    td->dyNum = dyShape->GetStorageShape().GetShapeSize();
    if (td->dyNum < 0) return ge::GRAPH_FAILED;
    const auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        auto v = attrs->GetInt(0); td->beginMask = v ? *v : 0;
        v = attrs->GetInt(1); td->endMask = v ? *v : 0;
        v = attrs->GetInt(2); td->ellipsisMask = v ? *v : 0;
        v = attrs->GetInt(3); td->newAxisMask = v ? *v : 0;
        v = attrs->GetInt(4); td->shrinkAxisMask = v ? *v : 0;
    }
    switch (dyDesc->GetDataType()) {
        case ge::DT_FLOAT16: td->dtypeFlag = 0; break;
        case ge::DT_FLOAT: td->dtypeFlag = 1; break;
        case ge::DT_BF16: td->dtypeFlag = 2; break;
        default: return ge::GRAPH_FAILED;
    }
    if (indexDesc->GetDataType() == ge::DT_INT32) td->indexFlag = 0;
    else if (indexDesc->GetDataType() == ge::DT_INT64) td->indexFlag = 1;
    else return ge::GRAPH_FAILED;
    // Each index tensor may independently use INT32 or INT64.
    const auto beginType = beginDesc->GetDataType();
    const auto endType = endDesc->GetDataType();
    const auto stridesType = stridesDesc->GetDataType();
    if (beginType == ge::DT_INT32) td->specIndexFlag = 0;
    else if (beginType == ge::DT_INT64) td->specIndexFlag = 1;
    else return ge::GRAPH_FAILED;
    if (endType == ge::DT_INT32) td->endIndexFlag = 0;
    else if (endType == ge::DT_INT64) td->endIndexFlag = 1;
    else return ge::GRAPH_FAILED;
    if (stridesType == ge::DT_INT32) td->stridesIndexFlag = 0;
    else if (stridesType == ge::DT_INT64) td->stridesIndexFlag = 1;
    else return ge::GRAPH_FAILED;
    auto *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    // Large outputs should not be written by one scalar AI Core.
    // Each core gets a 64-byte-aligned output range; no two cores touch
    // the same DCache line during SetValue + DataCacheCleanAndInvalid.
    const int64_t lineElems = td->dtypeFlag == 1 ? 16 : 32;
    int64_t logicalBlocks = td->totalNum <= 2048 ? 1 : (td->totalNum + 8191) / 8192;
    if (logicalBlocks > 32) logicalBlocks = 32;
    if (logicalBlocks < 1) logicalBlocks = 1;
    int64_t chunkLines = ((td->totalNum + lineElems - 1) / lineElems
        + logicalBlocks - 1) / logicalBlocks;
    if (chunkLines < 1) chunkLines = 1;
    td->elementsPerCore = chunkLines * lineElems;
    const int64_t actualBlocks = td->totalNum > 0
        ? (td->totalNum + td->elementsPerCore - 1) / td->elementsPerCore : 1;
    if (context->SetBlockDim(static_cast<uint32_t>(actualBlocks)) != ge::GRAPH_SUCCESS)
        return ge::GRAPH_FAILED;
    context->SetTilingKey(td->dtypeFlag == 1
        ? GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_1)
        : GET_TPL_TILING_KEY(STRIDEDSLICEGRAD_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}
struct StridedSliceGradCompileInfo {};
static ge::graphStatus StridedSliceGradParse(gert::TilingParseContext *) {
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(StridedSliceGrad).Tiling(StridedSliceGradTilingFunc)
    .TilingParse<StridedSliceGradCompileInfo>(StridedSliceGradParse);
} // namespace optiling
