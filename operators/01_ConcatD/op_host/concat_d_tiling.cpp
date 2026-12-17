/* ConcatD tiling: split the flattened output into disjoint byte ranges. */
#include <algorithm>
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/concat_d_tiling_data.h"
#include "../op_kernel/concat_d_tiling_key.h"

namespace optiling {

static int64_t GetTypeSize(ge::DataType type)
{
    switch (type) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16: return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32: return 4;
        case ge::DT_INT8:
        case ge::DT_UINT8: return 1;
        case ge::DT_INT64:
        case ge::DT_UINT64: return 8;
        default: return 0;
    }
}

static bool CheckedMultiply(int64_t x, int64_t y, int64_t &result)
{
    if (x < 0 || y < 0 || (y > 0 && x > std::numeric_limits<int64_t>::max() / y)) {
        return false;
    }
    result = x * y;
    return true;
}

static ge::graphStatus ConcatDTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *axisPtr = context->GetAttrs()->GetInt(0);
    const auto *firstStored = context->GetDynamicInputShape(0, 0);
    const auto *firstDesc = context->GetDynamicInputDesc(0, 0);
    auto *tiling = context->GetTilingData<ConcatDTilingData>();
    auto *platformPtr = context->GetPlatformInfo();
    if (axisPtr == nullptr || firstStored == nullptr || firstDesc == nullptr || tiling == nullptr || platformPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &first = firstStored->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(first.GetDimNum());
    if (rank <= 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t axis = *axisPtr;
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        return ge::GRAPH_FAILED;
    }
    const int64_t typeBytes = GetTypeSize(firstDesc->GetDataType());
    if (typeBytes == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t innerElements = 1;
    int64_t outerRows = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t dim = first.GetDim(i);
        if (dim < 0) return ge::GRAPH_FAILED;
        if (i < axis && !CheckedMultiply(outerRows, dim, outerRows)) return ge::GRAPH_FAILED;
        if (i > axis && !CheckedMultiply(innerElements, dim, innerElements)) return ge::GRAPH_FAILED;
    }
    int64_t innerBytes = 0;
    if (!CheckedMultiply(innerElements, typeBytes, innerBytes)) return ge::GRAPH_FAILED;

    int64_t rowBytes = 0;
    uint32_t inputCount = 0;
    for (; inputCount < CONCATD_MAX_INPUTS; ++inputCount) {
        const auto *stored = context->GetDynamicInputShape(0, inputCount);
        if (stored == nullptr) break;
        const auto *desc = context->GetDynamicInputDesc(0, inputCount);
        if (desc == nullptr || desc->GetDataType() != firstDesc->GetDataType()) return ge::GRAPH_FAILED;
        const auto &shape = stored->GetStorageShape();
        if (static_cast<int64_t>(shape.GetDimNum()) != rank) return ge::GRAPH_FAILED;
        for (int64_t d = 0; d < rank; ++d) {
            if (shape.GetDim(d) < 0 || (d != axis && shape.GetDim(d) != first.GetDim(d))) {
                return ge::GRAPH_FAILED;
            }
        }
        int64_t segment = 0;
        if (!CheckedMultiply(shape.GetDim(axis), innerBytes, segment)) return ge::GRAPH_FAILED;
        if (rowBytes > std::numeric_limits<int64_t>::max() - segment) return ge::GRAPH_FAILED;
        tiling->segmentBytes[inputCount] = segment;
        rowBytes += segment;
    }
    if (inputCount == 0 || context->GetDynamicInputShape(0, inputCount) != nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t totalBytes = 0;
    if (!CheckedMultiply(outerRows, rowBytes, totalBytes)) return ge::GRAPH_FAILED;

    auto platform = platform_ascendc::PlatformAscendC(platformPtr);
    const uint32_t availCores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (availCores == 0 || ubBytes < 4096) return ge::GRAPH_FAILED;

    // Keep 32-byte GM range boundaries between cores to avoid write overlap.
    const int64_t neededCores = (totalBytes + 31) / 32;
    const int64_t usedCores = std::max<int64_t>(1, std::min<int64_t>(neededCores, availCores));
    const int64_t bytesPerCore = (((totalBytes + usedCores - 1) / usedCores + 31) / 32) * 32;

    tiling->inputCount = inputCount;
    tiling->rowBytes = rowBytes;
    tiling->totalBytes = totalBytes;
    tiling->bytesPerCore = bytesPerCore;
    tiling->tileBytes = std::min<int64_t>(32768, static_cast<int64_t>(ubBytes / 4 / 32) * 32);

    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    // Both template modes execute the same bit-exact byte-copy kernel.
    context->SetTilingKey(GET_TPL_TILING_KEY(CONCATD_TPL_SCH_MODE_1));
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatD([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}
struct ConcatDCompileInfo {};
IMPL_OP_OPTILING(ConcatD).Tiling(ConcatDTilingFunc).TilingParse<ConcatDCompileInfo>(TilingParseForConcatD);
} // namespace optiling
