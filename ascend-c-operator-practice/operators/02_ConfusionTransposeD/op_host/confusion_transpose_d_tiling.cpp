/* ConfusionTransposeD host tiling, correctness-first baseline. */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"
#include <vector>
#include "exe_graph/runtime/runtime_attrs.h"
#include <cstdint>
#include <limits>

namespace optiling {
namespace {
int64_t TypeBytes(ge::DataType t)
{
    switch (t) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16: return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32: return 4;
        case ge::DT_INT64:
        case ge::DT_UINT64: return 8;
        case ge::DT_INT8:
        case ge::DT_UINT8: return 1;
        default: return 0;
    }
}

bool ResolveShape(const gert::Shape& in, const gert::TypedContinuousVector<int64_t>* attr,
                  std::vector<int64_t>& result)
{
    if (attr == nullptr || attr->GetSize() > CONFUSION_MAX_RANK) return false;
    int64_t count = 1;
    for (size_t j = 0; j < in.GetDimNum(); ++j) {
        const int64_t x = in.GetDim(j);
        if (x < 0 || (x != 0 && count > INT64_MAX / x)) return false;
        count *= x;
    }
    result.resize(attr->GetSize());
    for (size_t k = 0; k < result.size(); ++k) result[k] = attr->GetData()[k];
    int32_t unknown = -1;
    int64_t known = 1;
    for (size_t i = 0; i < result.size(); ++i) {
        const int64_t d = result[i];
        if (d == -1) {
            if (unknown != -1) return false;
            unknown = static_cast<int32_t>(i);
        } else {
            if (d < 0 || (d != 0 && known > INT64_MAX / d)) return false;
            known *= d;
        }
    }
    if (unknown >= 0) {
        if (known == 0 || count % known != 0) return false;
        result[unknown] = count / known;
    } else if (known != count) return false;
    return true;
}

bool MakeOrder(const gert::TypedContinuousVector<int64_t>* attr, size_t n,
               std::vector<int64_t>& order)
{
    if (attr == nullptr || attr->GetSize() != n || n > CONFUSION_MAX_RANK) return false;
    order.resize(n);
    std::vector<uint8_t> seen(n, 0);
    for (size_t i = 0; i < n; ++i) {
        int64_t axis = attr->GetData()[i];
        if (axis < 0) axis += static_cast<int64_t>(n);
        if (axis < 0 || axis >= static_cast<int64_t>(n) || seen[axis]) return false;
        seen[axis] = 1;
        order[i] = axis;
    }
    return true;
}
}  // namespace

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    auto* tiling = context->GetTilingData<ConfusionTransposeDTilingData>();
    if (!input || !desc || !attrs || !tiling) return ge::GRAPH_FAILED;
    const auto& source = input->GetStorageShape();
    const auto* permAttr = attrs->GetListInt(0);
    const auto* shapeAttr = attrs->GetListInt(1);
    const auto* firstAttr = attrs->GetBool(2);
    if (!firstAttr) return ge::GRAPH_FAILED;
    const int64_t elemBytes = TypeBytes(desc->GetDataType());
    if (elemBytes == 0 || source.GetDimNum() > CONFUSION_MAX_RANK) return ge::GRAPH_FAILED;

    std::vector<int64_t> reshaped;
    std::vector<int64_t> order;
    if (!ResolveShape(source, shapeAttr, reshaped)) return ge::GRAPH_FAILED;
    const size_t rank = *firstAttr ? source.GetDimNum() : reshaped.size();
    if (!MakeOrder(permAttr, rank, order)) return ge::GRAPH_FAILED;

    std::vector<int64_t> original(rank);
    if (*firstAttr) {
        for (size_t i = 0; i < rank; ++i) original[i] = source.GetDim(i);
    } else {
        original = reshaped;
    }
    int64_t stride[CONFUSION_MAX_RANK] = {};
    int64_t accum = 1;
    for (int64_t j = static_cast<int64_t>(rank) - 1; j >= 0; --j) {
        stride[j] = accum;
        if (original[j] < 0 || (original[j] != 0 && accum > INT64_MAX / original[j])) return ge::GRAPH_FAILED;
        accum *= original[j];
    }
    if (accum != 0 && accum > INT64_MAX / elemBytes) return ge::GRAPH_FAILED;

    tiling->totalNum = accum;
    tiling->elementBytes = elemBytes;
    tiling->logicalRank = static_cast<int64_t>(rank);
    for (size_t i = 0; i < rank; ++i) {
        tiling->logicalDims[i] = original[order[i]];
        tiling->sourceStrides[i] = stride[order[i]];
    }
    // Deliberately start with one core. This avoids output cacheline sharing;
    // a later optimized version can split output into cacheline-aligned blocks.
    tiling->blockBytes = accum * elemBytes;
    tiling->tileBytes = 4096;
    context->SetBlockDim(1);
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (!workspace) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    const bool isShort = desc->GetDataType() == ge::DT_FLOAT16 || desc->GetDataType() == ge::DT_BF16;
    context->SetTilingKey(isShort
        ? GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{ return ge::GRAPH_SUCCESS; }
struct ConfusionTransposeDCompileInfo {};
IMPL_OP_OPTILING(ConfusionTransposeD).Tiling(ConfusionTransposeDTilingFunc)
    .TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);
}  // namespace optiling
