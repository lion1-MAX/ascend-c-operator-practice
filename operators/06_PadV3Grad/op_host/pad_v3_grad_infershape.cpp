/* PadV3Grad: output dims depend on the VALUES of paddings, not its shape. */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include <cstdint>
#include <cstddef>
#include <limits>
namespace ops {
static ge::graphStatus InferShapePadV3Grad(gert::InferShapeContext *ctx)
{
    const auto *x = ctx->GetInputShape(0);
    auto *y = ctx->GetOutputShape(0);
    const auto *pad = ctx->GetInputTensor(1);
    const auto *attrs = ctx->GetAttrs();
    if (!x || !y || !pad || !attrs) return ge::GRAPH_FAILED;
    const size_t rank = x->GetDimNum();
    if (rank == 0 || rank > 8) return ge::GRAPH_FAILED;
    const auto *contigAttr = attrs->GetBool(1);
    const bool contiguous = contigAttr ? *contigAttr : true;
    // Only dereference memory that the runtime has materialized on the host.
    const auto place = pad->GetPlacement();
    const bool readable = (place == gert::TensorPlacement::kOnHost ||
                           place == gert::TensorPlacement::kFollowing);
    const bool is32 = pad->GetDataType() == ge::DT_INT32;
    const bool is64 = pad->GetDataType() == ge::DT_INT64;
    if (!is32 && !is64) return ge::GRAPH_FAILED;
    if (rank > std::numeric_limits<size_t>::max() / (2 * sizeof(int64_t))) return ge::GRAPH_FAILED;
    const size_t needed = 2 * rank * (is64 ? sizeof(int64_t) : sizeof(int32_t));
    if (!readable || pad->GetSize() < needed) {
        // If ACLNN supplied a concrete output shape in advance, retain it.
        // Never substitute x's shape: x is the padded gradient tensor.
        if (y->GetDimNum() == rank) {
            bool allConcrete = true;
            for (size_t d = 0; d < rank; ++d) allConcrete &= y->GetDim(d) >= 0;
            if (allConcrete) return ge::GRAPH_SUCCESS;
        }
        return ge::GRAPH_FAILED;
    }
    const int32_t *p32 = is32 ? pad->GetData<int32_t>() : nullptr;
    const int64_t *p64 = is64 ? pad->GetData<int64_t>() : nullptr;
    if ((is32 && !p32) || (is64 && !p64)) return ge::GRAPH_FAILED;
    y->SetDimNum(rank);
    for (size_t d = 0; d < rank; ++d) {
        const size_t i = contiguous ? 2 * d : d;
        const size_t j = contiguous ? 2 * d + 1 : d + rank;
        const int64_t a = is64 ? p64[i] : p32[i];
        const int64_t b = is64 ? p64[j] : p32[j];
        const int64_t inDim = x->GetDim(d);
        if (inDim < 0 || a < 0 || b < 0 || a > inDim || b > inDim - a) {
            // The reference also allows negative cropping pads: handle below.
            if (inDim < 0 || a == INT64_MIN || b == INT64_MIN) return ge::GRAPH_FAILED;
        }
        if ((a > 0 && b > INT64_MAX-a) ||
            (a < 0 && b < INT64_MIN-a)) return ge::GRAPH_FAILED;
        const int64_t total = a + b;
        if (total > inDim || (total < 0 && inDim > INT64_MAX + total)) return ge::GRAPH_FAILED;
        const int64_t outDim = inDim - total;
        if (outDim <= 0) return ge::GRAPH_FAILED;
        y->SetDim(d, outDim);
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(PadV3Grad).InferShape(InferShapePadV3Grad).InputsDataDependency({1});
} // namespace ops
