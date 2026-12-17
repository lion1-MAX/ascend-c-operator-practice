/*
 * ConcatD: shape inference for an arbitrary number of ND tensors.
 * The output has the same rank and all non-concatenated dimensions,
 * while the concatenated dimension is the sum of input dimensions.
 */
#include <cstddef>
#include <cstdint>
#include <limits>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeConcatD(gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *axisPtr = context->GetAttrs()->GetInt(0);
    const auto *first = context->GetDynamicInputShape(0, 0);
    auto *out = context->GetOutputShape(0);
    if (axisPtr == nullptr || first == nullptr || out == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rank = static_cast<int64_t>(first->GetDimNum());
    if (rank <= 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t axis = *axisPtr;
    if (axis < 0) {
        axis += rank;
    }
    if (axis < 0 || axis >= rank) {
        return ge::GRAPH_FAILED;
    }
    *out = *first;
    int64_t sum = 0;
    size_t n = 0;
    for (;; ++n) {
        const auto *s = context->GetDynamicInputShape(0, n);
        if (s == nullptr) {
            break;
        }
        if (s->GetDimNum() != static_cast<size_t>(rank)) {
            return ge::GRAPH_FAILED;
        }
        for (int64_t d = 0; d < rank; ++d) {
            const int64_t value = s->GetDim(d);
            if (value < 0) {
                return ge::GRAPH_FAILED; // This version expects concrete runtime shapes.
            }
            if (d != axis && value != first->GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
        const int64_t width = s->GetDim(axis);
        if (width > std::numeric_limits<int64_t>::max() - sum) {
            return ge::GRAPH_FAILED;
        }
        sum += width;
    }
    if (n == 0) {
        return ge::GRAPH_FAILED;
    }
    out->SetDim(axis, sum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConcatD).InferShape(InferShapeConcatD);
} // namespace ops
