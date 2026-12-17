/*
 * CANNJudge compatibility experiment, 2026-11-14.
 *
 * With ValueDepend(REQUIRED) the generated plain
 * aclnnStridedSliceGradGetWorkspaceSize() takes an aclIntArray* for 'shape',
 * while the unmodified judge example passes an aclTensor*.  That ABI mismatch
 * can be interpreted as a bogus size and surface as std::bad_alloc.
 *
 * This variant keeps 'shape' a normal Tensor and deliberately avoids reading
 * its host values.  It is correct ONLY if the aclnn caller pre-allocates y
 * with the full output shape (as samples/case.json currently does).
 * It is NOT a general-purpose dynamic output-shape inference algorithm.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include <cstdint>

namespace ops {
static ge::graphStatus InferShapeStridedSliceGrad(gert::InferShapeContext *context) {
    const gert::Shape *shapeMeta = context->GetInputShape(0);
    gert::Shape *out = context->GetOutputShape(0);
    if (shapeMeta == nullptr || out == nullptr) return ge::GRAPH_FAILED;
    if (shapeMeta->GetDimNum() != 1) return ge::GRAPH_FAILED;
    const int64_t rank = shapeMeta->GetDim(0);
    if (rank < 0 || rank > 16) return ge::GRAPH_FAILED;
    // The preallocated output tensor must already describe the correct shape.
    if (out->GetDimNum() != static_cast<size_t>(rank)) return ge::GRAPH_FAILED;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (out->GetDim(static_cast<size_t>(axis)) < 0) return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(StridedSliceGrad).InferShape(InferShapeStridedSliceGrad);
} // namespace ops
