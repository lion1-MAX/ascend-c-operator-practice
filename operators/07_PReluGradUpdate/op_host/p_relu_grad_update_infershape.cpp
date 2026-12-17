/* PReluGradUpdate: two elementwise outputs have the shape of features/grads. */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapePReluGradUpdate(gert::InferShapeContext *ctx)
{
    const gert::Shape *grads = ctx->GetInputShape(0);
    const gert::Shape *features = ctx->GetInputShape(1);
    gert::Shape *dx = ctx->GetOutputShape(0);
    gert::Shape *update = ctx->GetOutputShape(1);
    if (!grads || !features || !dx || !update) return ge::GRAPH_FAILED;
    if (grads->GetDimNum() != features->GetDimNum()) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < grads->GetDimNum(); ++i) {
        if (grads->GetDim(i) != features->GetDim(i)) return ge::GRAPH_FAILED;
    }
    *dx = *features;
    *update = *features;  // IMPORTANT: update is not reduced to [C].
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(PReluGradUpdate).InferShape(InferShapePReluGradUpdate);
}  // namespace ops
