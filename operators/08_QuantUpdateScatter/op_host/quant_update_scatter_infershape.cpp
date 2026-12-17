#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeQuantUpdateScatter(gert::InferShapeContext *ctx)
{
    const auto *input = ctx->GetInputShape(0);
    auto *output = ctx->GetOutputShape(0);
    if (!input || !output) return ge::GRAPH_FAILED;
    *output = *input; // scatter replaces rows, never changes var's shape
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(QuantUpdateScatter).InferShape(InferShapeQuantUpdateScatter);
} // namespace ops
