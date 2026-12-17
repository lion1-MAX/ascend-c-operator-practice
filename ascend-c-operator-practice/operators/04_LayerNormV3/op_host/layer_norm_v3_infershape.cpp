/* LayerNormV3: y preserves x; mean/rstd keep leading dims and turn normalized dims into 1. */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include <cstdint>
namespace ops {
static ge::graphStatus InferShapeLayerNormV3(gert::InferShapeContext *ctx)
{
    const auto *x = ctx->GetInputShape(0);
    auto *y = ctx->GetOutputShape(0);
    if (!x || !y) return ge::GRAPH_FAILED;
    const auto *attrs = ctx->GetAttrs();
    if (!attrs) return ge::GRAPH_FAILED;
    const auto *axisPtr = attrs->GetInt(0);
    if (!axisPtr) return ge::GRAPH_FAILED;
    const int64_t rank = static_cast<int64_t>(x->GetDimNum());
    int64_t axis = *axisPtr;
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return ge::GRAPH_FAILED;
    *y = *x;
    for (int idx = 1; idx < 3; ++idx) {
        auto *out = ctx->GetOutputShape(idx);
        if (!out) continue;  // mean/rstd are optional outputs
        *out = *x;
        for (int64_t j = axis; j < rank; ++j) out->SetDim(j, 1);
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LayerNormV3).InferShape(InferShapeLayerNormV3);
} // namespace ops
