/* MultilabelMarginLoss InferShape: none->[N], mean/sum->[1], is_target->[N,C]. */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include <cstring>
namespace ops {
static ge::graphStatus InferShapeMultilabelMarginLoss(gert::InferShapeContext *ctx)
{
    const auto *x = ctx->GetInputShape(0);
    const auto *targets = ctx->GetInputShape(1);
    auto *outY = ctx->GetOutputShape(0);
    auto *outFlags = ctx->GetOutputShape(1);
    if (!x || !targets || !outY || !outFlags ||
        x->GetDimNum() != 2 || targets->GetDimNum() != 2) return ge::GRAPH_FAILED;
    if (x->GetDim(0) != targets->GetDim(0)) return ge::GRAPH_FAILED;
    const auto *attrs = ctx->GetAttrs();
    const char *reduction = attrs ? attrs->GetAttrPointer<char>(0) : nullptr;
    const bool none = reduction && std::strcmp(reduction, "none") == 0;
    if (reduction && !none && std::strcmp(reduction, "mean") != 0 &&
        std::strcmp(reduction, "sum") != 0) return ge::GRAPH_FAILED;
    *outFlags = *x;
    outY->SetDimNum(1);
    outY->SetDim(0, none ? x->GetDim(0) : 1);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(MultilabelMarginLoss).InferShape(InferShapeMultilabelMarginLoss);
} // namespace ops
