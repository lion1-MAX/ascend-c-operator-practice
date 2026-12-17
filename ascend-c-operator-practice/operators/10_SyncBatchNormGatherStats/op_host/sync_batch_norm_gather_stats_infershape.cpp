#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
static ge::graphStatus InferShapeSyncBatchNormGatherStats(gert::InferShapeContext* context)
{
    // All four results contain one value for each channel. Use the shape of
    // the running mean, never the [1] shape of sample_count.
    const gert::Shape* channels = context->GetInputShape(3);
    if (channels == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 4; ++i) {
        gert::Shape* out = context->GetOutputShape(i);
        if (out == nullptr) return ge::GRAPH_FAILED;
        *out = *channels;
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(SyncBatchNormGatherStats).InferShape(InferShapeSyncBatchNormGatherStats);
} // namespace ops
