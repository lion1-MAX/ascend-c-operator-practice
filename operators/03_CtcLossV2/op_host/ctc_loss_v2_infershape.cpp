// CTCLossV2 v3: read host-accessible length values only.
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include <cstddef>
#include <cstdint>

namespace ops {
static ge::graphStatus InferShapeCtcLossV2(gert::InferShapeContext *ctx)
{
    const gert::Shape *lp = ctx->GetInputShape(0);
    const gert::Shape *targets = ctx->GetInputShape(1);
    gert::Shape *loss = ctx->GetOutputShape(0);
    gert::Shape *alpha = ctx->GetOutputShape(1);
    if (lp == nullptr || targets == nullptr || loss == nullptr || alpha == nullptr || lp->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t T = lp->GetDim(0);
    const int64_t N = lp->GetDim(1);
    if (targets->GetDimNum() != 1 && targets->GetDimNum() != 2) return ge::GRAPH_FAILED;
    const int64_t S = targets->GetDimNum() == 2 ? targets->GetDim(1) : targets->GetDim(0);
    if (T < 0 || N <= 0 || S < 0) return ge::GRAPH_FAILED;
    if (targets->GetDimNum() == 2 && targets->GetDim(0) != N) return ge::GRAPH_FAILED;

    int64_t maxLen = S;  // Safe fallback if values are not host-readable.
    const gert::Tensor *lens = ctx->GetInputTensor(3);
    if (lens != nullptr &&
        (lens->GetPlacement() == gert::TensorPlacement::kOnHost ||
         lens->GetPlacement() == gert::TensorPlacement::kFollowing) &&
        N <= static_cast<int64_t>(static_cast<size_t>(-1) / sizeof(int64_t))) {
        const size_t n = static_cast<size_t>(N);
        if (lens->GetDataType() == ge::DT_INT32 && lens->GetSize() >= n * sizeof(int32_t)) {
            const int32_t *v = lens->GetData<int32_t>();
            if (v != nullptr) {
                maxLen = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (v[i] < 0 || (targets->GetDimNum() == 2 && v[i] > S)) return ge::GRAPH_FAILED;
                    if (v[i] > maxLen) maxLen = v[i];
                }
            }
        } else if (lens->GetDataType() == ge::DT_INT64 && lens->GetSize() >= n * sizeof(int64_t)) {
            const int64_t *v = lens->GetData<int64_t>();
            if (v != nullptr) {
                maxLen = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (v[i] < 0 || (targets->GetDimNum() == 2 && v[i] > S)) return ge::GRAPH_FAILED;
                    if (v[i] > maxLen) maxLen = v[i];
                }
            }
        }
    }
    *loss = gert::Shape({N});
    *alpha = gert::Shape({N, T, 2 * maxLen + 1});
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(CtcLossV2).InferShape(InferShapeCtcLossV2).InputsDataDependency({3});
}  // namespace ops
