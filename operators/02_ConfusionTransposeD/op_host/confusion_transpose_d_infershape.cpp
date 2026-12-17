/* ConfusionTransposeD output shape inference. */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include <cstdint>
#include <vector>
#include <limits>

namespace ops {
namespace {
constexpr int64_t kMaxRank = 16;

bool ResolveShape(const gert::Shape& in, const gert::TypedContinuousVector<int64_t>* target,
                  std::vector<int64_t>& result)
{
    if (target == nullptr || target->GetSize() > kMaxRank) return false;
    int64_t total = 1;
    for (size_t i = 0; i < in.GetDimNum(); ++i) {
        const auto dim = in.GetDim(i);
        if (dim < 0 || (dim != 0 && total > INT64_MAX / dim)) return false;
        total *= dim;
    }
    result.resize(target->GetSize());
    for (size_t k = 0; k < result.size(); ++k) result[k] = target->GetData()[k];
    int32_t unknown = -1;
    int64_t known = 1;
    for (size_t i = 0; i < result.size(); ++i) {
        const int64_t dim = result[i];
        if (dim == -1) {
            if (unknown != -1) return false;
            unknown = static_cast<int32_t>(i);
        } else {
            if (dim < 0 || (dim != 0 && known > INT64_MAX / dim)) return false;
            known *= dim;
        }
    }
    if (unknown >= 0) {
        if (known == 0 || total % known != 0) return false;
        result[unknown] = total / known;
    } else if (known != total) return false;
    return true;
}
}

static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    if (input == nullptr || output == nullptr || attrs == nullptr) return ge::GRAPH_FAILED;
    const auto* perm = attrs->GetListInt(0);
    const auto* target = attrs->GetListInt(1);
    const auto* transposeFirst = attrs->GetBool(2);
    if (perm == nullptr || target == nullptr || transposeFirst == nullptr) return ge::GRAPH_FAILED;

    std::vector<int64_t> reshaped;
    if (!ResolveShape(*input, target, reshaped)) return ge::GRAPH_FAILED;
    const size_t p = perm->GetSize();
    const size_t beforeRank = *transposeFirst ? input->GetDimNum() : reshaped.size();
    if (p != beforeRank || p > static_cast<size_t>(kMaxRank)) return ge::GRAPH_FAILED;

    std::vector<int64_t> order(p);
    std::vector<uint8_t> seen(p, 0);
    for (size_t i = 0; i < p; ++i) {
        int64_t a = perm->GetData()[i];
        if (a < 0) a += static_cast<int64_t>(p);
        if (a < 0 || a >= static_cast<int64_t>(p) || seen[a]) return ge::GRAPH_FAILED;
        seen[a] = 1;
        order[i] = a;
    }
    if (!*transposeFirst) {
        std::vector<int64_t> transposed(p);
        for (size_t i = 0; i < p; ++i) transposed[i] = reshaped[order[i]];
        reshaped.swap(transposed);
    }
    output->SetDimNum(reshaped.size());
    for (size_t i = 0; i < reshaped.size(); ++i) output->SetDim(i, reshaped[i]);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);
}  // namespace ops
