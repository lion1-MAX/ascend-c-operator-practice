#include "p_relu_grad_update.h"

template <uint32_t schMode>
__global__ __aicore__ void p_relu_grad_update(GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
    GM_ADDR dx, GM_ADDR update, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PReluGradUpdateTilingData);
    GET_TILING_DATA_WITH_STRUCT(PReluGradUpdateTilingData, td, tiling);
    if constexpr (schMode == 0) {
        if (td.dtypeFlag == 2) {
            NsPReluGradUpdate::PReluGradUpdate<bfloat16_t> op;
            op.Init(grads, features, weights, dx, update, &td);
            op.Process();
        } else {
            NsPReluGradUpdate::PReluGradUpdate<half> op;
            op.Init(grads, features, weights, dx, update, &td);
            op.Process();
        }
    } else if constexpr (schMode == 1) {
        NsPReluGradUpdate::PReluGradUpdate<float> op;
        op.Init(grads, features, weights, dx, update, &td);
        op.Process();
    }
}
