/* PadV3Grad Ascend C kernel entry, mapped from the official template keys. */
#include "pad_v3_grad.h"
template <uint32_t schMode>
__global__ __aicore__ void pad_v3_grad(GM_ADDR x, GM_ADDR paddings,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PadV3GradTilingData);
    GET_TILING_DATA_WITH_STRUCT(PadV3GradTilingData, td, tiling);
    if constexpr (schMode == PADV3GRAD_TPL_SCH_MODE_0) {
        NsPadV3Grad::PadV3Grad<half> op;
        op.Init(x, paddings, y, &td);
        op.Process();
    }
    if constexpr (schMode == PADV3GRAD_TPL_SCH_MODE_1) {
        NsPadV3Grad::PadV3Grad<float> op;
        op.Init(x, paddings, y, &td);
        op.Process();
    }
}
