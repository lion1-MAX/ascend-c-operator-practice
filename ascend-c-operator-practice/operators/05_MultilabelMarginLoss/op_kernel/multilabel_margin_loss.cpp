#include "multilabel_margin_loss.h"
template <uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss(GM_ADDR x, GM_ADDR target,
    GM_ADDR y, GM_ADDR is_target, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, td, tiling);
    if constexpr (schMode == MULTILABELMARGINLOSS_TPL_SCH_MODE_1) {
        NsMultilabelMarginLoss::MultilabelMarginLoss<float> op;
        op.Init(x, target, y, is_target, &td);
        op.Process();
    } else {
        if (td.dtype == 2) {
            NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t> op;
            op.Init(x, target, y, is_target, &td);
            op.Process();
        } else {
            NsMultilabelMarginLoss::MultilabelMarginLoss<half> op;
            op.Init(x, target, y, is_target, &td);
            op.Process();
        }
    }
}
