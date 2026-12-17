#include "quant_update_scatter.h"
template <uint32_t schMode>
__global__ __aicore__ void quant_update_scatter(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR quant_scales,
    GM_ADDR quant_zero_points, GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantUpdateScatterTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantUpdateScatterTilingData, td, tiling);
    if constexpr (schMode == QUANTUPDATESCATTER_TPL_SCH_MODE_0) {
        NsQuantUpdateScatter::QuantUpdateScatter<half> op;
        op.Init(var, indices, updates, quant_scales, quant_zero_points, var_out, &td);
        op.Process();
    } else if constexpr (schMode == QUANTUPDATESCATTER_TPL_SCH_MODE_1) {
        NsQuantUpdateScatter::QuantUpdateScatter<bfloat16_t> op;
        op.Init(var, indices, updates, quant_scales, quant_zero_points, var_out, &td);
        op.Process();
    }
}
