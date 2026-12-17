#include "strided_slice_grad.h"

namespace NsStridedSliceGrad {
template<typename T>
__aicore__ inline void Launch(GM_ADDR shape, GM_ADDR begin, GM_ADDR end,
    GM_ADDR strides, GM_ADDR dy, GM_ADDR y, const StridedSliceGradTilingData* td) {
    StridedSliceGrad<T> op;
    op.Init(shape, begin, end, strides, dy, y, td);
    op.Process();
}
} // namespace NsStridedSliceGrad

// Keep the CANNJudge template-key entry and the original tiling keys.
template <uint32_t schMode>
__global__ __aicore__ void strided_slice_grad(GM_ADDR shape, GM_ADDR begin,
    GM_ADDR end, GM_ADDR strides, GM_ADDR dy, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(StridedSliceGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(StridedSliceGradTilingData, td, tiling);
    if constexpr (schMode == STRIDEDSLICEGRAD_TPL_SCH_MODE_0) {
        if (td.dtypeFlag == 2) {
            NsStridedSliceGrad::Launch<bfloat16_t>(shape,begin,end,strides,dy,y,&td);
        } else {
            NsStridedSliceGrad::Launch<half>(shape,begin,end,strides,dy,y,&td);
        }
    } else {
        NsStridedSliceGrad::Launch<float>(shape,begin,end,strides,dy,y,&td);
    }
}
