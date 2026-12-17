#include "layer_norm_v3.h"

template<typename X, typename G, typename B>
__aicore__ inline void RunTyped(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR rstd, const LayerNormV3TilingData &td)
{
    NsLayerNormV3::LayerNormV3<X, G, B> op;
    op.Init(x, gamma, beta, y, mean, rstd, &td);
    op.Process();
}

template<typename X, typename G>
__aicore__ inline void SelectBeta(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR rstd, const LayerNormV3TilingData &td)
{
    if (td.betaDtypeCode == 0) {
        RunTyped<X, G, float>(x, gamma, beta, y, mean, rstd, td);
    } else if (td.betaDtypeCode == 1) {
        RunTyped<X, G, half>(x, gamma, beta, y, mean, rstd, td);
    } else {
        RunTyped<X, G, bfloat16_t>(x, gamma, beta, y, mean, rstd, td);
    }
}

template<typename X>
__aicore__ inline void SelectGamma(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR rstd, const LayerNormV3TilingData &td)
{
    if (td.gammaDtypeCode == 0) {
        SelectBeta<X, float>(x, gamma, beta, y, mean, rstd, td);
    } else if (td.gammaDtypeCode == 1) {
        SelectBeta<X, half>(x, gamma, beta, y, mean, rstd, td);
    } else {
        SelectBeta<X, bfloat16_t>(x, gamma, beta, y, mean, rstd, td);
    }
}

template<uint32_t schMode>
__global__ __aicore__ void layer_norm_v3(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mean, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LayerNormV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(LayerNormV3TilingData, td, tiling);
    if constexpr (schMode == 0) {
        if (td.dtypeCode == 2) {
            SelectGamma<bfloat16_t>(x, gamma, beta, y, mean, rstd, td);
        } else {
            SelectGamma<half>(x, gamma, beta, y, mean, rstd, td);
        }
    } else {
        SelectGamma<float>(x, gamma, beta, y, mean, rstd, td);
    }
}
