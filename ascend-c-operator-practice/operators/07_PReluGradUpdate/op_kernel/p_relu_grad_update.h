#ifndef PRELU_GRAD_UPDATE_KERNEL_H
#define PRELU_GRAD_UPDATE_KERNEL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "p_relu_grad_update_tiling_data.h"
#include "p_relu_grad_update_tiling_key.h"

namespace NsPReluGradUpdate {
using namespace AscendC;

// Scalar conversions: perform the mathematical operations in fp32, just like
// the template's reference.py, then round only when storing the outputs.
template <typename T>
__aicore__ inline float ToFloatValue(T v) { return static_cast<float>(v); }
template <>
__aicore__ inline float ToFloatValue<bfloat16_t>(bfloat16_t v)
{
    return AscendC::ToFloat(v);
}
template <typename T>
__aicore__ inline T FromFloatValue(float v) { return static_cast<T>(v); }
template <>
__aicore__ inline bfloat16_t FromFloatValue<bfloat16_t>(float v)
{
    return AscendC::ToBfloat16(v);
}

template <typename T>
class PReluGradUpdate {
public:
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR features, GM_ADDR weights,
                                GM_ADDR dx, GM_ADDR update,
                                const PReluGradUpdateTilingData *td)
    {
        td_ = td;
        grads_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grads));
        features_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(features));
        weights_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
        dx_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dx));
        update_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(update));
    }

    __aicore__ inline void Process()
    {
        if (!td_ || td_->totalNum <= 0 || td_->channelStride <= 0 || td_->channels <= 0) return;
        for (int64_t i = 0; i < td_->totalNum; ++i) {
            const int64_t channel = (i / td_->channelStride) % td_->channels;
            const float grad = ToFloatValue<T>(grads_.GetValue(i));
            const float feature = ToFloatValue<T>(features_.GetValue(i));
            const float weight = ToFloatValue<T>(weights_.GetValue(channel));
            const float dxValue = feature > 0.0f ? grad : (weight * grad);
            const float updateValue = feature > 0.0f ? 0.0f : (feature * grad);
            dx_.SetValue(i, FromFloatValue<T>(dxValue));
            update_.SetValue(i, FromFloatValue<T>(updateValue));
        }
        // Scalar GM SetValue updates the DataCache; publish writes to GM.
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(dx_);
    }
private:
    GlobalTensor<T> grads_;
    GlobalTensor<T> features_;
    GlobalTensor<T> weights_;
    GlobalTensor<T> dx_;
    GlobalTensor<T> update_;
    const PReluGradUpdateTilingData *td_ = nullptr;
};
}  // namespace NsPReluGradUpdate
#endif
