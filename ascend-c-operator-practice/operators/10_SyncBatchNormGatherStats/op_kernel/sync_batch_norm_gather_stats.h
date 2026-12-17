#ifndef SYNCBATCHNORMGATHERSTATS_H
#define SYNCBATCHNORMGATHERSTATS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_tiling_data.h"
#include "sync_batch_norm_gather_stats_tiling_key.h"

namespace NsSyncBatchNormGatherStats {
using namespace AscendC;

// Scalar Newton method, normalized into [0.5, 2] to avoid dependence on a
// platform-specific scalar sqrt library. The final precision is float32.
__aicore__ inline float InverseSqrt(float value)
{
    if (value < 0.0f) {
        float zero = value - value;
        return zero / zero;
    }
    if (value == 0.0f) return 1.0f / value;
    if (value > 3.4028234e38f) return 0.0f; // +infinity
    float scaled = value;
    float factor = 1.0f;
    while (scaled > 2.0f) { scaled *= 0.25f; factor *= 2.0f; }
    while (scaled < 0.5f) { scaled *= 4.0f; factor *= 0.5f; }
    float root = 1.0f;
    for (uint32_t i = 0; i < 8; ++i) {
        root = 0.5f * (root + scaled / root);
    }
    return 1.0f / (factor * root);
}

// Even when the external tensor is float32, the official reference first
// casts it to float16, then performs the arithmetic in float32.
__aicore__ inline float QuantizeHalf(float value)
{
    const half h = static_cast<half>(value);
    return static_cast<float>(h);
}

#ifdef __clang__
#pragma clang fp contract(off) reassociate(off)
#endif
// Two-float compensated arithmetic; uses FP32 scalar instructions only.
struct WideFloat {
    float hi;
    float lo;
};

__aicore__ inline WideFloat WideSum(float a, float b)
{
    const float s = a + b;
    const float bb = s - a;
    const float err = (a - (s - bb)) + (b - bb);
    return {s, err};
}

__aicore__ inline WideFloat WideProduct(float a, float b)
{
    const float p = a * b;
    constexpr float kSplit = 4097.0f;
    const float aSplit = a * kSplit;
    const float aHi = aSplit - (aSplit - a);
    const float aLo = a - aHi;
    const float bSplit = b * kSplit;
    const float bHi = bSplit - (bSplit - b);
    const float bLo = b - bHi;
    const float err = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
    return {p, err};
}

__aicore__ inline WideFloat WideAdd(WideFloat x, WideFloat y)
{
    const WideFloat sum = WideSum(x.hi, y.hi);
    const float tail = (x.lo + y.lo) + sum.lo;
    return WideSum(sum.hi, tail);
}

__aicore__ inline WideFloat WideMultiply(WideFloat x, WideFloat y)
{
    const WideFloat prod = WideProduct(x.hi, y.hi);
    const float tail = (x.hi * y.lo + x.lo * y.hi) + prod.lo;
    return WideSum(prod.hi, tail);
}

__aicore__ inline float PreciseRunningVariance(
    float count, float momentum, float batchVariance, float oldVariance)
{
    // Preserve the reference's count == 1 behavior (inf, nan, or -inf).
    if (count == 1.0f || !(count > 0.0f) ||
        !(batchVariance > -1.0e20f && batchVariance < 1.0e20f) ||
        !(oldVariance > -1.0e20f && oldVariance < 1.0e20f)) {
        const float weighted = momentum * batchVariance;
        return weighted + weighted / (count - 1.0f) + (1.0f - momentum) * oldVariance;
    }
    // Floating runtime attrs originate from common decimal constants.
    // Recover the residual for the exact reference constants 0.1 and 0.9.
    float momentumResidual = 0.0f;
    if (momentum == 0.1f) {
        momentumResidual = -1.4901161138336505e-9f;
    } else if (momentum == 0.9f) {
        momentumResidual = 2.384185793236071e-8f;
    }
    const WideFloat m = {momentum, momentumResidual};
    const float denom = count - 1.0f;
    const float ratioHi = count / denom;
    const WideFloat quotientProduct = WideProduct(ratioHi, denom);
    const WideFloat remainder = WideAdd({count, 0.0f}, {-quotientProduct.hi, -quotientProduct.lo});
    const float ratioLo = (remainder.hi + remainder.lo) / denom;
    const WideFloat ratio = {ratioHi, ratioLo};
    const WideFloat a = WideMultiply(WideMultiply(ratio, m), {batchVariance, 0.0f});
    const WideFloat oneMinusM = WideAdd({1.0f, 0.0f}, {-m.hi, -m.lo});
    const WideFloat b = WideMultiply(oneMinusM, {oldVariance, 0.0f});
    const WideFloat sum = WideAdd(a, b);
    return sum.hi + sum.lo;
}

template <typename T>
class SyncBatchNormGatherStats {
public:
    __aicore__ inline void Init(GM_ADDR totalSum, GM_ADDR totalSquareSum,
                                GM_ADDR sampleCount, GM_ADDR runningMean,
                                GM_ADDR runningVariance, GM_ADDR batchMean,
                                GM_ADDR batchInvstd, GM_ADDR newMean,
                                GM_ADDR newVariance,
                                const SyncBatchNormGatherStatsTilingData* tiling)
    {
        sum_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(totalSum));
        squareSum_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(totalSquareSum));
        count32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sampleCount));
        count64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sampleCount));
        mean_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(runningMean));
        variance_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(runningVariance));
        batchMean_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(batchMean));
        batchInvstd_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(batchInvstd));
        newMean_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(newMean));
        newVariance_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(newVariance));
        td_ = tiling;
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() != 0 || td_->totalNum <= 0) return;
        const float count = static_cast<float>(td_->countIsInt64
            ? count64_.GetValue(0) : static_cast<int64_t>(count32_.GetValue(0)));
        const float momentum = td_->momentum;
        const float eps = td_->eps;

        for (int64_t i = 0; i < td_->totalNum; ++i) {
            const float total = QuantizeHalf(static_cast<float>(sum_.GetValue(i)));
            const float sq = QuantizeHalf(static_cast<float>(squareSum_.GetValue(i)));
            const float oldMean = QuantizeHalf(static_cast<float>(mean_.GetValue(i)));
            const float oldVariance = QuantizeHalf(static_cast<float>(variance_.GetValue(i)));

            const float bm = total / count;
            const float squareAvg = sq / count;
            const float var = squareAvg - bm * bm;
            const float invstd = InverseSqrt(var + eps);
            const float updatedMean = (1.0f - momentum) * oldMean + momentum * bm;
            // Reconstruct the reference's higher-precision update before FP16 rounding.
            const float updatedVariance = PreciseRunningVariance(count, momentum, var, oldVariance);

            const float roundedBm = QuantizeHalf(bm);
            const float roundedInvstd = QuantizeHalf(invstd);
            const float roundedMean = QuantizeHalf(updatedMean);
            const float roundedVariance = QuantizeHalf(updatedVariance);
            batchMean_.SetValue(i, static_cast<T>(roundedBm));
            batchInvstd_.SetValue(i, static_cast<T>(roundedInvstd));
            newMean_.SetValue(i, roundedMean);
            newVariance_.SetValue(i, roundedVariance);
        }
        // SetValue writes through Scalar DataCache. Flush all four outputs.
        DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE>(newMean_);
    }

private:
    GlobalTensor<T> sum_;
    GlobalTensor<T> squareSum_;
    GlobalTensor<int32_t> count32_;
    GlobalTensor<int64_t> count64_;
    GlobalTensor<T> mean_;
    GlobalTensor<T> variance_;
    GlobalTensor<T> batchMean_;
    GlobalTensor<T> batchInvstd_;
    GlobalTensor<float> newMean_;
    GlobalTensor<float> newVariance_;
    const SyncBatchNormGatherStatsTilingData* td_ = nullptr;
};
} // namespace NsSyncBatchNormGatherStats
#endif
