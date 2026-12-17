#ifndef MULTILABEL_MARGIN_LOSS_H
#define MULTILABEL_MARGIN_LOSS_H
#include "kernel_operator.h"
#include "basic_api/kernel_operator_cache_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "multilabel_margin_loss_tiling_data.h"
#include "multilabel_margin_loss_tiling_key.h"
namespace NsMultilabelMarginLoss {
using namespace AscendC;

template<typename T>
__aicore__ inline float MllToFloat(T a) { return static_cast<float>(a); }
template<>
__aicore__ inline float MllToFloat<bfloat16_t>(bfloat16_t a) { return ToFloat(a); }
template<typename T>
__aicore__ inline T MllFromFloat(float a) { return static_cast<T>(a); }
template<>
__aicore__ inline bfloat16_t MllFromFloat<bfloat16_t>(float a) { return ToBfloat16(a); }

template<typename T>
class MultilabelMarginLoss {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR isTarget,
                               const MultilabelMarginLossTilingData *td)
    {
        td_ = td;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        target_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(target));
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        flags_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(isTarget));
        if (td_->useUb != 0) {
            pipe_.InitBuffer(countsBuf_, static_cast<uint32_t>(td_->ubBytes));
            pipe_.InitBuffer(keysBuf_, static_cast<uint32_t>(td_->ubBytes));
            pipe_.InitBuffer(prefixBuf_, static_cast<uint32_t>(td_->ubBytes));
        }
    }
    __aicore__ inline void Process()
    {
        if (GetBlockIdx() != 0 || td_->classes <= 0) return;
        float total = 0.0f;
        float correction = 0.0f;
        for (int64_t row = 0; row < td_->batch; ++row) {
            const float loss = td_->useUb != 0 ? ProcessUb(row) : ProcessFallback(row);
            if (td_->reduction == 0) {
                y_.SetValue(row, MllFromFloat<T>(loss));
            } else {
                AddKahan(loss, total, correction);
            }
        }
        if (td_->reduction != 0) {
            const float val = td_->reduction == 1 && td_->batch > 0
                ? total / static_cast<float>(td_->batch) : total;
            y_.SetValue(0, MllFromFloat<T>(val));
        }
        // Flush scalar writes to GM before the kernel exits.
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(y_);
    }
private:
    __aicore__ inline void AddKahan(float term, float &acc, float &error)
    {
        const float y = term - error;
        const float t = acc + y;
        error = (t - acc) - y;
        acc = t;
    }
    __aicore__ inline float ReadX(int64_t index) { return MllToFloat<T>(x_.GetValue(index)); }
    __aicore__ inline int32_t ReadCount(LocalTensor<int32_t> counts, int64_t idx)
    { return counts.GetValue(idx); }
    __aicore__ inline void Swap(LocalTensor<float> keys, int64_t a, int64_t b)
    {
        const float va = keys.GetValue(a);
        keys.SetValue(a, keys.GetValue(b));
        keys.SetValue(b, va);
    }
    __aicore__ inline void SiftDown(LocalTensor<float> keys, int64_t start, int64_t n)
    {
        int64_t parent = start;
        while (2 * parent + 1 < n) {
            int64_t child = 2 * parent + 1;
            if (child + 1 < n && keys.GetValue(child) < keys.GetValue(child + 1)) ++child;
            if (!(keys.GetValue(parent) < keys.GetValue(child))) break;
            Swap(keys, parent, child);
            parent = child;
        }
    }
    __aicore__ inline void HeapSort(LocalTensor<float> keys, int64_t n)
    {
        for (int64_t i = n / 2; i > 0; --i) SiftDown(keys, i - 1, n);
        for (int64_t len = n; len > 1; --len) {
            Swap(keys, 0, len - 1);
            SiftDown(keys, 0, len - 1);
        }
    }
    __aicore__ inline float ProcessUb(int64_t row)
    {
        const int64_t c = td_->classes;
        const int64_t k = td_->targetWidth;
        auto cnt = countsBuf_.Get<int32_t>();
        auto keys = keysBuf_.Get<float>();
        auto prefix = prefixBuf_.Get<float>();
        for (int64_t j = 0; j < c; ++j) cnt.SetValue(j, 0);
        for (int64_t p = 0; p < k; ++p) {
            const int32_t label = target_.GetValue(row * k + p);
            if (label < 0) break; // first negative terminates the target list
            if (label < c) cnt.SetValue(label, cnt.GetValue(label) + 1);
        }
        int64_t m = 0;
        for (int64_t j = 0; j < c; ++j) {
            const int32_t n = cnt.GetValue(j);
            flags_.SetValue(row * c + j, n);
            if (n == 0) keys.SetValue(m++, ReadX(row * c + j));
        }
        if (m == 0) return 0.0f;
        float acc = 0.0f;
        float correction = 0.0f;
        if (c <= 64) {
            // Exact semantics: direct float32 margins in ascending target/class order.
            for (int64_t l = 0; l < c; ++l) {
                const int32_t weight = cnt.GetValue(l);
                if (weight == 0) continue;
                const float s = ReadX(row * c + l);
                for (int64_t j = 0; j < m; ++j) {
                    float diff = (keys.GetValue(j) + 1.0f) - s;
                    if (diff > 0.0f) AddKahan(diff * static_cast<float>(weight), acc, correction);
                }
            }
        } else {
            HeapSort(keys, m);
            float cumulative = 0.0f;
            for (int64_t j = 0; j < m; ++j) {
                cumulative += keys.GetValue(j);
                prefix.SetValue(j, cumulative);
            }
            for (int64_t l = 0; l < c; ++l) {
                const int32_t weight = cnt.GetValue(l);
                if (weight == 0) continue;
                const float s = ReadX(row * c + l);
                // Binary search for the first positive hinge margin.
                int64_t lo = 0, hi = m;
                while (lo < hi) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    const float v = (keys.GetValue(mid) + 1.0f) - s;
                    if (v <= 0.0f) lo = mid + 1;
                    else hi = mid;
                }
                if (lo == m) continue;
                const float suffix = prefix.GetValue(m - 1) -
                    (lo == 0 ? 0.0f : prefix.GetValue(lo - 1));
                const float contribution = suffix +
                    static_cast<float>(m - lo) * (1.0f - s);
                AddKahan(contribution * static_cast<float>(weight), acc, correction);
            }
        }
        return acc / static_cast<float>(c);
    }
    __aicore__ inline float ProcessFallback(int64_t row)
    {
        const int64_t c = td_->classes;
        const int64_t k = td_->targetWidth;
        for (int64_t j = 0; j < c; ++j) flags_.SetValue(row * c + j, 0);
        for (int64_t p = 0; p < k; ++p) {
            const int32_t label = target_.GetValue(row * k + p);
            if (label < 0) break;
            if (label < c) {
                const int64_t index = row * c + label;
                flags_.SetValue(index, flags_.GetValue(index) + 1);
            }
        }
        float acc = 0.0f, correction = 0.0f;
        for (int64_t l = 0; l < c; ++l) {
            const int32_t weight = flags_.GetValue(row * c + l);
            if (weight == 0) continue;
            const float sl = ReadX(row * c + l);
            for (int64_t j = 0; j < c; ++j) {
                if (flags_.GetValue(row * c + j) != 0) continue;
                const float margin = (ReadX(row * c + j) + 1.0f) - sl;
                if (margin > 0.0f) AddKahan(margin * static_cast<float>(weight), acc, correction);
            }
        }
        return acc / static_cast<float>(c);
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> countsBuf_, keysBuf_, prefixBuf_;
    GlobalTensor<T> x_, y_;
    GlobalTensor<int32_t> target_, flags_;
    const MultilabelMarginLossTilingData *td_ = nullptr;
};
} // namespace NsMultilabelMarginLoss
#endif
