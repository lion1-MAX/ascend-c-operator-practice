#ifndef QUANT_UPDATE_SCATTER_KERNEL_H
#define QUANT_UPDATE_SCATTER_KERNEL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quant_update_scatter_tiling_data.h"
#include "quant_update_scatter_tiling_key.h"

namespace NsQuantUpdateScatter {
using namespace AscendC;
template <typename T>
__aicore__ inline float AsFloat(T x) { return static_cast<float>(x); }
template <>
__aicore__ inline float AsFloat<bfloat16_t>(bfloat16_t x) { return AscendC::ToFloat(x); }

template <typename UpdateT>
class QuantUpdateScatter {
public:
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
        GM_ADDR scales, GM_ADDR zeros, GM_ADDR output, const QuantUpdateScatterTilingData *td)
    {
        td_ = td;
        var_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(var));
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(output));
        idx32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indices));
        idx64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indices));
        updates_.SetGlobalBuffer(reinterpret_cast<__gm__ UpdateT *>(updates));
        scales32_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scales));
        scalesBF_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scales));
        if (td_->hasZero) {
            zeros32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(zeros));
            zerosBF_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(zeros));
        }
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() != 0 || !td_ || td_->varNum <= 0) return;
        // Output initially equals var (including all untouched rows).
        for (int64_t i = 0; i < td_->varNum; ++i) out_.SetValue(i, var_.GetValue(i));
        for (int64_t p = 0; p < td_->updateBatch; ++p) {
            const int64_t row0 = td_->indexIs64 ? idx64_.GetValue(p) : idx32_.GetValue(p);
            if (row0 < 0 || row0 + td_->updateRows > td_->varRows) continue;
            for (int64_t o = 0; o < td_->outer; ++o) {
                for (int64_t k = 0; k < td_->updateRows; ++k) {
                    const int64_t src = ((p*td_->outer + o)*td_->updateRows + k)*td_->width;
                    const int64_t dst = ((p*td_->outer + o)*td_->varRows + row0 + k)*td_->width;
                    for (int64_t w=0; w < td_->width; ++w) {
                        const float u = AsFloat<UpdateT>(updates_.GetValue(src+w));
                        const float sc = td_->scaleIsBF16 ?
                            AsFloat<bfloat16_t>(scalesBF_.GetValue(w)) : scales32_.GetValue(w);
                        const float z = !td_->hasZero ? 0.0f :
                            (td_->zeroIsBF16 ? AsFloat<bfloat16_t>(zerosBF_.GetValue(w)) :
                             static_cast<float>(zeros32_.GetValue(w)));
                        const float val = td_->reciprocalScale ? (u * sc + z) : (u / sc + z);
                        float clipped = val;
                        if (clipped > 127.0f) clipped = 127.0f;
                        if (clipped < -128.0f) clipped = -128.0f;
                        const int32_t rounded = AscendC::ScalarCast<float, int32_t,
                            AscendC::RoundMode::CAST_RINT>(clipped);
                        out_.SetValue(dst+w, static_cast<int8_t>(rounded));
                    }
                }
            }
        }
        // SetValue updates per-core DataCache, not GM immediately.
        AscendC::DataCacheCleanAndInvalid<int8_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(out_);
    }
private:
    GlobalTensor<int8_t> var_;
    GlobalTensor<int8_t> out_;
    GlobalTensor<int32_t> idx32_;
    GlobalTensor<int64_t> idx64_;
    GlobalTensor<UpdateT> updates_;
    GlobalTensor<float> scales32_;
    GlobalTensor<bfloat16_t> scalesBF_;
    GlobalTensor<int32_t> zeros32_;
    GlobalTensor<bfloat16_t> zerosBF_;
    const QuantUpdateScatterTilingData *td_ = nullptr;
};
} // namespace NsQuantUpdateScatter
#endif
