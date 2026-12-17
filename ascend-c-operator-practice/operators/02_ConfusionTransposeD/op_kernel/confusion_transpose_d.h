/* ConfusionTransposeD correctness-first gather implementation.
 * Every output byte is read from its exact source position and then written
 * in contiguous 32-byte-aligned output tiles.
 * This is a scalar reference kernel, NOT an optimized high-score solution.
 */
#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {
using namespace AscendC;

class ConfusionTransposeD {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* td)
    {
        td_ = td;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));
        pipe_.InitBuffer(tmp_, 4096 + 32);
    }

    __aicore__ inline int64_t MapIndex(int64_t linear) const
    {
        int64_t index = 0;
        for (int64_t j = td_->logicalRank - 1; j >= 0; --j) {
            const int64_t dim = td_->logicalDims[j];
            const int64_t coordinate = linear % dim;
            linear /= dim;
            index += coordinate * td_->sourceStrides[j];
        }
        return index;
    }

    __aicore__ inline void Process()
    {
        if (td_->totalNum <= 0 || td_->elementBytes <= 0) return;
        const int64_t totalBytes = td_->totalNum * td_->elementBytes;
        const int64_t begin = static_cast<int64_t>(GetBlockIdx()) * td_->blockBytes;
        if (begin >= totalBytes) return;
        const int64_t end = (begin + td_->blockBytes < totalBytes)
            ? begin + td_->blockBytes : totalBytes;
        auto local = tmp_.Get<uint8_t>();
        for (int64_t offset = begin; offset < end;) {
            const int64_t n = (end - offset < td_->tileBytes)
                ? end - offset : td_->tileBytes;
            const int64_t numElems = n / td_->elementBytes;
            for (int64_t i = 0; i < numElems; ++i) {
                const int64_t inputElem = MapIndex(offset / td_->elementBytes + i);
                const int64_t from = inputElem * td_->elementBytes;
                const int64_t to = i * td_->elementBytes;
                for (int64_t b = 0; b < td_->elementBytes; ++b) {
                    local.SetValue(static_cast<uint32_t>(to + b),
                                   input_.GetValue(static_cast<uint64_t>(from + b)));
                }
            }
            // Scalar stores to UB must finish before the MTE3 copy.
            const int32_t eventId = static_cast<int32_t>(
                GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
            SetFlag<HardEvent::S_MTE3>(eventId);
            WaitFlag<HardEvent::S_MTE3>(eventId);
            const DataCopyExtParams params{1, static_cast<uint32_t>(n), 0, 0, 0};
            DataCopyPad(output_[offset], local, params);
            PipeBarrier<PIPE_MTE3>(); // Prevent overwriting local before writeback completes.
            offset += n;
        }
    }
private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> tmp_;
    GlobalTensor<uint8_t> input_;
    GlobalTensor<uint8_t> output_;
    const ConfusionTransposeDTilingData* td_ = nullptr;
};
} // namespace NsConfusionTransposeD
#endif
