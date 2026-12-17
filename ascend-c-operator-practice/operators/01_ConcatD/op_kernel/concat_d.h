/*
 * ConcatD AI Vector kernel.
 * Copy raw bytes instead of performing numeric conversions. Therefore the
 * same kernel preserves FP16, BF16, FP32 and signed/unsigned integer bits.
 */
#ifndef CONCATD_H
#define CONCATD_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "concat_d_tiling_data.h"
#include "concat_d_tiling_key.h"

namespace NsConcatD {
using namespace AscendC;

class ConcatD {
public:
    __aicore__ inline void Init(GM_ADDR inputValues, GM_ADDR outputData, const ConcatDTilingData *td)
    {
        inputValues_ = inputValues;
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(outputData));
        td_ = td;
        pipe_.InitBuffer(queue_, 1, static_cast<uint32_t>(td_->tileBytes + 32));
    }

    __aicore__ inline void Process()
    {
        if (td_->rowBytes == 0 || td_->totalBytes == 0) return;
        const int64_t begin = static_cast<int64_t>(GetBlockIdx()) * td_->bytesPerCore;
        const int64_t end = begin + td_->bytesPerCore < td_->totalBytes
            ? begin + td_->bytesPerCore : td_->totalBytes;
        ListTensorDesc list(reinterpret_cast<__gm__ void *>(inputValues_));
        int64_t pos = begin;
        while (pos < end) {
            const int64_t row = pos / td_->rowBytes;
            const int64_t col = pos % td_->rowBytes;
            int64_t prefix = 0;
            int64_t inputIndex = 0;
            for (; inputIndex < td_->inputCount; ++inputIndex) {
                if (col < prefix + td_->segmentBytes[inputIndex]) break;
                prefix += td_->segmentBytes[inputIndex];
            }
            if (inputIndex >= td_->inputCount) return;
            const int64_t segmentSize = td_->segmentBytes[inputIndex];
            const int64_t sourceOffset = row * segmentSize + col - prefix;
            int64_t length = segmentSize - (col - prefix);
            if (length > end - pos) length = end - pos;
            GM_ADDR inputPtr = reinterpret_cast<GM_ADDR>(
                list.GetDataPtr<__gm__ uint8_t>(static_cast<uint32_t>(inputIndex)));
            GlobalTensor<uint8_t> input;
            input.SetGlobalBuffer(inputPtr);
            int64_t copied = 0;
            while (copied < length) {
                const int64_t n = length - copied < td_->tileBytes ? length - copied : td_->tileBytes;
                auto local = queue_.AllocTensor<uint8_t>();
                const DataCopyExtParams params{1, static_cast<uint32_t>(n), 0, 0, 0};
                DataCopyPadExtParams<uint8_t> pad{};
                pad.isPad = false;
                pad.leftPadding = 0;
                pad.rightPadding = 0;
                DataCopyPad(local, input[sourceOffset + copied], params, pad);
                queue_.EnQue(local);
                auto ready = queue_.DeQue<uint8_t>();
                DataCopyPad(output_[pos + copied], ready, params);
                AscendC::PipeBarrier<PIPE_MTE3>();  // Ensure ordered GM writes within one 32-byte block.
                queue_.FreeTensor(ready);
                copied += n;
            }
            pos += length;
        }
    }

private:
    TPipe pipe_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> queue_;
    GlobalTensor<uint8_t> output_;
    GM_ADDR inputValues_ = nullptr;
    const ConcatDTilingData *td_ = nullptr;
};
} // namespace NsConcatD
#endif
