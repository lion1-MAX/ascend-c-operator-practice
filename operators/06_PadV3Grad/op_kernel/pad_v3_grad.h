/* Output-centric gradient gather: exact reflect/edge/symmetric/circular/constant index map.
 * One core, one writer per output address; no GM read-modify-write races.
 */
#ifndef PADV3GRAD_H
#define PADV3GRAD_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pad_v3_grad_tiling_data.h"
#include "pad_v3_grad_tiling_key.h"
namespace NsPadV3Grad {
using namespace AscendC;

template <typename T> class PadV3Grad {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y,
                                const PadV3GradTilingData *td)
    {
        td_ = td;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x), td->xNum);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y), td->outputNum);
        pad32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(paddings));
        pad64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(paddings));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() != 0) return;
        const uint32_t rank = td_->rank;
        int64_t front[PAD_V3_MAX_RANK] = {};
        int64_t back[PAD_V3_MAX_RANK] = {};
        for (uint32_t d = 0; d < rank; ++d) {
            const int64_t fi = td_->contiguous ? 2 * d : d;
            const int64_t bi = td_->contiguous ? 2 * d + 1 : d + rank;
            front[d] = td_->padIs64 ? pad64_.GetValue(fi) : pad32_.GetValue(fi);
            back[d] = td_->padIs64 ? pad64_.GetValue(bi) : pad32_.GetValue(bi);
            // Guard the actual device-side pad values against the inferred output shape.
            if (td_->xDims[d] - front[d] - back[d] != td_->yDims[d]) return;
        }
        int64_t outCoords[PAD_V3_MAX_RANK] = {};
        int64_t xCoords[PAD_V3_MAX_RANK] = {};
        for (int64_t outIndex = 0; outIndex < td_->outputNum; ++outIndex) {
            int64_t temp = outIndex;
            bool any = true;
            for (int64_t d = static_cast<int64_t>(rank) - 1; d >= 0; --d) {
                outCoords[d] = temp % td_->yDims[d];
                temp /= td_->yDims[d];
                xCoords[d] = NextMatch(0, outCoords[d], td_->xDims[d],
                                       td_->yDims[d], front[d], td_->mode);
                if (xCoords[d] < 0) any = false;
            }
            float sum = 0.0f;
            while (any) {
                int64_t inOffset = 0;
                for (uint32_t d = 0; d < rank; ++d) {
                    inOffset += xCoords[d] * td_->xStrides[d];
                }
                sum += static_cast<float>(x_.GetValue(inOffset));
                int64_t dim;
                for (dim = static_cast<int64_t>(rank) - 1; dim >= 0; --dim) {
                    const int64_t candidate = NextMatch(xCoords[dim] + 1, outCoords[dim],
                        td_->xDims[dim], td_->yDims[dim], front[dim], td_->mode);
                    if (candidate >= 0) {
                        xCoords[dim] = candidate;
                        for (uint32_t j = static_cast<uint32_t>(dim) + 1; j < rank; ++j) {
                            xCoords[j] = NextMatch(0, outCoords[j], td_->xDims[j],
                                td_->yDims[j], front[j], td_->mode);
                        }
                        break;
                    }
                }
                if (dim < 0) any = false;
            }
            y_.SetValue(outIndex, static_cast<T>(sum));
        }
    }

private:
    __aicore__ inline int64_t PosMod(int64_t a, int64_t b) const
    {
        const int64_t r = a % b;
        return r < 0 ? r + b : r;
    }
    __aicore__ inline int64_t FirstInClass(int64_t from, int64_t remainder,
                                           int64_t period) const
    {
        return from + PosMod(PosMod(remainder, period) - PosMod(from, period), period);
    }
    __aicore__ inline int64_t NextMatch(int64_t from, int64_t coord,
        int64_t xDim, int64_t n, int64_t front, uint32_t mode) const
    {
        if (from >= xDim) return -1;
        if (n == 1 && mode != 4) return from;
        if (mode == 4) {
            const int64_t p = front + coord;
            return p >= from && p < xDim ? p : -1;
        }
        if (mode == 1) {
            if (coord == 0) {
                return from <= front && from < xDim ? from : -1;
            }
            if (coord == n - 1) {
                int64_t candidate = front + n - 1;
                if (candidate < from) candidate = from;
                return candidate < xDim ? candidate : -1;
            }
            const int64_t p = front + coord;
            return p >= from && p < xDim ? p : -1;
        }
        const int64_t period = mode == 0 ? 2 * (n - 1) :
                               mode == 2 ? 2 * n : n;
        const int64_t a = FirstInClass(from, front + coord, period);
        int64_t best = a;
        if (mode != 3) {
            const int64_t mirrorResidue = (mode == 0 ? period - coord : period - 1 - coord);
            const int64_t b = FirstInClass(from, front + mirrorResidue, period);
            if (b < best) best = b;
        }
        return best < xDim ? best : -1;
    }
    GlobalTensor<T> x_;
    GlobalTensor<T> y_;
    GlobalTensor<int32_t> pad32_;
    GlobalTensor<int64_t> pad64_;
    const PadV3GradTilingData *td_ = nullptr;
};
} // namespace NsPadV3Grad
#endif
