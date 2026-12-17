#ifndef STRIDEDSLICEGRAD_H
#define STRIDEDSLICEGRAD_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "strided_slice_grad_tiling_data.h"
#include "strided_slice_grad_tiling_key.h"

namespace NsStridedSliceGrad {
using namespace AscendC;

template<typename T>
class StridedSliceGrad {
public:
    __aicore__ inline void Init(GM_ADDR shape, GM_ADDR begin, GM_ADDR end,
                                GM_ADDR strides, GM_ADDR dy, GM_ADDR y,
                                const StridedSliceGradTilingData *td) {
        td_ = td;
        shape32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(shape));
        shape64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(shape));
        begin32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(begin));
        begin64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(begin));
        end32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(end));
        end64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(end));
        stride32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(strides));
        stride64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(strides));
        dy_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dy));
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
    }

    __aicore__ inline void Process() {
        constexpr int64_t MAX_RANK = 16;
        const int64_t rank = td_->rank;
        const int64_t count = td_->specCount;
        if (rank < 0 || rank > MAX_RANK || count < 0 || count > MAX_RANK) return;
        int64_t dim[MAX_RANK] = {};
        int64_t start[MAX_RANK] = {};
        int64_t stop[MAX_RANK] = {};
        int64_t step[MAX_RANK] = {};
        int64_t dyAxis[MAX_RANK] = {};
        int64_t dyLen[MAX_RANK] = {};
        int64_t dyStride[MAX_RANK] = {};
        int64_t yStride[MAX_RANK] = {};
        uint8_t shrink[MAX_RANK] = {};
        int64_t total = 1;
        for (int64_t d = 0; d < rank; ++d) {
            dim[d] = static_cast<int64_t>(ReadShape(d));
            if (dim[d] < 0) return;
            total *= dim[d];
        }
        if (total != td_->totalNum || total <= 0) return;
        if (td_->elementsPerCore <= 0) return;
        const int64_t blockBegin = static_cast<int64_t>(GetBlockIdx()) * td_->elementsPerCore;
        if (blockBegin >= total) return;
        const int64_t blockEnd = td_->elementsPerCore < total - blockBegin
            ? blockBegin + td_->elementsPerCore : total;

        int64_t consumed = 0;
        int64_t ellipses = 0;
        for (int64_t i = 0; i < count; ++i) {
            if (Bit(td_->ellipsisMask, i)) { ++ellipses; continue; }
            if (Bit(td_->newAxisMask, i)) continue;
            ++consumed;
        }
        if (ellipses > 1 || consumed > rank) return;
        const int64_t ellipsisSpan = rank - consumed;
        int64_t axis = 0;
        int64_t da = 0;
        bool explicitEllipsis = false;
        for (int64_t s = 0; s < count; ++s) {
            if (Bit(td_->ellipsisMask, s)) {
                explicitEllipsis = true;
                for (int64_t k = 0; k < ellipsisSpan; ++k) {
                    if (!FullAxis(axis, da, dim, start, stop, step, dyAxis, dyLen, shrink)) return;
                }
                continue;
            }
            if (Bit(td_->newAxisMask, s)) {
                if (da >= MAX_RANK) return;
                dyLen[da++] = 1;
                continue;
            }
            if (axis >= rank) return;
            int64_t st = static_cast<int64_t>(ReadStride(s));
            if (Bit(td_->shrinkAxisMask, s)) {
                int64_t b = static_cast<int64_t>(ReadBegin(s));
                if (b < 0) b += dim[axis];
                start[axis] = b;
                stop[axis] = b + 1;
                step[axis] = 1;
                dyAxis[axis] = -1;
                shrink[axis] = 1;
                ++axis;
                continue;
            }
            if (st == 0 || da >= MAX_RANK) return;
            const int64_t rawBegin = static_cast<int64_t>(ReadBegin(s));
            const int64_t rawEnd = static_cast<int64_t>(ReadEnd(s));
            const int64_t b = Normalized(rawBegin, dim[axis], st, true,
                                         Bit(td_->beginMask, s));
            const int64_t e = Normalized(rawEnd, dim[axis], st, false,
                                         Bit(td_->endMask, s));
            start[axis] = b;
            stop[axis] = e;
            step[axis] = st;
            dyAxis[axis] = da;
            if (st > 0) dyLen[da] = e > b ? (e - b - 1) / st + 1 : 0;
            else dyLen[da] = b > e ? (b - e - 1) / (-st) + 1 : 0;
            ++axis;
            ++da;
        }
        // Without explicit ellipsis, all trailing input axes are full slices.
        if (!explicitEllipsis) {
            while (axis < rank) {
                if (!FullAxis(axis, da, dim, start, stop, step,
                              dyAxis, dyLen, shrink)) return;
            }
        }
        if (axis != rank) return;
        int64_t acc = 1;
        for (int64_t i = da; i > 0; --i) {
            dyStride[i - 1] = acc;
            acc *= dyLen[i - 1];
        }
        int64_t yAcc = 1;
        for (int64_t i = rank; i > 0; --i) {
            yStride[i - 1] = yAcc;
            yAcc *= dim[i - 1];
        }
        for (int64_t flat = blockBegin; flat < blockEnd; ++flat) {
            bool selected = true;
            int64_t inDy = 0;
            for (int64_t d = 0; d < rank; ++d) {
                const int64_t c = (flat / yStride[d]) % dim[d];
                if (shrink[d]) {
                    if (c != start[d]) { selected = false; break; }
                    continue;
                }
                const int64_t st = step[d];
                if (st > 0) {
                    const int64_t dist = c - start[d];
                    if (dist < 0 || c >= stop[d] || dist % st) {
                        selected = false; break;
                    }
                    inDy += (dist / st) * dyStride[dyAxis[d]];
                } else {
                    const int64_t dist = start[d] - c;
                    if (dist < 0 || c <= stop[d] || dist % (-st)) {
                        selected = false; break;
                    }
                    inDy += (dist / (-st)) * dyStride[dyAxis[d]];
                }
            }
            // An invalid gradient offset must never become an unbounded GM access.
            const bool valid = selected && inDy >= 0 && inDy < td_->dyNum;
            T value = valid ? dy_.GetValue(static_cast<uint64_t>(inDy)) : static_cast<T>(0);
            y_.SetValue(static_cast<uint64_t>(flat), value);
        }
        // Single-core scalar writes must be flushed to GM before kernel returns.
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(y_);
    }
private:
    __aicore__ inline static bool Bit(int64_t mask, int64_t pos) {
        return ((static_cast<uint64_t>(mask) >> pos) & 1U) != 0;
    }
    __aicore__ inline static int64_t Normalized(int64_t v, int64_t n,
                                                int64_t stride, bool isBegin,
                                                bool masked) {
        if (masked) {
            if (stride > 0) return isBegin ? 0 : n;
            return isBegin ? n - 1 : -1;
        }
        if (v < 0) v += n;
        if (stride > 0) {
            if (v < 0) v = 0;
            if (v > n) v = n;
        } else {
            if (v < -1) v = -1;
            if (v >= n) v = n - 1;
        }
        return v;
    }
    __aicore__ inline static bool FullAxis(int64_t &axis, int64_t &da,
                          const int64_t *dim, int64_t *start, int64_t *stop,
                          int64_t *step, int64_t *dyAxis, int64_t *dyLen,
                          uint8_t *shrink) {
        if (axis >= 16 || da >= 16) return false;
        start[axis] = 0;
        stop[axis] = dim[axis];
        step[axis] = 1;
        dyAxis[axis] = da;
        dyLen[da] = dim[axis];
        shrink[axis] = 0;
        ++axis;
        ++da;
        return true;
    }
    __aicore__ inline int64_t ReadShape(int64_t pos) const {
        return td_->indexFlag == 0
            ? static_cast<int64_t>(shape32_.GetValue(static_cast<uint64_t>(pos)))
            : static_cast<int64_t>(shape64_.GetValue(static_cast<uint64_t>(pos)));
    }
    __aicore__ inline int64_t ReadBegin(int64_t pos) const {
        return td_->specIndexFlag == 0
            ? static_cast<int64_t>(begin32_.GetValue(static_cast<uint64_t>(pos)))
            : static_cast<int64_t>(begin64_.GetValue(static_cast<uint64_t>(pos)));
    }
    __aicore__ inline int64_t ReadEnd(int64_t pos) const {
        return td_->endIndexFlag == 0
            ? static_cast<int64_t>(end32_.GetValue(static_cast<uint64_t>(pos)))
            : static_cast<int64_t>(end64_.GetValue(static_cast<uint64_t>(pos)));
    }
    __aicore__ inline int64_t ReadStride(int64_t pos) const {
        return td_->stridesIndexFlag == 0
            ? static_cast<int64_t>(stride32_.GetValue(static_cast<uint64_t>(pos)))
            : static_cast<int64_t>(stride64_.GetValue(static_cast<uint64_t>(pos)));
    }
    const StridedSliceGradTilingData *td_ = nullptr;
    GlobalTensor<int32_t> shape32_, begin32_, end32_, stride32_;
    GlobalTensor<int64_t> shape64_, begin64_, end64_, stride64_;
    GlobalTensor<T> dy_, y_;
};
} // namespace NsStridedSliceGrad
#endif
