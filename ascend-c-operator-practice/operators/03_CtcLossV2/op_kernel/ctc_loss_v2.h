#ifndef CTC_LOSS_V2_H
#define CTC_LOSS_V2_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ctc_loss_v2_tiling_data.h"
#include "ctc_loss_v2_tiling_key.h"

namespace NsCtcLossV2 {
using namespace AscendC;

class CtcLossV2 {
public:
    __aicore__ inline void Init(GM_ADDR lp, GM_ADDR tg, GM_ADDR il, GM_ADDR tl,
        GM_ADDR nll, GM_ADDR alpha, const CtcLossV2TilingData *td)
    {
        td_ = td;
        logProb_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lp));
        target32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tg));
        target64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(tg));
        inputLength32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(il));
        inputLength64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(il));
        targetLength32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tl));
        targetLength64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(tl));
        loss_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(nll));
        alpha_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(alpha));
        const uint32_t bytes = static_cast<uint32_t>(td_->alignedU * sizeof(float));
        pipe_.InitBuffer(calc_, bytes * 9);
    }

    __aicore__ inline void Process()
    {
        // An entire batch is handled by one core to prevent scalar cache-line races.
        if (GetBlockIdx() != 0) return;
        const int32_t U = static_cast<int32_t>(td_->U);
        const int32_t A = static_cast<int32_t>(td_->alignedU);
        const uint32_t stride = static_cast<uint32_t>(A * sizeof(float));
        LocalTensor<float> row0 = calc_.GetWithOffset<float>(A, 0 * stride);
        LocalTensor<float> row1 = calc_.GetWithOffset<float>(A, 1 * stride);
        LocalTensor<float> v1 = calc_.GetWithOffset<float>(A, 2 * stride);
        LocalTensor<float> v2 = calc_.GetWithOffset<float>(A, 3 * stride);
        LocalTensor<float> v3 = calc_.GetWithOffset<float>(A, 4 * stride);
        LocalTensor<float> vmax = calc_.GetWithOffset<float>(A, 5 * stride);
        LocalTensor<float> emit = calc_.GetWithOffset<float>(A, 6 * stride);
        LocalTensor<int32_t> sinc = calc_.GetWithOffset<int32_t>(A, 7 * stride);
        LocalTensor<int32_t> einc = calc_.GetWithOffset<int32_t>(A, 8 * stride);
        const float negInf = -__builtin_inff();
        for (int64_t i = 0; i < td_->N * td_->T * td_->U; ++i) {
            alpha_.SetValue(i, 0.0f);
        }
        int64_t packedOffset = 0;
        for (int64_t n = 0; n < td_->N; ++n) {
            const int32_t ti = static_cast<int32_t>(td_->inputLengthIs64 != 0
                ? inputLength64_.GetValue(n) : inputLength32_.GetValue(n));
            const int32_t si = static_cast<int32_t>(td_->targetLengthIs64 != 0
                ? targetLength64_.GetValue(n) : targetLength32_.GetValue(n));
            const int64_t targetBase = td_->targetIs1D ? packedOffset : n * td_->maxTargetSize;
            packedOffset += si;
            if (si < 0 || si > td_->maxTargetSize || ti < 0 || ti > td_->T) return;
            if (ti < si || ti <= 0) {
                loss_.SetValue(n, td_->zeroInfinity ? 0.0f : __builtin_inff());
                continue;
            }
            for (int32_t u = 0; u < A; ++u) {
                row0.SetValue(u, negInf);
                row1.SetValue(u, negInf);
                sinc.SetValue(u, 0);
                einc.SetValue(u, 0);
            }
            int32_t repeats = 0;
            int32_t counter = 1;
            sinc.SetValue(0, 1);
            for (int32_t j = 1; j < si; ++j) {
                const int64_t left = TargetAt(targetBase + j - 1);
                const int64_t right = TargetAt(targetBase + j);
                if (left == right) {
                    sinc.SetValue(counter, 1);
                    einc.SetValue(counter - 1, 1);
                    sinc.SetValue(counter + 1, 1);
                    einc.SetValue(counter, 1);
                    counter += 2;
                    repeats++;
                } else {
                    sinc.SetValue(counter, 2);
                    einc.SetValue(counter - 1, 2);
                    counter++;
                }
            }
            einc.SetValue(counter - 1, 1);
            row0.SetValue(0, LogProbAt(0, n, static_cast<int32_t>(td_->blank)));
            if (si > 0) {
                const int32_t cls = static_cast<int32_t>(TargetAt(targetBase));
                row0.SetValue(1, LogProbAt(0, n, cls < 0 ? static_cast<int32_t>(td_->blank) : cls));
            }
            int32_t start = repeats < ti - si ? 0 : 1;
            int32_t end = si > 0 ? 2 : 1;
            for (int32_t t = 1; t < ti; ++t) {
                const int32_t remain = si + repeats - ti + t;
                if (remain >= 0 && remain < A) start += sinc.GetValue(remain);
                if (t <= si + repeats) end += einc.GetValue(t - 1);
                if (end > U) end = U;
                if (start > U) start = U;
                if (t % 2 == 1) {
                    Step(row0, row1, v1, v2, v3, vmax, emit,
                         t, n, targetBase, start, end, U, A, negInf);
                    WriteRow(n, t - 1, row0, U);
                } else {
                    Step(row1, row0, v1, v2, v3, vmax, emit,
                         t, n, targetBase, start, end, U, A, negInf);
                    WriteRow(n, t - 1, row1, U);
                }
            }
            LocalTensor<float> finalRow = ((ti - 1) % 2 == 0) ? row0 : row1;
            WriteRow(n, ti - 1, finalRow, U);
            const float a = finalRow.GetValue(2 * si);
            const float b = si > 0 ? finalRow.GetValue(2 * si - 1) : negInf;
            const float value = ComputeLoss(a, b, v1, v2, A);
            loss_.SetValue(n, td_->zeroInfinity && value == __builtin_inff() ? 0.0f : value);
        }
    }

private:
    __aicore__ inline int64_t TargetAt(int64_t i)
    {
        return td_->targetIs64 ? target64_.GetValue(i) : target32_.GetValue(i);
    }
    __aicore__ inline float LogProbAt(int32_t t, int64_t n, int32_t cls)
    {
        if (cls < 0) cls = 0;
        if (cls >= td_->C) cls = 0;
        return logProb_.GetValue((static_cast<int64_t>(t) * td_->N + n) * td_->C + cls);
    }
    __aicore__ inline void WriteRow(int64_t n, int32_t t, LocalTensor<float> row, int32_t U)
    {
        const int64_t offset = (n * td_->T + t) * td_->U;
        for (int32_t i = 0; i < U; ++i) alpha_.SetValue(offset + i, row.GetValue(i));
    }
    __aicore__ inline void Step(LocalTensor<float> prev, LocalTensor<float> curr,
        LocalTensor<float> v1, LocalTensor<float> v2, LocalTensor<float> v3,
        LocalTensor<float> vmax, LocalTensor<float> emit,
        int32_t t, int64_t n, int64_t targetBase, int32_t start,
        int32_t end, int32_t U, int32_t A, float negInf)
    {
        const float first = start == 0
            ? prev.GetValue(0) + LogProbAt(t, n, static_cast<int32_t>(td_->blank)) : negInf;
        for (int32_t s = 0; s < A; ++s) {
            v1.SetValue(s, negInf);
            v2.SetValue(s, negInf);
            v3.SetValue(s, negInf);
            emit.SetValue(s, 0.0f);
        }
        int32_t firstLoop = start == 0 ? 1 : start;
        for (int32_t s = firstLoop; s < end; ++s) {
            const int32_t cls = (s & 1) ? static_cast<int32_t>(TargetAt(targetBase + s / 2))
                                        : static_cast<int32_t>(td_->blank);
            v1.SetValue(s, prev.GetValue(s));
            v2.SetValue(s, s > 0 ? prev.GetValue(s - 1) : negInf);
            if ((s & 1) && s > 1) {
                const int32_t oldCls = static_cast<int32_t>(TargetAt(targetBase + s / 2 - 1));
                if (oldCls != cls) v3.SetValue(s, prev.GetValue(s - 2));
            }
            emit.SetValue(s, LogProbAt(t, n, cls));
        }
        // Scalar (GetValue/SetValue) to vector execution synchronization.
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Max(vmax, v1, v2, A);
        Max(vmax, vmax, v3, A);
        Sub(v1, v1, vmax, A);
        Sub(v2, v2, vmax, A);
        Sub(v3, v3, vmax, A);
        Exp(v1, v1, A);
        Exp(v2, v2, A);
        Exp(v3, v3, A);
        Add(v1, v1, v2, A);
        Add(v1, v1, v3, A);
        Ln(v1, v1, A);
        Add(v1, v1, vmax, A);
        Add(curr, v1, emit, A);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int32_t s = 0; s < U; ++s) {
            if (s < start || s >= end) curr.SetValue(s, negInf);
        }
        if (start == 0) curr.SetValue(0, first);
    }
    __aicore__ inline float ComputeLoss(float a, float b,
        LocalTensor<float> v1, LocalTensor<float> v2, int32_t A)
    {
        const float negInf = -__builtin_inff();
        if (a == negInf && b == negInf) return __builtin_inff();
        const float mx = a > b ? a : b;
        for (int32_t i = 0; i < 8; ++i) {
            v1.SetValue(i, i == 0 ? a - mx : 0.0f);
            v2.SetValue(i, i == 0 ? b - mx : 0.0f);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Exp(v1, v1, 8);
        Exp(v2, v2, 8);
        Add(v1, v1, v2, 8);
        Ln(v1, v1, 8);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return -v1.GetValue(0) - mx;
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> calc_;
    const CtcLossV2TilingData *td_ = nullptr;
    GlobalTensor<float> logProb_;
    GlobalTensor<float> loss_;
    GlobalTensor<float> alpha_;
    GlobalTensor<int32_t> target32_, inputLength32_, targetLength32_;
    GlobalTensor<int64_t> target64_, inputLength64_, targetLength64_;
};
} // namespace NsCtcLossV2
#endif
