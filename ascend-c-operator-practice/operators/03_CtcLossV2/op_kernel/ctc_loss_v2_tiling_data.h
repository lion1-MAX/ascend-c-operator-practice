#ifndef CTC_LOSS_V2_TILING_DATA_H
#define CTC_LOSS_V2_TILING_DATA_H

#include <cstdint>
struct CtcLossV2TilingData {
    int64_t T = 0;
    int64_t N = 0;
    int64_t C = 0;
    int64_t maxTargetSize = 0;
    int64_t U = 0;
    int64_t targetIs1D = 0;
    int64_t targetIs64 = 0;
    int64_t inputLengthIs64 = 0;
    int64_t targetLengthIs64 = 0;
    int64_t blank = 0;
    int64_t zeroInfinity = 0;
    int64_t alignedU = 0;
};
#endif
