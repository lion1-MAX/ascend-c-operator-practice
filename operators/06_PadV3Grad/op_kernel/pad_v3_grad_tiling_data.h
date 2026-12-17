#ifndef PAD_V3_GRAD_TILING_DATA_H
#define PAD_V3_GRAD_TILING_DATA_H
#include <cstdint>
constexpr uint32_t PAD_V3_MAX_RANK = 8;
struct PadV3GradTilingData {
    int64_t xDims[PAD_V3_MAX_RANK] = {};
    int64_t yDims[PAD_V3_MAX_RANK] = {};
    int64_t xStrides[PAD_V3_MAX_RANK] = {};
    int64_t outputNum = 0;
    int64_t xNum = 0;
    uint32_t rank = 0;
    uint32_t mode = 0;           // reflect=0, replicate=1, symmetric=2, circular=3, constant=4
    uint32_t padIs64 = 0;
    uint32_t contiguous = 1;
};
#endif
