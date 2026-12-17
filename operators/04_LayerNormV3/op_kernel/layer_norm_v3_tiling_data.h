#ifndef LAYERNORMV3_TILING_DATA_H
#define LAYERNORMV3_TILING_DATA_H
#include <cstdint>
constexpr int64_t LN_MAX_RANK = 16;
struct LayerNormV3TilingData {
    int64_t totalNum = 0;
    int64_t outerNum = 0;
    int64_t normNum = 0;
    int64_t rank = 0;
    int64_t gammaNum = 0;
    int64_t betaNum = 0;
    int64_t dtypeCode = 0;  // x and output dtype: 0 FP32, 1 FP16, 2 BF16
    int64_t gammaDtypeCode = 0;
    int64_t betaDtypeCode = 0;
    int64_t xDims[LN_MAX_RANK] = {};
    int64_t gammaStrides[LN_MAX_RANK] = {};  // zero for broadcast dimensions
    int64_t betaStrides[LN_MAX_RANK] = {};
    float epsilon = 1.0e-5f;
};
#endif
