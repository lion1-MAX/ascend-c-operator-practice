#ifndef PRELU_GRAD_UPDATE_TILING_DATA_H
#define PRELU_GRAD_UPDATE_TILING_DATA_H
#include <cstdint>
struct PReluGradUpdateTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    int64_t channels = 0;
    int64_t channelStride = 1;
    int64_t dtypeFlag = 0;  // 0:fp32, 1:fp16, 2:bf16
};
#endif
