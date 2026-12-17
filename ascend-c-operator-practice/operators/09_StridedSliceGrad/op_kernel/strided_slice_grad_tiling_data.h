#ifndef STRIDED_SLICE_GRAD_TILING_DATA_H
#define STRIDED_SLICE_GRAD_TILING_DATA_H
#include <cstdint>
struct StridedSliceGradTilingData {
    int64_t totalNum = 0;
    int64_t rank = 0;
    int64_t specCount = 0;
    int64_t beginMask = 0;
    int64_t endMask = 0;
    int64_t ellipsisMask = 0;
    int64_t newAxisMask = 0;
    int64_t shrinkAxisMask = 0;
    int64_t dtypeFlag = 0; // 0=FP16, 1=FP32, 2=BF16
    int64_t indexFlag = 0; // dtype of shape: 0=INT32, 1=INT64
    int64_t specIndexFlag = 0; // dtype of begin/end/strides: 0=INT32, 1=INT64
    int64_t elementsPerCore = 0; // cacheline-aligned partition, except final block
    int64_t dyNum = 0; // input dy elements, for source bounds checking
    int64_t endIndexFlag = 0; // dtype of end: 0=INT32, 1=INT64
    int64_t stridesIndexFlag = 0; // dtype of strides: 0=INT32, 1=INT64
};
#endif
