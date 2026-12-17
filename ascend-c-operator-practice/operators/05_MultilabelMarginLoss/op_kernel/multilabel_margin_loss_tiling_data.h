#ifndef MULTILABEL_MARGIN_LOSS_TILING_DATA_H
#define MULTILABEL_MARGIN_LOSS_TILING_DATA_H
#include <cstdint>
struct MultilabelMarginLossTilingData {
    int64_t batch = 0;
    int64_t classes = 0;
    int64_t targetWidth = 0;
    int64_t reduction = 1; // none=0, mean=1, sum=2
    int64_t dtype = 0;     // float=0, fp16=1, bf16=2
    int64_t useUb = 0;     // 1: local counts + heapsort fast path
    int64_t ubBytes = 32;
};
#endif
