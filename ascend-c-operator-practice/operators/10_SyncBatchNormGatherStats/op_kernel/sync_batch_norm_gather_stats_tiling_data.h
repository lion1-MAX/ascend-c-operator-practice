#ifndef SYNC_BATCH_NORM_GATHER_STATS_TILING_DATA_H
#define SYNC_BATCH_NORM_GATHER_STATS_TILING_DATA_H
#include <stdint.h>
struct SyncBatchNormGatherStatsTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    float momentum = 0.1f;
    float eps = 1.0e-5f;
    uint32_t countIsInt64 = 0;
};
#endif
