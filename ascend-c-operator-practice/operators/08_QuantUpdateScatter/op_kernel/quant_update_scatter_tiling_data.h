#ifndef QUANT_UPDATE_SCATTER_TILING_DATA_H
#define QUANT_UPDATE_SCATTER_TILING_DATA_H
#include <cstdint>
// Keep this POD exactly in sync with the duplicate in op_host/quant_update_scatter_tiling.cpp
struct QuantUpdateScatterTilingData {
    int64_t varNum = 0;
    int64_t batch = 0;
    int64_t updateBatch = 0;
    int64_t outer = 0;
    int64_t varRows = 0;
    int64_t updateRows = 0;
    int64_t width = 0;
    int64_t indexIs64 = 0;
    int64_t scaleIsBF16 = 0;
    int64_t zeroIsBF16 = 0;
    int64_t hasZero = 0;
    int64_t reciprocalScale = 0;
};
#endif
