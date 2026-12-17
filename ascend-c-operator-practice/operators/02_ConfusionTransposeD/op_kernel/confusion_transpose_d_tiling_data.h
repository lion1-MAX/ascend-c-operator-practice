#ifndef CONFUSIONTRANSPOSED_TILING_DATA_H
#define CONFUSIONTRANSPOSED_TILING_DATA_H
#include <cstdint>

constexpr int64_t CONFUSION_MAX_RANK = 16;
struct ConfusionTransposeDTilingData {
    int64_t totalNum = 0;
    int64_t elementBytes = 0;
    int64_t logicalRank = 0;
    int64_t blockBytes = 0;
    int64_t tileBytes = 0;
    // A flattened output index is unraveled by logicalDims, and mapped
    // back into the original storage with sourceStrides.
    int64_t logicalDims[CONFUSION_MAX_RANK] = {};
    int64_t sourceStrides[CONFUSION_MAX_RANK] = {};
};
#endif
