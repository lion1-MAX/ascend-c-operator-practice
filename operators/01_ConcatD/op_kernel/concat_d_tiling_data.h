/* ConcatD runtime metadata. Plain POD is shared by host and kernel. */
#ifndef CONCATD_TILING_DATA_H
#define CONCATD_TILING_DATA_H

#include <cstdint>

constexpr uint32_t CONCATD_MAX_INPUTS = 64;

struct ConcatDTilingData {
    int64_t inputCount = 0;
    int64_t rowBytes = 0;       // Bytes in one concatenated output row.
    int64_t totalBytes = 0;     // Total output bytes.
    int64_t bytesPerCore = 0;   // Aligned output partition per AI Vector core.
    int64_t tileBytes = 32768;  // Bytes copied in one GM->UB->GM operation.
    int64_t segmentBytes[CONCATD_MAX_INPUTS] = {0}; // Input's contiguous data per outer row.
};

#endif
