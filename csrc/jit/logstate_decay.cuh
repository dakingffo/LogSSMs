#pragma once

#include <cstdint>

namespace logssms {

template <bool kSegmented, typename Ptr>
__device__ __forceinline__ Ptr logstate_decay_address(
    Ptr storage, const std::int32_t* indices, std::int32_t slot,
    std::int64_t element, std::int64_t frame_bytes, std::int64_t record_bytes) {
  if constexpr (!kSegmented) {
    const auto frame = indices[slot * 2];
    const auto index = indices[slot * 2 + 1];
    return storage + frame * frame_bytes + index * record_bytes + element * sizeof(float);
  } else {
    const auto full = record_bytes / frame_bytes;
    const auto tail = record_bytes % frame_bytes;
    const auto* row = indices + static_cast<std::int64_t>(slot) * (full + 2);
    const auto bytes = static_cast<std::int64_t>(element * sizeof(float));
    const auto part = bytes / frame_bytes;
    const auto offset = bytes % frame_bytes;
    if (part == full) return storage + row[0] * frame_bytes + row[1] * tail + offset;
    return storage + row[2 + part] * frame_bytes + offset;
  }
}

}
