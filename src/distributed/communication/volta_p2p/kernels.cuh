#pragma once

#include "core/dtype.h"
#include "distributed/communication.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ninfer::distributed::volta_p2p {

inline constexpr int kMaxRanks        = 8;
inline constexpr int kTier0Blocks     = 4;  // <= 16 KiB LL/LL3 (5.30 us @ 4 KiB)
inline constexpr int kTier1ABlocks    = 4;  // 24..40 KiB LL3 2-step uni (16.8 us @ 32 KiB)
inline constexpr int kTier1BBlocks    = 2;  // 40..512 KiB 2-step uint4 ring (37.4 us @ 64K, 50.3 us @ 128K)
inline constexpr int kTier2Blocks     = 16; // > 256 KiB uint4 ring / RS+AG (3327 us @ 16 MiB, 10.09 GB/s)
inline constexpr int kTotalBlocks     = kTier0Blocks + kTier1ABlocks + kTier1BBlocks + kTier2Blocks; // 26
inline constexpr int kRawSlots        = 2;
inline constexpr std::size_t kTier0MaxBytes  = 16ULL << 10;  // 16 KiB raw -> 32 KiB LL
inline constexpr std::size_t kTier1AMaxBytes = 40ULL << 10;  // 40 KiB raw -> 80 KiB LL
inline constexpr std::size_t kTier1BMaxBytes = 256ULL << 10; // 256 KiB raw (2-CTA uint4 ring); >256 KiB uses 8-CTA RS+AG
inline constexpr std::size_t kLlTier0Stride  = 32ULL << 10;  // per-rank LL bytes (Tier 0)
inline constexpr std::size_t kLlTier1Stride  = 80ULL << 10;  // per-rank LL bytes (Tier 1A)

struct FlagLayout {
    // Tier 2 raw arrival[slot][block_idx][sender_rank] -> monotonic sequence number
    std::uint32_t arrival[kRawSlots][kTotalBlocks][kMaxRanks];
    std::uint32_t arrival2[kRawSlots][kTotalBlocks][kMaxRanks];
    // Per-block monotonic sequence counter (persists across CUDA graph replays)
    std::uint32_t seq[kTotalBlocks];
};

struct PeerPointers {
    std::byte* ll_tier0[kMaxRanks]{}; // [2 slots][world_size][kLlTier0Stride]
    std::byte* ll_tier1[kMaxRanks]{}; // [2 slots][world_size][kLlTier1Stride]
    std::byte* raw[kMaxRanks]{};      // [2 slots][world_size][raw_rank_stride]
    FlagLayout* flags[kMaxRanks]{};
    std::size_t raw_rank_stride = 0;
    std::size_t raw_slot_stride = 0;
    std::size_t ll0_slot_stride = 0;
    std::size_t ll1_slot_stride = 0;
    int rank                    = 0;
    int world_size              = 0;
};

void launch_collective(const PeerPointers& peers, const CollectiveCall& call, const void* source,
                       void* destination, cudaStream_t stream);

} // namespace ninfer::distributed::volta_p2p
