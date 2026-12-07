#include "distributed/communication/volta_p2p/kernels.cuh"

#include "core/device.h"
#include "core/layout.h"

#include <cuda_fp16.h>
#include <stdexcept>

namespace ninfer::distributed::volta_p2p {
namespace {

__device__ __forceinline__ void st_release_sys(std::uint32_t* ptr, std::uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_sys(const std::uint32_t* ptr) {
    std::uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ std::uint32_t make_tag32(std::uint32_t seq) {
    // Bit 31 (bit 63 of 64-bit word) is always 0; never 0.
    return (seq % 0x7fffffffu) + 1u;
}

__device__ __forceinline__ std::uint16_t make_tag16(std::uint32_t seq) {
    // Bit 15 (bit 63 of 64-bit word) is always 1; disjoint from make_tag32 forever.
    return static_cast<std::uint16_t>(0x8000u | ((seq % 32767u) + 1u));
}

__device__ __forceinline__ void put_ll(std::uint64_t* dst, std::uint32_t payload,
                                       std::uint32_t seq) {
    const std::uint32_t tag = make_tag32(seq);
    const std::uint64_t w   = static_cast<std::uint64_t>(payload) |
                              (static_cast<std::uint64_t>(tag) << 32);
    *reinterpret_cast<volatile std::uint64_t*>(dst) = w;
}

__device__ __forceinline__ std::uint32_t take_ll(const std::uint64_t* src, std::uint32_t seq) {
    const std::uint32_t tag = make_tag32(seq);
    std::uint64_t w;
    for (;;) {
        w = *reinterpret_cast<const volatile std::uint64_t*>(src);
        if (static_cast<std::uint32_t>(w >> 32) == tag) break;
    }
    return static_cast<std::uint32_t>(w);
}

__device__ __forceinline__ void put_ll3(std::uint64_t* dst, std::uint16_t b0, std::uint16_t b1,
                                        std::uint16_t b2, std::uint16_t tag16) {
    const std::uint64_t w = static_cast<std::uint64_t>(b0) |
                            (static_cast<std::uint64_t>(b1) << 16) |
                            (static_cast<std::uint64_t>(b2) << 32) |
                            (static_cast<std::uint64_t>(tag16) << 48);
    *reinterpret_cast<volatile std::uint64_t*>(dst) = w;
}

__device__ __forceinline__ std::uint64_t take_ll3(const std::uint64_t* src, std::uint16_t tag16) {
    std::uint64_t w;
    for (;;) {
        w = *reinterpret_cast<const volatile std::uint64_t*>(src);
        if (static_cast<std::uint16_t>(w >> 48) == tag16) break;
    }
    return w;
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float x) {
    const std::uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    const std::uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>((u + rounding) >> 16);
}

__device__ __forceinline__ uint4 ldcg_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint32_t ldcg_u32(const std::uint32_t* ptr) {
    std::uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ std::uint16_t ldcg_u16(const std::uint16_t* ptr) {
    std::uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ std::uint8_t ldcg_u8(const std::uint8_t* ptr) {
    unsigned short v;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return static_cast<std::uint8_t>(v);
}

template <typename T>
__device__ __forceinline__ T ldcg_val(const T* ptr) {
    if constexpr (sizeof(T) == 8) {
        unsigned long long v;
        asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
        T out;
        memcpy(&out, &v, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 4) {
        std::uint32_t v = ldcg_u32(reinterpret_cast<const std::uint32_t*>(ptr));
        T out;
        memcpy(&out, &v, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 2) {
        std::uint16_t v = ldcg_u16(reinterpret_cast<const std::uint16_t*>(ptr));
        T out;
        memcpy(&out, &v, sizeof(T));
        return out;
    } else {
        return *ptr;
    }
}

__device__ __forceinline__ void copy_chunk(std::byte* __restrict__ dst,
                                           const std::byte* __restrict__ src, std::size_t bytes,
                                           int tid, int stride) {
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | bytes) &
         15u) == 0u;
    if (aligned16) {
        auto* d             = reinterpret_cast<uint4*>(dst);
        const auto* s       = reinterpret_cast<const uint4*>(src);
        const std::size_t n = bytes >> 4;
        for (std::size_t i = tid; i < n; i += stride) d[i] = s[i];
    } else if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) |
                 bytes) &
                3u) == 0u) {
        auto* d             = reinterpret_cast<std::uint32_t*>(dst);
        const auto* s       = reinterpret_cast<const std::uint32_t*>(src);
        const std::size_t n = bytes >> 2;
        for (std::size_t i = tid; i < n; i += stride) d[i] = s[i];
    } else {
        for (std::size_t i = tid; i < bytes; i += stride) dst[i] = src[i];
    }
}

__device__ __forceinline__ void copy_from_staging(std::byte* __restrict__ dst,
                                                  const std::byte* __restrict__ src,
                                                  std::size_t bytes, int tid, int stride) {
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | bytes) &
         15u) == 0u;
    if (aligned16) {
        auto* d             = reinterpret_cast<uint4*>(dst);
        const auto* s       = reinterpret_cast<const uint4*>(src);
        const std::size_t n = bytes >> 4;
        for (std::size_t i = tid; i < n; i += stride) d[i] = ldcg_u4(s + i);
    } else if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) |
                 bytes) &
                3u) == 0u) {
        auto* d             = reinterpret_cast<std::uint32_t*>(dst);
        const auto* s       = reinterpret_cast<const std::uint32_t*>(src);
        const std::size_t n = bytes >> 2;
        for (std::size_t i = tid; i < n; i += stride) d[i] = ldcg_u32(s + i);
    } else {
        auto* d       = reinterpret_cast<std::uint8_t*>(dst);
        const auto* s = reinterpret_cast<const std::uint8_t*>(src);
        for (std::size_t i = tid; i < bytes; i += stride) d[i] = ldcg_u8(s + i);
    }
}

__device__ __forceinline__ std::uint32_t begin_seq(FlagLayout* my_flags, int g_blk) {
    __shared__ std::uint32_t s_seq;
    if (threadIdx.x == 0) {
        std::uint32_t next = my_flags->seq[g_blk] + 1u;
        if (next == 0u) next = 1u;
        my_flags->seq[g_blk] = next;
        s_seq                = next;
    }
    __syncthreads();
    return s_seq;
}

// ============================================================================
// 64-bit LL-word kernels (Tier 0 & Tier 1: <= 512 KiB)
// Tag rides in the high 32 bits of the same 64-bit volatile PCIe write as the
// 32-bit payload -> zero membar.sys, zero bar.sync, zero flag-vs-data hazard!
// ============================================================================
template <bool Tier1>
__global__ void k_allreduce_ll(PeerPointers p, DType dtype, Reduction red, const std::byte* src,
                               std::byte* dst, std::size_t slice_bytes, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t tag = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(tag & 1u);
    const std::size_t rstr  = Tier1 ? kLlTier1Stride : kLlTier0Stride;
    const std::size_t sstr  = Tier1 ? p.ll1_slot_stride : p.ll0_slot_stride;
    std::byte* const* base  = Tier1 ? p.ll_tier1 : p.ll_tier0;

    const std::size_t nwords = slice_bytes >> 2;
    const std::size_t pairs  = (nwords + 1u) >> 1;
    const std::size_t w0     = min(nwords, ((pairs * blk) / nblks) << 1);
    const std::size_t w1     = min(nwords, ((pairs * (blk + 1)) / nblks) << 1);
    if (w0 >= w1) return;

    const auto* src32 = reinterpret_cast<const std::uint32_t*>(src);
    auto* dst32       = reinterpret_cast<std::uint32_t*>(dst);

    const std::size_t peer_dst_off = std::size_t(slot) * sstr + std::size_t(p.rank) * rstr;
    for (int step = 1; step < p.world_size; ++step) {
        const int r   = (p.rank + step) % p.world_size;
        auto* peer_ll = reinterpret_cast<std::uint64_t*>(base[r] + peer_dst_off);
        for (std::size_t i = w0 + tid; i < w1; i += nthr) put_ll(peer_ll + i, src32[i], tag);
    }

    const std::byte* my_slot = base[p.rank] + std::size_t(slot) * sstr;
    const bool is_max        = (red == Reduction::Max);

    if (dtype == DType::BF16) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            float a0 = 0.0f, a1 = 0.0f;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t w =
                    (r == p.rank)
                        ? src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                const float f0 = bf16_to_f32(static_cast<std::uint16_t>(w & 0xffffu));
                const float f1 = bf16_to_f32(static_cast<std::uint16_t>(w >> 16));
                if (r == 0) {
                    a0 = f0;
                    a1 = f1;
                } else if (is_max) {
                    a0 = fmaxf(a0, f0);
                    a1 = fmaxf(a1, f1);
                } else {
                    a0 += f0;
                    a1 += f1;
                }
            }
            dst32[i] = static_cast<std::uint32_t>(f32_to_bf16(a0)) |
                       (static_cast<std::uint32_t>(f32_to_bf16(a1)) << 16);
        }
    } else if (dtype == DType::U32) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            std::uint32_t acc = 0u;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t v =
                    (r == p.rank)
                        ? src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                acc = (r == 0) ? v : (is_max ? max(acc, v) : (acc + v));
            }
            dst32[i] = acc;
        }
    } else if (dtype == DType::FP32) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            float acc = 0.0f;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t raw =
                    (r == p.rank)
                        ? src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                const float v = __uint_as_float(raw);
                acc           = (r == 0) ? v : (is_max ? fmaxf(acc, v) : (acc + v));
            }
            dst32[i] = __float_as_uint(acc);
        }
    } else if (dtype == DType::FP16) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            float a0 = 0.0f, a1 = 0.0f;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t raw =
                    (r == p.rank)
                        ? src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                const __half2 h = *reinterpret_cast<const __half2*>(&raw);
                const float2 f  = __half22float2(h);
                if (r == 0) {
                    a0 = f.x;
                    a1 = f.y;
                } else if (is_max) {
                    a0 = fmaxf(a0, f.x);
                    a1 = fmaxf(a1, f.y);
                } else {
                    a0 += f.x;
                    a1 += f.y;
                }
            }
            const __half2 oh = __floats2half2_rn(a0, a1);
            dst32[i]         = *reinterpret_cast<const std::uint32_t*>(&oh);
        }
    } else if (dtype == DType::I32) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            std::int32_t acc = 0;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t raw =
                    (r == p.rank)
                        ? src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                const auto v = static_cast<std::int32_t>(raw);
                acc          = (r == 0) ? v : (is_max ? max(acc, v) : (acc + v));
            }
            dst32[i] = static_cast<std::uint32_t>(acc);
        }
    } else if (dtype == DType::I64 || dtype == DType::U64) {
        const std::size_t p0 = w0 >> 1;
        const std::size_t p1 = w1 >> 1;
        for (std::size_t k = p0 + tid; k < p1; k += nthr) {
            std::uint64_t acc_u = 0;
            std::int64_t acc_s  = 0;
            for (int r = 0; r < p.world_size; ++r) {
                std::uint32_t lo, hi;
                if (r == p.rank) {
                    lo = src32[2 * k];
                    hi = src32[2 * k + 1];
                } else {
                    const auto* pl = reinterpret_cast<const std::uint64_t*>(
                        my_slot + std::size_t(r) * rstr);
                    lo = take_ll(pl + 2 * k, tag);
                    hi = take_ll(pl + 2 * k + 1, tag);
                }
                const std::uint64_t u = static_cast<std::uint64_t>(lo) |
                                        (static_cast<std::uint64_t>(hi) << 32);
                if (dtype == DType::U64) {
                    acc_u = (r == 0) ? u : (is_max ? (u > acc_u ? u : acc_u) : (acc_u + u));
                } else {
                    const auto s = static_cast<std::int64_t>(u);
                    acc_s        = (r == 0) ? s : (is_max ? (s > acc_s ? s : acc_s) : (acc_s + s));
                }
            }
            const std::uint64_t out =
                (dtype == DType::U64) ? acc_u : static_cast<std::uint64_t>(acc_s);
            dst32[2 * k]     = static_cast<std::uint32_t>(out & 0xffffffffu);
            dst32[2 * k + 1] = static_cast<std::uint32_t>(out >> 32);
        }
    }
}


// 1-hop All-to-All BF16 AllReduce with 3xBF16 + 16-bit tag LL-words (33% fewer PCIe bytes).
template <bool Tier1, bool IsMax>
__global__ void k_allreduce_bf16_ll3(PeerPointers p, const std::byte* src, std::byte* dst,
                                     std::size_t count, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq   = begin_seq(p.flags[p.rank], g_blk);
    const std::uint16_t tag16 = make_tag16(seq);
    const int slot            = int(seq & 1u);
    const std::size_t rstr    = Tier1 ? kLlTier1Stride : kLlTier0Stride;
    const std::size_t sstr    = Tier1 ? p.ll1_slot_stride : p.ll0_slot_stride;
    std::byte* const* base    = Tier1 ? p.ll_tier1 : p.ll_tier0;

    const std::size_t ntriples = (count + 2u) / 3u;
    const std::size_t t0       = (ntriples * blk) / nblks;
    const std::size_t t1       = (ntriples * (blk + 1)) / nblks;
    if (t0 >= t1) return;

    const auto* src16 = reinterpret_cast<const std::uint16_t*>(src);
    auto* dst16       = reinterpret_cast<std::uint16_t*>(dst);

    const std::size_t peer_dst_off = std::size_t(slot) * sstr + std::size_t(p.rank) * rstr;
    const std::byte* my_slot       = base[p.rank] + std::size_t(slot) * sstr;
    if (p.world_size == 3) {
        // 2-step unidirectional ring eliminates PCIe Gen3 bidirectional contention (1.74x @ 32 KiB).
        const int p1 = (p.rank + 1) % 3;
        const int p2 = (p.rank + 2) % 3;
        auto* peer_ll1 = reinterpret_cast<std::uint64_t*>(base[p1] + peer_dst_off);
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t idx  = t * 3u;
            const std::uint16_t b0 = src16[idx];
            const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
            const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            put_ll3(peer_ll1 + t, b0, b1, b2, tag16);
        }
        const auto* recv_p2 =
            reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(p2) * rstr);
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            (void)take_ll3(recv_p2 + t, tag16);
        }
        __syncthreads();
        auto* peer_ll2 = reinterpret_cast<std::uint64_t*>(base[p2] + peer_dst_off);
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t idx  = t * 3u;
            const std::uint16_t b0 = src16[idx];
            const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
            const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            put_ll3(peer_ll2 + t, b0, b1, b2, tag16);
        }
    } else {
        for (int step = 1; step < p.world_size; ++step) {
            const int r   = (p.rank + step) % p.world_size;
            auto* peer_ll = reinterpret_cast<std::uint64_t*>(base[r] + peer_dst_off);
            for (std::size_t t = t0 + tid; t < t1; t += nthr) {
                const std::size_t idx  = t * 3u;
                const std::uint16_t b0 = src16[idx];
                const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
                const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
                put_ll3(peer_ll + t, b0, b1, b2, tag16);
            }
        }
    }

    for (std::size_t t = t0 + tid; t < t1; t += nthr) {
        const std::size_t idx = t * 3u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int r = 0; r < p.world_size; ++r) {
            std::uint16_t b0, b1, b2;
            if (r == p.rank) {
                b0 = src16[idx];
                b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
                b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            } else {
                const auto* peer_ll =
                    reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(r) * rstr);
                const std::uint64_t w = take_ll3(peer_ll + t, tag16);
                b0                    = static_cast<std::uint16_t>(w & 0xffffu);
                b1                    = static_cast<std::uint16_t>((w >> 16) & 0xffffu);
                b2                    = static_cast<std::uint16_t>((w >> 32) & 0xffffu);
            }
            const float f0 = bf16_to_f32(b0);
            const float f1 = bf16_to_f32(b1);
            const float f2 = bf16_to_f32(b2);
            if (r == 0) {
                a0 = f0;
                a1 = f1;
                a2 = f2;
            } else if constexpr (IsMax) {
                a0 = fmaxf(a0, f0);
                a1 = fmaxf(a1, f1);
                a2 = fmaxf(a2, f2);
            } else {
                a0 += f0;
                a1 += f1;
                a2 += f2;
            }
        }
        dst16[idx] = f32_to_bf16(a0);
        if (idx + 1u < count) dst16[idx + 1u] = f32_to_bf16(a1);
        if (idx + 2u < count) dst16[idx + 2u] = f32_to_bf16(a2);
    }
}

// Pipelined 2-step Direct RS+AG BF16 AllReduce with 3xBF16 + 16-bit tag LL-words (W == 3).
// Cuts Tier 1 (16..512 KiB) PCIe traffic by 2.20x with zero membar.sys and zero syncthreads.
template <bool IsMax>
__global__ void k_allreduce_bf16_rsag_ll3_tier1(PeerPointers p, const std::byte* src,
                                                std::byte* dst, std::size_t count, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq   = begin_seq(p.flags[p.rank], g_blk);
    const std::uint16_t tag16 = make_tag16(seq);
    const int slot            = int(seq & 1u);
    const std::size_t rstr    = kLlTier1Stride;
    const std::size_t ag_off  = kLlTier1Stride >> 1; // upper 512 KiB of each rank's 1 MiB stripe
    const std::size_t sstr    = p.ll1_slot_stride;

    const std::size_t ntriples      = (count + 2u) / 3u;
    const std::size_t chunk_triples = (ntriples + 2u) / 3u;
    const std::size_t t0            = (chunk_triples * blk) / nblks;
    const std::size_t t1            = (chunk_triples * (blk + 1)) / nblks;
    if (t0 >= t1) return;

    const auto* src16 = reinterpret_cast<const std::uint16_t*>(src);
    auto* dst16       = reinterpret_cast<std::uint16_t*>(dst);

    const int p1 = (p.rank + 1) % 3;
    const int p2 = (p.rank + 2) % 3;
    const std::size_t my_rs_off = std::size_t(slot) * sstr + std::size_t(p.rank) * rstr;
    const std::size_t my_ag_off = my_rs_off + ag_off;

    // Step 1a: push peer p1's chunk to p1 and peer p2's chunk to p2.
    {
        auto* peer_ll_1           = reinterpret_cast<std::uint64_t*>(p.ll_tier1[p1] + my_rs_off);
        const std::size_t base_p1 = std::size_t(p1) * chunk_triples;
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t gt = base_p1 + t;
            if (gt >= ntriples) break;
            const std::size_t idx  = gt * 3u;
            const std::uint16_t b0 = src16[idx];
            const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
            const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            put_ll3(peer_ll_1 + t, b0, b1, b2, tag16);
        }
        auto* peer_ll_2           = reinterpret_cast<std::uint64_t*>(p.ll_tier1[p2] + my_rs_off);
        const std::size_t base_p2 = std::size_t(p2) * chunk_triples;
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t gt = base_p2 + t;
            if (gt >= ntriples) break;
            const std::size_t idx  = gt * 3u;
            const std::uint16_t b0 = src16[idx];
            const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
            const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            put_ll3(peer_ll_2 + t, b0, b1, b2, tag16);
        }
    }

    // Step 1b + Step 2a (pipelined per triple): reduce my chunk in canonical order 0,1,2,
    // write local dst, and immediately push reduced triple to both peers' AG buffers.
    const std::byte* my_slot  = p.ll_tier1[p.rank] + std::size_t(slot) * sstr;
    const auto* recv_rs_0     = reinterpret_cast<const std::uint64_t*>(my_slot + 0u * rstr);
    const auto* recv_rs_1     = reinterpret_cast<const std::uint64_t*>(my_slot + 1u * rstr);
    const auto* recv_rs_2     = reinterpret_cast<const std::uint64_t*>(my_slot + 2u * rstr);
    auto* send_ag_1           = reinterpret_cast<std::uint64_t*>(p.ll_tier1[p1] + my_ag_off);
    auto* send_ag_2           = reinterpret_cast<std::uint64_t*>(p.ll_tier1[p2] + my_ag_off);
    const std::size_t my_base = std::size_t(p.rank) * chunk_triples;

    for (std::size_t t = t0 + tid; t < t1; t += nthr) {
        const std::size_t gt = my_base + t;
        if (gt >= ntriples) break;
        const std::size_t idx = gt * 3u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            std::uint16_t b0, b1, b2;
            if (r == p.rank) {
                b0 = src16[idx];
                b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
                b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            } else {
                const auto* src_ll    = (r == 0) ? recv_rs_0 : (r == 1 ? recv_rs_1 : recv_rs_2);
                const std::uint64_t w = take_ll3(src_ll + t, tag16);
                b0                    = static_cast<std::uint16_t>(w & 0xffffu);
                b1                    = static_cast<std::uint16_t>((w >> 16) & 0xffffu);
                b2                    = static_cast<std::uint16_t>((w >> 32) & 0xffffu);
            }
            const float f0 = bf16_to_f32(b0);
            const float f1 = bf16_to_f32(b1);
            const float f2 = bf16_to_f32(b2);
            if (r == 0) {
                a0 = f0;
                a1 = f1;
                a2 = f2;
            } else if constexpr (IsMax) {
                a0 = fmaxf(a0, f0);
                a1 = fmaxf(a1, f1);
                a2 = fmaxf(a2, f2);
            } else {
                a0 += f0;
                a1 += f1;
                a2 += f2;
            }
        }
        const std::uint16_t o0 = f32_to_bf16(a0);
        const std::uint16_t o1 = f32_to_bf16(a1);
        const std::uint16_t o2 = f32_to_bf16(a2);
        put_ll3(send_ag_1 + t, o0, o1, o2, tag16);
        put_ll3(send_ag_2 + t, o0, o1, o2, tag16);
        dst16[idx] = o0;
        if (idx + 1u < count) dst16[idx + 1u] = o1;
        if (idx + 2u < count) dst16[idx + 2u] = o2;
    }

    // Step 2b: receive both peers' reduced chunks into dst.
    {
        const auto* recv_ag_1     = reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(p1) * rstr + ag_off);
        const std::size_t base_p1 = std::size_t(p1) * chunk_triples;
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t gt = base_p1 + t;
            if (gt >= ntriples) break;
            const std::size_t idx = gt * 3u;
            const std::uint64_t w = take_ll3(recv_ag_1 + t, tag16);
            dst16[idx]            = static_cast<std::uint16_t>(w & 0xffffu);
            if (idx + 1u < count) dst16[idx + 1u] = static_cast<std::uint16_t>((w >> 16) & 0xffffu);
            if (idx + 2u < count) dst16[idx + 2u] = static_cast<std::uint16_t>((w >> 32) & 0xffffu);
        }
        const auto* recv_ag_2     = reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(p2) * rstr + ag_off);
        const std::size_t base_p2 = std::size_t(p2) * chunk_triples;
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t gt = base_p2 + t;
            if (gt >= ntriples) break;
            const std::size_t idx = gt * 3u;
            const std::uint64_t w = take_ll3(recv_ag_2 + t, tag16);
            dst16[idx]            = static_cast<std::uint16_t>(w & 0xffffu);
            if (idx + 1u < count) dst16[idx + 1u] = static_cast<std::uint16_t>((w >> 16) & 0xffffu);
            if (idx + 2u < count) dst16[idx + 2u] = static_cast<std::uint16_t>((w >> 32) & 0xffffu);
        }
    }
}

// 3xBF16 + 16-bit tag LL-word AllGather (33% fewer PCIe bytes for Token-Split QSA!).
template <bool Tier1>
__global__ void k_allgather_bf16_ll3(PeerPointers p, const std::byte* src, std::byte* dst,
                                     std::size_t count, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq   = begin_seq(p.flags[p.rank], g_blk);
    const std::uint16_t tag16 = make_tag16(seq);
    const int slot            = int(seq & 1u);
    const std::size_t rstr    = Tier1 ? kLlTier1Stride : kLlTier0Stride;
    const std::size_t sstr    = Tier1 ? p.ll1_slot_stride : p.ll0_slot_stride;
    std::byte* const* base    = Tier1 ? p.ll_tier1 : p.ll_tier0;

    const std::size_t ntriples = (count + 2u) / 3u;
    const std::size_t t0       = (ntriples * blk) / nblks;
    const std::size_t t1       = (ntriples * (blk + 1)) / nblks;
    if (t0 >= t1) return;

    const auto* src16 = reinterpret_cast<const std::uint16_t*>(src);
    auto* dst16       = reinterpret_cast<std::uint16_t*>(dst);

    const std::size_t peer_dst_off = std::size_t(slot) * sstr + std::size_t(p.rank) * rstr;
    const std::byte* my_slot       = base[p.rank] + std::size_t(slot) * sstr;
    if (p.world_size == 3) {
        const int p1 = (p.rank + 1) % 3;
        const int p2 = (p.rank + 2) % 3;
        auto* peer_ll1 = reinterpret_cast<std::uint64_t*>(base[p1] + peer_dst_off);
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t idx  = t * 3u;
            const std::uint16_t b0 = src16[idx];
            const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
            const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            put_ll3(peer_ll1 + t, b0, b1, b2, tag16);
        }
        if (dst + std::size_t(p.rank) * count * 2u != src) {
            auto* my_dst = dst16 + std::size_t(p.rank) * count;
            for (std::size_t t = t0 + tid; t < t1; t += nthr) {
                const std::size_t idx = t * 3u;
                my_dst[idx]           = src16[idx];
                if (idx + 1u < count) my_dst[idx + 1u] = src16[idx + 1u];
                if (idx + 2u < count) my_dst[idx + 2u] = src16[idx + 2u];
            }
        }
        const auto* recv_p2 =
            reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(p2) * rstr);
        auto* out_p2 = dst16 + std::size_t(p2) * count;
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t idx = t * 3u;
            const std::uint64_t w = take_ll3(recv_p2 + t, tag16);
            out_p2[idx]           = static_cast<std::uint16_t>(w & 0xffffu);
            if (idx + 1u < count) out_p2[idx + 1u] = static_cast<std::uint16_t>((w >> 16) & 0xffffu);
            if (idx + 2u < count) out_p2[idx + 2u] = static_cast<std::uint16_t>((w >> 32) & 0xffffu);
        }
        __syncthreads();
        auto* peer_ll2 = reinterpret_cast<std::uint64_t*>(base[p2] + peer_dst_off);
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t idx  = t * 3u;
            const std::uint16_t b0 = src16[idx];
            const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
            const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
            put_ll3(peer_ll2 + t, b0, b1, b2, tag16);
        }
        const auto* recv_p1 =
            reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(p1) * rstr);
        auto* out_p1 = dst16 + std::size_t(p1) * count;
        for (std::size_t t = t0 + tid; t < t1; t += nthr) {
            const std::size_t idx = t * 3u;
            const std::uint64_t w = take_ll3(recv_p1 + t, tag16);
            out_p1[idx]           = static_cast<std::uint16_t>(w & 0xffffu);
            if (idx + 1u < count) out_p1[idx + 1u] = static_cast<std::uint16_t>((w >> 16) & 0xffffu);
            if (idx + 2u < count) out_p1[idx + 2u] = static_cast<std::uint16_t>((w >> 32) & 0xffffu);
        }
    } else {
        for (int step = 1; step < p.world_size; ++step) {
            const int r   = (p.rank + step) % p.world_size;
            auto* peer_ll = reinterpret_cast<std::uint64_t*>(base[r] + peer_dst_off);
            for (std::size_t t = t0 + tid; t < t1; t += nthr) {
                const std::size_t idx  = t * 3u;
                const std::uint16_t b0 = src16[idx];
                const std::uint16_t b1 = (idx + 1u < count) ? src16[idx + 1u] : 0u;
                const std::uint16_t b2 = (idx + 2u < count) ? src16[idx + 2u] : 0u;
                put_ll3(peer_ll + t, b0, b1, b2, tag16);
            }
        }
        if (dst + std::size_t(p.rank) * count * 2u != src) {
            auto* my_dst = dst16 + std::size_t(p.rank) * count;
            for (std::size_t t = t0 + tid; t < t1; t += nthr) {
                const std::size_t idx = t * 3u;
                my_dst[idx]           = src16[idx];
                if (idx + 1u < count) my_dst[idx + 1u] = src16[idx + 1u];
                if (idx + 2u < count) my_dst[idx + 2u] = src16[idx + 2u];
            }
        }
        for (int r = 0; r < p.world_size; ++r) {
            if (r == p.rank) continue;
            const auto* peer_ll =
                reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(r) * rstr);
            auto* out = dst16 + std::size_t(r) * count;
            for (std::size_t t = t0 + tid; t < t1; t += nthr) {
                const std::size_t idx = t * 3u;
                const std::uint64_t w = take_ll3(peer_ll + t, tag16);
                out[idx]              = static_cast<std::uint16_t>(w & 0xffffu);
                if (idx + 1u < count) out[idx + 1u] = static_cast<std::uint16_t>((w >> 16) & 0xffffu);
                if (idx + 2u < count) out[idx + 2u] = static_cast<std::uint16_t>((w >> 32) & 0xffffu);
            }
        }
    }
}

template <bool Tier1>
__global__ void k_allgather_ll(PeerPointers p, const std::byte* src, std::byte* dst,
                               std::size_t slice_bytes, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t tag = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(tag & 1u);
    const std::size_t rstr  = Tier1 ? kLlTier1Stride : kLlTier0Stride;
    const std::size_t sstr  = Tier1 ? p.ll1_slot_stride : p.ll0_slot_stride;
    std::byte* const* base  = Tier1 ? p.ll_tier1 : p.ll_tier0;

    const std::size_t nwords = slice_bytes >> 2;
    const std::size_t pairs  = (nwords + 1u) >> 1;
    const std::size_t w0     = min(nwords, ((pairs * blk) / nblks) << 1);
    const std::size_t w1     = min(nwords, ((pairs * (blk + 1)) / nblks) << 1);
    if (w0 >= w1) return;

    const auto* src32 = reinterpret_cast<const std::uint32_t*>(src);
    auto* dst32       = reinterpret_cast<std::uint32_t*>(dst);

    const std::size_t peer_dst_off = std::size_t(slot) * sstr + std::size_t(p.rank) * rstr;
    for (int step = 1; step < p.world_size; ++step) {
        const int r   = (p.rank + step) % p.world_size;
        auto* peer_ll = reinterpret_cast<std::uint64_t*>(base[r] + peer_dst_off);
        for (std::size_t i = w0 + tid; i < w1; i += nthr) put_ll(peer_ll + i, src32[i], tag);
    }
    if (dst + std::size_t(p.rank) * slice_bytes != src) {
        auto* my_dst = dst32 + std::size_t(p.rank) * nwords;
        for (std::size_t i = w0 + tid; i < w1; i += nthr) my_dst[i] = src32[i];
    }

    const std::byte* my_slot = base[p.rank] + std::size_t(slot) * sstr;
    for (int r = 0; r < p.world_size; ++r) {
        if (r == p.rank) continue;
        const auto* peer_ll =
            reinterpret_cast<const std::uint64_t*>(my_slot + std::size_t(r) * rstr);
        auto* out = dst32 + std::size_t(r) * nwords;
        for (std::size_t i = w0 + tid; i < w1; i += nthr) out[i] = take_ll(peer_ll + i, tag);
    }
}

template <bool Tier1>
__global__ void k_reducescatter_ll(PeerPointers p, DType dtype, Reduction red,
                                   const std::byte* src, std::byte* dst, std::size_t slice_bytes,
                                   int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t tag = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(tag & 1u);
    const std::size_t rstr  = Tier1 ? kLlTier1Stride : kLlTier0Stride;
    const std::size_t sstr  = Tier1 ? p.ll1_slot_stride : p.ll0_slot_stride;
    std::byte* const* base  = Tier1 ? p.ll_tier1 : p.ll_tier0;

    const std::size_t nwords = slice_bytes >> 2;
    const std::size_t pairs  = (nwords + 1u) >> 1;
    const std::size_t w0     = min(nwords, ((pairs * blk) / nblks) << 1);
    const std::size_t w1     = min(nwords, ((pairs * (blk + 1)) / nblks) << 1);
    if (w0 >= w1) return;

    const std::size_t peer_dst_off = std::size_t(slot) * sstr + std::size_t(p.rank) * rstr;
    for (int step = 1; step < p.world_size; ++step) {
        const int r     = (p.rank + step) % p.world_size;
        const auto* s32 = reinterpret_cast<const std::uint32_t*>(src + std::size_t(r) * slice_bytes);
        auto* peer_ll   = reinterpret_cast<std::uint64_t*>(base[r] + peer_dst_off);
        for (std::size_t i = w0 + tid; i < w1; i += nthr) put_ll(peer_ll + i, s32[i], tag);
    }

    const auto* my_src32 =
        reinterpret_cast<const std::uint32_t*>(src + std::size_t(p.rank) * slice_bytes);
    auto* dst32              = reinterpret_cast<std::uint32_t*>(dst);
    const std::byte* my_slot = base[p.rank] + std::size_t(slot) * sstr;
    const bool is_max        = (red == Reduction::Max);

    if (dtype == DType::BF16) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            float a0 = 0.0f, a1 = 0.0f;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t w =
                    (r == p.rank)
                        ? my_src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                const float f0 = bf16_to_f32(static_cast<std::uint16_t>(w & 0xffffu));
                const float f1 = bf16_to_f32(static_cast<std::uint16_t>(w >> 16));
                if (r == 0) {
                    a0 = f0;
                    a1 = f1;
                } else if (is_max) {
                    a0 = fmaxf(a0, f0);
                    a1 = fmaxf(a1, f1);
                } else {
                    a0 += f0;
                    a1 += f1;
                }
            }
            dst32[i] = static_cast<std::uint32_t>(f32_to_bf16(a0)) |
                       (static_cast<std::uint32_t>(f32_to_bf16(a1)) << 16);
        }
    } else if (dtype == DType::FP32) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            float acc = 0.0f;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t raw =
                    (r == p.rank)
                        ? my_src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                const float v = __uint_as_float(raw);
                acc           = (r == 0) ? v : (is_max ? fmaxf(acc, v) : (acc + v));
            }
            dst32[i] = __float_as_uint(acc);
        }
    } else if (dtype == DType::U32) {
        for (std::size_t i = w0 + tid; i < w1; i += nthr) {
            std::uint32_t acc = 0u;
            for (int r = 0; r < p.world_size; ++r) {
                const std::uint32_t v =
                    (r == p.rank)
                        ? my_src32[i]
                        : take_ll(reinterpret_cast<const std::uint64_t*>(
                                      my_slot + std::size_t(r) * rstr) +
                                      i,
                                  tag);
                acc = (r == 0) ? v : (is_max ? max(acc, v) : (acc + v));
            }
            dst32[i] = acc;
        }
    }
}

template <bool Tier1>
__global__ void k_broadcast_ll(PeerPointers p, int root, const std::byte* src, std::byte* dst,
                               std::size_t total_bytes, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t tag = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(tag & 1u);
    const std::size_t rstr  = Tier1 ? kLlTier1Stride : kLlTier0Stride;
    const std::size_t sstr  = Tier1 ? p.ll1_slot_stride : p.ll0_slot_stride;
    std::byte* const* base  = Tier1 ? p.ll_tier1 : p.ll_tier0;

    const std::size_t nwords = total_bytes >> 2;
    const std::size_t pairs  = (nwords + 1u) >> 1;
    const std::size_t w0     = min(nwords, ((pairs * blk) / nblks) << 1);
    const std::size_t w1     = min(nwords, ((pairs * (blk + 1)) / nblks) << 1);
    if (w0 >= w1) return;

    if (p.rank == root) {
        const auto* src32         = reinterpret_cast<const std::uint32_t*>(src);
        const std::size_t dst_off = std::size_t(slot) * sstr + std::size_t(root) * rstr;
        for (int r = 0; r < p.world_size; ++r) {
            if (r == root) continue;
            auto* peer_ll = reinterpret_cast<std::uint64_t*>(base[r] + dst_off);
            for (std::size_t i = w0 + tid; i < w1; i += nthr) put_ll(peer_ll + i, src32[i], tag);
        }
        if (dst != src) {
            auto* dst32 = reinterpret_cast<std::uint32_t*>(dst);
            for (std::size_t i = w0 + tid; i < w1; i += nthr) dst32[i] = src32[i];
        }
        const std::byte* my_slot = base[root] + std::size_t(slot) * sstr;
        if (tid == 0) {
            for (int r = 0; r < p.world_size; ++r) {
                if (r == root) continue;
                (void)take_ll(reinterpret_cast<const std::uint64_t*>(
                                  my_slot + std::size_t(r) * rstr) +
                                  w0,
                              tag);
            }
        }
        __syncthreads();
    } else {
        auto* dst32         = reinterpret_cast<std::uint32_t*>(dst);
        const auto* peer_ll = reinterpret_cast<const std::uint64_t*>(
            base[p.rank] + std::size_t(slot) * sstr + std::size_t(root) * rstr);
        for (std::size_t i = w0 + tid; i < w1; i += nthr) dst32[i] = take_ll(peer_ll + i, tag);
        __syncthreads();
        if (tid == 0) {
            auto* ack = reinterpret_cast<std::uint64_t*>(
                            base[root] + std::size_t(slot) * sstr + std::size_t(p.rank) * rstr) +
                        w0;
            put_ll(ack, 1u, tag);
        }
    }
}

// ============================================================================
// Tier 2 Raw Kernels (> 512 KiB, Prefill):
// 2-step unidirectional 3-GPU ring (r->(r+1)%3 then r->(r+2)%3) for full
// ~12.6 GB/s PCIe Gen3 unidirectional link bandwidth + canonical rank order!
// ============================================================================
template <bool IsMax>
__device__ __forceinline__ void reduce_bf16_raw(const PeerPointers& p, int slot,
                                                const std::byte* local_src, std::byte* dst,
                                                std::size_t elem_offset, std::size_t elem_count,
                                                int tid, int stride) {
    const auto* loc = reinterpret_cast<const std::uint16_t*>(local_src) + elem_offset;
    auto* out       = reinterpret_cast<std::uint16_t*>(dst) + elem_offset;
    const bool vec8 =
        (((reinterpret_cast<std::uintptr_t>(loc) | reinterpret_cast<std::uintptr_t>(out)) & 15u) ==
         0u) &&
        ((elem_count & 7u) == 0u);
    const std::size_t peer_base_off = std::size_t(slot) * p.raw_slot_stride;
    if (vec8) {
        const std::size_t n8 = elem_count >> 3;
        for (std::size_t i = tid; i < n8; i += stride) {
            float acc[8];
            for (int r = 0; r < p.world_size; ++r) {
                const auto* rbuf =
                    (r == p.rank)
                        ? loc
                        : (reinterpret_cast<const std::uint16_t*>(
                               p.raw[p.rank] + peer_base_off + std::size_t(r) * p.raw_rank_stride) +
                           elem_offset);
                uint4 v = (r == p.rank)
                              ? reinterpret_cast<const uint4*>(rbuf)[i]
                              : ldcg_u4(reinterpret_cast<const uint4*>(rbuf) + i);
                const auto* w = reinterpret_cast<const std::uint16_t*>(&v);
                if (r == 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = bf16_to_f32(w[j]);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float fv = bf16_to_f32(w[j]);
                        acc[j]         = IsMax ? fmaxf(acc[j], fv) : (acc[j] + fv);
                    }
                }
            }
            uint4 ov;
            auto* ow = reinterpret_cast<std::uint16_t*>(&ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) ow[j] = f32_to_bf16(acc[j]);
            reinterpret_cast<uint4*>(out)[i] = ov;
        }
    } else {
        for (std::size_t i = tid; i < elem_count; i += stride) {
            float acc = 0.0f;
            for (int r = 0; r < p.world_size; ++r) {
                const auto* rbuf =
                    (r == p.rank)
                        ? loc
                        : (reinterpret_cast<const std::uint16_t*>(
                               p.raw[p.rank] + peer_base_off + std::size_t(r) * p.raw_rank_stride) +
                           elem_offset);
                const float fv = bf16_to_f32((r == p.rank) ? rbuf[i] : ldcg_u16(rbuf + i));
                acc            = (r == 0) ? fv : (IsMax ? fmaxf(acc, fv) : (acc + fv));
            }
            out[i] = f32_to_bf16(acc);
        }
    }
}

template <typename T, bool IsMax>
__device__ __forceinline__ void reduce_typed_raw(const PeerPointers& p, int slot,
                                                 const std::byte* local_src, std::byte* dst,
                                                 std::size_t elem_offset, std::size_t elem_count,
                                                 int tid, int stride) {
    const auto* loc                 = reinterpret_cast<const T*>(local_src) + elem_offset;
    auto* out                       = reinterpret_cast<T*>(dst) + elem_offset;
    const std::size_t peer_base_off = std::size_t(slot) * p.raw_slot_stride;
    for (std::size_t i = tid; i < elem_count; i += stride) {
        T acc{};
        for (int r = 0; r < p.world_size; ++r) {
            const auto* rbuf =
                (r == p.rank)
                    ? loc
                    : (reinterpret_cast<const T*>(p.raw[p.rank] + peer_base_off +
                                                  std::size_t(r) * p.raw_rank_stride) +
                       elem_offset);
            const T v = (r == p.rank) ? rbuf[i] : ldcg_val(rbuf + i);
            if (r == 0)
                acc = v;
            else if constexpr (IsMax)
                acc = v > acc ? v : acc;
            else
                acc = acc + v;
        }
        out[i] = acc;
    }
}

__device__ __forceinline__ void sync_step_ring(const PeerPointers& p, int slot, int g_blk,
                                               std::uint32_t seq, int send_peer, int recv_peer) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        st_release_sys(&p.flags[send_peer]->arrival[slot][g_blk][p.rank], seq);
        auto* flag = &p.flags[p.rank]->arrival[slot][g_blk][recv_peer];
        while (ld_acquire_sys(flag) < seq) {
        }
    }
    __syncthreads();
}

__global__ void k_reducescatter_raw(PeerPointers p, DType dtype, Reduction red,
                                    const std::byte* src, std::byte* dst, std::size_t slice_count,
                                    std::size_t elem_bytes, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(seq & 1u);

    const std::size_t align       = (elem_bytes == 2) ? 8 : (elem_bytes == 4 ? 4 : 1);
    const std::size_t chunks      = (slice_count + align - 1) / align;
    const std::size_t e0          = min(slice_count, ((chunks * blk) / nblks) * align);
    const std::size_t e1          = min(slice_count, ((chunks * (blk + 1)) / nblks) * align);
    const std::size_t ec          = e1 - e0;
    const std::size_t b0          = e0 * elem_bytes;
    const std::size_t bc          = ec * elem_bytes;
    const std::size_t slice_bytes = slice_count * elem_bytes;

    const std::size_t dst_off =
        std::size_t(slot) * p.raw_slot_stride + std::size_t(p.rank) * p.raw_rank_stride + b0;
    for (int step = 1; step < p.world_size; ++step) {
        const int send_peer = (p.rank + step) % p.world_size;
        const int recv_peer = (p.rank + p.world_size - step) % p.world_size;
        if (bc > 0) {
            copy_chunk(p.raw[send_peer] + dst_off, src + std::size_t(send_peer) * slice_bytes + b0,
                       bc, tid, nthr);
        }
        sync_step_ring(p, slot, g_blk, seq, send_peer, recv_peer);
    }

    if (ec == 0) return;
    const std::byte* my_src = src + std::size_t(p.rank) * slice_bytes;
    if (dtype == DType::BF16) {
        if (red == Reduction::Max)
            reduce_bf16_raw<true>(p, slot, my_src, dst, e0, ec, tid, nthr);
        else
            reduce_bf16_raw<false>(p, slot, my_src, dst, e0, ec, tid, nthr);
    } else if (dtype == DType::FP32) {
        if (red == Reduction::Max)
            reduce_typed_raw<float, true>(p, slot, my_src, dst, e0, ec, tid, nthr);
        else
            reduce_typed_raw<float, false>(p, slot, my_src, dst, e0, ec, tid, nthr);
    } else if (dtype == DType::U32) {
        if (red == Reduction::Max)
            reduce_typed_raw<std::uint32_t, true>(p, slot, my_src, dst, e0, ec, tid, nthr);
        else
            reduce_typed_raw<std::uint32_t, false>(p, slot, my_src, dst, e0, ec, tid, nthr);
    }
}

__global__ void k_allgather_raw(PeerPointers p, const std::byte* src, std::byte* dst,
                                std::size_t slice_bytes, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(seq & 1u);

    const std::size_t chunks = (slice_bytes + 15u) >> 4;
    const std::size_t b0     = min(slice_bytes, ((chunks * blk) / nblks) << 4);
    const std::size_t b1     = min(slice_bytes, ((chunks * (blk + 1)) / nblks) << 4);
    const std::size_t bc     = b1 - b0;

    const std::size_t dst_off =
        std::size_t(slot) * p.raw_slot_stride + std::size_t(p.rank) * p.raw_rank_stride + b0;
    for (int step = 1; step < p.world_size; ++step) {
        const int send_peer = (p.rank + step) % p.world_size;
        const int recv_peer = (p.rank + p.world_size - step) % p.world_size;
        if (bc > 0) copy_chunk(p.raw[send_peer] + dst_off, src + b0, bc, tid, nthr);
        sync_step_ring(p, slot, g_blk, seq, send_peer, recv_peer);
    }
    if (bc > 0) {
        if (dst + std::size_t(p.rank) * slice_bytes != src)
            copy_chunk(dst + std::size_t(p.rank) * slice_bytes + b0, src + b0, bc, tid, nthr);
        const std::size_t base_off = std::size_t(slot) * p.raw_slot_stride + b0;
        for (int r = 0; r < p.world_size; ++r) {
            if (r == p.rank) continue;
            copy_from_staging(dst + std::size_t(r) * slice_bytes + b0,
                              p.raw[p.rank] + base_off + std::size_t(r) * p.raw_rank_stride, bc,
                              tid, nthr);
        }
    }
}

__global__ void k_allreduce_raw(PeerPointers p, DType dtype, Reduction red, const std::byte* src,
                                std::byte* dst, std::size_t count, std::size_t elem_bytes,
                                int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(seq & 1u);

    const std::size_t align  = (elem_bytes == 2) ? 8 : (elem_bytes == 4 ? 4 : 1);
    const std::size_t chunks = (count + align - 1) / align;
    const std::size_t e0     = min(count, ((chunks * blk) / nblks) * align);
    const std::size_t e1     = min(count, ((chunks * (blk + 1)) / nblks) * align);
    const std::size_t ec     = e1 - e0;
    const std::size_t b0     = e0 * elem_bytes;
    const std::size_t bc     = ec * elem_bytes;

    const std::size_t dst_off =
        std::size_t(slot) * p.raw_slot_stride + std::size_t(p.rank) * p.raw_rank_stride + b0;
    for (int step = 1; step < p.world_size; ++step) {
        const int send_peer = (p.rank + step) % p.world_size;
        const int recv_peer = (p.rank + p.world_size - step) % p.world_size;
        if (bc > 0) copy_chunk(p.raw[send_peer] + dst_off, src + b0, bc, tid, nthr);
        sync_step_ring(p, slot, g_blk, seq, send_peer, recv_peer);
    }

    if (ec == 0) return;
    if (dtype == DType::BF16) {
        if (red == Reduction::Max)
            reduce_bf16_raw<true>(p, slot, src, dst, e0, ec, tid, nthr);
        else
            reduce_bf16_raw<false>(p, slot, src, dst, e0, ec, tid, nthr);
    } else if (dtype == DType::FP32) {
        if (red == Reduction::Max)
            reduce_typed_raw<float, true>(p, slot, src, dst, e0, ec, tid, nthr);
        else
            reduce_typed_raw<float, false>(p, slot, src, dst, e0, ec, tid, nthr);
    } else if (dtype == DType::U32) {
        if (red == Reduction::Max)
            reduce_typed_raw<std::uint32_t, true>(p, slot, src, dst, e0, ec, tid, nthr);
        else
            reduce_typed_raw<std::uint32_t, false>(p, slot, src, dst, e0, ec, tid, nthr);
    } else if (dtype == DType::I32) {
        if (red == Reduction::Max)
            reduce_typed_raw<std::int32_t, true>(p, slot, src, dst, e0, ec, tid, nthr);
        else
            reduce_typed_raw<std::int32_t, false>(p, slot, src, dst, e0, ec, tid, nthr);
    } else if (dtype == DType::I64) {
        if (red == Reduction::Max)
            reduce_typed_raw<std::int64_t, true>(p, slot, src, dst, e0, ec, tid, nthr);
        else
            reduce_typed_raw<std::int64_t, false>(p, slot, src, dst, e0, ec, tid, nthr);
    } else if (dtype == DType::U64) {
        if (red == Reduction::Max)
            reduce_typed_raw<std::uint64_t, true>(p, slot, src, dst, e0, ec, tid, nthr);
        else
            reduce_typed_raw<std::uint64_t, false>(p, slot, src, dst, e0, ec, tid, nthr);
    }
}


__device__ __forceinline__ void sync_step_ring2(const PeerPointers& p, int slot, int g_blk,
                                                std::uint32_t seq, int send_peer, int recv_peer) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        st_release_sys(&p.flags[send_peer]->arrival2[slot][g_blk][p.rank], seq);
        const std::uint32_t* wait_ptr = &p.flags[p.rank]->arrival2[slot][g_blk][recv_peer];
        while (ld_acquire_sys(wait_ptr) < seq) {
        }
    }
    __syncthreads();
}

// 4-step unidirectional ReduceScatter + AllGather for large BF16 Sum AllReduce (>256 KiB).
// Sends 4/3 * bytes total (vs 2 * bytes all-to-all) with zero bidirectional PCIe contention.
__global__ void k_allreduce_raw_rsag_uni(PeerPointers p, const std::byte* src, std::byte* dst,
                                         std::size_t count, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(seq & 1u);

    // Partition count into W 8-BF16 (16-byte) aligned slices.
    const std::size_t n8 = count >> 3;
    std::size_t s_beg[kMaxRanks], s_end[kMaxRanks];
    for (int r = 0; r < p.world_size; ++r) {
        s_beg[r] = ((n8 * r) / p.world_size) << 3;
        s_end[r] = ((n8 * (r + 1)) / p.world_size) << 3;
    }
    const std::size_t my_send_base =
        std::size_t(slot) * p.raw_slot_stride + std::size_t(p.rank) * p.raw_rank_stride;

    // Phase 1 (Reduce-Scatter): send peer sp's slice to peer sp, one unidirectional hop at a time.
    for (int step = 1; step < p.world_size; ++step) {
        const int sp = (p.rank + step) % p.world_size;
        const int rp = (p.rank + p.world_size - step) % p.world_size;
        const std::size_t len8 = (s_end[sp] - s_beg[sp]) >> 3;
        const std::size_t e0   = s_beg[sp] + (((len8 * blk) / nblks) << 3);
        const std::size_t e1   = s_beg[sp] + (((len8 * (blk + 1)) / nblks) << 3);
        const std::size_t b0   = e0 * 2u;
        const std::size_t bc   = (e1 - e0) * 2u;
        if (bc > 0) copy_chunk(p.raw[sp] + my_send_base + b0, src + b0, bc, tid, nthr);
        sync_step_ring(p, slot, g_blk, seq, sp, rp);
    }

    // Reduce own slice [m0, m1) into dst in exact rank order (0..W-1).
    const std::size_t my_len8 = (s_end[p.rank] - s_beg[p.rank]) >> 3;
    const std::size_t m0      = s_beg[p.rank] + (((my_len8 * blk) / nblks) << 3);
    const std::size_t m1      = s_beg[p.rank] + (((my_len8 * (blk + 1)) / nblks) << 3);
    if (m1 > m0) reduce_bf16_raw<false>(p, slot, src, dst, m0, m1 - m0, tid, nthr);
    __syncthreads();

    // Phase 2 (All-Gather): send reduced own slice [m0, m1) to each peer (disjoint from Phase 1).
    const std::size_t mb0 = m0 * 2u;
    const std::size_t mbc = (m1 - m0) * 2u;
    for (int step = 1; step < p.world_size; ++step) {
        const int sp = (p.rank + step) % p.world_size;
        const int rp = (p.rank + p.world_size - step) % p.world_size;
        if (mbc > 0) copy_chunk(p.raw[sp] + my_send_base + mb0, dst + mb0, mbc, tid, nthr);
        sync_step_ring2(p, slot, g_blk, seq, sp, rp);
    }

    // Copy each peer's reduced slice into dst.
    const std::size_t slot_base = std::size_t(slot) * p.raw_slot_stride;
    for (int r = 0; r < p.world_size; ++r) {
        if (r == p.rank) continue;
        const std::size_t len8 = (s_end[r] - s_beg[r]) >> 3;
        const std::size_t e0   = s_beg[r] + (((len8 * blk) / nblks) << 3);
        const std::size_t e1   = s_beg[r] + (((len8 * (blk + 1)) / nblks) << 3);
        const std::size_t b0   = e0 * 2u;
        const std::size_t bc   = (e1 - e0) * 2u;
        if (bc > 0) {
            copy_from_staging(dst + b0,
                              p.raw[p.rank] + slot_base + std::size_t(r) * p.raw_rank_stride + b0,
                              bc, tid, nthr);
        }
    }
}

__global__ void k_broadcast_raw(PeerPointers p, int root, const std::byte* src, std::byte* dst,
                                std::size_t total_bytes, int blk_base) {
    const int blk   = int(blockIdx.x);
    const int g_blk = blk_base + blk;
    const int nblks = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int nthr  = int(blockDim.x);

    const std::uint32_t seq = begin_seq(p.flags[p.rank], g_blk);
    const int slot          = int(seq & 1u);

    const std::size_t chunks = (total_bytes + 15u) >> 4;
    const std::size_t b0     = min(total_bytes, ((chunks * blk) / nblks) << 4);
    const std::size_t b1     = min(total_bytes, ((chunks * (blk + 1)) / nblks) << 4);
    const std::size_t bc     = b1 - b0;

    if (p.rank == root) {
        if (bc > 0) {
            const std::size_t dst_off =
                std::size_t(slot) * p.raw_slot_stride + std::size_t(root) * p.raw_rank_stride + b0;
            for (int r = 0; r < p.world_size; ++r) {
                if (r == root) continue;
                copy_chunk(p.raw[r] + dst_off, src + b0, bc, tid, nthr);
            }
            if (dst != src) copy_chunk(dst + b0, src + b0, bc, tid, nthr);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            for (int r = 0; r < p.world_size; ++r) {
                if (r == root) continue;
                st_release_sys(&p.flags[r]->arrival[slot][g_blk][root], seq);
            }
            for (int r = 0; r < p.world_size; ++r) {
                if (r == root) continue;
                while (ld_acquire_sys(&p.flags[root]->arrival[slot][g_blk][r]) < seq) {
                }
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            while (ld_acquire_sys(&p.flags[p.rank]->arrival[slot][g_blk][root]) < seq) {
            }
        }
        __syncthreads();
        if (bc > 0) {
            const std::size_t src_off =
                std::size_t(slot) * p.raw_slot_stride + std::size_t(root) * p.raw_rank_stride + b0;
            copy_from_staging(dst + b0, p.raw[p.rank] + src_off, bc, tid, nthr);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) st_release_sys(&p.flags[root]->arrival[slot][g_blk][p.rank], seq);
    }
}

} // namespace

void launch_collective(const PeerPointers& peers, const CollectiveCall& call, const void* source,
                       void* destination, cudaStream_t stream) {
    const std::size_t elem_bytes  = dtype_size(call.dtype);
    const std::size_t slice_bytes = call.count * elem_bytes;
    constexpr int kThreads        = 256;
    const auto* src               = static_cast<const std::byte*>(source);
    auto* dst                     = static_cast<std::byte*>(destination);

    const bool use_ll = (slice_bytes <= kTier1AMaxBytes) && ((slice_bytes & 3u) == 0u);
    if (use_ll) {
        const bool tier1   = slice_bytes > kTier0MaxBytes;
        const int blocks   = tier1 ? kTier1ABlocks : kTier0Blocks;
        const int blk_base = tier1 ? kTier0Blocks : 0;
        switch (call.operation) {
        case Collective::AllReduce:
            if (call.dtype == DType::BF16 && tier1) {
                if (call.reduction == Reduction::Max)
                    k_allreduce_bf16_ll3<true, true><<<blocks, kThreads, 0, stream>>>(
                        peers, src, dst, call.count, blk_base);
                else
                    k_allreduce_bf16_ll3<true, false><<<blocks, kThreads, 0, stream>>>(
                        peers, src, dst, call.count, blk_base);
            } else if (call.dtype == DType::BF16 && !tier1) {
                if (call.reduction == Reduction::Max)
                    k_allreduce_bf16_ll3<false, true><<<blocks, kThreads, 0, stream>>>(
                        peers, src, dst, call.count, blk_base);
                else
                    k_allreduce_bf16_ll3<false, false><<<blocks, kThreads, 0, stream>>>(
                        peers, src, dst, call.count, blk_base);
            } else if (tier1) {
                k_allreduce_ll<true><<<blocks, kThreads, 0, stream>>>(
                    peers, call.dtype, call.reduction, src, dst, slice_bytes, blk_base);
            } else {
                k_allreduce_ll<false><<<blocks, kThreads, 0, stream>>>(
                    peers, call.dtype, call.reduction, src, dst, slice_bytes, blk_base);
            }
            break;
        case Collective::ReduceScatter:
            if (tier1)
                k_reducescatter_ll<true><<<blocks, kThreads, 0, stream>>>(
                    peers, call.dtype, call.reduction, src, dst, slice_bytes, blk_base);
            else
                k_reducescatter_ll<false><<<blocks, kThreads, 0, stream>>>(
                    peers, call.dtype, call.reduction, src, dst, slice_bytes, blk_base);
            break;
        case Collective::AllGather:
            if (call.dtype == DType::BF16) {
                if (tier1)
                    k_allgather_bf16_ll3<true><<<blocks, kThreads, 0, stream>>>(
                        peers, src, dst, call.count, blk_base);
                else
                    k_allgather_bf16_ll3<false><<<blocks, kThreads, 0, stream>>>(
                        peers, src, dst, call.count, blk_base);
            } else if (tier1) {
                k_allgather_ll<true><<<blocks, kThreads, 0, stream>>>(peers, src, dst, slice_bytes,
                                                                      blk_base);
            } else {
                k_allgather_ll<false><<<blocks, kThreads, 0, stream>>>(peers, src, dst, slice_bytes,
                                                                       blk_base);
            }
            break;
        case Collective::Broadcast:
            if (tier1)
                k_broadcast_ll<true><<<blocks, kThreads, 0, stream>>>(
                    peers, int(call.root), src, dst, slice_bytes, blk_base);
            else
                k_broadcast_ll<false><<<blocks, kThreads, 0, stream>>>(
                    peers, int(call.root), src, dst, slice_bytes, blk_base);
            break;
        default:
            throw std::invalid_argument("volta_p2p: unsupported collective");
        }
    } else {
        const bool tier1b  = slice_bytes <= kTier1BMaxBytes;
        const int blocks   = tier1b ? kTier1BBlocks : kTier2Blocks;
        const int blk_base = tier1b ? (kTier0Blocks + kTier1ABlocks)
                                    : (kTier0Blocks + kTier1ABlocks + kTier1BBlocks);
        switch (call.operation) {
        case Collective::AllReduce:
            if (!tier1b && call.dtype == DType::BF16 && call.reduction == Reduction::Sum &&
                peers.world_size == 3 && ((slice_bytes & 15u) == 0u)) {
                k_allreduce_raw_rsag_uni<<<blocks, kThreads, 0, stream>>>(
                    peers, src, dst, call.count, blk_base);
            } else {
                k_allreduce_raw<<<blocks, kThreads, 0, stream>>>(
                    peers, call.dtype, call.reduction, src, dst, call.count, elem_bytes, blk_base);
            }
            break;
        case Collective::ReduceScatter:
            k_reducescatter_raw<<<blocks, kThreads, 0, stream>>>(
                peers, call.dtype, call.reduction, src, dst, call.count, elem_bytes, blk_base);
            break;
        case Collective::AllGather:
            k_allgather_raw<<<blocks, kThreads, 0, stream>>>(peers, src, dst, slice_bytes,
                                                             blk_base);
            break;
        case Collective::Broadcast:
            k_broadcast_raw<<<blocks, kThreads, 0, stream>>>(peers, int(call.root), src, dst,
                                                             slice_bytes, blk_base);
            break;
        default:
            throw std::invalid_argument("volta_p2p: unsupported collective");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::distributed::volta_p2p
