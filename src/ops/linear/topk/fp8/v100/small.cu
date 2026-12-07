#include "core/device.h"
#include "ninfer/ops/volta_fused.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/linear/topk/dispatch.h"
#include "ops/linear/topk/keys/dispatch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

__device__ __forceinline__ std::uint64_t sort_key(std::uint64_t key, int lane) {
#pragma unroll
    for (int span = 2; span <= 32; span <<= 1) {
#pragma unroll
        for (int stride = span >> 1; stride; stride >>= 1) {
            const auto peer = __shfl_xor_sync(0xffffffffu, key, stride);
            const bool high = ((lane & span) == 0) == ((lane & stride) == 0);
            key             = high ? max(key, peer) : min(key, peer);
        }
    }
    return key;
}

// Branchless E4M3 quad decode -> 2 half2 scaled by 2^-8 (restored once in FP32 epilogue).
__device__ __forceinline__ void decode_fp8_quad_scaled(unsigned word, half2& lo, half2& hi) {
    const unsigned p0 = __byte_perm(word, word, 0x0110);
    const unsigned p1 = __byte_perm(word, word, 0x2332);
    const unsigned v0 = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    const unsigned v1 = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    lo                = *reinterpret_cast<const half2*>(&v0);
    hi                = *reinterpret_cast<const half2*>(&v1);
}

// Native Volta QPN HMMA.884 FP8_E4M3FN_ROW_BF16 proposal head + register bitonic Top-16.
// Processes 128 rows per CTA (4 x 32-row QPN tiles) to match kLinearTopKGroupedRows=128,
// cutting partial-key workspace and merge work by 4x while maximizing L1 reuse of hidden.
template <int K, int Tiles, bool Prepacked, bool UseGm>
__global__ __launch_bounds__(128, Tiles == 1 ? 8 : 4) void fp8_volta_qpn_topk(
    const __nv_bfloat16* __restrict__ hidden, const uint4* __restrict__ gm_hidden,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    std::uint64_t* __restrict__ keys, int rows, int valid_rows, int row_begin, int columns) {
    constexpr int kGroupK   = 16;
    constexpr int kGroups   = K / kGroupK; // 128 (K=2048) or 320 (K=5120)
    constexpr int kSplitK   = 4;
    constexpr int kBlk      = 4;
    constexpr int kRowsTile = 8;
    constexpr int kColsTile = 32;
    constexpr int kRowTiles = 4; // 4 * 32 = 128 rows per CTA
    static_assert(kGroups % (kSplitK * kBlk) == 0);

    __shared__ float cs[kSplitK][Tiles * kRowsTile][kColsTile];
    __shared__ std::uint64_t best[Tiles * kRowsTile][kLinearTopK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int g0   = warp * (kGroups / kSplitK);
    const int gend = g0 + (kGroups / kSplitK);

    for (int rt = 0; rt < kRowTiles; ++rt) {
        const int tile_idx = static_cast<int>(blockIdx.x) * kRowTiles + rt;
        const int row0     = tile_idx * kColsTile;
        if (row0 >= valid_rows) break;
        const int col   = row0 + qp * 8 + r;
        const bool good = col < rows;

        const std::uint8_t* crow = codes + static_cast<std::int64_t>(good ? col : 0) * K;
        const auto* codes_pre =
            reinterpret_cast<const uint4*>(codes) +
            static_cast<std::int64_t>(tile_idx) * kGroups * 32 +
            static_cast<std::int64_t>(g0) * 32 + lane;
        const uint4* gp =
            UseGm ? (gm_hidden + static_cast<std::int64_t>(g0) * (Tiles * 16) + r) : nullptr;

        float c[Tiles][8]{};
        uint4 cw[kBlk];

        for (int gb = g0; gb < gend; gb += kBlk) {
            if constexpr (Prepacked) {
#pragma unroll
                for (int e = 0; e < kBlk; ++e) {
                    cw[e] = __ldcs(codes_pre + e * 32);
                }
                codes_pre += kBlk * 32;
            } else {
#pragma unroll
                for (int e = 0; e < kBlk; ++e) {
                    cw[e] = __ldcs(reinterpret_cast<const uint4*>(crow + (gb + e) * kGroupK));
                }
            }

#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                half2 b[8];
                decode_fp8_quad_scaled(cw[e].x, b[0], b[1]);
                decode_fp8_quad_scaled(cw[e].y, b[2], b[3]);
                decode_fp8_quad_scaled(cw[e].z, b[4], b[5]);
                decode_fp8_quad_scaled(cw[e].w, b[6], b[7]);
                const auto* bv = reinterpret_cast<const unsigned*>(b);

                if constexpr (UseGm) {
                    const uint4* gptr = gp + e * (Tiles * 16);
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        const uint4 raw0 = __ldg(gptr + tile * 16);
                        const uint4 raw1 = __ldg(gptr + tile * 16 + 8);
                        const auto* av0  = reinterpret_cast<const unsigned*>(&raw0);
                        const auto* av1  = reinterpret_cast<const unsigned*>(&raw1);
                        volta_qpn_mma(c[tile], av0[0], av0[1], bv[0], bv[1]);
                        volta_qpn_mma(c[tile], av0[2], av0[3], bv[2], bv[3]);
                        volta_qpn_mma(c[tile], av1[0], av1[1], bv[4], bv[5]);
                        volta_qpn_mma(c[tile], av1[2], av1[3], bv[6], bv[7]);
                    }
                } else {
                    const int kbase = (gb + e) * kGroupK;
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        const int token = tile * kRowsTile + r;
                        half2 a0[4], a1[4];
                        if (token < columns) {
                            const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(
                                hidden + static_cast<std::int64_t>(token) * K + kbase));
                            const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(
                                hidden + static_cast<std::int64_t>(token) * K + kbase + 8));
                            const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
                            const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 f0 = __bfloat1622float2(p0[j]);
                                const float2 f1 = __bfloat1622float2(p1[j]);
                                a0[j]           = __floats2half2_rn(f0.x, f0.y);
                                a1[j]           = __floats2half2_rn(f1.x, f1.y);
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                a0[j] = __half2half2(__ushort_as_half(0));
                                a1[j] = __half2half2(__ushort_as_half(0));
                            }
                        }
                        const auto* av0 = reinterpret_cast<const unsigned*>(a0);
                        const auto* av1 = reinterpret_cast<const unsigned*>(a1);
                        volta_qpn_mma(c[tile], av0[0], av0[1], bv[0], bv[1]);
                        volta_qpn_mma(c[tile], av0[2], av0[3], bv[2], bv[3]);
                        volta_qpn_mma(c[tile], av1[0], av1[1], bv[4], bv[5]);
                        volta_qpn_mma(c[tile], av1[2], av1[3], bv[6], bv[7]);
                    }
                }
            }
            if constexpr (UseGm) gp += kBlk * (Tiles * 16);
        }

#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cl    = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                cs[warp][tile * kRowsTile + token][qp * 8 + cl] = c[tile][i];
            }
        }
        __syncthreads();

        const bool in_vocab = (row0 + lane < valid_rows);
        const float sc      = in_vocab ? (__bfloat162float(scales[row0 + lane]) * 256.0f) : 0.0f;
        for (int t = warp; t < columns; t += kSplitK) {
            const float score =
                (cs[0][t][lane] + cs[1][t][lane] + cs[2][t][lane] + cs[3][t][lane]) * sc;
            const auto key    = in_vocab ? common::score_id_order_key(score, row_begin + row0 + lane) : 0ull;
            const auto sorted = sort_key(key, lane);
            if (rt == 0) {
                if (lane < kLinearTopK) best[t][lane] = sorted;
            } else {
                const auto candidate = (lane < kLinearTopK) ? sorted : best[t][lane - kLinearTopK];
                const auto merged    = sort_key(candidate, lane);
                if (lane < kLinearTopK) best[t][lane] = merged;
            }
        }
        __syncthreads();
    }

    const int block_row0 = static_cast<int>(blockIdx.x) * (kRowTiles * kColsTile);
    for (int t = warp; t < columns; t += kSplitK) {
        if (lane < kLinearTopK) {
            keys[(static_cast<std::int64_t>(t) * gridDim.x + blockIdx.x) * kLinearTopK + lane] =
                (block_row0 < valid_rows) ? best[t][lane] : 0ull;
        }
    }
}

template <int K, int Tiles, bool Prepacked, bool UseGm>
void launch_topk_fp8_volta_impl(const Tensor& hidden, const uint4* gm_hidden, const Weight& head,
                                const LinearTopKWorkspace& workspace, int row_begin, int valid_rows,
                                int columns, cudaStream_t stream) {
    fp8_volta_qpn_topk<K, Tiles, Prepacked, UseGm><<<workspace.producer_groups, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data), gm_hidden,
        static_cast<const std::uint8_t*>(head.qdata),
        static_cast<const __nv_bfloat16*>(head.scales),
        static_cast<std::uint64_t*>(workspace.partial_keys.data), head.n, valid_rows, row_begin,
        columns);
    CUDA_CHECK(cudaGetLastError());
}

template <int K, bool Prepacked>
void dispatch_topk_fp8_volta_gm(const Tensor& hidden, const uint4* gm_hidden, const Weight& head,
                                const LinearTopKWorkspace& workspace, int row_begin, int valid_rows,
                                int columns, cudaStream_t stream) {
    if (gm_hidden) {
        if (columns <= 8)
            launch_topk_fp8_volta_impl<K, 1, Prepacked, true>(hidden, gm_hidden, head, workspace,
                                                              row_begin, valid_rows, columns,
                                                              stream);
        else
            launch_topk_fp8_volta_impl<K, 2, Prepacked, true>(hidden, gm_hidden, head, workspace,
                                                              row_begin, valid_rows, columns,
                                                              stream);
    } else {
        if (columns <= 8)
            launch_topk_fp8_volta_impl<K, 1, Prepacked, false>(hidden, nullptr, head, workspace,
                                                               row_begin, valid_rows, columns,
                                                               stream);
        else
            launch_topk_fp8_volta_impl<K, 2, Prepacked, false>(hidden, nullptr, head, workspace,
                                                               row_begin, valid_rows, columns,
                                                               stream);
    }
}

void launch_topk_fp8_volta_range(const Tensor& hidden, const Weight& head,
                                 const LinearTopKWorkspace& workspace, int row_begin, int domain,
                                 cudaStream_t stream) {
    const int columns     = hidden.ne[1];
    const int valid_rows  = std::min(head.n, std::max(0, domain - row_begin));
    const bool prepacked  = head.layout == QuantLayout::VoltaQpn;
    const auto* gm_hidden = static_cast<const uint4*>(
        volta_stage_bf16_to_gm(hidden.data, head.k, columns, stream));
    if (head.k == 2048) {
        if (prepacked)
            dispatch_topk_fp8_volta_gm<2048, true>(hidden, gm_hidden, head, workspace, row_begin,
                                                   valid_rows, columns, stream);
        else
            dispatch_topk_fp8_volta_gm<2048, false>(hidden, gm_hidden, head, workspace, row_begin,
                                                    valid_rows, columns, stream);
    } else {
        if (prepacked)
            dispatch_topk_fp8_volta_gm<5120, true>(hidden, gm_hidden, head, workspace, row_begin,
                                                   valid_rows, columns, stream);
        else
            dispatch_topk_fp8_volta_gm<5120, false>(hidden, gm_hidden, head, workspace, row_begin,
                                                    valid_rows, columns, stream);
    }
}

} // namespace

void launch_topk_fp8_volta_small(const Tensor& hidden, const Weight& head, const Tensor*,
                                 const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    launch_topk_fp8_volta_range(hidden, head, workspace, 0, kLinearTopKFullValidRows, stream);
}

void topk_keys::launch_v100_fp8(const Tensor& hidden, const Weight& head, int begin, int domain,
                                const topk_keys::Workspace& workspace, cudaStream_t stream) {
    launch_topk_fp8_volta_range(hidden, head, workspace.candidates, begin, domain, stream);
}

} // namespace ninfer::ops::detail
