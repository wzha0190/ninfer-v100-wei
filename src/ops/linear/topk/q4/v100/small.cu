#include "core/device.h"
#include "ninfer/ops/volta_fused.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/linear/topk/dispatch.h"
#include "ops/linear/topk/keys/dispatch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// Register bitonic network from ninfer-v100-fast de8baafa. Compare the full
// score/id key so exact ties keep the global vocabulary ordering.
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

// Native Volta QPN HMMA Q4_G64_FP16 proposal head + register bitonic Top-16.
// Supports both row_split_k128_v1 (Prepacked=false) and load-time coalesced VoltaQpn (Prepacked=true),
// with optional GroupMajor FP16 staged activations (UseGm=true).
template <int K, int Tiles, bool Prepacked, bool UseGm>
__global__ __launch_bounds__(128, Tiles == 1 ? 8 : 4) void q4_mapped_volta_qpn_topk(
    const __nv_bfloat16* __restrict__ hidden, const uint4* __restrict__ gm_hidden,
    const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ scales,
    const std::int32_t* __restrict__ ids, std::uint64_t* __restrict__ keys, int rows,
    int valid_rows, int row_begin, int padded_groups, int columns) {
    constexpr int kGroupK   = 64;
    constexpr int kCodeB    = 32;
    constexpr int kGroups   = K / kGroupK; // 80 (k=5120) or 32 (k=2048)
    constexpr int kSplitK   = 4;
    constexpr int kBlk      = 2; // 2 groups = 64 code bytes + 4 scale bytes per lane
    constexpr int kRowsTile = 8;
    constexpr int kColsCta  = 32;
    static_assert(kGroups % (kSplitK * kBlk) == 0);

    __shared__ float cs[kSplitK][Tiles * kRowsTile][kColsCta];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int row0  = static_cast<int>(blockIdx.x) * kColsCta;
    const int col   = row0 + qp * 8 + r;
    const bool good = col < rows;

    const int g0   = warp * (kGroups / kSplitK);
    const int gend = g0 + (kGroups / kSplitK);

    const std::uint8_t* crow =
        codes + static_cast<std::int64_t>(good ? col : 0) * padded_groups * kCodeB;
    const std::uint16_t* srow = scales + static_cast<std::int64_t>(good ? col : 0) * padded_groups;

    const auto* codes_pre =
        reinterpret_cast<const uint4*>(codes) +
        static_cast<std::int64_t>(blockIdx.x) * padded_groups * 64 + lane;
    const std::uint16_t* scales_pre =
        scales + static_cast<std::int64_t>(blockIdx.x) * padded_groups * 32 + lane;

    float c[Tiles][8];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) c[tile][i] = 0.0f;
    }

    const half2 bias = __half2half2(__ushort_as_half(0x6408)); // 1032.0f
    uint4 cw[2 * kBlk];
    std::uint16_t scv[kBlk];

    for (int gb = g0; gb < gend; gb += kBlk) {
        if constexpr (Prepacked) {
#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                const int g   = gb + e;
                cw[2 * e]     = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64);
                cw[2 * e + 1] = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64 + 32);
                scv[e] = good ? __ldcs(scales_pre + static_cast<std::int64_t>(g) * 32)
                              : static_cast<std::uint16_t>(0);
            }
        } else {
#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                const int g           = gb + e;
                const std::uint8_t* p = crow + static_cast<std::int64_t>(g) * kCodeB;
                cw[2 * e]             = __ldg(reinterpret_cast<const uint4*>(p));
                cw[2 * e + 1]         = __ldg(reinterpret_cast<const uint4*>(p + 16));
            }
            const std::uint32_t sc_pair =
                good ? __ldg(reinterpret_cast<const std::uint32_t*>(srow + gb)) : 0u;
            scv[0] = static_cast<std::uint16_t>(sc_pair & 0xffffu);
            scv[1] = static_cast<std::uint16_t>(sc_pair >> 16);
        }

#pragma unroll
        for (int e = 0; e < kBlk; ++e) {
            const int g                  = gb + e;
            const half2 sc2              = __half2half2(__ushort_as_half(scv[e]));
            const std::uint32_t words[8] = {cw[2 * e].x,     cw[2 * e].y,     cw[2 * e].z,
                                            cw[2 * e].w,     cw[2 * e + 1].x, cw[2 * e + 1].y,
                                            cw[2 * e + 1].z, cw[2 * e + 1].w};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const std::uint32_t p4 = words[w] ^ 0x88888888u;
                half2 b[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t byte = (p4 >> (8 * j)) & 0xffu;
                    const std::uint32_t bits =
                        ((byte & 0x0fu) | ((byte & 0xf0u) << 12)) | 0x64006400u;
                    b[j] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&bits), bias), sc2);
                }
                const auto* bv = reinterpret_cast<const unsigned*>(b);
                if constexpr (UseGm) {
                    const int group16 = g * 4 + (w >> 1);
                    const int khalf   = w & 1;
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        const std::int64_t idx =
                            ((static_cast<std::int64_t>(group16) * Tiles + tile) * 2 + khalf) * 8 +
                            r;
                        const uint4 raw = __ldg(gm_hidden + idx);
                        const auto* av  = reinterpret_cast<const unsigned*>(&raw);
                        volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                        volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
                    }
                } else {
                    const int kbase = g * kGroupK + w * 8;
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        const int token = tile * kRowsTile + r;
                        half2 a[4];
                        if (token < columns) {
                            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                                hidden + static_cast<std::int64_t>(token) * K + kbase));
                            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 fv = __bfloat1622float2(pairs[j]);
                                a[j]            = __floats2half2_rn(fv.x, fv.y);
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) a[j] = __half2half2(__ushort_as_half(0));
                        }
                        const auto* av = reinterpret_cast<const unsigned*>(a);
                        volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                        volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
                    }
                }
            }
        }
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
    const int id        = in_vocab ? (ids ? ids[row0 + lane] : (row_begin + row0 + lane)) : 0;
    for (int t = warp; t < columns; t += kSplitK) {
        const float score =
            cs[0][t][lane] + cs[1][t][lane] + cs[2][t][lane] + cs[3][t][lane];
        const auto key    = in_vocab ? common::score_id_order_key(score, id) : 0ull;
        const auto sorted = sort_key(key, lane);
        if (lane < kLinearTopK) {
            keys[(static_cast<std::int64_t>(t) * gridDim.x + blockIdx.x) * kLinearTopK + lane] =
                sorted;
        }
    }
}

template <int K, int Tiles, bool Prepacked, bool UseGm>
void launch_topk_q4_volta_impl(const Tensor& hidden, const uint4* gm_hidden, const Weight& head,
                               const Tensor* id_map, const LinearTopKWorkspace& workspace,
                               int row_begin, int valid_rows, int padded_groups, int columns,
                               cudaStream_t stream) {
    q4_mapped_volta_qpn_topk<K, Tiles, Prepacked, UseGm>
        <<<workspace.producer_groups, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden.data), gm_hidden,
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const std::uint16_t*>(head.scales),
            id_map ? static_cast<const std::int32_t*>(id_map->data) : nullptr,
            static_cast<std::uint64_t*>(workspace.partial_keys.data), head.n, valid_rows,
            row_begin, padded_groups, columns);
}

template <int K, bool Prepacked>
void dispatch_topk_q4_volta_gm(const Tensor& hidden, const uint4* gm_hidden, const Weight& head,
                               const Tensor* id_map, const LinearTopKWorkspace& workspace,
                               int row_begin, int valid_rows, int padded_groups, int columns,
                               cudaStream_t stream) {
    if (gm_hidden) {
        if (columns <= 8)
            launch_topk_q4_volta_impl<K, 1, Prepacked, true>(hidden, gm_hidden, head, id_map,
                                                             workspace, row_begin, valid_rows,
                                                             padded_groups, columns, stream);
        else
            launch_topk_q4_volta_impl<K, 2, Prepacked, true>(hidden, gm_hidden, head, id_map,
                                                             workspace, row_begin, valid_rows,
                                                             padded_groups, columns, stream);
    } else {
        if (columns <= 8)
            launch_topk_q4_volta_impl<K, 1, Prepacked, false>(hidden, nullptr, head, id_map,
                                                              workspace, row_begin, valid_rows,
                                                              padded_groups, columns, stream);
        else
            launch_topk_q4_volta_impl<K, 2, Prepacked, false>(hidden, nullptr, head, id_map,
                                                              workspace, row_begin, valid_rows,
                                                              padded_groups, columns, stream);
    }
}

void launch_topk_q4_volta_range(const Tensor& hidden, const Weight& head, const Tensor* id_map,
                                const LinearTopKWorkspace& workspace, int row_begin, int domain,
                                cudaStream_t stream) {
    const int columns       = hidden.ne[1];
    const int valid_rows    = id_map ? head.n : std::min(head.n, std::max(0, domain - row_begin));
    const int padded_groups = head.padded_shape[1] / 64;
    const bool prepacked    = head.layout == QuantLayout::VoltaQpn;
    const auto* gm_hidden   = static_cast<const uint4*>(
        volta_stage_bf16_to_gm(hidden.data, head.k, columns, stream));
    if (head.k == 2048) {
        if (prepacked)
            dispatch_topk_q4_volta_gm<2048, true>(hidden, gm_hidden, head, id_map, workspace,
                                                  row_begin, valid_rows, padded_groups, columns,
                                                  stream);
        else
            dispatch_topk_q4_volta_gm<2048, false>(hidden, gm_hidden, head, id_map, workspace,
                                                   row_begin, valid_rows, padded_groups, columns,
                                                   stream);
    } else {
        if (prepacked)
            dispatch_topk_q4_volta_gm<kLinearTopKHidden, true>(
                hidden, gm_hidden, head, id_map, workspace, row_begin, valid_rows, padded_groups,
                columns, stream);
        else
            dispatch_topk_q4_volta_gm<kLinearTopKHidden, false>(
                hidden, gm_hidden, head, id_map, workspace, row_begin, valid_rows, padded_groups,
                columns, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_topk_q4_volta_small(const Tensor& hidden, const Weight& head, const Tensor* id_map,
                                const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    launch_topk_q4_volta_range(hidden, head, id_map, workspace, 0, kLinearTopKFullValidRows,
                               stream);
}

void topk_keys::launch_v100_q4(const Tensor& hidden, const Weight& head, int begin, int domain,
                               const topk_keys::Workspace& workspace, cudaStream_t stream) {
    launch_topk_q4_volta_range(hidden, head, nullptr, workspace.candidates, begin, domain, stream);
}

} // namespace ninfer::ops::detail
