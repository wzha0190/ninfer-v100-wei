#pragma once
#include <cstdlib>

#include "core/device.h"
#include "ninfer/ops/volta_fused.h"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/kernels/q8/q8_operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Native Volta quadpair-split-N W8 (Q8_G32_FP16 RowSplit or prepacked VoltaQpn) x BF16/GM-FP16 GEMM.
// Each CTA computes 32 output rows (or 16 gate + 16 up rows when Paired=true) across up to
// Tiles*8 tokens, splitting K across SplitK warps.
template <int Tiles, int SplitK, bool Paired, bool Prepacked, bool UseGm, class Output,
          class Epilogue>
__global__ __launch_bounds__(SplitK * 32,
                             (32 / SplitK / Tiles) > 0 ? (32 / SplitK / Tiles) : 1) void
volta_q8_qpn_kernel(Q8LinearOperands p, const uint4* __restrict__ gm_x, Output output,
                    Epilogue epilogue, int token_offset) {
    constexpr int kColsPerCta = 32;
    constexpr int kRowsTile   = 8;
    constexpr int kGroupK     = 32;
    constexpr int kBlk        = 4; // 4 groups = 128 code bytes + 8 scale bytes per lane
    constexpr int kThreads    = SplitK * 32;
    static_assert(Tiles == 1 || Tiles == 2);
    static_assert(SplitK == 4 || SplitK == 8 || SplitK == 16);

    __shared__ float cs[SplitK][Tiles * kRowsTile * kColsPerCta];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int groups       = p.k / kGroupK;
    const int total_blocks = (groups + kBlk - 1) / kBlk;
    const int base_blocks  = total_blocks / SplitK;
    const int rem_blocks   = total_blocks % SplitK;
    const int b0           = warp * base_blocks + (warp < rem_blocks ? warp : rem_blocks);
    const int bend         = b0 + base_blocks + (warp < rem_blocks ? 1 : 0);

    float c[Tiles][8];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) c[tile][i] = 0.0f;
    }

    const half2 bias = __half2half2(__ushort_as_half(0x6480)); // 1152.0f
    uint4 cw[2 * kBlk];
    std::uint16_t scv[kBlk];

    if constexpr (Prepacked) {
        // Prepacked layout: codes [N/32 tile][K/128 block][8 16B slices][lane],
        // scales [N/32 tile][K/128 block][lane] x 4 FP16.
        // For Paired=true (rows % 64 == 0), qp 0..1 read gate half-tile and qp 2..3 read up half-tile.
        const int src_tile =
            Paired ? ((qp >= 2 ? (p.rows >> 6) : 0) + (static_cast<int>(blockIdx.x) >> 1))
                   : static_cast<int>(blockIdx.x);
        const int src_lane =
            Paired ? ((lane & ~12) | ((((static_cast<int>(blockIdx.x) & 1) << 1) | (qp & 1)) << 2))
                   : lane;
        const std::int64_t packed_code_tile =
            static_cast<std::int64_t>(src_tile) * total_blocks * 8 * 32 + src_lane;
        const std::int64_t packed_scale_tile =
            static_cast<std::int64_t>(src_tile) * total_blocks * 32 + src_lane;
        const auto* codes_u4  = reinterpret_cast<const uint4*>(p.codes) + packed_code_tile;
        const auto* scales_u2 = reinterpret_cast<const uint2*>(p.scales) + packed_scale_tile;
        for (int b = b0; b < bend; ++b) {
            const std::int64_t cbase = static_cast<std::int64_t>(b) * 256;
#pragma unroll
            for (int s = 0; s < 2 * kBlk; ++s) {
                cw[s] = __ldcs(codes_u4 + cbase + s * 32);
            }
            const uint2 packed = __ldcs(scales_u2 + static_cast<std::int64_t>(b) * 32);
            const auto* sc     = reinterpret_cast<const std::uint16_t*>(&packed);
#pragma unroll
            for (int e = 0; e < kBlk; ++e) scv[e] = sc[e];

#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                const int g                  = b * kBlk + e;
                const half2 sc2              = __half2half2(__ushort_as_half(scv[e]));
                const std::uint32_t words[8] = {cw[2 * e].x,     cw[2 * e].y,     cw[2 * e].z,
                                                cw[2 * e].w,     cw[2 * e + 1].x, cw[2 * e + 1].y,
                                                cw[2 * e + 1].z, cw[2 * e + 1].w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const std::uint32_t w0 = words[2 * u] ^ 0x80808080u;
                    const std::uint32_t w1 = words[2 * u + 1] ^ 0x80808080u;
                    half2 bv_h[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const std::uint32_t src = (j < 2) ? w0 : w1;
                        const int shift         = (j & 1) * 16;
                        const std::uint32_t bits =
                            (((src >> shift) & 0xffu) | (((src >> shift) & 0xff00u) << 8)) |
                            0x64006400u;
                        bv_h[j] =
                            __hmul2(__hsub2(*reinterpret_cast<const half2*>(&bits), bias), sc2);
                    }
                    const auto* bv = reinterpret_cast<const unsigned*>(bv_h);
                    if constexpr (UseGm) {
                        const int group16 = g * 2 + (u >> 1);
                        const int khalf   = u & 1;
#pragma unroll
                        for (int tile = 0; tile < Tiles; ++tile) {
                            const std::int64_t idx =
                                ((static_cast<std::int64_t>(group16) * Tiles + tile) * 2 + khalf) *
                                    8 +
                                r;
                            const uint4 raw = __ldg(gm_x + idx);
                            const auto* av  = reinterpret_cast<const unsigned*>(&raw);
                            volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                            volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
                        }
                    } else {
                        const int kbase = g * kGroupK + u * 8;
#pragma unroll
                        for (int tile = 0; tile < Tiles; ++tile) {
                            const int token = tile * kRowsTile + r;
                            half2 a[4];
                            if (token < p.tokens) {
                                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                                    p.x + static_cast<std::int64_t>(token) * p.k + kbase));
                                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float2 fv = __bfloat1622float2(pairs[j]);
                                    a[j]            = __floats2half2_rn(fv.x, fv.y);
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    a[j] = __half2half2(__ushort_as_half(0));
                            }
                            const auto* av = reinterpret_cast<const unsigned*>(a);
                            volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                            volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
                        }
                    }
                }
            }
        }
    } else {
        const int local_col = qp * 8 + r;
        const int col       = Paired ? (static_cast<int>(blockIdx.x) * 16 + (local_col & 15) +
                                        (local_col >= 16 ? p.rows / 2 : 0))
                                     : (static_cast<int>(blockIdx.x) * kColsPerCta + local_col);
        const bool good     = col < p.rows;
        const int padded_g  = p.padded_k / kGroupK;
        const int g0        = b0 * kBlk;
        const int gend      = min(bend * kBlk, groups);
        const std::uint8_t* crow =
            p.codes + static_cast<std::int64_t>(good ? col : 0) * p.padded_k;
        const std::uint16_t* srow = reinterpret_cast<const std::uint16_t*>(p.scales) +
                                    static_cast<std::int64_t>(good ? col : 0) * padded_g;
        for (int gb = g0; gb < gend; gb += kBlk) {
            const int blk  = min(kBlk, gend - gb);
            const int last = gend - 1;
#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                const int g           = min(gb + e, last);
                const std::uint8_t* q = crow + static_cast<std::int64_t>(g) * kGroupK;
                cw[2 * e]             = __ldg(reinterpret_cast<const uint4*>(q));
                cw[2 * e + 1]         = __ldg(reinterpret_cast<const uint4*>(q + 16));
            }
            if (blk == kBlk && (gb % kBlk) == 0) {
                const uint2 packed = __ldg(reinterpret_cast<const uint2*>(srow + gb));
                const auto* sc     = reinterpret_cast<const std::uint16_t*>(&packed);
#pragma unroll
                for (int e = 0; e < kBlk; ++e) scv[e] = good ? sc[e] : static_cast<std::uint16_t>(0);
            } else {
#pragma unroll
                for (int e = 0; e < kBlk; ++e) {
                    const int g = min(gb + e, last);
                    scv[e]      = good ? srow[g] : static_cast<std::uint16_t>(0);
                }
            }

            for (int e = 0; e < blk; ++e) {
                const int g                  = gb + e;
                const half2 sc2              = __half2half2(__ushort_as_half(scv[e]));
                const std::uint32_t words[8] = {cw[2 * e].x,     cw[2 * e].y,     cw[2 * e].z,
                                                cw[2 * e].w,     cw[2 * e + 1].x, cw[2 * e + 1].y,
                                                cw[2 * e + 1].z, cw[2 * e + 1].w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const std::uint32_t w0 = words[2 * u] ^ 0x80808080u;
                    const std::uint32_t w1 = words[2 * u + 1] ^ 0x80808080u;
                    half2 bv_h[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const std::uint32_t src = (j < 2) ? w0 : w1;
                        const int shift         = (j & 1) * 16;
                        const std::uint32_t bits =
                            (((src >> shift) & 0xffu) | (((src >> shift) & 0xff00u) << 8)) |
                            0x64006400u;
                        bv_h[j] =
                            __hmul2(__hsub2(*reinterpret_cast<const half2*>(&bits), bias), sc2);
                    }
                    const auto* bv = reinterpret_cast<const unsigned*>(bv_h);
                    if constexpr (UseGm) {
                        const int group16 = g * 2 + (u >> 1);
                        const int khalf   = u & 1;
#pragma unroll
                        for (int tile = 0; tile < Tiles; ++tile) {
                            const std::int64_t idx =
                                ((static_cast<std::int64_t>(group16) * Tiles + tile) * 2 + khalf) *
                                    8 +
                                r;
                            const uint4 raw = __ldg(gm_x + idx);
                            const auto* av  = reinterpret_cast<const unsigned*>(&raw);
                            volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                            volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
                        }
                    } else {
                        const int kbase = g * kGroupK + u * 8;
#pragma unroll
                        for (int tile = 0; tile < Tiles; ++tile) {
                            const int token = tile * kRowsTile + r;
                            half2 a[4];
                            if (token < p.tokens) {
                                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                                    p.x + static_cast<std::int64_t>(token) * p.k + kbase));
                                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float2 fv = __bfloat1622float2(pairs[j]);
                                    a[j]            = __floats2half2_rn(fv.x, fv.y);
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    a[j] = __half2half2(__ushort_as_half(0));
                            }
                            const auto* av = reinterpret_cast<const unsigned*>(a);
                            volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                            volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
                        }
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
            cs[warp][(tile * kRowsTile + token) * kColsPerCta + qp * 8 + cl] = c[tile][i];
        }
    }
    __syncthreads();

    if constexpr (Paired) {
        for (int e = tid; e < p.tokens * 16; e += kThreads) {
            const int token = e >> 4;
            const int local = e & 15;
            const int row   = static_cast<int>(blockIdx.x) * 16 + local;
            if (row < p.rows / 2) {
                float gate = 0.0f, up = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) {
                    gate += cs[w][token * kColsPerCta + local];
                    up += cs[w][token * kColsPerCta + local + 16];
                }
                epilogue.apply_pair(output, row, token_offset + token, gate, up);
            }
        }
    } else {
        for (int e = tid; e < p.tokens * kColsPerCta; e += kThreads) {
            const int token = e / kColsPerCta;
            const int local = e % kColsPerCta;
            const int row   = static_cast<int>(blockIdx.x) * kColsPerCta + local;
            if (row < p.rows) {
                float val = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) val += cs[w][e];
                output.store(row, token_offset + token,
                             epilogue.apply(row, token_offset + token, val));
            }
        }
    }
}

template <int Tiles, int SplitK, bool Paired, bool Prepacked, bool UseGm, class Output,
          class Epilogue>
void launch_q8_qpn_kernel(const Q8LinearOperands& operands, const uint4* gm_x, Output output,
                          Epilogue epilogue, int token_offset, cudaStream_t stream) {
    const unsigned grid = static_cast<unsigned>((operands.rows + 31) / 32);
    volta_q8_qpn_kernel<Tiles, SplitK, Paired, Prepacked, UseGm>
        <<<grid, SplitK * 32, 0, stream>>>(operands, gm_x, output, epilogue, token_offset);
}

// Narrow (<= 2048-row) decode projections with K at or above this width use 16 K-split warps
// per CTA: with only 64 CTAs on 80 SMs, more warps per CTA raise memory-level parallelism.
// NINFER_Q8_WIDE_SPLIT_MINK overrides it (a large value restores the 8-warp selection).
inline int q8_wide_split_min_k() {
    static const int value = [] {
        const char* v = std::getenv("NINFER_Q8_WIDE_SPLIT_MINK");
        const int parsed = v ? std::atoi(v) : 0;
        return parsed > 0 ? parsed : 4096;
    }();
    return value;
}

template <int Tiles, bool Paired, bool Prepacked, bool UseGm, class Output, class Epilogue>
void dispatch_q8_qpn_tiles(const Q8LinearOperands& operands, const uint4* gm_x, Output output,
                           Epilogue epilogue, int token_offset, cudaStream_t stream) {
    if (operands.rows >= 16384) {
        launch_q8_qpn_kernel<Tiles, 4, Paired, Prepacked, UseGm>(operands, gm_x, output, epilogue,
                                                                 token_offset, stream);
    } else if (Tiles == 1 && ((operands.rows <= 8192 && operands.k >= 16384) ||
                              (operands.rows <= 2048 && operands.k >= q8_wide_split_min_k()))) {
        launch_q8_qpn_kernel<Tiles, 16, Paired, Prepacked, UseGm>(operands, gm_x, output, epilogue,
                                                                  token_offset, stream);
    } else {
        launch_q8_qpn_kernel<Tiles, 8, Paired, Prepacked, UseGm>(operands, gm_x, output, epilogue,
                                                                 token_offset, stream);
    }
}

template <bool Paired, bool Prepacked, class Output, class Epilogue>
void dispatch_q8_qpn_gm(const Q8LinearOperands& chunk, const uint4* gm_x, Output output,
                        Epilogue epilogue, int off, cudaStream_t stream) {
    if (gm_x) {
        if (chunk.tokens <= 8)
            dispatch_q8_qpn_tiles<1, Paired, Prepacked, true>(chunk, gm_x, output, epilogue, off,
                                                              stream);
        else
            dispatch_q8_qpn_tiles<2, Paired, Prepacked, true>(chunk, gm_x, output, epilogue, off,
                                                              stream);
    } else {
        if (chunk.tokens <= 8)
            dispatch_q8_qpn_tiles<1, Paired, Prepacked, false>(chunk, nullptr, output, epilogue,
                                                               off, stream);
        else
            dispatch_q8_qpn_tiles<2, Paired, Prepacked, false>(chunk, nullptr, output, epilogue,
                                                               off, stream);
    }
}

template <bool Paired = false, class Output, class Epilogue>
void launch_volta_q8_qpn(const Tensor& x, const Weight& w, Output output, Epilogue epilogue,
                         cudaStream_t stream) {
    const auto base = q8_linear_operands(x, w);
    validate_q8_operands(base);
    const bool prepacked = w.layout == QuantLayout::VoltaQpn;
    if (prepacked) {
        if ((base.rows % (Paired ? 64 : 32)) != 0 || (base.k % 128) != 0 ||
            base.padded_k != base.k) {
            throw std::invalid_argument("Volta Q8 QPN prepacked: unsupported aligned geometry");
        }
    }
    for (int off = 0; off < base.tokens; off += 16) {
        Q8LinearOperands chunk = base;
        chunk.x                = base.x + static_cast<std::int64_t>(off) * base.k;
        chunk.tokens           = (base.tokens - off) < 16 ? (base.tokens - off) : 16;
        const auto* gm_x       = static_cast<const uint4*>(
            volta_stage_bf16_to_gm(chunk.x, chunk.k, chunk.tokens, stream));
        if (prepacked)
            dispatch_q8_qpn_gm<Paired, true>(chunk, gm_x, output, epilogue, off, stream);
        else
            dispatch_q8_qpn_gm<Paired, false>(chunk, gm_x, output, epilogue, off, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
