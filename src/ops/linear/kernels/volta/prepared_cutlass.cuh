#pragma once
#include "ops/linear/kernels/volta/prepared_activation.cuh"
#include "ops/linear/swiglu/paired_output.cuh"
#include "cutlass/gemm/device/gemm.h"
#include <stdexcept>

namespace ninfer::ops::detail {

template <class Operands>
__global__ void volta_decode_weight(Operands p, half* weights) {
    const int v = int(blockIdx.x) * 256 + threadIdx.x;
    if (v >= p.rows * (p.k / 8)) return;
    const int row = v / (p.k / 8), k = (v % (p.k / 8)) * 8;
    __align__(16) half result[8];
    if constexpr (std::is_same_v<Operands, Nvfp4A16Operands>) {
        const unsigned word = __ldg(
            reinterpret_cast<const unsigned*>(p.codes + std::int64_t(row) * (p.k / 2) + k / 2));
        const unsigned code = p.scales[volta_nvfp4_scale(row, k / 16, p.k)];
        const half2 sc      = volta_fp8_pair(code, code);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned bits =
                ((word << (12 - 4 * j)) & 0x80008000u) |
                (j < 3 ? (word << (9 - 4 * j)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
            const half2 val = __hmul2(
                __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.f)), sc);
            result[j]     = __low2half(val);
            result[j + 4] = __high2half(val);
        }
    } else {
        const uint2 words =
            __ldg(reinterpret_cast<const uint2*>(p.codes + std::int64_t(row) * p.k + k));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half2 val = volta_fp8_pair(words.x >> (j * 8), words.y >> (j * 8));
            result[j]       = __low2half(val);
            result[j + 4]   = __high2half(val);
        }
    }
    reinterpret_cast<uint4*>(weights)[v] = *reinterpret_cast<const uint4*>(result);
}

template <class Operands>
__global__ void volta_decode_packed_weight(Operands p, half* weights) {
    __shared__ __align__(16) half tile[32][136];
    const int row_block = int(blockIdx.x) / (p.k / 128);
    const int k_block   = int(blockIdx.x) % (p.k / 128);
    const int i         = row_block * 32 * (p.k / 16) + (k_block * 8 + int(threadIdx.x) / 32) * 32 +
                  int(threadIdx.x) % 32;
    const int lane = i % 32, group = (i / 32) % (p.k / 16);
    const int row = i / (32 * (p.k / 16)) * 32 + (lane / 4 % 4) * 8 + lane % 4 + (lane / 16) * 4;
    __align__(16) half2 result[8];
    if constexpr (volta_nvfp4_v<Operands>) {
        const uint2 raw     = __ldg(reinterpret_cast<const uint2*>(p.codes + std::int64_t(i) * 8));
        const unsigned code = p.scales[i];
        const half2 scale   = volta_fp8_pair(code, code);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned word = j < 4 ? raw.x : raw.y;
            const int shift     = j % 4;
            const unsigned bits =
                ((word << (12 - 4 * shift)) & 0x80008000u) |
                (shift < 3 ? (word << (9 - 4 * shift)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
            result[j] = __hmul2(
                __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.f)), scale);
        }
    } else {
        const uint4 raw   = __ldg(reinterpret_cast<const uint4*>(p.codes + std::int64_t(i) * 16));
        const auto* words = reinterpret_cast<const unsigned*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            result[j] =
                volta_fp8_pair(words[j / 2] >> (j % 2 * 16), words[j / 2] >> (j % 2 * 16 + 8));
    }
    auto* dst = reinterpret_cast<uint4*>(&tile[row % 32][(group % 8) * 16]);
    dst[0]    = reinterpret_cast<const uint4*>(result)[0];
    dst[1]    = reinterpret_cast<const uint4*>(result)[1];
    __syncthreads();
#pragma unroll
    for (int item = 0; item < 2; ++item) {
        const int linear = int(threadIdx.x) * 8 + item * 2048;
        const int r = linear / 128, c = linear % 128;
        *reinterpret_cast<uint4*>(weights + std::int64_t(row_block * 32 + r) * p.k + k_block * 128 +
                                  c) = *reinterpret_cast<const uint4*>(&tile[r][c]);
    }
}

template <class Operands>
__global__ void volta_decode_packed_weight_k64(Operands p, half* weights) {
    __shared__ __align__(16) half tile[32][72];
    const int k_blocks  = p.k / 64;
    const int row_block = int(blockIdx.x) / k_blocks;
    const int k_block   = int(blockIdx.x) % k_blocks;
    const int i         = row_block * 32 * (p.k / 16) + (k_block * 4 + int(threadIdx.x) / 32) * 32 +
                  int(threadIdx.x) % 32;
    const int lane = i % 32, group = (i / 32) % (p.k / 16);
    const int row = i / (32 * (p.k / 16)) * 32 + (lane / 4 % 4) * 8 + lane % 4 + (lane / 16) * 4;
    __align__(16) half2 result[8];
    if constexpr (volta_nvfp4_v<Operands>) {
        const uint2 raw     = __ldg(reinterpret_cast<const uint2*>(p.codes + std::int64_t(i) * 8));
        const unsigned code = p.scales[i];
        const half2 scale   = volta_fp8_pair(code, code);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned word = j < 4 ? raw.x : raw.y;
            const int shift     = j % 4;
            const unsigned bits =
                ((word << (12 - 4 * shift)) & 0x80008000u) |
                (shift < 3 ? (word << (9 - 4 * shift)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
            result[j] = __hmul2(
                __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.f)), scale);
        }
    } else {
        const uint4 raw   = __ldg(reinterpret_cast<const uint4*>(p.codes + std::int64_t(i) * 16));
        const auto* words = reinterpret_cast<const unsigned*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            result[j] =
                volta_fp8_pair(words[j / 2] >> (j % 2 * 16), words[j / 2] >> (j % 2 * 16 + 8));
    }
    auto* dst = reinterpret_cast<uint4*>(&tile[row % 32][(group % 4) * 16]);
    dst[0]    = reinterpret_cast<const uint4*>(result)[0];
    dst[1]    = reinterpret_cast<const uint4*>(result)[1];
    __syncthreads();
#pragma unroll
    for (int item = 0; item < 2; ++item) {
        const int linear = int(threadIdx.x) * 8 + item * 1024;
        const int r = linear / 64, c = linear % 64;
        *reinterpret_cast<uint4*>(weights + std::int64_t(row_block * 32 + r) * p.k + k_block * 64 +
                                  c) = *reinterpret_cast<const uint4*>(&tile[r][c]);
    }
}

template <class Operands>
__device__ float volta_finish_value(Operands p, VoltaPreparedActivation prepared,
                                    const float* values, int row, int token) {
    const auto& tile = prepared.tiles[token];
    float value      = values[std::int64_t(token) * p.rows + row] * volta_inverse_scale(tile.scale);
    value            = volta_correct(p, row, 0, value, tile.residuals);
    return value * volta_weight_factor(p, row);
}

// Exceptional rows keep full BF16 range. A warp cooperates on each dot product
// so a dense correction does not serialize the entire K dimension in one thread.
template <class Operands>
__device__ float volta_fallback_dot(Operands p, int row, int token) {
    float value = 0.f;
    for (int k = threadIdx.x % 32; k < p.k; k += 32)
        value = fmaf(__bfloat162float(p.x[std::int64_t(token) * p.k + k]), volta_weight(p, row, k),
                     value);
    for (int step = 16; step; step /= 2) value += __shfl_down_sync(0xffffffffu, value, step);
    return value * volta_weight_factor(p, row);
}

template <class Operands>
__device__ __forceinline__ float4 volta_weight_factor4(Operands p, int row) {
    if constexpr (volta_nvfp4_v<Operands>) {
        return make_float4(p.alpha, p.alpha, p.alpha, p.alpha);
    } else {
        const uint2 raw  = __ldg(reinterpret_cast<const uint2*>(p.scales + row));
        const auto* pair = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0  = __bfloat1622float2(pair[0]);
        const float2 f1  = __bfloat1622float2(pair[1]);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

template <bool Paired, class Operands, class Output, class Epilogue>
__global__ void volta_finish_gemm_vec4(Operands p, VoltaPreparedActivation prepared,
                                       const float* __restrict__ values, Output output,
                                       Epilogue epilogue) {
    const int token  = int(blockIdx.y);
    const int rows   = Paired ? p.rows / 2 : p.rows;
    const auto& tile = prepared.tiles[token];
    if (tile.fallback) {
        for (int row = int(blockIdx.x) * 1024 + int(threadIdx.x) / 32;
             row < min(rows, int(blockIdx.x + 1) * 1024); row += 8) {
            const float value = volta_fallback_dot(p, row, token);
            if constexpr (Paired) {
                const float up = volta_fallback_dot(p, row + rows, token);
                if ((threadIdx.x & 31) == 0) epilogue.apply_pair(output, row, token, value, up);
            } else if ((threadIdx.x & 31) == 0) {
                output.store(row, token, epilogue.apply(row, token, value));
            }
        }
        return;
    }
    const int row = (int(blockIdx.x) * 256 + int(threadIdx.x)) * 4;
    if (row >= rows) return;
    if (tile.residuals.count != 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float value = volta_finish_value(p, prepared, values, row + j, token);
            if constexpr (Paired)
                epilogue.apply_pair(output, row + j, token, value,
                                    volta_finish_value(p, prepared, values, row + j + rows, token));
            else
                output.store(row + j, token, epilogue.apply(row + j, token, value));
        }
        return;
    }
    const float inv          = volta_inverse_scale(tile.scale);
    const std::int64_t base  = std::int64_t(token) * p.rows + row;
    const float4 v0          = *reinterpret_cast<const float4*>(values + base);
    const float4 wf0         = volta_weight_factor4(p, row);
    const float g0           = v0.x * inv * wf0.x;
    const float g1           = v0.y * inv * wf0.y;
    const float g2           = v0.z * inv * wf0.z;
    const float g3           = v0.w * inv * wf0.w;
    if constexpr (Paired) {
        const float4 v1  = *reinterpret_cast<const float4*>(values + base + rows);
        const float4 wf1 = volta_weight_factor4(p, row + rows);
        const __nv_bfloat162 o0 =
            __floats2bfloat162_rn(common::silu(g0) * (v1.x * inv * wf1.x),
                                  common::silu(g1) * (v1.y * inv * wf1.y));
        const __nv_bfloat162 o1 =
            __floats2bfloat162_rn(common::silu(g2) * (v1.z * inv * wf1.z),
                                  common::silu(g3) * (v1.w * inv * wf1.w));
        *reinterpret_cast<uint2*>(output.at(row, token)) = make_uint2(
            *reinterpret_cast<const std::uint32_t*>(&o0),
            *reinterpret_cast<const std::uint32_t*>(&o1));
    } else {
        const auto* res_ptr = epilogue.residual.data +
                              std::int64_t(token) * epilogue.residual.leading_dim +
                              epilogue.residual.row_begin + row;
        const uint2 cur         = *reinterpret_cast<const uint2*>(res_ptr);
        const auto* cb          = reinterpret_cast<const __nv_bfloat162*>(&cur);
        const float2 c0         = __bfloat1622float2(cb[0]);
        const float2 c1         = __bfloat1622float2(cb[1]);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(g0 + c0.x, g1 + c0.y);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(g2 + c1.x, g3 + c1.y);
        *reinterpret_cast<uint2*>(output.at(row, token)) = make_uint2(
            *reinterpret_cast<const std::uint32_t*>(&o0),
            *reinterpret_cast<const std::uint32_t*>(&o1));
    }
}

template <bool Paired, class Operands, class Output, class Epilogue>
__global__ void volta_finish_gemm(Operands p, VoltaPreparedActivation prepared, const float* values,
                                  Output output, Epilogue epilogue) {
    constexpr int Items = Paired ? 1 : 8;
    const int token     = blockIdx.y;
    const int rows      = Paired ? p.rows / 2 : p.rows;
    const auto& tile    = prepared.tiles[token];
    if (tile.fallback) {
        for (int row = int(blockIdx.x) * (256 * Items) + threadIdx.x / 32;
             row < min(rows, int(blockIdx.x + 1) * (256 * Items)); row += 8) {
            const float value = volta_fallback_dot(p, row, token);
            if constexpr (Paired) {
                const float up = volta_fallback_dot(p, row + rows, token);
                if (threadIdx.x % 32 == 0) epilogue.apply_pair(output, row, token, value, up);
            } else if (threadIdx.x % 32 == 0)
                output.store(row, token, epilogue.apply(row, token, value));
        }
        return;
    }
    const float inv          = volta_inverse_scale(tile.scale);
    const bool has_residuals = tile.residuals.count != 0;
    const std::int64_t tbase = std::int64_t(token) * p.rows;
    for (int item = 0; item < Items; ++item) {
        const int row = int(blockIdx.x) * (256 * Items) + threadIdx.x + item * 256;
        if (row >= rows) return;
        float value = values[tbase + row] * inv;
        if (has_residuals) value = volta_correct(p, row, 0, value, tile.residuals);
        value *= volta_weight_factor(p, row);
        if constexpr (Paired) {
            float up = values[tbase + row + rows] * inv;
            if (has_residuals) up = volta_correct(p, row + rows, 0, up, tile.residuals);
            up *= volta_weight_factor(p, row + rows);
            epilogue.apply_pair(output, row, token, value, up);
        } else {
            output.store(row, token, epilogue.apply(row, token, value));
        }
    }
}

template <int TileN>
using VoltaGemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor, cutlass::half_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm70,
    cutlass::gemm::GemmShape<128, TileN, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<8, 8, 4>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 2>;

template <bool Paired, class Operands, class Output, class Epilogue>
void launch_volta_prepared_gemm(Operands p, Output output, Epilogue epilogue,
                                VoltaPreparedActivation prepared, half* weight, float* values,
                                cudaStream_t stream) {
    volta_prepare_activation<1><<<p.tokens, 128, 0, stream>>>(p.x, p.k, p.tokens, prepared);
    if constexpr (volta_packed_v<Operands>) {
        if ((p.k & 127) == 0)
            volta_decode_packed_weight<<<(p.rows * (p.k / 16) + 255) / 256, 256, 0, stream>>>(
                p, weight);
        else
            volta_decode_packed_weight_k64<<<(p.rows / 32) * (p.k / 64), 128, 0, stream>>>(
                p, weight);
    }
    else
        volta_decode_weight<<<(p.rows * (p.k / 8) + 255) / 256, 256, 0, stream>>>(p, weight);
    const auto run_gemm = [&]<int TileN>() {
        using Kernel = VoltaGemm<TileN>;
        typename Kernel::Arguments args{{p.tokens, p.rows, p.k},
                                        {reinterpret_cast<cutlass::half_t*>(prepared.values), p.k},
                                        {reinterpret_cast<cutlass::half_t*>(weight), p.k},
                                        {values, p.rows},
                                        {values, p.rows},
                                        {1.f, 0.f},
                                        1};
        Kernel gemm;
        if (gemm(args, nullptr, stream) != cutlass::Status::kSuccess)
            throw std::runtime_error("Volta GEMM launch failed");
    };
    if (p.rows >= 12288 || p.tokens < 1024)
        run_gemm.template operator()<128>();
    else
        run_gemm.template operator()<256>();
    const int rows = Paired ? p.rows / 2 : p.rows;
    if constexpr (std::is_same_v<Output, LinearBf16Output> &&
                  ((Paired && std::is_same_v<Epilogue, SwiGluPairEpilogue>) ||
                   (!Paired && std::is_same_v<Epilogue, LinearResidualAddEpilogue>))) {
        bool aligned = (rows & 3) == 0 && (p.rows & 3) == 0;
        if constexpr (!Paired)
            aligned = aligned && (epilogue.residual.leading_dim & 3) == 0 &&
                      (epilogue.residual.row_begin & 3) == 0;
        if (aligned) {
            volta_finish_gemm_vec4<Paired>
                <<<dim3((rows / 4 + 255) / 256, p.tokens), 256, 0, stream>>>(
                    p, prepared, values, output, epilogue);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    constexpr int Items = Paired ? 1 : 8;
    volta_finish_gemm<Paired>
        <<<dim3((rows + 256 * Items - 1) / (256 * Items), p.tokens), 256, 0, stream>>>(
            p, prepared, values, output, epilogue);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
