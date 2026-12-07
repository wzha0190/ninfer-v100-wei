#pragma once

#include "ops/linear/kernels/volta/prepared.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

using Shape       = SwiGLUH2048I512E256K8;
namespace grouped = block_scaled::clamped;

inline constexpr int kDecode        = 1;
inline constexpr int kSingleBlock   = 64;
inline constexpr int kDecodeGrouped = 64;
inline constexpr int kSliceTokens   = 2048;

inline constexpr std::array kAllocationBoundaries{kDecode + 1, kDecodeGrouped, kDecodeGrouped + 1,
                                                  128,         512,            513};

inline int job_columns(int tokens) { return tokens <= kDecodeGrouped ? 8 : (tokens <= 512 ? 32 : 64); }

struct Storage {
    grouped::Storage experts;
    float* activation_fp32         = nullptr;
    std::uint16_t* x_fp16          = nullptr;
    float* x_scale                 = nullptr;
    std::uint8_t* x_fallback       = nullptr;
    float* product_fp32            = nullptr;
    std::uint16_t* product_fp16    = nullptr;
    float* product_scale           = nullptr;
    std::uint8_t* product_fallback = nullptr;
    Tensor shared_product;
    Tensor shared_output;
    VoltaLinearScratch shared_gate_scratch;
    VoltaLinearScratch shared_down_scratch;
};

template <class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile& profile, const SwiGLUProfile* shared, int tokens,
                 ExpertSubsetKind subset) {
    Storage s{};
    constexpr int H = Shape::hidden, E = Shape::experts, K = Shape::top_k;
    const int I     = profile.intermediate;
    const int assignments = K * tokens;

    if (shared) {
        const int si     = shared->intermediate;
        s.shared_product = arena.alloc(DType::BF16, {si, tokens}, 256);
        s.shared_output  = arena.alloc(DType::BF16, {H, tokens}, 256);
        // Shared gate_up and down execute sequentially and share their Volta scratch window.
        s.shared_gate_scratch = allocate_volta_linear(arena, 2 * si, H, tokens);
        s.shared_down_scratch = allocate_volta_linear(arena, H, si, tokens);
    }

    if (subset == ExpertSubsetKind::None) return s;

    if (tokens == kDecode) {
        s.activation_fp32 =
            static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}, 256).data);
        return s;
    }

    const auto ints = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}, 256).data);
    };
    const int cols = job_columns(tokens);
    const int jobs = assignments / cols + std::min(E, assignments);
    auto& e        = s.experts;
    e.groups       = {ints(E),
                      ints(E + 1),
                      tokens > kSingleBlock ? ints(E) : nullptr,
                      ints(jobs),
                      ints(jobs),
                      ints(1),
                      ints(assignments),
                      nullptr,
                      nullptr};
    e.routed_sum   = static_cast<float*>(arena.alloc(DType::FP32, {H, tokens}, 256).data);

    s.x_fp16     = static_cast<std::uint16_t*>(arena.alloc(DType::FP16, {H, tokens}, 256).data);
    s.x_scale    = static_cast<float*>(arena.alloc(DType::FP32, {tokens}, 256).data);
    s.x_fallback = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(tokens), 256).data);

    s.product_fp32 = static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}, 256).data);
    s.product_fp16 =
        static_cast<std::uint16_t*>(arena.alloc(DType::FP16, {I, assignments}, 256).data);
    s.product_scale = static_cast<float*>(arena.alloc(DType::FP32, {assignments}, 256).data);
    s.product_fallback =
        static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(assignments), 256).data);
    return s;
}

void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& storage, TokenValidity validity,
            CudaExecutionView execution, bool programmatic = false, bool shared_prepared = false);

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, ExpertSubset subset,
                                  const Tensor& coefficient, const routing::RouteStorage& router,
                                  const Storage& storage, TokenValidity validity,
                                  CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
