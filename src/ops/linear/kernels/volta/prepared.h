#pragma once
#include "core/layout.h"
#include <cuda_runtime_api.h>
#include "core/weight.h"
#include <algorithm>
#include <cstdlib>
#include <span>

namespace ninfer::ops::detail {

// Scratch lasts until the stream finishes this projection. No persistent
// expansion or allocation occurs inside the CUDA implementation.
struct VoltaLinearScratch {
    void* activations = nullptr;
    void* metadata    = nullptr;
    void* weights     = nullptr;
    float* results    = nullptr;
};

inline constexpr int kVoltaTokenCapacity = 2048;

inline constexpr int volta_row_capacity(int rows) { return rows > 34816 ? 8192 : rows; }

inline constexpr std::size_t kVoltaActivationTileBytes = 528;

// Narrow-N (<= 2048 rows), T <= 8 projections with K at or above this width use the split-K
// kernel (4 K slices) so all 80 SMs participate. Pass 4C lowered the default from 4096 to 1024
// (TP-sharded GDN output projections, K = 1408/1408/1280): 12.23-12.27 vs 12.27-12.34 ms per
// DFlash2 round on all three ranks. NINFER_SPLITK_MINK=4096 restores the Pass 4A selection.
inline int volta_splitk_min_k() {
    static const int value = [] {
        const char* v = std::getenv("NINFER_SPLITK_MINK");
        const int parsed = v ? std::atoi(v) : 0;
        return parsed > 0 ? parsed : 1024;
    }();
    return value;
}

template <class Allocator>
VoltaLinearScratch allocate_volta_linear(Allocator& arena, int n, int k, int tokens) {
    tokens = std::min(tokens, kVoltaTokenCapacity);
    n      = volta_row_capacity(n);
    VoltaLinearScratch out;
    out.activations = arena.alloc_bytes(std::size_t(k) * tokens * 2, 256).data;
    out.metadata    = arena.alloc_bytes(std::size_t(tokens) * kVoltaActivationTileBytes, 256).data;
    if (tokens >= 128) {
        out.weights = arena.alloc_bytes(std::size_t(n) * k * 2, 256).data;
        out.results = static_cast<float*>(arena.alloc_bytes(std::size_t(n) * tokens * 4, 256).data);
    } else if (tokens <= 8 && n <= 2048 && k >= volta_splitk_min_k()) {
        out.results =
            static_cast<float*>(arena.alloc_bytes(std::size_t(n) * tokens * 4 * 4, 256).data);
    }
    return out;
}

inline std::size_t volta_linear_capacity(int n, int k, int tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_volta_linear(layout, n, k, tokens);
    std::size_t peak = layout.peak_bytes(1);
    if (tokens > 8 && tokens < 128 && n <= 2048 && k >= volta_splitk_min_k()) {
        WorkspaceLayoutBuilder small_layout;
        (void)allocate_volta_linear(small_layout, n, k, 8);
        peak = std::max(peak, small_layout.peak_bytes(1));
    }
    return peak;
}

void volta_linear_projection(const Tensor&, const Weight&, std::span<const Tensor>,
                             VoltaLinearScratch, cudaStream_t);
void volta_linear_add(const Tensor&, const Weight&, Tensor&, VoltaLinearScratch, cudaStream_t);
void volta_linear_swiglu(const Tensor&, const Weight&, Tensor&, VoltaLinearScratch, cudaStream_t);
} // namespace ninfer::ops::detail
