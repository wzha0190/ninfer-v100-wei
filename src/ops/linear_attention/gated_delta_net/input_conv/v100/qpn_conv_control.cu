#include "ops/linear_attention/gated_delta_net/input_conv/v100/qpn_conv_control.h"

#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/kernels/volta/prepared_qpn.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::gdn_v100 {
namespace {

constexpr int kInputRows = 2048;
template <int ValueHeads> inline constexpr int kGdnWarps = (ValueHeads <= 16) ? 8 : 4;

struct ControlOperands {
    const __nv_bfloat16* a_weights;
    const __nv_bfloat16* b_weights;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

template <int ValueHeads, int Tokens, class Publish>
__global__ __launch_bounds__(kGdnWarps<ValueHeads> * 32, ValueHeads <= 16 ? 3 : 5)
void volta_gdn_qpn_conv_control_kernel(
    VoltaPackedFp8 p, ControlOperands ctrl, GdnConvEpilogue<Publish> conv, __nv_bfloat16* z_base) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    constexpr int kWarps         = kGdnWarps<ValueHeads>;
    constexpr int kHeads         = ValueHeads;
    constexpr int kValueRows     = ValueHeads * 128;
    constexpr int kChannels      = ValueHeads * 256;
    constexpr int kProjectedRows = ValueHeads * 384;
    constexpr int kFp8Blocks     = kProjectedRows / 32;
    constexpr int kThreads       = kWarps * 32;
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int batch_row    = int(blockIdx.y);
    const auto* x          = p.x + std::int64_t(batch_row) * Tokens * kInputRows;

    // Extra tail-wave CTAs compute the 64 BF16 GDN control rows concurrently with the FP8
    // input projection, keeping the 384 FP8 CTAs at zero extra register overhead.
    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        float acc[Tokens]{};
        for (int vec = lane; vec < kInputRows / 8; vec += 32) {
            const uint4 wv     = __ldcs(reinterpret_cast<const uint4*>(wrow + vec * 8));
            const float2 wf[4] = {
                common::bf16x2_bits_to_float2(wv.x), common::bf16x2_bits_to_float2(wv.y),
                common::bf16x2_bits_to_float2(wv.z), common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4 xv =
                    __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t) * kInputRows + vec * 8));
                const float2 xf[4] = {
                    common::bf16x2_bits_to_float2(xv.x), common::bf16x2_bits_to_float2(xv.y),
                    common::bf16x2_bits_to_float2(xv.z), common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[t] = fmaf(wf[j].x, xf[j].x, acc[t]);
                    acc[t] = fmaf(wf[j].y, xf[j].y, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float sum = common::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const std::int64_t out_idx =
                    (std::int64_t(batch_row) * Tokens + t) * kHeads + head;
                if (is_b)
                    ctrl.beta[out_idx] = common::sigmoid(sum);
                else
                    ctrl.g[out_idx] =
                        -expf(ctrl.a_log[head]) * common::softplus(sum + ctrl.dt_bias[head]);
            }
        }
        return;
    }

    __shared__ float partial[kWarps][8 * 32];
    __shared__ unsigned s_max[kWarps][8];
    __shared__ std::uint8_t s_tok_fb[8];

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[8]{};
        unsigned tok_max = 0u;

        constexpr int kChunks        = kInputRows / 16; // 128
        constexpr int kChunksPerWarp = kChunks / kWarps; // 16
        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_packed_group<VoltaPackedFp8>(cw[u], 0u, b);
                const auto* bv = reinterpret_cast<const unsigned*>(b);
                uint4 raw[2]{};
                if (r < Tokens) {
                    const auto* source = x + std::int64_t(r) * kInputRows + (cb + u) * 16;
                    raw[0]             = volta_bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(source)), tok_max);
                    raw[1] = volta_bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_max);
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int j = 0; j < 8; j += 2) volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]);
            }
            cp += kBatch * 32;
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][token * 32 + qp * 8 + col] = c[i];
        }
        if (qp == 0) s_max[warp][r] = tok_max;
        __syncthreads();

        if (tid < Tokens) {
            unsigned mx = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) mx = max(mx, s_max[w][tid]);
            const bool fb = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
            s_tok_fb[tid] = fb ? 1u : 0u;
            if (fb) thread_fb = true;
        }
        for (int e = tid; e < Tokens * 32; e += kThreads) {
            float value = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) value += partial[w][e];
            const int row = int(blockIdx.x) * 32 + (e & 31);
            partial[0][e] = value * 256.0f * volta_weight_factor(p, row);
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < Tokens * 32; e += kWarps) {
            if (!s_tok_fb[e >> 5]) continue;
            const int row  = int(blockIdx.x) * 32 + (e & 31);
            const auto* xt = x + std::int64_t(e >> 5) * kInputRows;
            float value    = 0.0f;
            for (int k = lane; k < kInputRows; k += 32)
                value = fmaf(__bfloat162float(xt[k]), volta_weight(p, row, k), value);
            value = common::warp_reduce_sum(value) * volta_weight_factor(p, row);
            if (lane == 0) partial[0][e] = value;
        }
        __syncthreads();
    }

    if (tid < 32) {
        const int row = int(blockIdx.x) * 32 + tid;
        float vals[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) vals[t] = partial[0][t * 32 + tid];
        if (row < kChannels) {
            conv.batch_row = batch_row;
            conv.store<Tokens>(row, vals);
        } else {
            const int z_row = row - kChannels;
            auto* z_dst     = z_base + std::int64_t(batch_row) * Tokens * kValueRows + z_row;
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                z_dst[std::int64_t(t) * kValueRows] = __float2bfloat16_rn(vals[t]);
        }
    }
}

template <int ValueHeads, int Tokens, class Publish>
void launch_typed(const Tensor& x, const Weight& input_weight, const Tensor& conv_weight,
                  ConstStateFieldView source, const Tensor& valid, GdnConvOutputs out,
                  const ControlOperands& ctrl, Publish publish, int batch_rows,
                  cudaStream_t stream) {
    constexpr int kValueRows     = ValueHeads * 128;
    constexpr int kKeyRows       = ValueHeads * 64;
    constexpr int kProjectedRows = ValueHeads * 384;
    constexpr int kWarps         = kGdnWarps<ValueHeads>;
    constexpr int kFp8Blocks     = kProjectedRows / 32;
    constexpr int kCtrlBlocks    = (2 * ValueHeads + kWarps - 1) / kWarps;
    VoltaPackedFp8 p{fp8_a16_operands(x.view({kInputRows, Tokens * batch_rows}), input_weight)};
    auto conv_out = make_gdn_conv_output<GdnConvGeometry<kValueRows, kKeyRows, kKeyRows>, Tokens>(
        conv_weight, source, valid, out.query, out.key, out.value, out.z, publish);
    const dim3 grid(kFp8Blocks + kCtrlBlocks, static_cast<unsigned>(batch_rows));
    volta_gdn_qpn_conv_control_kernel<ValueHeads, Tokens, Publish>
        <<<grid, kWarps * 32, 0, stream>>>(p, ctrl, conv_out.conv, conv_out.z);
    CUDA_CHECK(cudaGetLastError());
}

template <int ValueHeads>
void dispatch_heads(const Tensor& x, const Weight& input_weight, const Tensor& conv,
                    ConstStateFieldView source, GdnConvDestination destination, const Tensor& valid,
                    GdnConvOutputs out, const gdn_control::Weights& control_weights,
                    GdnConvControl control, gdn_input::Batch batch, cudaStream_t stream) {
    constexpr int kChannels = ValueHeads * 256;
    const auto* a_w         = static_cast<const __nv_bfloat16*>(control_weights.first->qdata);
    const auto* b_w         = control_weights.second
                                  ? static_cast<const __nv_bfloat16*>(control_weights.second->qdata)
                                  : (a_w + std::int64_t(ValueHeads) * kInputRows);
    const ControlOperands ctrl{a_w,
                               b_w,
                               static_cast<const float*>(control.a_log.data),
                               static_cast<const float*>(control.dt_bias.data),
                               static_cast<float*>(control.out.g.data),
                               static_cast<float*>(control.out.beta.data)};

    if (auto* state = std::get_if<StateFieldView>(&destination)) {
        const gdn_input::HistoryDestination dst{
            state->records.storage.data,
            static_cast<const std::int64_t*>(state->records.byte_offsets.data), nullptr,
            state->field.tensor.region.offset, 0};
        launch_typed<ValueHeads, 1>(x, input_weight, conv, source, valid, out, ctrl,
                                    make_snapshot_history_publish(dst, kChannels), batch.rows,
                                    stream);
        return;
    }

    const RecordColumnPublish publish{
        static_cast<__nv_bfloat16*>(std::get<Tensor>(destination).data), kChannels, batch.tokens};
    const auto dispatch = [&]<int T>() {
        launch_typed<ValueHeads, T>(x, input_weight, conv, source, valid, out, ctrl, publish,
                                    batch.rows, stream);
    };
    switch (batch.tokens) {
    case 2:
        return dispatch.template operator()<2>();
    case 3:
        return dispatch.template operator()<3>();
    case 4:
        return dispatch.template operator()<4>();
    case 5:
        return dispatch.template operator()<5>();
    case 6:
        return dispatch.template operator()<6>();
    case 7:
        return dispatch.template operator()<7>();
    case 8:
        return dispatch.template operator()<8>();
    default:
        throw std::logic_error("volta_gdn_qpn_conv_control: unsupported token count");
    }
}

} // namespace

void launch_qpn_conv_control(const Tensor& x, const Weight& input_weight, const Tensor& conv,
                             ConstStateFieldView source, GdnConvDestination destination,
                             const Tensor& valid, GdnConvOutputs out,
                             const gdn_control::Weights& control_weights, GdnConvControl control,
                             gdn_input::Batch batch, cudaStream_t stream) {
    switch (control_weights.geometry.heads) {
    case 32:
        return dispatch_heads<32>(x, input_weight, conv, source, destination, valid, out,
                                  control_weights, control, batch, stream);
    case 12:
        return dispatch_heads<12>(x, input_weight, conv, source, destination, valid, out,
                                  control_weights, control, batch, stream);
    case 10:
        return dispatch_heads<10>(x, input_weight, conv, source, destination, valid, out,
                                  control_weights, control, batch, stream);
    case 16:
        return dispatch_heads<16>(x, input_weight, conv, source, destination, valid, out,
                                  control_weights, control, batch, stream);
    default:
        throw std::logic_error("volta_gdn_qpn_conv_control: unsupported value head count");
    }
}

} // namespace ninfer::ops::detail::gdn_v100
