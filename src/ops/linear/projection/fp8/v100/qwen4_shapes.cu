#include "ops/linear/kernels/volta/tiled.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"

namespace ninfer::ops::detail {
namespace {
void launch_v100_fp8_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_volta_linear<2, 32, false, 1>(
        fp8_a16_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n},
        LinearIdentityEpilogue{}, stream);
}

bool never_a8(std::int32_t, std::int32_t) { return false; }
} // namespace

const Fp8LinearShape kFp8N2048K2048{2048, 2048, launch_v100_fp8_a16, nullptr, never_a8};
const Fp8LinearShape kFp8N2048K4096{2048, 4096, launch_v100_fp8_a16, nullptr, never_a8};
const Fp8LinearShape kFp8N248320K2048{248320, 2048, launch_v100_fp8_a16, nullptr, never_a8};
const Fp8LinearShape kFp8N2048K1536{2048, 1536, launch_v100_fp8_a16, nullptr, never_a8};
const Fp8LinearShape kFp8N2048K1280{2048, 1280, launch_v100_fp8_a16, nullptr, never_a8};
const Fp8LinearShape kFp8N82816K2048{82816, 2048, launch_v100_fp8_a16, nullptr, never_a8};
const Fp8LinearShape kFp8N82688K2048{82688, 2048, launch_v100_fp8_a16, nullptr, never_a8};
const Fp8LinearShape kFp8N124160K2048{124160, 2048, launch_v100_fp8_a16, nullptr, never_a8};
} // namespace ninfer::ops::detail
