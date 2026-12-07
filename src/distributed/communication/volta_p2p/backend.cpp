#include "distributed/communication/implementation.h"
#include "distributed/communication/volta_p2p/kernels.cuh"

#include "core/device.h"
#include "core/layout.h"
#include "distributed/wire.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::distributed::detail {
namespace {

using namespace volta_p2p;

bool dtype_supported(DType t) noexcept {
    switch (t) {
    case DType::BF16:
    case DType::FP16:
    case DType::FP32:
    case DType::U32:
    case DType::I32:
    case DType::I64:
    case DType::U64:
    case DType::U8:
    case DType::I8:
        return true;
    default:
        return false;
    }
}

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

class VoltaP2pBackend final : public Backend {
public:
    VoltaP2pBackend(const DeviceContext& device, const GroupDescription& group, std::uint32_t rank)
        : device_(device), group_(group), rank_(rank) {}

    ~VoltaP2pBackend() override { cleanup(); }

    CommunicationBackend kind() const noexcept override { return CommunicationBackend::Native; }

    bool supports_graph_gating() const noexcept override { return true; }

    bool supports(const CollectiveCall& call) const noexcept override {
        if (!dtype_supported(call.dtype)) return false;
        const std::size_t bytes = call.count * dtype_size(call.dtype);
        return bytes <= rank_stride_;
    }

    bool supports_peers(std::span<const PeerRequirement> peers) const noexcept override {
        return peers.empty();
    }

    BackendConnection prepare(const GroupRequirements& requirements) override {
        if (group_.members.size() < 2 || group_.members.size() > kMaxRanks)
            return {kind(), {}};
        std::size_t max_slice = 4096;
        for (const auto& r : requirements.collectives) {
            if (!dtype_supported(r.dtype)) continue;
            const std::size_t bytes = r.max_count * dtype_size(r.dtype);
            max_slice               = std::max(max_slice, bytes);
        }
        const std::size_t ws = group_.members.size();
        ll0_slot_stride_     = kLlTier0Stride * ws;
        ll1_slot_stride_     = kLlTier1Stride * ws;
        ll1_offset_          = align_up(ll0_slot_stride_ * 2, 256);
        raw_offset_          = align_up(ll1_offset_ + ll1_slot_stride_ * 2, 256);
        rank_stride_         = align_up(max_slice, 256);
        slot_stride_         = rank_stride_ * ws;
        staging_bytes_       = raw_offset_ + slot_stride_ * kRawSlots;

        CUDA_CHECK(cudaSetDevice(device_.device().index()));
        CUDA_CHECK(cudaMalloc(&local_staging_, staging_bytes_));
        CUDA_CHECK(cudaMemset(local_staging_, 0, staging_bytes_));
        CUDA_CHECK(cudaMalloc(&local_flags_, sizeof(FlagLayout)));
        CUDA_CHECK(cudaMemset(local_flags_, 0, sizeof(FlagLayout)));

        cudaIpcMemHandle_t staging_handle{};
        cudaIpcMemHandle_t flags_handle{};
        CUDA_CHECK(cudaIpcGetMemHandle(&staging_handle, local_staging_));
        CUDA_CHECK(cudaIpcGetMemHandle(&flags_handle, local_flags_));

        wire::Encoder out;
        out.u32(static_cast<std::uint32_t>(device_.device().index()));
        out.u64(rank_stride_);
        out.bytes(std::span<const std::byte>(reinterpret_cast<const std::byte*>(&staging_handle),
                                             sizeof(staging_handle)));
        out.bytes(std::span<const std::byte>(reinterpret_cast<const std::byte*>(&flags_handle),
                                             sizeof(flags_handle)));
        return {kind(), std::move(out).take()};
    }

    BackendConnection configure(const GroupRequirements& requirements) override {
        calls_.clear();
        for (const auto& r : requirements.collectives) {
            if (!dtype_supported(r.dtype)) continue;
            calls_.push_back({r.operation, r.dtype, r.min_count, r.reduction, r.root});
            if (r.max_count > r.min_count)
                calls_.push_back({r.operation, r.dtype, r.max_count, r.reduction, r.root});
        }
        std::size_t max_src = 0, max_dst = 0;
        for (const auto& c : calls_) {
            const auto b = c.count * dtype_size(c.dtype);
            max_src = std::max(max_src, b * (c.operation == Collective::ReduceScatter
                                                 ? group_.members.size()
                                                 : 1));
            max_dst = std::max(max_dst, b * (c.operation == Collective::AllGather
                                                 ? group_.members.size()
                                                 : 1));
        }
        LayoutBuilder layout;
        if (max_src) warmup_src_ = layout.add(max_src, 256, "volta_p2p warmup src");
        if (max_dst) warmup_dst_ = layout.add(max_dst, 256, "volta_p2p warmup dst");
        warmup_bytes_ = layout.finish();
        std::fprintf(stderr, "[volta_p2p rank=%u] configured %zu ranges, rank_stride=%zu B, staging=%zu MiB\n",
                     rank_, requirements.collectives.size(), rank_stride_, staging_bytes_ >> 20);
        return {kind(), {}};
    }

    void resolve(std::span<const CommunicationPreparation> peers,
                 std::chrono::steady_clock::time_point) override {
        CUDA_CHECK(cudaSetDevice(device_.device().index()));
        pointers_.rank        = static_cast<int>(rank_);
        pointers_.world_size  = static_cast<int>(group_.members.size());
        pointers_.raw_rank_stride = rank_stride_;
        pointers_.raw_slot_stride = slot_stride_;
        pointers_.ll0_slot_stride = ll0_slot_stride_;
        pointers_.ll1_slot_stride = ll1_slot_stride_;
        auto* my_base             = static_cast<std::byte*>(local_staging_);
        pointers_.ll_tier0[rank_] = my_base;
        pointers_.ll_tier1[rank_] = my_base + ll1_offset_;
        pointers_.raw[rank_]      = my_base + raw_offset_;
        pointers_.flags[rank_]    = static_cast<FlagLayout*>(local_flags_);

        for (std::uint32_t idx = 0; idx < group_.members.size(); ++idx) {
            if (idx == rank_) continue;
            const RankId peer_rank = group_.members[idx];
            const auto pit = std::find_if(peers.begin(), peers.end(),
                                          [&](const auto& p) { return p.rank == peer_rank; });
            if (pit == peers.end())
                throw std::invalid_argument("volta_p2p: peer preparation missing");
            const auto git = std::find_if(pit->groups.begin(), pit->groups.end(),
                                          [&](const auto& g) { return g.requirements.group == group_.id; });
            if (git == pit->groups.end())
                throw std::invalid_argument("volta_p2p: peer group missing");
            const auto bit = std::find_if(git->connections.begin(), git->connections.end(),
                                          [&](const auto& b) { return b.backend == kind(); });
            if (bit == git->connections.end() || bit->data.empty())
                throw std::invalid_argument("volta_p2p: peer native IPC handle missing");

            wire::Decoder in(bit->data);
            const int peer_dev          = static_cast<int>(in.u32());
            const std::uint64_t pstride = in.u64();
            const auto sh_bytes         = in.bytes();
            const auto fh_bytes         = in.bytes();
            in.finish();
            if (pstride != rank_stride_)
                throw std::invalid_argument("volta_p2p: peer rank_stride mismatch");
            if (sh_bytes.size() != sizeof(cudaIpcMemHandle_t) ||
                fh_bytes.size() != sizeof(cudaIpcMemHandle_t))
                throw std::invalid_argument("volta_p2p: invalid IPC handle size");

            int can_access = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, device_.device().index(), peer_dev));
            if (can_access) {
                const auto err = cudaDeviceEnablePeerAccess(peer_dev, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled)
                    CUDA_CHECK(err);
                else if (err == cudaErrorPeerAccessAlreadyEnabled)
                    (void)cudaGetLastError();
            }

            cudaIpcMemHandle_t sh{}, fh{};
            std::memcpy(&sh, sh_bytes.data(), sizeof(sh));
            std::memcpy(&fh, fh_bytes.data(), sizeof(fh));
            void* p_staging = nullptr;
            void* p_flags   = nullptr;
            CUDA_CHECK(cudaIpcOpenMemHandle(&p_staging, sh, cudaIpcMemLazyEnablePeerAccess));
            CUDA_CHECK(cudaIpcOpenMemHandle(&p_flags, fh, cudaIpcMemLazyEnablePeerAccess));
            auto* p_base             = static_cast<std::byte*>(p_staging);
            pointers_.ll_tier0[idx]  = p_base;
            pointers_.ll_tier1[idx]  = p_base + ll1_offset_;
            pointers_.raw[idx]       = p_base + raw_offset_;
            pointers_.flags[idx]     = static_cast<FlagLayout*>(p_flags);
            ipc_handles_opened_[idx] = true;
        }
    }

    std::size_t warmup_bytes() const noexcept override { return warmup_bytes_; }

    void warmup(MemorySpan workspace, CudaExecutionView execution) override {
        if (calls_.empty()) return;
        const void* src = warmup_src_.bytes ? warmup_src_.bind(workspace).data : nullptr;
        void* dst       = warmup_dst_.bytes ? warmup_dst_.bind(workspace).data : nullptr;
        if (src) CUDA_CHECK(cudaMemsetAsync(const_cast<void*>(src), 0, warmup_src_.bytes, execution.stream()));
        for (const auto& call : calls_) enqueue(call, src, dst, execution);
        CUDA_CHECK(cudaStreamSynchronize(execution.stream()));
    }

    void enqueue(const CollectiveCall& call, const void* source, void* destination,
                 CudaExecutionView execution) override {
        launch_collective(pointers_, call, source, destination, execution.stream());
    }

    void exchange(std::span<const PeerTransfer>, CudaExecutionView) override {
        throw std::logic_error("volta_p2p: peer exchange not implemented");
    }

    void check() override {}

    void abort() noexcept override {}

    void close(std::chrono::steady_clock::time_point) override { cleanup(); }

    CommunicationMemory memory() const override {
        return {staging_bytes_ + sizeof(FlagLayout), 0};
    }

private:
    void cleanup() noexcept {
        if (cleaned_) return;
        cleaned_ = true;
        (void)cudaSetDevice(device_.device().index());
        for (int i = 0; i < kMaxRanks; ++i) {
            if (!ipc_handles_opened_[i]) continue;
            if (pointers_.ll_tier0[i]) (void)cudaIpcCloseMemHandle(pointers_.ll_tier0[i]);
            if (pointers_.flags[i]) (void)cudaIpcCloseMemHandle(pointers_.flags[i]);
            pointers_.ll_tier0[i] = nullptr;
            pointers_.ll_tier1[i] = nullptr;
            pointers_.raw[i]      = nullptr;
            pointers_.flags[i]    = nullptr;
            ipc_handles_opened_[i] = false;
        }
        if (local_staging_) {
            (void)cudaFree(local_staging_);
            local_staging_ = nullptr;
        }
        if (local_flags_) {
            (void)cudaFree(local_flags_);
            local_flags_ = nullptr;
        }
    }

    const DeviceContext& device_;
    GroupDescription group_;
    std::uint32_t rank_        = 0;
    std::size_t rank_stride_     = 0;
    std::size_t slot_stride_     = 0;
    std::size_t ll0_slot_stride_ = 0;
    std::size_t ll1_slot_stride_ = 0;
    std::size_t ll1_offset_      = 0;
    std::size_t raw_offset_      = 0;
    std::size_t staging_bytes_   = 0;
    void* local_staging_       = nullptr;
    void* local_flags_         = nullptr;
    PeerPointers pointers_{};
    bool ipc_handles_opened_[kMaxRanks]{};
    bool cleaned_ = false;
    std::vector<CollectiveCall> calls_;
    LayoutRegion warmup_src_{};
    LayoutRegion warmup_dst_{};
    std::size_t warmup_bytes_ = 0;
};

} // namespace

std::unique_ptr<Backend> make_volta_p2p_backend(const DeviceContext& device,
                                                const GroupDescription& group,
                                                std::uint32_t rank) {
    if (group.members.size() < 2 || group.members.size() > volta_p2p::kMaxRanks) return nullptr;
    return std::make_unique<VoltaP2pBackend>(device, group, rank);
}

} // namespace ninfer::distributed::detail
