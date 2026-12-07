#include "ops/linear_attention/gated_delta_net/input_conv/kernels/projected_conv_parallel.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
void launch_gdn_projected_conv_parallel_snapshot(
    const Tensor& projected, const Tensor& conv_weight, const ConstStateFieldView& conv_states,
    const Tensor& valid_columns, const gdn_input::HistoryDestination& destination, Tensor& query,
    Tensor& key, Tensor& value, gdn_input::ProjectedConvKernel, cudaStream_t stream) {
    if (projected.ne[1] <= 16) {
        launch_gdn_projected_conv_snapshot(projected, conv_weight, conv_states, valid_columns,
                                           destination, query, key, value, stream);
        return;
    }
    if (projected.ne[0] == GdnConvGeometry<4096>::channels) {
        gdn_projected_parallel::launch<32, GdnConvGeometry<4096>>(
            projected, conv_weight, conv_states, valid_columns, query, key, value,
            make_snapshot_history_publish(destination, GdnConvGeometry<4096>::channels), stream);
        return;
    }
    if (projected.ne[0] == 3072 && value.ne[0] == 1536) {
        using G = GdnConvGeometry<1536, 768, 768>;
        gdn_projected_parallel::launch<32, G>(
            projected, conv_weight, conv_states, valid_columns, query, key, value,
            make_snapshot_history_publish(destination, G::channels), stream);
        return;
    }
    if (projected.ne[0] == 2560 && value.ne[0] == 1280) {
        using G = GdnConvGeometry<1280, 640, 640>;
        gdn_projected_parallel::launch<32, G>(
            projected, conv_weight, conv_states, valid_columns, query, key, value,
            make_snapshot_history_publish(destination, G::channels), stream);
        return;
    }
    if (projected.ne[0] == 4096 && value.ne[0] == 2048) {
        using G = GdnConvGeometry<2048, 1024, 1024>;
        gdn_projected_parallel::launch<32, G>(
            projected, conv_weight, conv_states, valid_columns, query, key, value,
            make_snapshot_history_publish(destination, G::channels), stream);
        return;
    }
    if (projected.ne[0] == ConvGeometry::channels) {
        gdn_projected_parallel::launch<32, ConvGeometry>(
            projected, conv_weight, conv_states, valid_columns, query, key, value,
            make_snapshot_history_publish(destination, ConvGeometry::channels), stream);
        return;
    }
    throw std::invalid_argument("GDN parallel snapshot received an unregistered geometry");
}

void launch_gdn_projected_conv_parallel_record(const Tensor& conv_record, const Tensor& conv_weight,
                                               const ConstStateFieldView& conv_states,
                                               const Tensor& valid_columns, Tensor& query,
                                               Tensor& key, Tensor& value,
                                               gdn_input::ProjectedConvKernel,
                                               cudaStream_t stream) {
    if (conv_record.ne[1] <= 16) {
        launch_gdn_projected_conv_record(conv_record, conv_weight, conv_states, valid_columns,
                                         query, key, value, stream);
        return;
    }
    if (conv_record.ne[0] == GdnConvGeometry<4096>::channels) {
        gdn_projected_parallel::launch<32, GdnConvGeometry<4096>>(
            conv_record, conv_weight, conv_states, valid_columns, query, key, value,
            NoHistoryPublish{}, stream);
        return;
    }
    if (conv_record.ne[0] == 3072 && value.ne[0] == 1536) {
        using G = GdnConvGeometry<1536, 768, 768>;
        gdn_projected_parallel::launch<32, G>(conv_record, conv_weight, conv_states, valid_columns,
                                              query, key, value, NoHistoryPublish{}, stream);
        return;
    }
    if (conv_record.ne[0] == 2560 && value.ne[0] == 1280) {
        using G = GdnConvGeometry<1280, 640, 640>;
        gdn_projected_parallel::launch<32, G>(conv_record, conv_weight, conv_states, valid_columns,
                                              query, key, value, NoHistoryPublish{}, stream);
        return;
    }
    if (conv_record.ne[0] == 4096 && value.ne[0] == 2048) {
        using G = GdnConvGeometry<2048, 1024, 1024>;
        gdn_projected_parallel::launch<32, G>(conv_record, conv_weight, conv_states, valid_columns,
                                              query, key, value, NoHistoryPublish{}, stream);
        return;
    }
    if (conv_record.ne[0] == ConvGeometry::channels) {
        gdn_projected_parallel::launch<32, ConvGeometry>(conv_record, conv_weight, conv_states,
                                                         valid_columns, query, key, value,
                                                         NoHistoryPublish{}, stream);
        return;
    }
    throw std::invalid_argument("GDN parallel record received an unregistered geometry");
}

} // namespace ninfer::ops::detail
