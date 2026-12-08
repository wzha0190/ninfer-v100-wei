#include <cstdlib>
#include "models/qwen4/parallel/plan.h"

#include "ninfer/ops/weight_input.h"

#include <algorithm>
#include <array>
#include <numeric>

namespace ninfer::models::qwen4 {
namespace {
IndexRange partition_units(std::uint32_t total, std::uint32_t unit, std::uint32_t parts,
                           std::uint32_t rank) {
    if (!total || !unit || !parts || rank >= parts || (total % unit) != 0)
        throw std::invalid_argument("parallel unit partition requires aligned total");
    const auto units = total / unit;
    if (units < parts) throw std::invalid_argument("parallel unit partition underflow");
    const auto base  = units / parts;
    const auto extra = units % parts;
    const auto begin = rank * base + std::min(rank, extra);
    const auto count = base + (rank < extra ? 1U : 0U);
    return {begin * unit, count * unit};
}

RankPlan rank_plan(const ModelDefinition& definition, std::uint32_t size, std::uint32_t rank,
                   std::uint32_t ep_size) {
    const auto& c               = definition.config().text;
    const auto& w               = definition.weights();
    const bool replicate_qsa    = (size > 1) &&
                               ((c.qsa.kv_heads % size) != 0 || (c.qsa.query_heads % size) != 0);
    const bool replicate_shared = false;
    RankPlan p;
    p.rank    = rank;
    p.size    = size;
    p.ep_size = ep_size;
    if (c.ple) p.ple_placement = size == 1 ? ple::Placement::Disk : ple::Placement::Device;
    p.gdn_keys    = partition_units(c.gdn.key_heads, 1, size, rank);
    p.gdn_values  = partition_units(c.gdn.value_heads, c.gdn.value_heads / c.gdn.key_heads, size, rank);
    p.qsa_queries = replicate_qsa ? IndexRange{0, c.qsa.query_heads}
                                  : partition_range(c.qsa.query_heads, size, rank);
    p.qsa_kv      = replicate_qsa ? IndexRange{0, c.qsa.kv_heads}
                                  : partition_range(c.qsa.kv_heads, size, rank);
    p.vocabulary  = size == 1
                        ? IndexRange{0, c.vocabulary}
                        : ((c.vocabulary % size) == 0 ? partition_range(c.vocabulary, size, rank)
                                                      : partition_units(c.vocabulary, 128, size, rank));
    if (c.ple) p.ple_shards = partition_units(c.ple->shards, 1, size, rank);
    IndexRange shared_range{};
    if (c.is_moe()) {
        const auto& m = c.moe_ffn();
        shared_range =
            (size == 1 || replicate_shared)
                ? IndexRange{0, m.shared_intermediate}
                : ((m.shared_intermediate % size) == 0
                       ? partition_range(m.shared_intermediate, size, rank)
                       : partition_units(m.shared_intermediate, 64, size, rank));
        p.shared_intermediate = shared_range.size;
        if (ep_size == 1)
            (void)partition_range(m.experts, 1, 0);
        else if (m.experts < ep_size)
            throw std::invalid_argument("experts fewer than EP size");
        p.experts.resize(definition.expert_banks().size());
        for (std::size_t layer = 0; layer < p.experts.size(); ++layer) {
            auto& bank = p.experts[layer];
            bank.intermediate =
                (ep_size == 1 && (m.intermediate % size) != 0)
                    ? partition_units(m.intermediate, 64, size, rank)
                    : partition_range(m.intermediate, size / ep_size, ep_size == 1 ? rank : 0);
            if (ep_size == 1) {
                bank.ids.resize(m.experts);
                std::iota(bank.ids.begin(), bank.ids.end(), 0);
            } else {
                const auto priority = layer < w.text.layers.size()
                                          ? default_expert_priority(c, layer)
                                          : std::span<const std::uint32_t>{};
                if (ep_size == 3 && m.experts == 256 && shared_range.size != m.shared_intermediate / 3) {
                    // Ranks 0 & 1 have 192 shared rows vs 128 on rank 2; deal 85 / 85 / 86 routed experts.
                    // Pass 4C: by default every expert is resident on two ranks (home h and h - 1)
                    // and decode balances each step's selected experts across ranks; static MaskOnes
                    // paths (prefill, T=1) still run each expert once on its home rank.
                    // NINFER_EP_REPLICA=1 restores single residency.
                    const char* replica_env = std::getenv("NINFER_EP_REPLICA");
                    const bool replicate    = !replica_env || std::atoi(replica_env) != 1;
                    if (replicate) bank.mask_values.assign(m.experts, 0);
                    for (std::uint32_t index = 0; index < m.experts; ++index) {
                        const std::uint32_t owner = (index < 255) ? (index % 3) : 2U;
                        const std::uint32_t id    = priority.empty() ? index : priority[index];
                        if (owner == rank || (replicate && owner == (rank + 1) % 3))
                            bank.ids.push_back(id);
                        if (replicate)
                            bank.mask_values[id] =
                                owner == rank ? 1 : 2 + 4 * static_cast<std::int32_t>(owner);
                    }
                } else {
                    for (std::uint32_t index = rank; index < m.experts; index += ep_size)
                        bank.ids.push_back(priority.empty() ? index : priority[index]);
                }
                std::sort(bank.ids.begin(), bank.ids.end());
            }
        }
    }
    if (size == 1) return p;

    const auto rows_ranges = [&](std::initializer_list<std::pair<WeightId, IndexRange>> parameters) {
        ParameterAssembly a;
        std::uint64_t n = 0, k = 0;
        for (const auto& [id, r] : parameters) {
            const auto& shape = definition.parameter(id).shape;
            k                 = shape.at(1);
            a.slices.push_back({id, r.begin, 0, r.size, k, n, 0});
            a.bindings.push_back({id, {r.size, k}, n * k, (n + r.size) * k});
            n += r.size;
        }
        a.shape = {n, k};
        p.assemblies.push_back(std::move(a));
    };
    const auto rows = [&](std::initializer_list<std::pair<WeightId, bool>> parameters) {
        ParameterAssembly a;
        std::uint64_t n = 0, k = 0;
        for (const auto& [id, split] : parameters) {
            const auto& shape = definition.parameter(id).shape;
            k                 = shape.at(1);
            const auto r = partition_range(dimension(shape[0]), split ? size : 1, split ? rank : 0);
            a.slices.push_back({id, r.begin, 0, r.size, k, n, 0});
            a.bindings.push_back({id, {r.size, k}, n * k, (n + r.size) * k});
            n += r.size;
        }
        a.shape = {n, k};
        p.assemblies.push_back(std::move(a));
    };
    const auto columns_range = [&](WeightId id, IndexRange r) {
        const auto& shape = definition.parameter(id).shape;
        const auto n      = shape.size() == 1 ? 1 : shape.at(0);
        ParameterAssembly a;
        a.shape = shape.size() == 1 ? artifact::Shape{r.size} : artifact::Shape{n, r.size};
        a.slices.push_back({id, 0, r.begin, n, r.size});
        a.bindings.push_back({id, a.shape, 0, n * r.size});
        p.assemblies.push_back(std::move(a));
    };
    const auto columns = [&](WeightId id) {
        const auto& shape = definition.parameter(id).shape;
        columns_range(id, partition_range(dimension(shape.back()), size, rank));
    };
    const IndexRange gdn_q_range{p.gdn_keys.begin * c.gdn.key_dim,
                                 p.gdn_keys.size * c.gdn.key_dim};
    const IndexRange gdn_v_range{p.gdn_values.begin * c.gdn.value_dim,
                                 p.gdn_values.size * c.gdn.value_dim};
    const auto block = [&](const BlockWeights& b) {
        if (const auto* g = std::get_if<GdnWeights>(&b.mixer)) {
            rows_ranges({{g->query, gdn_q_range},
                         {g->key, gdn_q_range},
                         {g->value, gdn_v_range},
                         {g->z, gdn_v_range}});
            rows_ranges({{g->a, p.gdn_values}, {g->b, p.gdn_values}});
            columns_range(g->a_log, p.gdn_values);
            columns_range(g->dt_bias, p.gdn_values);
            columns_range(g->output, gdn_v_range);
            ParameterAssembly conv;
            const auto k         = 2 * gdn_q_range.size + gdn_v_range.size;
            conv.shape           = {c.gdn.conv_width, k};
            std::uint64_t source = 0, destination = 0;
            const std::array<std::pair<std::uint64_t, IndexRange>, 3> segs{
                {{c.gdn.key_width(), gdn_q_range},
                 {c.gdn.key_width(), gdn_q_range},
                 {c.gdn.value_width(), gdn_v_range}}};
            for (const auto& [width, r] : segs) {
                conv.slices.push_back({g->convolution, 0, source + r.begin, c.gdn.conv_width,
                                       r.size, 0, destination});
                source += width;
                destination += r.size;
            }
            conv.bindings.push_back({g->convolution, conv.shape, 0, c.gdn.conv_width * k});
            p.assemblies.push_back(std::move(conv));
        } else if (!replicate_qsa) {
            const auto& q = std::get<QsaWeights>(b.mixer);
            const std::array all{definition.input(q.key),       definition.input(q.value),
                                 definition.input(q.index_key), definition.input(q.query),
                                 definition.input(q.gate),      definition.input(q.index_query)};
            if (ops::linear_rows_are_contiguous(all))
                rows({{q.key, true},
                      {q.value, true},
                      {q.index_key, false},
                      {q.query, true},
                      {q.gate, true},
                      {q.index_query, false}});
            else {
                rows({{q.query, true}, {q.gate, true}});
                rows(
                    {{q.key, true}, {q.value, true}, {q.index_query, false}, {q.index_key, false}});
            }
            columns(q.output);
        }
        if (const auto* dense = std::get_if<DenseWeights>(&b.ffn)) {
            rows({{dense->gate, true}, {dense->up, true}});
            columns(dense->down);
            return;
        }
        const auto& m = std::get<MoeWeights>(b.ffn);
        rows({{m.router, false}, {m.shared_score, false}});
        if (!replicate_shared) {
            rows_ranges({{m.shared_gate, shared_range}, {m.shared_up, shared_range}});
            columns_range(m.shared_down, shared_range);
        }
    };
    for (const auto& b : w.text.layers) block(b);
    rows_ranges({{w.text.head, p.vocabulary}});
    if (w.mtp) {
        block(w.mtp->layer);
        rows_ranges({{w.mtp->head, p.vocabulary}});
    }
    if (w.draft && w.draft->output_head.index != w.text.head.index) {
        rows_ranges({{w.draft->output_head, p.vocabulary}});
    }
    return p;
}
} // namespace

RankPlan plan_single_rank(const ModelDefinition& definition) {
    return rank_plan(definition, 1, 0, 1);
}

ParallelPlan plan_parallel(const ModelDefinition& definition, const DeploymentOptions& deployment) {
    const auto& o   = deployment.parallel;
    const auto size = static_cast<std::uint32_t>(deployment.ranks.size());
    if ((size != 1 && size != 2 && size != 3) || o.tp != size ||
        (o.ep != 1 && o.ep != size) ||
        o.dp != 1 || o.pp != 1 ||
        o.adp != 1)
        throw std::invalid_argument(
            "Qwen4 supports 1 rank, TP2 with EP1/EP2, or TP3 with EP3 and DP1/ADP1/PP1");
    ParallelPlan out;
    for (const auto& r : deployment.ranks) {
        out.ranks.push_back(rank_plan(definition, size, r.rank, o.ep));
        std::uint32_t local = 0;
        for (const auto& other : deployment.ranks)
            if (other.node == r.node && other.rank < r.rank) ++local;
        out.topology.ranks.push_back({r.rank,
                                      r.node,
                                      local,
                                      r.device,
                                      {r.rank, size},
                                      {o.ep == 1 ? 0U : r.rank, o.ep},
                                      {0, 1},
                                      {0, 1}});
    }
    std::sort(out.ranks.begin(), out.ranks.end(),
              [](const auto& a, const auto& b) { return a.rank < b.rank; });
    std::sort(out.topology.ranks.begin(), out.topology.ranks.end(),
              [](const auto& a, const auto& b) { return a.rank < b.rank; });
    std::uint64_t identity = 14695981039346656037ULL;
    const auto mix         = [&](std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) {
            identity ^= (value >> (i * 8)) & 255;
            identity *= 1099511628211ULL;
        }
    };
    for (const auto byte : definition.artifact_id()) mix(std::to_integer<unsigned>(byte));
    mix(size);
    mix(o.ep);
    mix(definition.options().vision);
    mix(static_cast<std::uint64_t>(definition.options().purpose));
    mix(static_cast<std::uint64_t>(definition.options().speculative));
    mix(static_cast<std::uint64_t>(definition.options().proposal_head));
    for (const auto& rank : out.ranks) {
        mix(rank.rank);
        mix(rank.ple_placement ? static_cast<std::uint64_t>(*rank.ple_placement) + 1 : 0);
        for (const auto& bank : rank.experts) {
            mix(bank.intermediate.begin);
            mix(bank.intermediate.size);
            for (auto expert : bank.ids) mix(expert);
        }
        for (const auto& a : rank.assemblies) {
            for (auto dimension : a.shape) mix(dimension);
            for (const auto& s : a.slices) {
                mix(s.parameter.index);
                mix(s.row);
                mix(s.column);
                mix(s.rows);
                mix(s.columns);
                mix(s.destination_row);
                mix(s.destination_column);
            }
        }
    }
    out.topology.plan = identity ? identity : 1;
    if (size > 1) {
        std::vector<distributed::RankId> members(size);
        std::iota(members.begin(), members.end(), 0);
        out.topology.groups.push_back({0, std::move(members)});
        out.topology.roles = {{"tensor", 0}, {"vocabulary", 0}};
        if (definition.config().text.is_moe()) out.topology.roles.push_back({"expert", 0});
        if (definition.config().text.ple) out.topology.roles.push_back({"ple", 0});
    }
    out.topology.validate(deployment);
    return out;
}
} // namespace ninfer::models::qwen4
