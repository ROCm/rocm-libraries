// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <stdexcept>
#include <vector>

#include "ck_tile/ops/gemm/kernel/grouped_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/kernel/streamk_gemm/streamk_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/kernel/streamk_gemm/streamk_gemm_tile_partitioner.hpp"

namespace ck_tile {

/// One Stream-K partition per independent GEMM. All groups share the pipeline, layouts
/// and data types, but not their dimensions, strides, operand pointers or partial tiles.
template <typename TilePartitioner, typename GemmPipeline, typename EpiloguePipeline>
struct GroupedStreamKKernel
{
    using Job              = StreamKKernel<TilePartitioner, GemmPipeline, EpiloguePipeline>;
    using Args             = typename Job::KernelArgs;
    using Output           = typename Job::CDataType;
    using barrier_pipeline = typename Job::barrier_pipeline;

    static constexpr index_t kBlockSize = Job::kBlockSize;
    static constexpr index_t TileM      = TilePartitioner::MPerBlock;
    static constexpr index_t TileN      = TilePartitioner::NPerBlock;
    static constexpr index_t TileSize   = TileM * TileN;
    static constexpr auto Reduction     = TilePartitioner::ReductionStrategy;
    static constexpr bool Atomic        = Reduction == StreamKReductionStrategy::Atomic;

    static_assert(!Job::kClusterLaunch && !Job::PersistentDP,
                  "Grouped Stream-K requires non-persistent, non-clustered workgroups");
    static_assert(
        std::is_same_v<typename Job::CLayout, tensor_layout::gemm::RowMajor> &&
            std::is_same_v<typename Job::AccDataType, float> &&
            std::is_same_v<typename EpiloguePipeline::CDElementwise, element_wise::PassThrough> &&
            EpiloguePipeline::NumDTensor == 0,
        "Grouped Stream-K requires row-major C, FP32 accumulation and a plain store");

    struct Group
    {
        Args args;
        index_t begin;
        index_t end;
    };

    struct SplitTile
    {
        index_t group;
        index_t tile;
        index_t first;
        index_t last;
    };

    // Each CTA owns a contiguous interval of K iterations. At most its first and
    // last tiles can be partial. A tile owner starts at K=0 (odd slot); all its
    // contributors start inside this tile (even slots). No slot is ever reused.
    CK_TILE_HOST_DEVICE static constexpr std::size_t Slot(index_t cta, bool starts_tile)
    {
        return 2 * static_cast<std::size_t>(cta) + (starts_tile ? 1 : 0);
    }

    // A boundary inside a tile, not the number of SK tiles, identifies a split.
    // Group adjacent boundaries of the same tile into one final store.
    template <typename Emit>
    CK_TILE_HOST static void ForEachSplitTile(const TilePartitioner& p, index_t group, Emit emit)
    {
        SplitTile current{group, -1, 0, 0};
        for(index_t i = 1; i < p.get_sk_ctas(); ++i)
        {
            const index_t start =
                p.get_total_dp_iters() + i * p.get_iters_per_sk_cta() + min(i, p.get_extra_iters());
            if(start % p.get_iters_per_tile() == 0)
                continue;
            const index_t tile = start / p.get_iters_per_tile();
            if(current.tile == tile)
                current.last = i;
            else
            {
                if(current.tile >= 0)
                    emit(current);
                current = {group, tile, i - 1, i};
            }
        }
        if(current.tile >= 0)
            emit(current);
    }

    struct PartialWriter
    {
        template <typename AccTile>
        CK_TILE_DEVICE void
        operator()(void* workspace, index_t cta, bool starts_tile, const AccTile& acc) const
        {
            // Store the logical M x N tile, not the single-launch partials' lane layout.
            auto* ptr = static_cast<float*>(workspace) + Slot(cta, starts_tile) * TileSize;
            auto view = make_naive_tensor_view<address_space_enum::global>(
                ptr, make_tuple(number<TileM>{}, number<TileN>{}), make_tuple(TileN, 1));
            auto window = make_tile_window(view,
                                           make_tuple(number<TileM>{}, number<TileN>{}),
                                           {0, 0},
                                           acc.get_tile_distribution());
            store_tile(window, acc);
        }
    };

    struct Reduce
    {
        static constexpr index_t kBlockSize = 256;

        CK_TILE_DEVICE void operator()(const Group* groups, const SplitTile* splits) const
        {
            const auto split       = splits[get_block_1d_id()];
            const auto& args       = groups[split.group].args;
            const auto origin      = args.tile_partitioner.get_output_tile_index(split.tile);
            const auto* partials   = static_cast<const float*>(args.workspace_ptr);
            auto* output           = static_cast<Output*>(args.e_ptr);
            constexpr bool tree    = Reduction == StreamKReductionStrategy::Tree;
            constexpr index_t span = tree ? 8 : 1;
            const index_t tid      = get_thread_local_1d_id();
            const index_t lane     = tid % span;

            // All lanes participate, including the ones whose final store is clipped.
            // Linear sums in CTA order. Tree folds eight independent partial sums per output.
            for(index_t i = tid / span; i < TileSize; i += kBlockSize / span)
            {
                float sum = 0;
                for(index_t j = split.first + lane; j <= split.last; j += span)
                    sum += partials[Slot(j, j == split.first) * TileSize + i];
                if constexpr(tree)
                {
                    for(index_t d = span / 2; d > 0; d /= 2)
                        sum += __shfl_down(sum, d, span);
                }
                const index_t m = origin[number<0>{}] * TileM + i / TileN;
                const index_t n = origin[number<1>{}] * TileN + i % TileN;
                if(lane == 0 && m < args.M && n < args.N)
                    output[static_cast<long_index_t>(m) * args.stride_E + n] =
                        type_convert<Output>(sum);
            }
        }
    };

    CK_TILE_DEVICE void operator()(const Group* groups, index_t count) const
    {
        const index_t block = get_block_1d_id();
        index_t lo = 0, hi = count;
        while(lo < hi)
        {
            const index_t mid = lo + (hi - lo) / 2;
            if(block >= groups[mid].end)
                lo = mid + 1;
            else
                hi = mid;
        }
        if(lo == count)
            return;

        auto args        = groups[lo].args;
        const auto& p    = args.tile_partitioner;
        const auto local = p.remap_xcd(block - groups[lo].begin, p.grid_size().x, args.num_xccs);
        __shared__ char smem[Job::UniversalGemmKernel::GetSmemSize()];
        const auto barriers = Job::InitBarriers();
        const Job job{};
        StreamKDispatch(
            p,
            [&](index_t tile) {
                job.template BaseGemm<memory_operation_enum::set>(
                    args, tile, p.get_iters_per_tile(), 0, 0, args.K, smem, barriers);
            },
            [&](index_t cta) {
                if constexpr(Atomic)
                    job.StreamKGemm(args, cta, smem, barriers);
                else
                    job.StreamKGemmImpl(args, cta, smem, barriers, PartialWriter{});
            },
            local);
    }

    /// Build the descriptor table once, outside the timed region. A workgroup never
    /// waits on a workgroup from this or any other group.
    CK_TILE_HOST static float Launch(const std::vector<GroupedGemmHostArgs<>>& descs,
                                     const stream_config& stream,
                                     int budget_pct = 100)
    {
        if(budget_pct < 1 || budget_pct > 100)
            throw std::invalid_argument("Grouped Stream-K budget must be in [1, 100]");
        if(!is_gfx125_supported())
            throw std::invalid_argument("Grouped Stream-K not supported on this device");

        constexpr auto limit = std::numeric_limits<index_t>::max();
        if(descs.size() > static_cast<std::size_t>(limit))
            throw std::overflow_error("Too many grouped Stream-K problems");
        index_t count = 0;
        for(const auto& d : descs)
        {
            if(d.M < 0 || d.N < 0 || d.K < 0 || d.k_batch != 1)
                throw std::invalid_argument(
                    "Grouped Stream-K: negative sizes or split-K not supported");
            if(!d.M || !d.N || !d.K)
                continue;
            if(!d.a_ptr || !d.b_ptr || !d.e_ptr)
                throw std::invalid_argument("Grouped Stream-K: null operands not supported");
            ++count;
        }
        if(count == 0)
            return 0;

        int occupancy     = 0;
        const auto kernel = kentry<1, GroupedStreamKKernel, const Group*, index_t>;
        HIP_CHECK_ERROR(hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &occupancy, kernel, Job::BlockSize().x, 0));
        const index_t num_cu = get_available_compute_units(stream);
        const index_t xccs   = get_num_xccs();
        occupancy            = min(max(occupancy, 1), Job::kMaxResidentPerWgpByBarriers);
        // Share one launch-wide budget. A one-slot group naturally falls back to DP.
        const index_t budget = max(
            1,
            static_cast<index_t>(static_cast<long_index_t>(num_cu) * occupancy * budget_pct / 100));

        std::vector<Group> groups;
        std::vector<SplitTile> splits;
        groups.reserve(count);
        index_t blocks       = 0;
        std::size_t elements = 0;
        for(const auto& d : descs)
        {
            if(!d.M || !d.N || !d.K)
                continue;
            const auto id       = static_cast<index_t>(groups.size());
            const index_t slots = max(1, budget / count + (id < budget % count));
            const StreamKHostArgs host{
                d.a_ptr, d.b_ptr, d.e_ptr, d.M, d.N, d.K, d.stride_A, d.stride_B, d.stride_E};
            const Args args{host, slots, xccs, num_cu};
            if(!Job::template IsSupportedArgumentImpl<false>(args))
                throw std::invalid_argument("Arguments not supported for grouped Stream-K");
            const auto& p   = args.tile_partitioner;
            const auto grid = p.grid_size().x;
            if(grid > static_cast<unsigned>(limit - blocks))
                throw std::overflow_error("Grouped Stream-K grid too large");
            const auto end = blocks + static_cast<index_t>(grid);
            groups.push_back({args, blocks, end});
            blocks = end;
            if constexpr(!Atomic)
            {
                ForEachSplitTile(p, id, [&](SplitTile tile) { splits.push_back(tile); });
                elements += Slot(p.get_sk_ctas(), false) * TileSize;
            }
        }

        DeviceMem partials(elements * sizeof(float));
        if constexpr(!Atomic)
        {
            auto* ptr = static_cast<float*>(partials.GetDeviceBuffer());
            for(auto& group : groups)
            {
                const auto n = group.args.tile_partitioner.get_sk_ctas();
                if(n > 0)
                {
                    group.args.workspace_ptr = ptr;
                    ptr += Slot(n, false) * TileSize;
                }
            }
        }
        DeviceMem descriptors(groups.size() * sizeof(Group));
        const auto* device_groups = static_cast<const Group*>(descriptors.GetDeviceBuffer());
        HIP_CHECK_ERROR(hipMemcpyWithStream(descriptors.GetDeviceBuffer(),
                                            groups.data(),
                                            groups.size() * sizeof(Group),
                                            hipMemcpyHostToDevice,
                                            stream.stream_id_));
        const auto main = make_kernel<1>(
            GroupedStreamKKernel{}, dim3(blocks), Job::BlockSize(), 0, device_groups, count);
        if constexpr(Atomic)
        {
            auto reset = [&] {
                for(const auto& group : groups)
                {
                    const auto& a = group.args;
                    if(a.tile_partitioner.get_sk_ctas() > 0)
                        HIP_CHECK_ERROR(hipMemset2DAsync(a.e_ptr,
                                                         a.stride_E * sizeof(Output),
                                                         0,
                                                         a.N * sizeof(Output),
                                                         a.M,
                                                         stream.stream_id_));
                }
            };
            return launch_kernel_time_mask(stream, reset, main);
        }
        else
        {
            if(splits.empty())
                return launch_kernel(stream, main);
            DeviceMem fixups(splits.size() * sizeof(SplitTile));
            HIP_CHECK_ERROR(hipMemcpyWithStream(fixups.GetDeviceBuffer(),
                                                splits.data(),
                                                splits.size() * sizeof(SplitTile),
                                                hipMemcpyHostToDevice,
                                                stream.stream_id_));
            const auto* device_splits = static_cast<const SplitTile*>(fixups.GetDeviceBuffer());
            return launch_kernel(stream,
                                 main,
                                 make_kernel<1>(Reduce{},
                                                dim3(static_cast<unsigned>(splits.size())),
                                                dim3(Reduce::kBlockSize),
                                                0,
                                                device_groups,
                                                device_splits));
        }
    }
};

} // namespace ck_tile
