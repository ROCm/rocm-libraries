// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include <cmath>
#include <iostream>
#include <numeric>
#include <hip/hip_runtime.h>
#include "ck/utility/env.hpp"
#include "ck/utility/number.hpp"
#include "ck/host_utility/hip_check_error.hpp"
#include "ck/ck.hpp"

namespace ck {
namespace tensor_operation {
namespace device {

/// Ensures GemmKBatch in conv to GEMM transforms is never 0 (would zero the divisor in
/// integer_divide_ceil(GemmKTotal, GemmK1Number * K0PerBlock * GemmKBatch)).
inline constexpr index_t clamp_gemm_k_batch(index_t k_batch) noexcept
{
    return k_batch < 1 ? index_t{1} : k_batch;
}

/// The instance's IsSupportedArgument for an argument built while choosing k_batch.
///
/// The caller attaches the workspace only after the argument is built, and some instances reject a
/// null workspace pointer outright. That rejection says nothing about k_batch, so the probe is
/// judged as if the workspace were attached. IsSupportedArgument only tests the pointer for null;
/// it never dereferences it.
template <typename DeviceOp, typename Argument>
bool is_supported_once_workspace_attached(Argument arg)
{
    arg.p_workspace_ = &arg;
    return DeviceOp::IsSupportedArgument(arg);
}

/// Makes an auto-deduced k_batch (split_k < 0) one the instance supports.
///
/// The occupancy-based deduction depends on the device's CU count and on the kernel's register
/// use, so the same problem can deduce a different k_batch on another device or after a compiler
/// change. An instance can reject some k_batch > 1 (for example when each split leaves too few K
/// loops for the pipeline's prefetch stages), so the deduced value alone can make a problem that
/// the instance supports at k_batch 1 unsupported under split_k = -1.
///
/// is_supported(k) must answer the instance's own IsSupportedArgument for the argument built with
/// k_batch = k. Returns the deduced k_batch if supported; otherwise the largest smaller supported
/// k_batch. If k_batch 1 is not supported either, the deduced value is returned unchanged, so an
/// instance rejected for reasons unrelated to k_batch behaves as before.
template <typename IsSupported>
index_t largest_supported_k_batch(index_t deduced_k_batch, IsSupported&& is_supported)
{
    if(deduced_k_batch <= 1 || is_supported(deduced_k_batch) || !is_supported(index_t{1}))
    {
        return deduced_k_batch;
    }
    for(index_t k_batch = deduced_k_batch - 1; k_batch > 1; --k_batch)
    {
        if(is_supported(k_batch))
        {
            return k_batch;
        }
    }
    return 1;
}

struct DeviceProperties
{
    DeviceProperties()
    {
        hipDeviceProp_t dev_prop;
        hipDevice_t dev;
        hip_check_error(hipGetDevice(&dev));
        hip_check_error(hipGetDeviceProperties(&dev_prop, dev));

        num_cu_ = dev_prop.multiProcessorCount;
    };
    int num_cu_;
};

inline ck::index_t get_best_occupancy_k_batch_value(int max_occupancy, ck::index_t grid_size)
{
    static DeviceProperties device_properties;
    const int max_capacity = max_occupancy * device_properties.num_cu_;

    ck::index_t k_batch = 1;
    if(grid_size <= 0)
    {
        return k_batch;
    }
    const auto optimal_split =
        static_cast<ck::index_t>(std::floor((1.0 * max_capacity) / grid_size));
    if(optimal_split > 1)
    {
        k_batch = optimal_split;
    }

    if(ck::EnvIsEnabled(CK_ENV(CK_LOGGING)))
    {
        std::cout << "[SPLIT-K AUTODEDUCE] Max active thread blocks per CU for GEMM kernel:  "
                  << max_occupancy << std::endl;
        std::cout << "[SPLIT-K AUTODEDUCE] Output grid size:  " << grid_size << std::endl;
        std::cout << "[SPLIT-K AUTODEDUCE] Optimal split-k value " << k_batch << std::endl;
    }
    return k_batch;
}

template <ck::index_t NDimSpatial, typename IndexType = index_t>
inline auto
get_bwd_weight_gemm_sizes(const std::array<IndexType, NDimSpatial + 3>& a_g_n_k_wos_lengths,
                          const std::array<IndexType, NDimSpatial + 3>& e_g_k_c_xs_lengths)
{
    static constexpr auto I1 = Number<1>{};
    static constexpr auto I2 = Number<2>{};

    // The input array has elements in the order: G, N, K, Do, Ho, Wo
    // GemmK = N * Do * Ho * Wo for the BWD weight pass.
    constexpr IndexType spatial_offset = 3;
    const IndexType DoHoWo = std::accumulate(begin(a_g_n_k_wos_lengths) + spatial_offset,
                                             end(a_g_n_k_wos_lengths),
                                             IndexType{1},
                                             std::multiplies<>{});
    const auto gemmK       = a_g_n_k_wos_lengths[I1] * DoHoWo;

    // The GEMM M dimension is the number of output channels.
    const auto gemmM = e_g_k_c_xs_lengths[I1];

    // The output array has elements in the order: G, K, C, X, Y, Z
    // GemmN = C * X * Y * Z for the BWD weight pass.
    const IndexType XYZ = std::accumulate(begin(e_g_k_c_xs_lengths) + spatial_offset,
                                          end(e_g_k_c_xs_lengths),
                                          IndexType{1},
                                          std::multiplies<>{});
    const auto gemmN    = e_g_k_c_xs_lengths[I2] * XYZ;
    return std::make_tuple(gemmM, gemmN, gemmK);
}

template <ck::index_t MPerBlock, ck::index_t NPerBlock>
inline ck::index_t calculate_mn_grid_size(ck::index_t gemmM, ck::index_t gemmN)
{
    const auto M0 = math::integer_divide_ceil(gemmM, MPerBlock);
    const auto N0 = math::integer_divide_ceil(gemmN, NPerBlock);
    return M0 * N0;
}

} // namespace device
} // namespace tensor_operation
} // namespace ck
