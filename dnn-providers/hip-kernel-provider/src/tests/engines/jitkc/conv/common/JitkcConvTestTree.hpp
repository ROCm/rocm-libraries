// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <filesystem>

/**
 * @file JitkcConvTestTree.hpp
 * @brief The descriptor tree a conv engine test's `jitkc` UKD is bounded by. A kernel directory is
 *        src/engines/jitkc/conv/<family>/kernels/<kernel>/, and its descriptor names the shared
 *        auxiliaries in common/kernels/ ("../../../common/kernels/<name>/<name>.jitkcd.json"), so the
 *        tree is the conv root that holds every family.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test
{

/// The tree root of kernel directory <conv>/<family>/kernels/<kernel>: <conv>. Empty when
/// @p kernelDirectory is (the binary runs without the source tree).
inline std::filesystem::path convTreeRoot(const std::filesystem::path& kernelDirectory)
{
    if(kernelDirectory.empty())
    {
        return {};
    }
    return kernelDirectory.parent_path().parent_path().parent_path();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test
