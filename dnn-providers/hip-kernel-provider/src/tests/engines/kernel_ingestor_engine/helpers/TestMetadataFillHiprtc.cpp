// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "engines/kernel_ingestor_engine/helpers/MetadataFillProgram.hpp"
#include "kernel_includes.hpp"
#include "kernel_sources.hpp"

/**
 * @file TestMetadataFillHiprtc.cpp
 * @brief The embedded fill kernel compiles with hipRTC for every architecture the unified
 *        engines run on.
 *
 * Compiling for an explicit --offload-arch needs hipRTC and comgr, and a lane without a GPU
 * may have neither the comgr nor the device bitcode they need, so the cases that call hipRTC
 * skip when no device is present, as the other hipRTC tests do. A plan build is where a
 * compiler failure would surface, so a typo in the source would otherwise be found on the first
 * plan build of a GPU run.
 *
 * Those device cases are in the `StandardTestMetadataFillHiprtc` suite: the `Standard` prefix
 * keeps them out of the host-only quick tier (HIP_KERNEL_PROVIDER_test_categories.yaml) and in
 * the standard tier. The registration check is host-only and stays in `TestMetadataFillHiprtc`.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

bool containsText(const std::vector<uint8_t>& bytes, std::string_view text)
{
    return std::search(bytes.begin(),
                       bytes.end(),
                       text.begin(),
                       text.end(),
                       [](uint8_t byte, char c) { return byte == static_cast<uint8_t>(c); })
           != bytes.end();
}

void expectCompiles(const std::string& arch)
{
    const MetadataFillCompileResult result = compileMetadataFillWithHiprtc(arch);

    EXPECT_EQ(result.status, 0) << result.statusName << "\n" << result.log;
    ASSERT_FALSE(result.codeObject.empty()) << arch << ": hipRTC returned no code\n" << result.log;
    EXPECT_TRUE(containsText(result.codeObject, METADATA_FILL_SYMBOL))
        << arch << ": the code object holds no symbol " << METADATA_FILL_SYMBOL;
    // The code is for the architecture asked for.
    EXPECT_TRUE(containsText(result.codeObject, arch)) << arch << ": the code names no such target";
}

} // namespace

TEST(StandardTestMetadataFillHiprtc, EmbeddedSourceCompilesForGfx942)
{
    SKIP_IF_NO_DEVICES();

    expectCompiles("gfx942");
}

TEST(StandardTestMetadataFillHiprtc, EmbeddedSourceCompilesForGfx950)
{
    SKIP_IF_NO_DEVICES();

    expectCompiles("gfx950");
}

TEST(TestMetadataFillHiprtc, EmbeddedSourceAndContractAreRegistered)
{
    std::string_view source;
    std::string_view contract;
    ASSERT_NO_THROW(source = hip_plugin::getKernelSrc(METADATA_FILL_SOURCE_KEY));
    ASSERT_NO_THROW(contract = hip_plugin::getKernelInc(METADATA_FILL_CONTRACT_KEY));

    EXPECT_NE(source.find(METADATA_FILL_SYMBOL), std::string_view::npos);
    EXPECT_NE(source.find("extern \"C\""), std::string_view::npos);
    EXPECT_NE(source.find(METADATA_FILL_CONTRACT_KEY), std::string_view::npos)
        << "the kernel includes the contract header by the name the include table holds";
    EXPECT_NE(contract.find("struct Args"), std::string_view::npos);
}

// A compiler failure is reported through the result, not thrown, because the cache turns it
// into the refusal that names the kernel, the status and the log.
TEST(StandardTestMetadataFillHiprtc, ACompilerFailureComesBackAsAStatusNotAnException)
{
    SKIP_IF_NO_DEVICES();

    MetadataFillCompileResult result;
    ASSERT_NO_THROW(result = compileMetadataFillWithHiprtc("gfx0000-not-an-architecture"));

    EXPECT_NE(result.status, 0);
    EXPECT_FALSE(result.statusName.empty());
    EXPECT_TRUE(result.codeObject.empty());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
