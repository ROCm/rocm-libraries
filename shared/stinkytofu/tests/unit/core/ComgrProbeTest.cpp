// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cstdlib>
#include <optional>
#include <string>

#include "stinkytofu/hardware/ComgrProbe.hpp"
#include "stinkytofu/hardware/ToolchainCaps.hpp"

using namespace stinkytofu;

TEST(ComgrProbeTest, HasComgrSupport) {
    EXPECT_TRUE(hasComgrSupport());
}

TEST(ComgrProbeTest, ValidInstructionAssembles) {
    constexpr const char* kIsa = "amdgcn-amd-amdhsa--gfx1250";
    if (!comgrSupportsIsa(kIsa)) {
        GTEST_SKIP() << "Installed comgr does not list " << kIsa
                     << "; skipping assembler round-trip test.";
    }
    EXPECT_TRUE(tryAssembleWithComgr("s_nop 0", kIsa, 32));
}

TEST(ComgrProbeTest, InvalidInstructionFails) {
    EXPECT_FALSE(tryAssembleWithComgr("s_bogus_not_real 0", "amdgcn-amd-amdhsa--gfx1250", 32));
}

TEST(ComgrProbeTest, InvalidIsaFails) {
    EXPECT_FALSE(tryAssembleWithComgr("s_nop 0", "amdgcn-amd-amdhsa--gfx0000", 32));
}

// comgr creates its work directory under TMPDIR before the assembler runs. When it cannot, the
// probe has no answer, and returning false would read as "the assembler rejected the input".
TEST(ComgrProbeTest, UnusableTmpdirIsAnError) {
    constexpr const char* kIsa = "amdgcn-amd-amdhsa--gfx1250";
    if (!comgrSupportsIsa(kIsa)) {
        GTEST_SKIP() << "Installed comgr does not list " << kIsa << ".";
    }
    const char* saved = std::getenv("TMPDIR");
    std::optional<std::string> previous = saved ? std::optional<std::string>(saved) : std::nullopt;
    setenv("TMPDIR", "/nonexistent/stinkytofu-comgr-probe", 1);
    auto starved = assembleWithComgr("s_nop 0", kIsa, 32);
    EXPECT_TRUE(starved.hasError());
    if (previous)
        setenv("TMPDIR", previous->c_str(), 1);
    else
        unsetenv("TMPDIR");
    auto accepted = assembleWithComgr("s_nop 0", kIsa, 32);
    ASSERT_TRUE(accepted.hasValue()) << accepted.getError();
    EXPECT_TRUE(*accepted);
}

TEST(ToolchainCapsTest, ProbeGfx1250ReturnsNonNone) {
    constexpr const char* kIsa = "amdgcn-amd-amdhsa--gfx1250";
    if (!comgrSupportsIsa(kIsa)) {
        GTEST_SKIP() << "Installed comgr does not list " << kIsa
                     << "; ToolchainCaps cannot probe vgprMsbMode.";
    }
    auto caps = ToolchainCaps::probe(GfxArchID::Gfx1250);
    EXPECT_NE(caps.vgprMsbMode, VgprMsbMode::None);
}

TEST(ToolchainCapsTest, ProbeIsCached) {
    auto caps1 = ToolchainCaps::probe(GfxArchID::Gfx1250);
    auto caps2 = ToolchainCaps::probe(GfxArchID::Gfx1250);
    EXPECT_EQ(caps1.vgprMsbMode, caps2.vgprMsbMode);
}
