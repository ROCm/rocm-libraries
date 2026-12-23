// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

namespace stinkytofu {

/// Try to assemble the given string against the specified ISA using comgr.
/// The value is true if assembly succeeds, and false if the assembler rejects
/// the input, comgr does not know the ISA, or comgr is unavailable. It is an
/// error if comgr could not run the assembler (for example when it cannot
/// create its work directory in TMPDIR), since that says nothing about the input.
STINKYTOFU_EXPORT Expected<bool> assembleWithComgr(const std::string& asmString,
                                                   const std::string& isaName,
                                                   uint32_t wavefrontSize);

/// assembleWithComgr(), reporting a fatal error if comgr could not run the
/// assembler rather than letting the failure read as a rejection.
STINKYTOFU_EXPORT bool tryAssembleWithComgr(const std::string& asmString,
                                            const std::string& isaName, uint32_t wavefrontSize);

/// Returns true if comgr support was compiled into this build.
STINKYTOFU_EXPORT bool hasComgrSupport();

/// Returns true if the installed comgr lists `isaName` as a supported ISA.
/// Useful for distinguishing "assembler rejected the input" from
/// "the ISA itself is unknown to this toolchain version".
STINKYTOFU_EXPORT bool comgrSupportsIsa(const std::string& isaName);

}  // namespace stinkytofu
