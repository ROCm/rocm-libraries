// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Target check for jitkc.intrinsic calls (RFC 0023 A3). LLVM's verifier checks an intrinsic's
// signature but not whether the target has the instruction: an AMDGPU intrinsic the target lacks
// ends in "Cannot select" (a fatal error) or, worse, in an instruction the target cannot encode,
// which crashes the backend (llvm.amdgcn.s.barrier.signal on gfx90a segfaults in BranchRelaxation).
// So llvm.amdgcn.* intrinsics must be in this table, with the targets they exist on.
#pragma once

#include "ir/ir.h"

#include <string>

namespace jitkc
{

// Returns "" if every intrinsic op in k is available on target, else a diagnostic naming the
// first one that is not (with its kernel line).
std::string checkIntrinsics(const ir::Kernel& k, const std::string& target);

// Whether JITKC_EXPERIMENT_NO_INTRINSIC_TABLE (a measurement switch) turns the table check off: read through
// the secure-environment helper, so ignored in secure execution. `secure` is for tests; checkIntrinsics
// passes isSecureExecution().
bool intrinsicTableDisabled(bool secure);

// The table as text (one row per family: name, targets), for documentation and tests.
std::string intrinsicTable();

} // namespace jitkc
