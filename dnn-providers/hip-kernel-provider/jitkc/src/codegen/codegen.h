// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// BIR -> LLVM-C module -> optimized module -> LLVM-C object -> comgr link -> HSACO.
#pragma once

#include "ir/ir.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace jitkc::codegen
{

struct Options
{
    std::string target; // "gfx1151", "gfx950", "gfx11-generic", ...
    bool keepLlvmText = false; // keep optimized .ll text for inspection
    bool keepIsa = false; // keep disassembly
    // Preload the leading kernel arguments into SGPRs (gfx942 / gfx950 kernarg preloading): they are in
    // registers at wave start instead of loaded from the kernarg segment. Off by default
    // (JITKC_KERNARG_PRELOAD=1 turns it on for those targets; it is part of the content key).
    bool kernargPreload = false;
    // Source-line tables: DWARF line rows (and inline frames for std modules and device functions) that map
    // each instruction to the jkl line whose op built it (ir::Op::loc). Off by default; on, it adds .debug_*
    // sections and leaves the code unchanged (it is part of the content key). debugFile: the kernel file's
    // name as its locations spell it (the descriptor's "kernel"), relative.
    bool debugLines = false;
    std::string debugFile;
};

struct Output
{
    std::vector<uint8_t> codeObject;
    std::vector<uint8_t> relocatable; // the object before linking
    std::string metadataJson; // amdhsa.kernels from the code object note, as JSON
    std::string llvmText; // optimized .ll (when requested)
    std::string isa; // disassembly (when requested)
    std::string llvmVersion;
    // Wall time of each codegen phase in ms (emit: BIR -> LLVM module incl. fragments and the
    // AutoUpgrade round trip; front_o3: the O3 pipeline; back: object (+ ISA) code generation; link:
    // comgr link + metadata). Reported on stderr with JITKC_PHASE_TIMES=1 (core/generate.cpp); never in
    // the metadata.
    double emitMs = 0, frontO3Ms = 0, backMs = 0, linkMs = 0;
    // The part of backMs that is code generation of the shipped object.
    double codegenMs = 0;
};

// Version of the LLVM codegen links: {major, minor, patch}.
std::array<int, 3> llvmVersion();
// "llvm 23.0.0 (build-id <hex>) comgr 3.0 (build-id <hex>) pipeline <shape>": the code generator, the
// linker and the pipeline shape jitkc runs, part of every content key (A5), since the same
// inputs compiled by another LLVM, comgr or pipeline can give other bytes. Ends with
// " llvm-args <words>" when JITKC_LLVM_ARGS sets code generator options in this process.
const std::string& toolchainVersion();

// True once a compile in this process applied LLVM options (a kernel's jitkc.llvm_option, or
// JITKC_LLVM_ARGS). LLVM's C API cannot reset them, so the compile worker exits after such a compile.
bool llvmOptionsApplied();

// Returns an empty string on success, or a diagnostic.
std::string compile(const ir::Kernel& k, const Options& opts, Output& out);

// Non-empty while codegen runs a step whose LLVM fatal error has a better diagnostic than LLVM's
// reason (the compile worker's fatal handler reports this instead). Thread-local.
std::string fatalContext();

// Links one kernel's relocatable into its code object, as every compile does (jitkc-worker-testfaults
// hands it a corrupt object to exercise the link's input checks).
std::string link(const std::vector<uint8_t>& relocatable,
                 const std::string& target,
                 std::vector<uint8_t>& codeObject);

} // namespace jitkc::codegen
