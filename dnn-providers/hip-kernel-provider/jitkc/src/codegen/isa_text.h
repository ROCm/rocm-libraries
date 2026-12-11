// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The ISA text a compile emits on request (--emit isa, JITKC_EMIT_ISA): a side output made after the code
// object is final. It never feeds the code object, the content key or a cache entry, and it is never
// assembled.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace jitkc::codegen::isa
{

// One function of a code object's executable sections (a kernel or a device function), disassembled with
// LLVM's disassembler. insts are "mnemonic operands" with single spaces; a branch's target operand is
// "@<index of the target instruction>" (or "@<hex address>" when the target is outside the function).
struct Function
{
    std::string name;
    uint64_t address = 0;
    std::vector<uint64_t> addresses; // per instruction
    std::vector<std::string> insts;
    std::vector<uint32_t> words; // the undecodable words, when an instruction does not decode
};

// Disassembles every function symbol of `codeObject` (ELF64 AMDGPU; bounds-checked) for `triple` / `cpu`.
// Empty string on success.
std::string disassemble(const std::vector<uint8_t>& codeObject,
                        const std::string& triple,
                        const std::string& cpu,
                        std::vector<Function>& out);

// The instructions of each function of an LLVM assembly listing, normalized as Function::insts (labels
// resolved to instruction indices). Functions are the listing's "name:" ... ".Lfunc_end" bodies.
std::vector<Function> listingFunctions(const std::string& listing);

// What LLVM's occupancy reads from the compile that the code object does not record: the minimum of the
// kernel's amdgpu-flat-work-group-size (0: its maximum) and the maximum of its amdgpu-waves-per-eu (0: none).
struct LaunchBounds
{
    uint32_t flatWorkgroupMin = 0;
    uint32_t wavesPerEu = 0;
};

// The ISA side output for a compile: `listing` (LLVM's assembly listing of a second codegen run, made from
// the same input as the object's) is kept, with a first line saying so, when its instructions are the code
// object's instruction for instruction; otherwise the text is the code object's disassembly, with its
// resource metadata (metadataJson: amdhsa.kernels), its occupancy (computed from the metadata, the kernel
// descriptor, jitkc's target table and `bounds`, as LLVM's listing reports it) and kernel descriptor fields,
// and a first line naming the first difference. Either way it describes the code that ships.
// JITKC_ISA_DISASSEMBLE=1 (a debug aid) always gives the disassembly. Empty string on success; on failure
// `text` is unchanged.
std::string sideOutput(const std::vector<uint8_t>& codeObject,
                       const std::string& triple,
                       const std::string& cpu,
                       const std::string& metadataJson,
                       const LaunchBounds& bounds,
                       std::string& text);

} // namespace jitkc::codegen::isa
