// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Reads an AMDGPU code object's metadata note (NT_AMDGPU_METADATA, msgpack) without LLVM.
// The input is treated as untrusted: every offset and length is bounds-checked, nesting and node
// counts are capped, and anything unexpected is a diagnostic, never a crash.
#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace jitkc::codegen
{

struct ElfInfo
{
    uint16_t type = 0; // e_type (ET_REL 1, ET_DYN 3)
    uint32_t flags = 0; // e_flags (mach + xnack/sramecc + generic version)
    uint8_t abiVersion = 0; // EI_ABIVERSION (code object v4 = 2, v5 = 3, v6 = 4)
};

// ELF64 little-endian EM_AMDGPU header checks; fills `info`. Empty string on success.
std::string readElfHeader(const uint8_t* data, size_t size, ElfInfo& info);

// Decodes the metadata note into JSON with the same conversions comgr's metadata API applied
// (jitkc's artifact metadata was produced through it): every scalar becomes its comgr string
// (booleans "1"/"0", integers in decimal, floats as %e, nil ""), then a string of 1-18 decimal
// digits becomes a JSON integer. Maps become objects, arrays arrays. Empty string on success.
std::string readMetadata(const uint8_t* data, size_t size, nlohmann::json& root);

// The "amdhsa.kernels" value of the metadata note as compact JSON (what codegen::Output::metadataJson
// held under comgr); empty `out` when the note has no kernels entry.
std::string kernelsMetadataJson(const std::vector<uint8_t>& codeObject, std::string& out);

} // namespace jitkc::codegen
