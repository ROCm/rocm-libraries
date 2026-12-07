// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/utilities/Sha256.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

/// @file CodeIdentity.hpp
/// @brief Identities of the code that produced a cached value (RFC 0026 §7.1): the compiler
/// fingerprint for JIT code objects, and the library fallback for an engine revision.
///
/// An identity is computed from file contents, never from a path or a version string, so
/// entries survive rebuilds that leave the code unchanged and miss after any change. When an
/// identity cannot be computed, the caller keeps the dependent namespaces in process memory
/// only (§7.1).
namespace hipdnn_backend::cache
{

using hipdnn_data_sdk::utilities::Sha256Digest;

class UnifiedCache;

/// What a file is on its volume: the memo key for its digest. A file replaced or rewritten
/// changes at least one of these.
struct FileStamp
{
    uint64_t device = 0;
    uint64_t inode = 0;
    uint64_t size = 0;
    int64_t modifiedNanoseconds = 0;

    bool operator==(const FileStamp& other) const
    {
        return device == other.device && inode == other.inode && size == other.size
               && modifiedNanoseconds == other.modifiedNanoseconds;
    }
};

/// The stamp of @p file, following symlinks; nothing if it cannot be read.
std::optional<FileStamp> stampOf(const std::filesystem::path& file);

/// SHA-256 of @p file's bytes. Remembered in @p cache by the file's path and stamp, so a node
/// hashes a large library (comgr is 164 MB) once per install rather than once per process.
/// Nothing if the file cannot be read or changes while it is hashed.
std::optional<Sha256Digest> fileDigest(UnifiedCache& cache, const std::filesystem::path& file);

/// The GNU build ID of the ELF file @p file, from its PT_NOTE segments. Nothing if the file is
/// not a little-endian ELF file or carries no build ID.
std::optional<std::vector<uint8_t>> elfBuildId(const std::filesystem::path& file);

/// The engine revision for an engine whose plugin reports none: the plugin library's ELF build
/// ID ("build-id:<hex>"), else the SHA-256 of its bytes ("sha256:<hex>"). Nothing if neither
/// can be computed.
std::optional<std::string> libraryRevisionFallback(UnifiedCache& cache,
                                                   const std::filesystem::path& library);

/// The files whose bytes decide what a JIT compile produces: the comgr and hipRTC libraries
/// (and hipRTC's builtin headers) that the loaded HIP runtime uses, and the device-library
/// bitcode installed beside it. A library already loaded is used as loaded; one not yet loaded
/// is the file the HIP runtime will load from its own directory. Nothing if comgr or hipRTC
/// cannot be found.
std::optional<std::vector<std::filesystem::path>> compilerFiles();

/// SHA-256 over the name and digest of each of @p files, in order. File names, not paths, so
/// the same toolchain installed under another prefix gives the same fingerprint. Nothing if any
/// file cannot be read.
std::optional<Sha256Digest> compilerFingerprintOf(UnifiedCache& cache,
                                                  const std::vector<std::filesystem::path>& files);

/// compilerFingerprintOf(compilerFiles()) through the process-wide cache, computed once per
/// process.
std::optional<Sha256Digest> compilerFingerprint();

} // namespace hipdnn_backend::cache
