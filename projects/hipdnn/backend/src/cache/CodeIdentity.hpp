// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CompilerEnvironment.hpp>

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
using hipdnn_data_sdk::utilities::cache::CompilerEnvironment;
using hipdnn_data_sdk::utilities::cache::compilerEnvironment;

class UnifiedCache;
struct NamespaceSpec;

/// What a file is on its volume: the memo key for its digest. A file replaced or rewritten
/// changes at least one of these.
struct FileStamp
{
    uint64_t device = 0;
    uint64_t inode = 0;
    uint64_t size = 0;
    uint64_t modifiedNanoseconds = 0;

    bool operator==(const FileStamp& other) const
    {
        return device == other.device && inode == other.inode && size == other.size
               && modifiedNanoseconds == other.modifiedNanoseconds;
    }

    bool operator!=(const FileStamp& other) const
    {
        return !(*this == other);
    }
};

/// The stamp of @p file, following symlinks; nothing if it cannot be read.
std::optional<FileStamp> stampOf(const std::filesystem::path& file);

#if defined(__linux__)
/// The file stamp only if @p address belongs to the same device and inode as @p path.
std::optional<FileStamp> mappedLibraryStamp(const std::filesystem::path& path, uintptr_t address);
#endif

/// The memo of file digests, `identity/files`, keyed by a file's path and stamp. Rotating
/// (unpinned) so digests of superseded files age out under LRU without consuming the pinned
/// budget. Local-only: a path, inode and mtime mean nothing on another node, so its entries
/// never reach a shared tier (RFC 0026 §8.5).
NamespaceSpec fileDigestSpec();

/// SHA-256 of @p file's bytes. Remembered in @p cache by the file's path and stamp
/// (fileDigestSpec), in process memory and the node-local tier only, so a node hashes a large
/// library (comgr is 164 MB) once per install rather than once per process. Nothing if the file
/// cannot be read or changes while it is hashed.
std::optional<Sha256Digest> fileDigest(UnifiedCache& cache, const std::filesystem::path& file);

/// The GNU build ID of the ELF file @p file, from its PT_NOTE segments. Nothing if the file is
/// not a little-endian ELF file or carries no build ID.
std::optional<std::vector<uint8_t>> elfBuildId(const std::filesystem::path& file);

/// DT_NEEDED sonames and DT_RUNPATH/DT_RPATH entries read from an ELF binary's PT_DYNAMIC table.
struct ElfDynamicInfo
{
    std::vector<std::string> needed;
    std::vector<std::string> runpaths;
};

/// Reads DT_NEEDED and DT_RUNPATH/DT_RPATH entries from the little-endian ELF file @p file.
/// Returns an empty ElfDynamicInfo if @p file has no PT_DYNAMIC segment, or std::nullopt if @p file
/// is unreadable or not a valid little-endian ELF image.
std::optional<ElfDynamicInfo> elfDynamicInfo(const std::filesystem::path& file);

/// The CodeView RSDS PDB GUID and age (20 bytes) of the PE/COFF file @p file. Nothing if the
/// file is not a PE image or carries no RSDS debug entry.
std::optional<std::vector<uint8_t>> peCodeViewId(const std::filesystem::path& file);

/// The engine revision for an engine whose plugin reports none: the plugin library's ELF build
/// ID ("build-id:<hex>"), else its PE CodeView PDB GUID and age ("pe-cv:<hex>"), else the SHA-256
/// of its bytes ("sha256:<hex>"). Nothing if none can be computed.
std::optional<std::string> libraryRevisionFallback(UnifiedCache& cache,
                                                   const std::filesystem::path& library);

/// Like libraryRevisionFallback(cache, library), but returns std::nullopt when @p library's
/// FileStamp differs from @p expectedStamp before or after reading it, preventing a binary
/// replaced on disk after load from being attributed to the in-memory image.
std::optional<std::string> libraryRevisionFallback(UnifiedCache& cache,
                                                   const std::filesystem::path& library,
                                                   const FileStamp& expectedStamp);
/// A compiler library under the name it is hashed as: a fixed logical stem ("amd_comgr",
/// "hiprtc", "hiprtc-builtins"), so "libhiprtc.so.7" and "libhiprtc.so.7.1.70100" holding the
/// same bytes give the same fingerprint.
struct CompilerLibrary
{
    std::string logicalName;
    std::filesystem::path path;
    std::optional<FileStamp> mappedStamp = std::nullopt;
};

/// The device-library bitcode a JIT compile links (RFC 0026 §7.1). @p source names the
/// directory logically, never by absolute path: "HIP_DEVICE_LIB_PATH", "llvm/amdgcn/bitcode",
/// "lib/llvm/amdgcn/bitcode", "amdgcn/bitcode" (relative to the library directory), or "none"
/// when no directory exists, which is not an error because comgr embeds its own device libraries.
struct DeviceBitcode
{
    std::string source = "none";
    std::vector<std::filesystem::path> files;
};

/// The files whose bytes decide what a JIT compile produces.
struct CompilerInputs
{
    std::vector<CompilerLibrary> libraries;
    DeviceBitcode bitcode;
};

/// The device-library bitcode for libraries installed in @p libraryDirectory: if
/// HIP_DEVICE_LIB_PATH is set (via getSecureEnv), that directory alone (failing closed with
/// std::nullopt if missing or unreadable, matching clang's driver); otherwise the first existing
/// directory of "<libdir>/llvm/amdgcn/bitcode" ("<dir>/../lib/llvm/amdgcn/bitcode" on Windows)
/// then "<libdir>/../amdgcn/bitcode", or "none" when neither exists. Returns std::nullopt if a
/// directory cannot be inspected or listed.
std::optional<DeviceBitcode> findDeviceBitcode(const std::filesystem::path& libraryDirectory);
/// Resolves the comgr and hipRTC libraries (and hipRTC's builtin headers), any dynamically
/// linked LLVM/clang-cpp DSOs they declare, and the device-library bitcode beside them against
/// @p loadedLibraries.
std::optional<CompilerInputs>
    compilerFiles(const std::vector<std::filesystem::path>& loadedLibraries);

/// The comgr and hipRTC libraries (and hipRTC's builtin headers) that the loaded HIP runtime
/// uses, and the device-library bitcode beside them (findDeviceBitcode). A library already
/// loaded is used as loaded; one not yet loaded is the file the HIP runtime will load from its
/// own directory. Nothing if comgr or hipRTC cannot be found.
std::optional<CompilerInputs> compilerFiles();

/// The compiler fingerprint (RFC 0026 §7.1): SHA-256 over
///   - each library's logical name and identity: "build-id:<hex>" when it carries a GNU build
///     ID, else "pe-cv:<hex>" on PE images with RSDS debug info, else "sha256:<hex>" of its bytes;
///   - the bitcode source name, then each .bc file's basename and SHA-256;
///   - @p environment, in order.
/// Names, never paths, so the same toolchain installed under another prefix gives the same
/// fingerprint. Nothing if any library or bitcode file cannot be read.
std::optional<Sha256Digest> compilerFingerprintOf(UnifiedCache& cache,
                                                  const CompilerInputs& inputs,
                                                  const std::vector<std::string>& environment);

/// Only the successful file digest is process-wide. The environment is sampled on each
/// request; callers may pass the same snapshot they use for the bypass decision.
std::optional<Sha256Digest> compilerFingerprint(const CompilerEnvironment& environment
                                                = compilerEnvironment());

} // namespace hipdnn_backend::cache
