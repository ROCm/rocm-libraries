// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

/// @file CachePlacement.hpp
/// @brief Where the persistent L1 tier lives and whether it may hold code (RFC 0026 §9.2, §9.3).
///
/// Placement judges the configured cache root with hipDNN's own filesystem allowlist, moves L1
/// to a per-user node-local directory when the root is on shared storage, and checks ownership
/// and mode of the directory it picks. Nothing here logs: results carry warnings and a summary
/// line for the core to log once.
namespace hipdnn_backend::cache
{

/// How a filesystem behaves for a cache root.
enum class FilesystemKind
{
    LOCAL, ///< Node-local disk.
    RAM, ///< Node-local and RAM-backed (tmpfs, ramfs, RAM disk).
    SHARED, ///< Network, distributed or unknown filesystem.
};

/// Classifies the filesystem of @p path, judged on its nearest existing ancestor (§9.2).
/// Linux: a statfs type allowlist; anything unknown, and a statfs failure, is SHARED. Windows:
/// UNC paths are SHARED; otherwise GetDriveTypeW on the volume root decides.
FilesystemKind classifyFilesystem(const std::filesystem::path& path);

#if defined(__linux__)
/// The pure statfs f_type mapping behind classifyFilesystem() on Linux.
FilesystemKind classifyFilesystemMagic(uint64_t magic);
#endif

/// Classifier used by resolvePlacement(); tests inject one to simulate shared storage.
using FilesystemClassifier = std::function<FilesystemKind(const std::filesystem::path&)>;

/// What the owner and mode of a directory allow (§9.3).
enum class DirectoryTrust
{
    PRIVATE, ///< Owned by the effective user and writable by no one else.
    LOOSE, ///< Owned by the effective user, but group or others can write it.
    FOREIGN, ///< Owned by another user.
    NOT_A_DIRECTORY, ///< Not a directory, or a symlink where symlinks are not allowed.
    MISSING, ///< Does not exist.
    FAILED, ///< Could not be inspected.
};

/// Checks owner and write access of @p path on an open handle. With @p allowSymlink false the
/// last component must not be a symlink (or, on Windows, any reparse point).
/// Linux: owner must be the effective user (else FOREIGN); group or other write is LOOSE.
/// Windows: owner must be the process user, LocalSystem or BUILTIN\Administrators (else
/// FOREIGN); a NULL DACL, or an allow ACE granting any write, delete or ownership right to
/// another SID (CREATOR OWNER and OWNER RIGHTS excepted) is LOOSE.
DirectoryTrust checkDirectoryTrust(const std::filesystem::path& path, bool allowSymlink);

/// Makes an owned directory private through an open handle: mode 0700 on Linux; on Windows a
/// protected DACL granting full control only to the user, LocalSystem and Administrators.
/// Fails on a directory owned by someone else, and on a symlink unless @p allowSymlink.
bool makeDirectoryPrivate(const std::filesystem::path& path, bool allowSymlink = false);

/// Creates @p path (missing parents with default permissions, the leaf private: mode 0700, or
/// the protected DACL on Windows), makes a LOOSE leaf private, and returns the final trust.
/// Only called on first write (C3).
DirectoryTrust ensurePrivateDirectory(const std::filesystem::path& path, bool allowSymlink = false);

/// Everything resolvePlacement() reads from the process environment.
struct PlacementInputs
{
    std::filesystem::path configuredRoot; ///< Empty disables persistence.
    bool explicitRoot = false; ///< Named by HIPDNN_CACHE_DIR; may then be a symlink.
    bool keepSharedL1 = false; ///< HIPDNN_CACHE_SHARED_L1.
    std::string tmpDir; ///< UTF-8. Linux ${TMPDIR:-/tmp}; Windows %TEMP%.
    std::string xdgRuntimeDir; ///< UTF-8. $XDG_RUNTIME_DIR, empty if unset.
    bool secureExecution = false;
};

/// Reads HIPDNN_CACHE_SHARED_L1, TMPDIR (Windows TEMP), XDG_RUNTIME_DIR and secure execution.
/// All variables are read with getSecureEnv, so under secure execution they take defaults.
PlacementInputs placementInputsFromEnvironment(std::filesystem::path configuredRoot,
                                               bool explicitRoot);

/// Where L1 goes.
struct Placement
{
    std::optional<std::filesystem::path> l1Root; ///< Empty: no L1, memory only.
    FilesystemKind l1Kind = FilesystemKind::LOCAL;
    bool relocated = false; ///< L1 moved off a shared root.
    std::optional<std::filesystem::path> relocatedFrom; ///< The shared root, when relocated.
    bool codeAllowed = true; ///< Whether code namespaces may persist in L1.
    std::vector<std::string> warnings; ///< Each fallback, for one warning log each.
    std::string summary; ///< One line for the info log and the info call.
};

/// Applies the placement and trust policy (§9.2, §9.3). Never creates anything; it may only
/// reset the mode of an owned LOOSE root to 0700.
Placement resolvePlacement(const PlacementInputs& inputs);

/// resolvePlacement() with an injected filesystem classifier.
Placement resolvePlacement(const PlacementInputs& inputs, const FilesystemClassifier& classify);

const char* toString(FilesystemKind kind);
const char* toString(DirectoryTrust trust);

namespace detail
{

/// The nearest ancestor of @p path (made absolute) that exists; @p path itself if it exists.
std::filesystem::path nearestExistingAncestor(const std::filesystem::path& path);

/// True for 1, true, on, yes, enable, enabled in any case.
bool isTruthy(const std::string& value);

/// Name of the relocated L1 directory under the temp directory: hipdnn-<euid> on Linux;
/// hipdnn-<first 16 hex digits of SHA-256 of the user's SID string> on Windows, where TEMP can
/// be shared (C:\Temp, or the Windows directory when GetTempPathW falls back to it).
std::filesystem::path relocatedDirectoryName();

/// Owner of @p path without following a symlink, such as "uid 1000" or "SID S-1-5-...";
/// empty if unknown.
std::string describeOwner(const std::filesystem::path& path);

} // namespace detail

} // namespace hipdnn_backend::cache
