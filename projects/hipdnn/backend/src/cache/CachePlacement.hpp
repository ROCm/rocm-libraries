// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <sys/stat.h>
#include <sys/types.h>
#endif

/// @file CachePlacement.hpp
/// @brief Where the persistent L1 tier lives and whether it may hold code (RFC 0026 §9.2, §9.3).
///
/// Placement judges the configured cache root with hipDNN's own filesystem allowlist and moves
/// L1 to a per-user node-local directory when the root is on shared storage. It protects against
/// accidents, not other users, with one exception: the relocated directory sits in a temp
/// directory that may be shared across local users, so on Linux and Windows it must be per-user,
/// owned by the effective user and writable by no one else (checkRelocatedDirectory()). Owners
/// and permissions of other existing directories, including a HIPDNN_CACHE_DIR root, are not
/// checked.
/// Nothing here logs: results carry warnings and a summary line for the core to log once.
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

/// What is at a cache directory path.
enum class DirectoryState
{
    DIRECTORY, ///< A usable directory.
    MISSING, ///< Does not exist.
    NOT_A_DIRECTORY, ///< Not a directory, or a symlink or junction where they are not allowed.
    NOT_PRIVATE, ///< Owned by another user, or writable by group or others (relocated root only).
    FAILED, ///< Could not be inspected.
};

/// Inspects @p path. With @p allowSymlink false the last component must not be a symlink (or,
/// on Windows, a junction).
DirectoryState checkDirectory(const std::filesystem::path& path, bool allowSymlink);

/// Creates @p path: missing parents with default permissions, and the leaf, if this call creates
/// it, with owner-only permissions on POSIX so another user's processes do not mix into it.
/// An existing leaf is left as it is and its owner is not checked; the relocated root uses
/// createRelocatedDirectory() instead. Returns the leaf's state. Only called on first write (C3).
DirectoryState createCacheDirectory(const std::filesystem::path& path, bool allowSymlink = false);

/// Inspects the relocated L1 directory @p path (§9.2, §9.3). Its last component may never be a
/// symlink or junction. Linux: the parent temp directory must be privately owned or sticky, and
/// the leaf is opened with O_NOFOLLOW and judged with fstat on that handle; it is DIRECTORY only
/// if owned by the effective user and not writable by group or others, else NOT_PRIVATE. Windows:
/// opened with FILE_FLAG_OPEN_REPARSE_POINT and judged by its owner SID and DACL so only the user,
/// SYSTEM and Administrators may write it.
DirectoryState checkRelocatedDirectory(const std::filesystem::path& path);

/// Creates the relocated L1 directory @p path (mode 0700 on POSIX; an owner-only DACL on Windows;
/// an existing leaf is never modified), then judges it with checkRelocatedDirectory(). Only
/// DIRECTORY means the root may be used; anything else, notably NOT_PRIVATE for a directory
/// another user created first, means L1 is not used. Only called on first write (C3).
DirectoryState createRelocatedDirectory(const std::filesystem::path& path);

/// Everything resolvePlacement() reads from the process environment.
struct PlacementInputs
{
    std::filesystem::path configuredRoot; ///< Empty disables persistence.
    bool explicitRoot = false; ///< Named by HIPDNN_CACHE_DIR; may then be a symlink.
    bool keepSharedL1 = false; ///< HIPDNN_CACHE_SHARED_L1.
    std::string tmpDir; ///< UTF-8. Linux ${TMPDIR:-/tmp}; Windows %TEMP%, else %TMP%, else empty.
    bool secureExecution = false;
};

/// Reads HIPDNN_CACHE_SHARED_L1, TMPDIR (Windows TEMP, then TMP) and secure execution. All
/// variables are read with getSecureEnv, so under secure execution they take defaults.
PlacementInputs placementInputsFromEnvironment(std::filesystem::path configuredRoot,
                                               bool explicitRoot);

/// Where L1 goes.
struct Placement
{
    std::optional<std::filesystem::path> l1Root; ///< Empty: no L1, memory only.
    FilesystemKind l1Kind = FilesystemKind::LOCAL;
    bool relocated = false; ///< L1 moved off a shared root.
    std::optional<std::filesystem::path> relocatedFrom; ///< The shared root, when relocated.
    bool codeAllowed = true; ///< Whether code namespaces may persist in L1 (§9.3).
    /// L1 is the networked or plugin-backed store at this URL instead of a directory (§8.3).
    std::string storeUrl;
    std::vector<std::string> warnings; ///< Each fallback, for one warning log each.
    std::string summary; ///< One line for the info log and the info call.
};

/// Applies the placement policy (§9.2, §9.3). Never creates or changes anything.
Placement resolvePlacement(const PlacementInputs& inputs);

/// resolvePlacement() with an injected filesystem classifier.
Placement resolvePlacement(const PlacementInputs& inputs, const FilesystemClassifier& classify);

const char* toString(FilesystemKind kind);
const char* toString(DirectoryState state);

#if defined(__linux__)
namespace file_ops
{
class FileHandle;
}
#endif

namespace detail
{

/// The nearest ancestor of @p path (made absolute) that exists; @p path itself if it exists.
std::filesystem::path nearestExistingAncestor(const std::filesystem::path& path);

/// True for 1, true, on, yes, enable, enabled in any case.
bool isTruthy(const std::string& value);

/// Name of the relocated L1 directory under the temp directory: hipdnn-<euid> on Linux and
/// hipdnn-<user SID> on Windows, so users sharing a temp directory get separate directories.
std::filesystem::path relocatedDirectoryName();

/// The leaf a directory operation acts on: "a/b/" names "a/b".
std::filesystem::path leafOf(const std::filesystem::path& path);

#if defined(__linux__)
/// The check behind checkRelocatedDirectory(). On DIRECTORY transfers the very handle that
/// passed the check to @p out. If requested, also verifies and returns its /proc/self/fd path
/// for I/O; failure to obtain that path is not permission to use the original name instead.
DirectoryState openRelocatedDirectory(const std::filesystem::path& path,
                                      file_ops::FileHandle& out,
                                      std::filesystem::path* handlePath);

/// Returns 0 and populates `stat` on success, or an `errno` value (`ENOENT`, `EACCES`, ...) on
/// failure.
using LstatFn = std::function<int(const std::filesystem::path&, struct stat&)>;

/// Parses `/proc/self/uid_map` (`<first> <lower> <count>` lines) and
/// `/proc/sys/kernel/overflowuid`, returning `overflowUid` iff @p euid is mapped in the current
/// user namespace and `overflowUid` is NOT mapped. Fails closed to `std::nullopt` on empty or
/// malformed inputs.
std::optional<uid_t> parseUnmappedOverflowUid(std::string_view uidMapText,
                                              std::string_view overflowUidText,
                                              uid_t euid);

/// Verifies that every existing ancestor from @p start up to `/` cannot have children replaced by
/// an unprivileged third party.
bool isSafeAncestorChain(const std::filesystem::path& start,
                         uid_t euid,
                         std::optional<uid_t> unmappedOverflowUid,
                         const LstatFn& lstatFn);
#endif

} // namespace detail

} // namespace hipdnn_backend::cache
