// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"
#include "FileOps.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <array>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/types.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace hipdnn_backend::cache
{

namespace
{

constexpr auto GROUP_OR_OTHER_WRITE = static_cast<mode_t>(S_IWGRP | S_IWOTH);
constexpr auto OWNER_ONLY = static_cast<mode_t>(S_IRWXU);
constexpr size_t MAX_PROC_FILE_BYTES = 65536;

bool isAsciiSpace(char c) noexcept
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

std::string_view trimAscii(std::string_view text) noexcept
{
    while(!text.empty() && isAsciiSpace(text.front()))
    {
        text.remove_prefix(1);
    }
    while(!text.empty() && isAsciiSpace(text.back()))
    {
        text.remove_suffix(1);
    }
    return text;
}

std::optional<uint64_t> parseUnsigned(std::string_view token) noexcept
{
    if(token.empty())
    {
        return std::nullopt;
    }
    uint64_t value = 0;
    for(const char c : token)
    {
        if(c < '0' || c > '9')
        {
            return std::nullopt;
        }
        const auto digit = static_cast<uint64_t>(c - '0');
        if(value > (std::numeric_limits<uint64_t>::max() - digit) / 10)
        {
            return std::nullopt;
        }
        value = value * 10 + digit;
    }
    return value;
}

std::optional<std::string> readSmallProcFile(const char* path)
{
    int fd = -1;
    do
    {
        fd = ::open(path, O_RDONLY | O_CLOEXEC);
    } while(fd < 0 && errno == EINTR);
    if(fd < 0)
    {
        return std::nullopt;
    }
    const file_ops::FileHandle handle(fd);

    std::string contents;
    std::array<char, 1024> chunk{};
    while(true)
    {
        const auto n = ::read(handle.get(), chunk.data(), chunk.size());
        if(n < 0)
        {
            if(errno == EINTR)
            {
                continue;
            }
            return std::nullopt;
        }
        if(n == 0)
        {
            return contents;
        }
        if(contents.size() + static_cast<size_t>(n) > MAX_PROC_FILE_BYTES)
        {
            return std::nullopt;
        }
        contents.append(chunk.data(), static_cast<size_t>(n));
    }
}

std::optional<uid_t> detectUnmappedOverflowUid(uid_t euid)
{
    const auto uidMap = readSmallProcFile("/proc/self/uid_map");
    const auto overflowUid = readSmallProcFile("/proc/sys/kernel/overflowuid");
    if(!uidMap || !overflowUid)
    {
        return std::nullopt;
    }
    return detail::parseUnmappedOverflowUid(*uidMap, *overflowUid, euid);
}

int realLstat(const std::filesystem::path& path, struct stat& info)
{
    if(::lstat(path.c_str(), &info) == 0)
    {
        return 0;
    }
    return errno != 0 ? errno : EIO;
}

/// The starting point for mkdirat(). Keep the checked parent open even if a temp-directory
/// cleaner removes it before the first mkdirat().
struct ExistingParent
{
    std::filesystem::path path;
    file_ops::FileHandle handle;
};

bool isSafeAncestorChainImpl(const std::filesystem::path& start,
                             uid_t euid,
                             std::optional<uid_t> unmappedOverflowUid,
                             const detail::LstatFn& lstatFn,
                             int symlinkDepth,
                             ExistingParent* nearestExisting = nullptr)
{
    if(symlinkDepth > 16 || !lstatFn)
    {
        return false;
    }
    std::error_code absEc;
    auto current = start.is_absolute() ? detail::leafOf(start)
                                       : detail::leafOf(std::filesystem::absolute(start, absEc));
    if(absEc || current.empty())
    {
        return false;
    }

    bool seenExisting = false;
    bool childWasOverflow = false;
    while(!current.empty())
    {
        struct stat info
        {
        };
        const int lstatErr = lstatFn(current, info);
        if(lstatErr == ENOENT && !seenExisting)
        {
            // Creating a missing component before ".." could expose a different, unchecked
            // ancestor further down the path. Never create such a suffix.
            auto parent = current.parent_path();
            if(current.filename() == ".." || parent.empty() || parent == current)
            {
                return false;
            }
            current = std::move(parent);
            continue;
        }
        if(lstatErr != 0)
        {
            return false;
        }
        auto* anchor = seenExisting ? nullptr : nearestExisting;
        if(anchor != nullptr && S_ISDIR(info.st_mode))
        {
            anchor->handle = file_ops::FileHandle(
                ::open(current.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            // Judge the same directory we will create in, not the prior lstat result.
            if(!anchor->handle.valid() || ::fstat(anchor->handle.get(), &info) != 0)
            {
                return false;
            }
        }
        seenExisting = true;

        const bool isOverflow = unmappedOverflowUid.has_value()
                                && info.st_uid == *unmappedOverflowUid && info.st_uid != 0
                                && info.st_uid != euid;
        if(info.st_uid != 0 && info.st_uid != euid && !isOverflow)
        {
            return false;
        }

        if(S_ISLNK(info.st_mode))
        {
            std::error_code ec;
            const auto resolved = std::filesystem::canonical(current, ec);
            if(ec
               || !isSafeAncestorChainImpl(
                   resolved, euid, unmappedOverflowUid, lstatFn, symlinkDepth + 1, anchor)
               || (anchor != nullptr && anchor->path != resolved))
            {
                return false;
            }
        }
        else if(S_ISDIR(info.st_mode))
        {
            const bool sticky = (info.st_mode & S_ISVTX) != 0;
            if((info.st_mode & S_IWOTH) != 0 && !sticky)
            {
                return false;
            }
            if((info.st_uid == 0 || isOverflow || info.st_gid != static_cast<gid_t>(euid))
               && (info.st_mode & S_IWGRP) != 0 && !sticky)
            {
                return false;
            }
            if((info.st_mode & GROUP_OR_OTHER_WRITE) != 0 && childWasOverflow)
            {
                return false;
            }
        }
        else
        {
            return false;
        }

        if(anchor != nullptr)
        {
            anchor->path = current;
        }
        childWasOverflow = isOverflow;
        auto parent = current.parent_path();
        if(parent.empty() || parent == current)
        {
            break;
        }
        current = std::move(parent);
    }
    return seenExisting;
}

/// Checks that every existing ancestor of @p leaf's parent directory cannot have children renamed
/// or replaced by an unprivileged third party (§9.2).
bool isSafeRelocatedParent(const std::filesystem::path& leaf, ExistingParent& nearestExisting)
{
    const auto parent = leaf.parent_path();
    if(parent.empty() || leaf.filename() == "..")
    {
        return false;
    }
    const uid_t euid = ::geteuid();
    return isSafeAncestorChainImpl(
        parent, euid, detectUnmappedOverflowUid(euid), realLstat, 0, &nearestExisting);
}

} // namespace

FilesystemKind classifyFilesystemMagic(uint64_t magic)
{
    switch(magic)
    {
    case 0xEF53u: // ext2, ext3, ext4
    case 0x58465342u: // XFS
    case 0x9123683Eu: // Btrfs
    case 0xF2F52010u: // F2FS
    case 0x2FC12FC1u: // ZFS
    case 0xCA451A4Eu: // bcachefs
    case 0x794C7630u: // overlayfs
        return FilesystemKind::LOCAL;
    case 0x01021994u: // tmpfs
    case 0x858458F6u: // ramfs
        return FilesystemKind::RAM;
    default:
        // NFS, Lustre, GPFS, DVS, BeeGFS, CephFS, FUSE, 9p, SMB and anything unknown.
        return FilesystemKind::SHARED;
    }
}

FilesystemKind classifyFilesystem(const std::filesystem::path& path)
{
    const auto ancestor = detail::nearestExistingAncestor(path);
    struct statfs info
    {
    };
    int result = -1;
    do
    {
        result = ::statfs(ancestor.c_str(), &info);
    } while(result != 0 && errno == EINTR);
    if(result != 0)
    {
        return FilesystemKind::SHARED;
    }
    // Filesystem magics are 32-bit; f_type is a signed word that sign-extends on 32-bit ABIs.
    return classifyFilesystemMagic(static_cast<uint32_t>(info.f_type));
}

namespace
{

DirectoryState openPrivateDirectoryAt(int parent,
                                      const std::filesystem::path& leaf,
                                      file_ops::FileHandle& out,
                                      std::filesystem::path* handlePath)
{
    // O_PATH needs no read permission, so another user's private directory is NOT_PRIVATE
    // rather than FAILED. O_NOFOLLOW refuses links even if they point at a private directory.
    int fd = -1;
    do
    {
        fd = ::openat(parent, leaf.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    } while(fd < 0 && errno == EINTR);
    if(fd < 0)
    {
        switch(errno)
        {
        case ENOENT:
            return DirectoryState::MISSING;
        case ELOOP:
        case ENOTDIR:
            return DirectoryState::NOT_A_DIRECTORY;
        default:
            return DirectoryState::FAILED;
        }
    }
    file_ops::FileHandle handle(fd);

    struct stat info
    {
    };
    if(::fstat(handle.get(), &info) != 0)
    {
        return DirectoryState::FAILED;
    }
    if(!S_ISDIR(info.st_mode))
    {
        return DirectoryState::NOT_A_DIRECTORY;
    }
    if(info.st_uid != ::geteuid() || (info.st_mode & GROUP_OR_OTHER_WRITE) != 0)
    {
        return DirectoryState::NOT_PRIVATE;
    }
    if(handlePath != nullptr)
    {
        // The store uses path-based filesystem operations. Bind all of them to this handle,
        // not a second lookup of the name in the shared temp directory.
        std::filesystem::path pinned = "/proc/self/fd/" + std::to_string(fd);
        struct stat resolved
        {
        };
        if(::stat(pinned.c_str(), &resolved) != 0 || resolved.st_dev != info.st_dev
           || resolved.st_ino != info.st_ino)
        {
            return DirectoryState::FAILED;
        }
        *handlePath = std::move(pinned);
    }
    out = std::move(handle);
    return DirectoryState::DIRECTORY;
}

DirectoryState accessRelocatedDirectory(const std::filesystem::path& path,
                                        bool create,
                                        file_ops::FileHandle& out,
                                        std::filesystem::path* handlePath)
{
    std::error_code ec;
    const auto leaf = detail::leafOf(std::filesystem::absolute(path, ec));
    if(ec || leaf.empty() || leaf.native().find('\0') != std::string::npos)
    {
        return DirectoryState::FAILED;
    }
    ExistingParent ancestor;
    if(!isSafeRelocatedParent(leaf, ancestor))
    {
        return DirectoryState::NOT_PRIVATE;
    }
    auto& parent = ancestor.handle;
    const auto parentPath = detail::leafOf(leaf.parent_path());
    if(parentPath != ancestor.path)
    {
        if(!create)
        {
            return DirectoryState::MISSING;
        }
        // A peer could win the race to create any missing TMPDIR component. Check each one
        // (also on EEXIST) before creating anything inside it. Never repair existing modes.
        for(const auto& part : parentPath.lexically_relative(ancestor.path))
        {
            if(part.empty() || part == ".")
            {
                continue;
            }
            ::mkdirat(parent.get(), part.c_str(), OWNER_ONLY);
            const auto state = openPrivateDirectoryAt(parent.get(), part, parent, nullptr);
            if(state != DirectoryState::DIRECTORY)
            {
                return state;
            }
        }
    }
    const auto name = leaf.has_filename() ? leaf.filename() : std::filesystem::path(".");
    if(create)
    {
        ::mkdirat(parent.get(), name.c_str(), OWNER_ONLY);
    }
    return openPrivateDirectoryAt(parent.get(), name, out, handlePath);
}

} // namespace

DirectoryState detail::openRelocatedDirectory(const std::filesystem::path& path,
                                              file_ops::FileHandle& out,
                                              std::filesystem::path* handlePath)
{
    return accessRelocatedDirectory(path, false, out, handlePath);
}

DirectoryState checkRelocatedDirectory(const std::filesystem::path& path)
{
    file_ops::FileHandle directory;
    return detail::openRelocatedDirectory(path, directory, nullptr);
}

DirectoryState createRelocatedDirectory(const std::filesystem::path& path)
{
    file_ops::FileHandle directory;
    return accessRelocatedDirectory(path, true, directory, nullptr);
}

PlacementInputs placementInputsFromEnvironment(std::filesystem::path configuredRoot,
                                               bool explicitRoot)
{
    namespace utilities = hipdnn_data_sdk::utilities;

    PlacementInputs inputs;
    inputs.configuredRoot = std::move(configuredRoot);
    inputs.explicitRoot = explicitRoot;
    inputs.keepSharedL1 = detail::isTruthy(utilities::getSecureEnv("HIPDNN_CACHE_SHARED_L1"));
    inputs.tmpDir = utilities::getSecureEnv("TMPDIR");
    if(inputs.tmpDir.empty())
    {
        inputs.tmpDir = "/tmp";
    }
    inputs.secureExecution = utilities::isSecureExecution();
    return inputs;
}

namespace detail
{

std::optional<uid_t> parseUnmappedOverflowUid(std::string_view uidMapText,
                                              std::string_view overflowUidText,
                                              uid_t euid)
{
    constexpr auto INVALID_UID = static_cast<uint64_t>(static_cast<uid_t>(-1));
    const auto parsedOverflow = parseUnsigned(trimAscii(overflowUidText));
    if(!parsedOverflow || *parsedOverflow >= INVALID_UID)
    {
        return std::nullopt;
    }
    const auto overflowUid = static_cast<uid_t>(*parsedOverflow);

    bool hasExtent = false;
    bool euidMapped = false;
    bool overflowMapped = false;

    size_t pos = 0;
    while(pos < uidMapText.size())
    {
        const auto lineEnd = uidMapText.find('\n', pos);
        const auto line = trimAscii(uidMapText.substr(
            pos, lineEnd == std::string_view::npos ? std::string_view::npos : lineEnd - pos));
        pos = lineEnd == std::string_view::npos ? uidMapText.size() : lineEnd + 1;
        if(line.empty())
        {
            continue;
        }

        std::array<uint64_t, 3> fields{};
        size_t fieldIdx = 0;
        size_t cursor = 0;
        while(cursor < line.size())
        {
            while(cursor < line.size() && isAsciiSpace(line[cursor]))
            {
                ++cursor;
            }
            if(cursor >= line.size())
            {
                break;
            }
            size_t tokenEnd = cursor;
            while(tokenEnd < line.size() && !isAsciiSpace(line[tokenEnd]))
            {
                ++tokenEnd;
            }
            if(fieldIdx >= fields.size())
            {
                return std::nullopt;
            }
            const auto parsed = parseUnsigned(line.substr(cursor, tokenEnd - cursor));
            if(!parsed)
            {
                return std::nullopt;
            }
            fields[fieldIdx++] = *parsed;
            cursor = tokenEnd;
        }
        if(fieldIdx != 3)
        {
            return std::nullopt;
        }

        const uint64_t first = fields[0];
        const uint64_t lower = fields[1];
        const uint64_t count = fields[2];
        if(count == 0 || first >= INVALID_UID || lower >= INVALID_UID || count > INVALID_UID - first
           || count > INVALID_UID - lower)
        {
            return std::nullopt;
        }

        hasExtent = true;
        const auto euidVal = static_cast<uint64_t>(euid);
        if(euidVal >= first && euidVal - first < count)
        {
            euidMapped = true;
        }
        if(*parsedOverflow >= first && *parsedOverflow - first < count)
        {
            overflowMapped = true;
        }
    }

    if(!hasExtent || !euidMapped || overflowMapped)
    {
        return std::nullopt;
    }
    return overflowUid;
}

bool isSafeAncestorChain(const std::filesystem::path& start,
                         uid_t euid,
                         std::optional<uid_t> unmappedOverflowUid,
                         const LstatFn& lstatFn)
{
    return isSafeAncestorChainImpl(start, euid, unmappedOverflowUid, lstatFn, 0);
}

std::filesystem::path relocatedDirectoryName()
{
    return "hipdnn-" + std::to_string(::geteuid());
}

} // namespace detail

} // namespace hipdnn_backend::cache
