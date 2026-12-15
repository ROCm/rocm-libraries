// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"
#include "FileOps.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <cerrno>
#include <fcntl.h>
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

bool isSafeAncestorChain(const std::filesystem::path& start, uid_t euid, int symlinkDepth)
{
    if(symlinkDepth > 16)
    {
        return false;
    }
    auto current = detail::nearestExistingAncestor(start);
    while(!current.empty())
    {
        struct stat info
        {
        };
        if(::lstat(current.c_str(), &info) != 0)
        {
            return false;
        }
        if(info.st_uid != 0 && info.st_uid != euid)
        {
            return false;
        }
        if(S_ISLNK(info.st_mode))
        {
            std::error_code ec;
            const auto resolved = std::filesystem::canonical(current, ec);
            if(ec || !isSafeAncestorChain(resolved, euid, symlinkDepth + 1))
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
            if(info.st_uid == 0 && (info.st_mode & S_IWGRP) != 0 && !sticky)
            {
                return false;
            }
        }
        else
        {
            return false;
        }

        auto parent = current.parent_path();
        if(parent.empty() || parent == current)
        {
            break;
        }
        current = std::move(parent);
    }
    return true;
}

/// Checks that every existing ancestor of @p leaf's parent directory cannot have children renamed
/// or replaced by an unprivileged third party: owned by root or the effective user, never
/// world-writable without the sticky bit, and if root-owned, never group-writable without the
/// sticky bit (§9.2).
bool isSafeRelocatedParent(const std::filesystem::path& leaf)
{
    const auto parent = leaf.parent_path();
    if(parent.empty())
    {
        return true;
    }
    return isSafeAncestorChain(parent, ::geteuid(), 0);
}

void createMissingParentsOwnerOnly(const std::filesystem::path& parent)
{
    std::error_code ec;
    const auto abs = std::filesystem::absolute(parent, ec);
    const auto& target = ec ? parent : abs;
    std::filesystem::path current;
    for(const auto& part : target)
    {
        current /= part;
        if(current.empty() || current == "/")
        {
            continue;
        }
        std::error_code existsEc;
        if(!std::filesystem::exists(current, existsEc) && !existsEc)
        {
            ::mkdir(current.c_str(), OWNER_ONLY);
        }
    }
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

DirectoryState checkRelocatedDirectory(const std::filesystem::path& path)
{
    const auto leaf = detail::leafOf(path);
    if(!isSafeRelocatedParent(leaf))
    {
        return DirectoryState::NOT_PRIVATE;
    }
    // One handle is opened and judged, so the check cannot be steered to another directory
    // between lookup and stat. O_NOFOLLOW refuses a symlink; O_PATH needs no read permission,
    // so another user's private directory is NOT_PRIVATE rather than FAILED. Once the directory
    // is known to be ours in a sticky or private parent, others cannot rename or remove it (§9.2).
    int fd = -1;
    do
    {
        fd = ::open(leaf.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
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
    const file_ops::FileHandle handle(fd);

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
    return DirectoryState::DIRECTORY;
}

DirectoryState createRelocatedDirectory(const std::filesystem::path& path)
{
    const auto leaf = detail::leafOf(path);
    if(!isSafeRelocatedParent(leaf))
    {
        return DirectoryState::NOT_PRIVATE;
    }
    const auto parent = leaf.parent_path();
    if(!parent.empty())
    {
        // Create missing TMPDIR parents with 0700 regardless of process umask.
        createMissingParentsOwnerOnly(parent);
    }
    // Created owner-only in one step, so the directory is never open to others. An existing
    // directory is not changed: EEXIST and every other failure are judged by the check below,
    // which rejects a directory another user created first.
    ::mkdir(leaf.c_str(), OWNER_ONLY);
    return checkRelocatedDirectory(leaf);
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

std::filesystem::path relocatedDirectoryName()
{
    return "hipdnn-" + std::to_string(::geteuid());
}

} // namespace detail

} // namespace hipdnn_backend::cache
