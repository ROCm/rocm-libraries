// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"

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

/// Owns one file descriptor.
class UniqueFd
{
public:
    explicit UniqueFd(int fd)
        : _fd(fd)
    {
    }
    ~UniqueFd()
    {
        if(_fd >= 0)
        {
            ::close(_fd);
        }
    }
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&&) = delete;
    UniqueFd& operator=(UniqueFd&&) = delete;

    int get() const
    {
        return _fd;
    }

private:
    int _fd;
};

/// Opens @p path as a directory; the last component may be a symlink only if @p allowSymlink.
/// Returns -1 with errno set on failure.
int openDirectory(const std::filesystem::path& path, bool allowSymlink)
{
    auto flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
    if(!allowSymlink)
    {
        flags |= O_NOFOLLOW;
    }
    int fd = -1;
    do
    {
        fd = ::open(path.c_str(), flags);
    } while(fd < 0 && errno == EINTR);
    return fd;
}

constexpr auto GROUP_OR_OTHER_WRITE = static_cast<mode_t>(S_IWGRP | S_IWOTH);
constexpr auto OWNER_ONLY = static_cast<mode_t>(S_IRWXU);

DirectoryTrust trustOfOpenDirectory(int fd)
{
    struct stat info
    {
    };
    if(::fstat(fd, &info) != 0)
    {
        return DirectoryTrust::FAILED;
    }
    if(!S_ISDIR(info.st_mode))
    {
        return DirectoryTrust::NOT_A_DIRECTORY;
    }
    if(info.st_uid != ::geteuid())
    {
        return DirectoryTrust::FOREIGN;
    }
    if((info.st_mode & GROUP_OR_OTHER_WRITE) != 0)
    {
        return DirectoryTrust::LOOSE;
    }
    return DirectoryTrust::PRIVATE;
}

/// The leaf a directory operation acts on: "a/b/" names "a/b".
std::filesystem::path leafOf(const std::filesystem::path& path)
{
    return path.has_filename() ? path : path.parent_path();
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

DirectoryTrust checkDirectoryTrust(const std::filesystem::path& path, bool allowSymlink)
{
    const UniqueFd fd(openDirectory(leafOf(path), allowSymlink));
    if(fd.get() < 0)
    {
        switch(errno)
        {
        case ENOENT:
            return DirectoryTrust::MISSING;
        case ELOOP:
        case ENOTDIR:
            return DirectoryTrust::NOT_A_DIRECTORY;
        default:
            return DirectoryTrust::FAILED;
        }
    }
    return trustOfOpenDirectory(fd.get());
}

bool makeDirectoryPrivate(const std::filesystem::path& path, bool allowSymlink)
{
    const UniqueFd fd(openDirectory(leafOf(path), allowSymlink));
    if(fd.get() < 0)
    {
        return false;
    }
    const auto trust = trustOfOpenDirectory(fd.get());
    if(trust == DirectoryTrust::PRIVATE)
    {
        return true;
    }
    if(trust != DirectoryTrust::LOOSE)
    {
        return false;
    }
    return ::fchmod(fd.get(), OWNER_ONLY) == 0;
}

DirectoryTrust ensurePrivateDirectory(const std::filesystem::path& path, bool allowSymlink)
{
    const auto leaf = leafOf(path);
    const auto parent = leaf.parent_path();
    if(!parent.empty())
    {
        // A failure here shows up as the leaf's trust below.
        std::error_code ignored;
        std::filesystem::create_directories(parent, ignored);
    }
    // EEXIST and every other failure are judged by the trust check that follows.
    ::mkdir(leaf.c_str(), OWNER_ONLY);

    auto trust = checkDirectoryTrust(leaf, allowSymlink);
    if(trust == DirectoryTrust::LOOSE && makeDirectoryPrivate(leaf, allowSymlink))
    {
        trust = checkDirectoryTrust(leaf, allowSymlink);
    }
    return trust;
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
    inputs.xdgRuntimeDir = utilities::getSecureEnv("XDG_RUNTIME_DIR");
    inputs.secureExecution = utilities::isSecureExecution();
    return inputs;
}

namespace detail
{

std::filesystem::path relocatedDirectoryName()
{
    return "hipdnn-" + std::to_string(::geteuid());
}

std::string describeOwner(const std::filesystem::path& path)
{
    struct stat info
    {
    };
    if(::lstat(leafOf(path).c_str(), &info) != 0)
    {
        return {};
    }
    return "uid " + std::to_string(info.st_uid);
}

} // namespace detail

} // namespace hipdnn_backend::cache
