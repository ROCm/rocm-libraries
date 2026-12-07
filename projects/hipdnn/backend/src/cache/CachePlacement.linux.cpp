// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CachePlacement.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <cerrno>
#include <string>
#include <sys/statfs.h>
#include <unistd.h>
#include <utility>

namespace hipdnn_backend::cache
{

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
