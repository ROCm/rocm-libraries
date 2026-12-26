// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CachePlacement.hpp"

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <winioctl.h>
#endif

using namespace hipdnn_backend::cache;
using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

namespace
{

std::filesystem::path makeUniqueTestDir()
{
    // The gtest seed alone is wall-clock based, so parallel runs could collide; salt it.
    static std::atomic<int> s_counter{0};
    std::random_device device;
    const auto unique = std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_"
                        + std::to_string(device()) + std::to_string(device()) + "_"
                        + std::to_string(s_counter++);
    return std::filesystem::temp_directory_path() / ("hipdnn_test_cacheplacement_" + unique);
}

/// Classifies @p sharedRoot as SHARED and every other path as LOCAL.
FilesystemClassifier sharedOnly(const std::filesystem::path& sharedRoot)
{
    return [sharedRoot](const std::filesystem::path& path) {
        return path == sharedRoot ? FilesystemKind::SHARED : FilesystemKind::LOCAL;
    };
}

FilesystemKind alwaysLocal(const std::filesystem::path& /*path*/)
{
    return FilesystemKind::LOCAL;
}

FilesystemKind alwaysShared(const std::filesystem::path& /*path*/)
{
    return FilesystemKind::SHARED;
}

bool containsText(const std::vector<std::string>& lines, const std::string& text)
{
    for(const auto& line : lines)
    {
        if(line.find(text) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

#if defined(__linux__)
mode_t modeOf(const std::filesystem::path& path)
{
    struct stat info
    {
    };
    if(::stat(path.c_str(), &info) != 0)
    {
        return 0;
    }
    return info.st_mode & static_cast<mode_t>(07777);
}

void setMode(const std::filesystem::path& path, mode_t mode)
{
    ASSERT_EQ(::chmod(path.c_str(), mode), 0);
}

bool isRoot()
{
    return ::geteuid() == 0;
}
#endif

} // namespace

class TestCachePlacement : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _dir = makeUniqueTestDir();
        std::filesystem::create_directories(_dir);
#if !defined(_WIN32)
        std::error_code ignored;
        std::filesystem::permissions(_dir,
                                     std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace,
                                     ignored);
#endif
    }

    void TearDown() override
    {
        std::error_code ignored;
        std::filesystem::remove_all(_dir, ignored);
    }

    /// Creates @p name under the test directory.
    std::filesystem::path makeDir(const std::string& name) const
    {
        auto path = _dir / name;
        std::filesystem::create_directories(path);
        return path;
    }

    /// Creates `_dir / "tmp"` with owner-only permissions on POSIX so `isSafeRelocatedParent()`
    /// accepts it regardless of process umask or effective UID (e.g. root with umask 0002).
    std::filesystem::path makeTmpDir() const
    {
        auto path = _dir / "tmp";
        std::filesystem::create_directories(path);
#if !defined(_WIN32)
        std::error_code ignored;
        std::filesystem::permissions(path,
                                     std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace,
                                     ignored);
#endif
        return path;
    }

    /// Creates a directory symlink; false where the process may not, as on Windows without
    /// Developer Mode or SeCreateSymbolicLinkPrivilege.
    static bool makeDirectorySymlink(const std::filesystem::path& target,
                                     const std::filesystem::path& link)
    {
        std::error_code error;
        std::filesystem::create_directory_symlink(target, link, error);
        return !error;
    }

    PlacementInputs inputsFor(const std::filesystem::path& root) const
    {
        PlacementInputs inputs;
        inputs.configuredRoot = root;
        inputs.explicitRoot = true;
        inputs.tmpDir = (_dir / "tmp").u8string();
        return inputs;
    }

    std::filesystem::path _dir;
};

#if defined(__linux__)

TEST_F(TestCachePlacement, ClassifyFilesystemMagicTable)
{
    EXPECT_EQ(classifyFilesystemMagic(0xEF53u), FilesystemKind::LOCAL);
    EXPECT_EQ(classifyFilesystemMagic(0x58465342u), FilesystemKind::LOCAL);
    EXPECT_EQ(classifyFilesystemMagic(0x9123683Eu), FilesystemKind::LOCAL);
    EXPECT_EQ(classifyFilesystemMagic(0xF2F52010u), FilesystemKind::LOCAL);
    EXPECT_EQ(classifyFilesystemMagic(0x2FC12FC1u), FilesystemKind::LOCAL);
    EXPECT_EQ(classifyFilesystemMagic(0xCA451A4Eu), FilesystemKind::LOCAL);
    EXPECT_EQ(classifyFilesystemMagic(0x794C7630u), FilesystemKind::LOCAL);
    EXPECT_EQ(classifyFilesystemMagic(0x01021994u), FilesystemKind::RAM);
    EXPECT_EQ(classifyFilesystemMagic(0x858458F6u), FilesystemKind::RAM);

    EXPECT_EQ(classifyFilesystemMagic(0x6969u), FilesystemKind::SHARED); // NFS
    EXPECT_EQ(classifyFilesystemMagic(0x0BD00BD0u), FilesystemKind::SHARED); // Lustre
    EXPECT_EQ(classifyFilesystemMagic(0x47504653u), FilesystemKind::SHARED); // GPFS
    EXPECT_EQ(classifyFilesystemMagic(0x65735546u), FilesystemKind::SHARED); // FUSE
    EXPECT_EQ(classifyFilesystemMagic(0u), FilesystemKind::SHARED);
}

TEST_F(TestCachePlacement, ClassifyDevShmIsRam)
{
    const std::filesystem::path devShm("/dev/shm");
    struct statfs info
    {
    };
    if(::statfs(devShm.c_str(), &info) != 0 || static_cast<uint32_t>(info.f_type) != 0x01021994u)
    {
        GTEST_SKIP() << "/dev/shm is missing or not tmpfs";
    }
    EXPECT_EQ(classifyFilesystem(devShm), FilesystemKind::RAM);
}

TEST_F(TestCachePlacement, UnknownFilesystemTypeIsShared)
{
    // procfs is not on the local allowlist; an allowlist must call it shared, not local.
    if(!std::filesystem::exists("/proc/self"))
    {
        GTEST_SKIP() << "procfs is not mounted";
    }
    EXPECT_EQ(classifyFilesystem("/proc/self"), FilesystemKind::SHARED);
    EXPECT_EQ(classifyFilesystem("/proc/no-such-entry/below"), FilesystemKind::SHARED);
}

#endif

TEST_F(TestCachePlacement, MissingPathIsJudgedByNearestExistingAncestor)
{
    const auto missing = _dir / "a" / "b" / "c";
    const auto ancestor = detail::nearestExistingAncestor(missing);
    EXPECT_TRUE(std::filesystem::equivalent(ancestor, _dir));
    EXPECT_EQ(classifyFilesystem(missing), classifyFilesystem(_dir));
    EXPECT_FALSE(std::filesystem::exists(_dir / "a"));
}

TEST_F(TestCachePlacement, CheckDirectoryStates)
{
    EXPECT_EQ(checkDirectory(makeDir("dir"), false), DirectoryState::DIRECTORY);
    EXPECT_EQ(checkDirectory(_dir / "missing", false), DirectoryState::MISSING);
    EXPECT_EQ(checkDirectory(_dir / "missing" / "deeper", true), DirectoryState::MISSING);
    const auto file = _dir / "file";
    std::ofstream(file) << "x";
    EXPECT_EQ(checkDirectory(file, false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(checkDirectory(file, true), DirectoryState::NOT_A_DIRECTORY);
}

TEST_F(TestCachePlacement, CreateCacheDirectoryCreatesMissingParents)
{
    const auto leaf = _dir / "x" / "y" / "z";
    EXPECT_EQ(detail::leafOf(leaf / "."), leaf);
    EXPECT_EQ(createCacheDirectory(leaf / "."), DirectoryState::DIRECTORY);
    EXPECT_TRUE(std::filesystem::is_directory(leaf));
    EXPECT_EQ(checkDirectory(leaf / ".", false), DirectoryState::DIRECTORY);
    // Idempotent on an existing directory.
    EXPECT_EQ(createCacheDirectory(leaf), DirectoryState::DIRECTORY);
}

TEST_F(TestCachePlacement, CreateCacheDirectoryOnFileIsNotADirectory)
{
    const auto file = _dir / "file";
    std::ofstream(file) << "x";
    EXPECT_EQ(createCacheDirectory(file), DirectoryState::NOT_A_DIRECTORY);
}

#if defined(__linux__)

TEST_F(TestCachePlacement, CreateCacheDirectoryMakesANewLeafOwnerOnly)
{
    const auto leaf = _dir / "new";
    ASSERT_EQ(createCacheDirectory(leaf), DirectoryState::DIRECTORY);
    EXPECT_EQ(modeOf(leaf), static_cast<mode_t>(0700));
}

#endif

TEST_F(TestCachePlacement, CreateCacheDirectoryRejectsSymlinkUnlessAllowed)
{
    const auto target = makeDir("target");
    const auto link = _dir / "link";
    if(!makeDirectorySymlink(target, link))
    {
        GTEST_SKIP() << "cannot create a directory symlink";
    }
    EXPECT_EQ(detail::leafOf(link / "."), link);
    EXPECT_EQ(checkDirectory(link, false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(checkDirectory(link / ".", false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(createCacheDirectory(link, false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(createCacheDirectory(link / ".", false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(checkRelocatedDirectory(link / "."), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(createRelocatedDirectory(link / "."), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(createCacheDirectory(link, true), DirectoryState::DIRECTORY);
}

TEST_F(TestCachePlacement, EmptyRootDisablesPersistence)
{
    const auto placement = resolvePlacement(inputsFor({}), alwaysLocal);
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.relocated);
    EXPECT_NE(placement.summary.find("disabled"), std::string::npos);
}

TEST_F(TestCachePlacement, LocalRootIsUsed)
{
    const auto root = makeDir("root");
    const auto placement = resolvePlacement(inputsFor(root), alwaysLocal);
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_EQ(*placement.l1Root, root);
    EXPECT_EQ(placement.l1Kind, FilesystemKind::LOCAL);
    EXPECT_FALSE(placement.relocated);
    EXPECT_FALSE(placement.relocatedFrom.has_value());
    EXPECT_TRUE(placement.codeAllowed);
    EXPECT_TRUE(placement.warnings.empty());
    EXPECT_FALSE(placement.summary.empty());
}

TEST_F(TestCachePlacement, DefaultClassifierUsesRealFilesystem)
{
    const auto root = makeDir("root");
    const auto placement = resolvePlacement(inputsFor(root));
    if(classifyFilesystem(root) == FilesystemKind::SHARED)
    {
        GTEST_SKIP() << "temp directory is on a shared filesystem";
    }
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_EQ(*placement.l1Root, root);
    EXPECT_EQ(placement.l1Kind, classifyFilesystem(root));
}

TEST_F(TestCachePlacement, MissingRootIsUsedAndNotCreated)
{
    const auto root = _dir / "not" / "yet";
    const auto placement = resolvePlacement(inputsFor(root), alwaysLocal);
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_EQ(*placement.l1Root, root);
    EXPECT_TRUE(placement.codeAllowed);
    EXPECT_FALSE(std::filesystem::exists(_dir / "not"));
}

TEST_F(TestCachePlacement, RootThatIsAFileDisablesPersistence)
{
    const auto file = _dir / "file";
    std::ofstream(file) << "x";
    const auto placement = resolvePlacement(inputsFor(file), alwaysLocal);
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_TRUE(containsText(placement.warnings, file.u8string()));
}

TEST_F(TestCachePlacement, SecureExecutionDisallowsCode)
{
    const auto root = makeDir("root");
    auto inputs = inputsFor(root);
    inputs.secureExecution = true;
    const auto placement = resolvePlacement(inputs, alwaysLocal);
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.codeAllowed);
    EXPECT_NE(placement.summary.find("secure execution"), std::string::npos);
}

TEST_F(TestCachePlacement, SharedRootIsRelocatedToTmpDir)
{
    const auto root = makeDir("shared");
    const auto placement = resolvePlacement(inputsFor(root), sharedOnly(root));
    const auto expected = _dir / "tmp" / detail::relocatedDirectoryName();
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_EQ(*placement.l1Root, expected);
    EXPECT_EQ(placement.l1Kind, FilesystemKind::LOCAL);
    EXPECT_TRUE(placement.relocated);
    ASSERT_TRUE(placement.relocatedFrom.has_value());
    EXPECT_EQ(*placement.relocatedFrom, root);
    EXPECT_TRUE(containsText(placement.warnings, root.u8string()));
    EXPECT_TRUE(containsText(placement.warnings, expected.u8string()));
    EXPECT_FALSE(std::filesystem::exists(_dir / "tmp"));
}

TEST_F(TestCachePlacement, SharedRootWithoutTmpDirDisablesPersistence)
{
    const auto root = makeDir("shared");
    auto inputs = inputsFor(root);
    inputs.tmpDir.clear();
    const auto placement = resolvePlacement(inputs, sharedOnly(root));
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.relocated);
    EXPECT_FALSE(placement.warnings.empty());
}

TEST_F(TestCachePlacement, SharedCandidateDisablesPersistence)
{
    const auto root = makeDir("shared");
    const auto placement = resolvePlacement(inputsFor(root), alwaysShared);
    EXPECT_FALSE(placement.l1Root.has_value());
    const auto candidate = _dir / "tmp" / detail::relocatedDirectoryName();
    EXPECT_TRUE(containsText(placement.warnings, candidate.u8string()));
}

TEST_F(TestCachePlacement, KeepSharedL1UsesSharedRoot)
{
    const auto root = makeDir("shared");
    auto inputs = inputsFor(root);
    inputs.keepSharedL1 = true;
    const auto placement = resolvePlacement(inputs, sharedOnly(root));
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_EQ(*placement.l1Root, root);
    EXPECT_EQ(placement.l1Kind, FilesystemKind::SHARED);
    EXPECT_FALSE(placement.relocated);
    EXPECT_TRUE(containsText(placement.warnings, "metadata"));
}

TEST_F(TestCachePlacement, PlacementInputsReadSharedL1Switch)
{
    for(const auto* value : {"1", "true", "ON", "Yes", "enable", "ENABLED"})
    {
        const ScopedEnvironmentVariableSetter sharedL1("HIPDNN_CACHE_SHARED_L1", value);
        EXPECT_TRUE(placementInputsFromEnvironment(_dir, true).keepSharedL1) << value;
    }
    for(const auto* value : {"", "0", "false", "off", "no", "disabled"})
    {
        const ScopedEnvironmentVariableSetter sharedL1("HIPDNN_CACHE_SHARED_L1", value);
        EXPECT_FALSE(placementInputsFromEnvironment(_dir, true).keepSharedL1) << value;
    }
    const auto inputs = placementInputsFromEnvironment(_dir, false);
    EXPECT_EQ(inputs.configuredRoot, _dir);
    EXPECT_FALSE(inputs.explicitRoot);
}

#if defined(__linux__)

TEST_F(TestCachePlacement, PlacementInputsDefaultTmpDir)
{
    {
        const ScopedEnvironmentVariableSetter tmpDir("TMPDIR", "");
        EXPECT_EQ(placementInputsFromEnvironment(_dir, true).tmpDir, "/tmp");
    }
    const ScopedEnvironmentVariableSetter tmpDir("TMPDIR", _dir.string());
    EXPECT_EQ(placementInputsFromEnvironment(_dir, true).tmpDir, _dir.string());
}

TEST_F(TestCachePlacement, RelocatedDirectoryNameCarriesUid)
{
    EXPECT_EQ(detail::relocatedDirectoryName(), "hipdnn-" + std::to_string(::geteuid()));
}

#endif

TEST_F(TestCachePlacement, SymlinkedRootFollowsExplicitRootPolicy)
{
    const auto target = makeDir("target");
    const auto link = _dir / "link";
    if(!makeDirectorySymlink(target, link))
    {
        GTEST_SKIP() << "cannot create a directory symlink";
    }

    auto inputs = inputsFor(link);
    const auto explicitPlacement = resolvePlacement(inputs, alwaysLocal);
    ASSERT_TRUE(explicitPlacement.l1Root.has_value());
    EXPECT_EQ(*explicitPlacement.l1Root, link);

    inputs.explicitRoot = false;
    const auto defaultPlacement = resolvePlacement(inputs, alwaysLocal);
    EXPECT_FALSE(defaultPlacement.l1Root.has_value());
}

TEST_F(TestCachePlacement, SymlinkedRelocationDirectoryDisablesPersistence)
{
    const auto root = makeDir("shared");
    const auto target = makeDir("target");
    const auto candidate = makeTmpDir() / detail::relocatedDirectoryName();
    if(!makeDirectorySymlink(target, candidate))
    {
        GTEST_SKIP() << "cannot create a directory symlink";
    }

    const auto placement = resolvePlacement(inputsFor(root), sharedOnly(root));
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.relocated);
    EXPECT_TRUE(containsText(placement.warnings, candidate.u8string()));
    EXPECT_TRUE(containsText(placement.warnings, "symlink"));
    // Creating it on first write refuses the symlink too, and leaves its target alone.
    EXPECT_EQ(checkRelocatedDirectory(candidate), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(createRelocatedDirectory(candidate), DirectoryState::NOT_A_DIRECTORY);
}

TEST_F(TestCachePlacement, CheckRelocatedDirectoryStates)
{
    const auto missing = _dir / "missing";
    EXPECT_EQ(checkRelocatedDirectory(missing), DirectoryState::MISSING);
    const auto file = _dir / "file";
    std::ofstream(file) << "x";
    EXPECT_EQ(checkRelocatedDirectory(file), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(createRelocatedDirectory(file), DirectoryState::NOT_A_DIRECTORY);

    const auto created = _dir / "parent" / "relocated";
    EXPECT_EQ(createRelocatedDirectory(created), DirectoryState::DIRECTORY);
    EXPECT_TRUE(std::filesystem::is_directory(created));
    EXPECT_EQ(checkRelocatedDirectory(created), DirectoryState::DIRECTORY);
    // Idempotent on a directory it created.
    EXPECT_EQ(createRelocatedDirectory(created), DirectoryState::DIRECTORY);
}

#if defined(__linux__)

TEST_F(TestCachePlacement, MissingRelocationDirectoryIsCreatedOwnerOnly)
{
    const auto root = makeDir("shared");
    const auto placement = resolvePlacement(inputsFor(root), sharedOnly(root));
    const auto candidate = _dir / "tmp" / detail::relocatedDirectoryName();
    ASSERT_TRUE(placement.l1Root.has_value());
    ASSERT_EQ(*placement.l1Root, candidate);
    EXPECT_FALSE(std::filesystem::exists(candidate));

    EXPECT_EQ(createRelocatedDirectory(*placement.l1Root), DirectoryState::DIRECTORY);
    EXPECT_EQ(modeOf(candidate), static_cast<mode_t>(0700));
    EXPECT_EQ(checkRelocatedDirectory(candidate), DirectoryState::DIRECTORY);
}

TEST_F(TestCachePlacement, MissingParentCannotHideUnsafeTempDirectoryBehindDotDot)
{
    const auto unsafe = makeDir("unsafe");
    setMode(unsafe, 0777);
    const auto missing = _dir / "missing";
    const auto leaf = missing / ".." / "unsafe" / "nested" / detail::relocatedDirectoryName();
    EXPECT_EQ(checkRelocatedDirectory(leaf), DirectoryState::NOT_PRIVATE);
    EXPECT_EQ(createRelocatedDirectory(leaf), DirectoryState::NOT_PRIVATE);
    EXPECT_FALSE(std::filesystem::exists(missing));
    EXPECT_TRUE(std::filesystem::is_empty(unsafe));
}

TEST_F(TestCachePlacement, MissingParentsBelowSafeTempSymlinkAreCreatedPrivately)
{
    const auto target = makeTmpDir();
    const auto link = _dir / "tmp-link";
    ASSERT_TRUE(makeDirectorySymlink(target, link));
    const auto candidate = link / "missing" / detail::relocatedDirectoryName();
    EXPECT_EQ(checkRelocatedDirectory(candidate), DirectoryState::MISSING);
    ASSERT_EQ(createRelocatedDirectory(candidate), DirectoryState::DIRECTORY);
    EXPECT_EQ(modeOf(target / "missing"), static_cast<mode_t>(0700));
    EXPECT_EQ(modeOf(target / "missing" / candidate.filename()), static_cast<mode_t>(0700));
}

TEST_F(TestCachePlacement, PrivateRelocationDirectoryIsUsed)
{
    const auto root = makeDir("shared");
    const auto candidate = makeTmpDir() / detail::relocatedDirectoryName();
    std::filesystem::create_directories(candidate);
    // Owned by us and writable by no one else; read and search by others are harmless.
    for(const auto mode : {static_cast<mode_t>(0700), static_cast<mode_t>(0755)})
    {
        setMode(candidate, mode);
        const auto placement = resolvePlacement(inputsFor(root), sharedOnly(root));
        ASSERT_TRUE(placement.l1Root.has_value()) << std::oct << mode;
        EXPECT_EQ(*placement.l1Root, candidate);
        EXPECT_TRUE(placement.relocated);
        EXPECT_EQ(createRelocatedDirectory(candidate), DirectoryState::DIRECTORY);
        EXPECT_EQ(modeOf(candidate), mode);
    }
}

TEST_F(TestCachePlacement, GroupOrOtherWritableRelocationDirectoryDisablesPersistence)
{
    const auto root = makeDir("shared");
    const auto candidate = makeTmpDir() / detail::relocatedDirectoryName();
    std::filesystem::create_directories(candidate);
    for(const auto mode :
        {static_cast<mode_t>(0770), static_cast<mode_t>(0707), static_cast<mode_t>(01777)})
    {
        setMode(candidate, mode);
        const auto placement = resolvePlacement(inputsFor(root), sharedOnly(root));
        EXPECT_FALSE(placement.l1Root.has_value()) << std::oct << mode;
        EXPECT_FALSE(placement.relocated);
        EXPECT_TRUE(containsText(placement.warnings, candidate.u8string()));
        EXPECT_TRUE(containsText(placement.warnings, "writable by group or others"));

        // The first write refuses it as well and does not repair it: entries may already be
        // planted.
        EXPECT_EQ(checkRelocatedDirectory(candidate), DirectoryState::NOT_PRIVATE);
        EXPECT_EQ(createRelocatedDirectory(candidate), DirectoryState::NOT_PRIVATE);
        EXPECT_EQ(modeOf(candidate), mode);
    }
}

TEST_F(TestCachePlacement, ForeignRelocationDirectoryIsNotPrivate)
{
    if(isRoot())
    {
        GTEST_SKIP() << "every directory checked as root may be owned by root";
    }
    const uid_t selfUid = ::geteuid();
    std::filesystem::path foreignDir;
    for(const char* candidate : {"/", "/proc", "/sys", "/dev"})
    {
        struct stat st
        {
        };
        if(::lstat(candidate, &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid != selfUid)
        {
            foreignDir = candidate;
            break;
        }
    }
    if(foreignDir.empty())
    {
        GTEST_SKIP() << "no directory owned by another uid is visible in this user namespace";
    }
    EXPECT_EQ(checkRelocatedDirectory(foreignDir), DirectoryState::NOT_PRIVATE);
    EXPECT_EQ(createRelocatedDirectory(foreignDir), DirectoryState::NOT_PRIVATE);
}

TEST_F(TestCachePlacement, GroupWritableExplicitRootIsUsed)
{
    // Only the relocated root is checked for owner and mode; a HIPDNN_CACHE_DIR root is not.
    const auto root = makeDir("root");
    setMode(root, 0777);
    const auto placement = resolvePlacement(inputsFor(root), alwaysLocal);
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_EQ(*placement.l1Root, root);
    EXPECT_EQ(createCacheDirectory(root, true), DirectoryState::DIRECTORY);
    EXPECT_EQ(modeOf(root), static_cast<mode_t>(0777));
}

TEST_F(TestCachePlacement, WorldWritableNonStickyTempDirectoryDisablesRelocation)
{
    const auto root = makeDir("shared");
    const auto badTmp = makeDir("bad_tmp");
    // World-writable without S_ISVTX allows another user to swap the relocated directory.
    setMode(badTmp, 0777);
    auto inputs = inputsFor(root);
    inputs.tmpDir = badTmp.u8string();

    const auto placement = resolvePlacement(inputs, sharedOnly(root));
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.relocated);
    const auto candidate = badTmp / detail::relocatedDirectoryName();
    EXPECT_EQ(checkRelocatedDirectory(candidate), DirectoryState::NOT_PRIVATE);
    EXPECT_EQ(createRelocatedDirectory(candidate), DirectoryState::NOT_PRIVATE);

    // Adding the sticky bit (like /tmp 01777) makes the parent safe.
    setMode(badTmp, 01777);
    const auto stickyPlacement = resolvePlacement(inputs, sharedOnly(root));
    ASSERT_TRUE(stickyPlacement.l1Root.has_value());
    EXPECT_EQ(*stickyPlacement.l1Root, candidate);
    EXPECT_EQ(createRelocatedDirectory(candidate), DirectoryState::DIRECTORY);
}

#endif

#if defined(__linux__)

namespace
{

struct stat fakeDirStat(uid_t uid, gid_t gid, mode_t mode)
{
    struct stat info
    {
    };
    info.st_uid = uid;
    info.st_gid = gid;
    info.st_mode = S_IFDIR | mode;
    return info;
}

detail::LstatFn lstatFromMap(const std::map<std::filesystem::path, struct stat>& entries)
{
    return [&entries](const std::filesystem::path& path, struct stat& out) -> int {
        const auto found = entries.find(path);
        if(found == entries.end())
        {
            return ENOENT;
        }
        out = found->second;
        return 0;
    };
}

} // namespace

TEST_F(TestCachePlacement, ParseUnmappedOverflowUidDistinguishesNamespaceMappings)
{
    // init_user_ns maps [0, 4294967295), including overflowuid 65534 -> std::nullopt.
    EXPECT_FALSE(
        detail::parseUnmappedOverflowUid("         0          0 4294967295\n", "65534\n", 1000)
            .has_value());

    // 65536-subuid container maps [0, 1) and [1, 65537), which covers 65534 -> std::nullopt.
    EXPECT_FALSE(
        detail::parseUnmappedOverflowUid(
            "         0       1000          1\n         1     100000      65536\n", "65534\n", 0)
            .has_value());

    // Empty or malformed inputs fail closed to std::nullopt.
    EXPECT_FALSE(detail::parseUnmappedOverflowUid("", "65534\n", 1000).has_value());
    EXPECT_FALSE(detail::parseUnmappedOverflowUid("   \n", "65534\n", 1000).has_value());
    EXPECT_FALSE(detail::parseUnmappedOverflowUid("0 1000 1\n", "", 0).has_value());
    EXPECT_FALSE(detail::parseUnmappedOverflowUid("0 1000\n", "65534\n", 0).has_value());
    EXPECT_FALSE(detail::parseUnmappedOverflowUid("0 1000 0\n", "65534\n", 0).has_value());

    // Single-UID rootless userns (euid 1000 mapped, 65534 unmapped) -> 65534.
    EXPECT_EQ(
        detail::parseUnmappedOverflowUid("      1000       1000          1\n", "65534\n", 1000),
        static_cast<uid_t>(65534));

    // unshare --user --map-root-user (euid 0 mapped to host 1000, 65534 unmapped) -> 65534.
    EXPECT_EQ(detail::parseUnmappedOverflowUid("         0       1000          1\n", "65534\n", 0),
              static_cast<uid_t>(65534));
}

TEST_F(TestCachePlacement, IsSafeAncestorChainHonorsUpgAndRootlessOverflowUidRules)
{
    constexpr uid_t EUID = 1000;
    constexpr uid_t OVERFLOW_UID = 65534;

    // (a) UPG 0775 (st_uid == euid, st_gid == euid) is allowed; shared-group 0775 and root 0775
    // are rejected; sticky 1775 is allowed.
    {
        const std::map<std::filesystem::path, struct stat> upgTree = {
            {"/", fakeDirStat(0, 0, 0755)},
            {"/home", fakeDirStat(0, 0, 0755)},
            {"/home/user", fakeDirStat(EUID, static_cast<gid_t>(EUID), 0775)},
        };
        EXPECT_TRUE(
            detail::isSafeAncestorChain("/home/user", EUID, std::nullopt, lstatFromMap(upgTree)));
        // Missing leaf parents walk up to /home/user cleanly.
        EXPECT_TRUE(detail::isSafeAncestorChain(
            "/home/user/missing/sub", EUID, std::nullopt, lstatFromMap(upgTree)));
    }
    {
        const std::map<std::filesystem::path, struct stat> sharedGroupTree = {
            {"/", fakeDirStat(0, 0, 0755)},
            {"/home", fakeDirStat(0, 0, 0755)},
            {"/home/user", fakeDirStat(EUID, 2000, 0775)},
        };
        EXPECT_FALSE(detail::isSafeAncestorChain(
            "/home/user", EUID, std::nullopt, lstatFromMap(sharedGroupTree)));
    }
    {
        const std::map<std::filesystem::path, struct stat> rootGroupWritableTree = {
            {"/", fakeDirStat(0, 0, 0755)},
            {"/var", fakeDirStat(0, 0, 0775)},
        };
        EXPECT_FALSE(detail::isSafeAncestorChain(
            "/var", EUID, std::nullopt, lstatFromMap(rootGroupWritableTree)));
    }
    {
        const std::map<std::filesystem::path, struct stat> stickyGroupTree = {
            {"/", fakeDirStat(0, 0, 0755)},
            {"/shared_tmp", fakeDirStat(0, 2000, 01775)},
        };
        EXPECT_TRUE(detail::isSafeAncestorChain(
            "/shared_tmp", EUID, std::nullopt, lstatFromMap(stickyGroupTree)));
    }

    // (b) Rootless userns: / (0755, uid 65534) -> /tmp (01777, uid 65534) succeeds when
    // unmappedOverflowUid = 65534 and fails when std::nullopt.
    {
        const std::map<std::filesystem::path, struct stat> rootlessTmp = {
            {"/", fakeDirStat(OVERFLOW_UID, OVERFLOW_UID, 0755)},
            {"/tmp", fakeDirStat(OVERFLOW_UID, OVERFLOW_UID, 01777)},
        };
        EXPECT_TRUE(
            detail::isSafeAncestorChain("/tmp", EUID, OVERFLOW_UID, lstatFromMap(rootlessTmp)));
        EXPECT_FALSE(
            detail::isSafeAncestorChain("/tmp", EUID, std::nullopt, lstatFromMap(rootlessTmp)));
    }

    // (c) Peer-squatted /tmp/squatted (01777 or 0755, uid 65534) inside writable /tmp (01777,
    // uid 65534) is rejected via childWasOverflow.
    for(const mode_t squattedMode : {static_cast<mode_t>(01777), static_cast<mode_t>(0755)})
    {
        const std::map<std::filesystem::path, struct stat> squattedTree = {
            {"/", fakeDirStat(OVERFLOW_UID, OVERFLOW_UID, 0755)},
            {"/tmp", fakeDirStat(OVERFLOW_UID, OVERFLOW_UID, 01777)},
            {"/tmp/squatted", fakeDirStat(OVERFLOW_UID, OVERFLOW_UID, squattedMode)},
        };
        EXPECT_FALSE(detail::isSafeAncestorChain(
            "/tmp/squatted", EUID, OVERFLOW_UID, lstatFromMap(squattedTree)))
            << std::oct << squattedMode;
    }
}

#endif

#if defined(__linux__)
TEST_F(TestCachePlacement, MissingTmpDirParentIsCreatedOwnerOnlyAndUnsafeGrandparentIsRejected)
{
    const auto missingParent = _dir / "nested_tmp" / "sub";
    const auto relocatedLeaf = missingParent / "hipdnn-test";
    EXPECT_EQ(createRelocatedDirectory(relocatedLeaf), DirectoryState::DIRECTORY);
    struct stat parentStat
    {
    };
    ASSERT_EQ(::stat(missingParent.c_str(), &parentStat), 0);
    EXPECT_EQ(parentStat.st_mode & 0777, 0700);

    const auto unsafeGrandparent = _dir / "world_writable_non_sticky";
    const auto innerTmp = unsafeGrandparent / "user_tmp";
    std::filesystem::create_directories(innerTmp);
    ASSERT_EQ(::chmod(unsafeGrandparent.c_str(), 0777), 0);
    ASSERT_EQ(::chmod(innerTmp.c_str(), 0700), 0);
    EXPECT_EQ(createRelocatedDirectory(innerTmp / "hipdnn-test"), DirectoryState::NOT_PRIVATE);
    EXPECT_EQ(checkRelocatedDirectory(innerTmp / "hipdnn-test"), DirectoryState::NOT_PRIVATE);
    EXPECT_TRUE(std::filesystem::is_empty(innerTmp));
}
#endif

#if defined(_WIN32)

namespace
{

/// Makes @p link a directory junction to @p target. Unlike a symlink, a junction needs no
/// privilege, so any user can put one where a cache directory is expected.
bool makeJunction(const std::filesystem::path& target, const std::filesystem::path& link)
{
    if(::CreateDirectoryW(link.c_str(), nullptr) == FALSE)
    {
        return false;
    }
    HANDLE handle = ::CreateFileW(link.c_str(),
                                  GENERIC_WRITE,
                                  0,
                                  nullptr,
                                  OPEN_EXISTING,
                                  FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                                  nullptr);
    if(handle == INVALID_HANDLE_VALUE)
    {
        return false;
    }
    // REPARSE_DATA_BUFFER's MountPointReparseBuffer: tag, data length, reserved, then the
    // substitute name and print name offsets and lengths, then both names, each terminated.
    const std::wstring printName = std::filesystem::absolute(target).wstring();
    const std::wstring substituteName = L"\\??\\" + printName;
    const auto substituteBytes = static_cast<uint16_t>(substituteName.size() * sizeof(wchar_t));
    const auto printBytes = static_cast<uint16_t>(printName.size() * sizeof(wchar_t));
    const auto dataBytes
        = static_cast<uint16_t>(8 + substituteBytes + printBytes + 2 * sizeof(wchar_t));
    std::vector<unsigned char> buffer(8 + size_t{dataBytes}, 0);
    const auto put = [&buffer](size_t offset, auto value) {
        std::memcpy(buffer.data() + offset, &value, sizeof(value));
    };
    put(0, static_cast<uint32_t>(IO_REPARSE_TAG_MOUNT_POINT));
    put(4, dataBytes);
    put(8, uint16_t{0});
    put(10, substituteBytes);
    put(12, static_cast<uint16_t>(substituteBytes + sizeof(wchar_t)));
    put(14, printBytes);
    std::memcpy(buffer.data() + 16, substituteName.c_str(), substituteBytes);
    std::memcpy(
        buffer.data() + 16 + substituteBytes + sizeof(wchar_t), printName.c_str(), printBytes);
    DWORD returned = 0;
    const BOOL set = ::DeviceIoControl(handle,
                                       FSCTL_SET_REPARSE_POINT,
                                       buffer.data(),
                                       static_cast<DWORD>(buffer.size()),
                                       nullptr,
                                       0,
                                       &returned,
                                       nullptr);
    ::CloseHandle(handle);
    return set != FALSE;
}

/// Sets a variable in UTF-16, or removes it when @p value is null, and restores it on
/// destruction. Unlike ScopedEnvironmentVariableSetter it tells an empty value from an unset
/// one and keeps values outside the ANSI code page intact.
class ScopedWideEnvironment
{
public:
    ScopedWideEnvironment(const wchar_t* name, const wchar_t* value)
        : _name(name)
    {
        const DWORD size = ::GetEnvironmentVariableW(name, nullptr, 0);
        if(size != 0)
        {
            std::wstring original(size, L'\0');
            original.resize(::GetEnvironmentVariableW(name, original.data(), size));
            _original = std::move(original);
        }
        ::SetEnvironmentVariableW(name, value);
    }
    ~ScopedWideEnvironment()
    {
        ::SetEnvironmentVariableW(_name.c_str(), _original ? _original->c_str() : nullptr);
    }
    ScopedWideEnvironment(const ScopedWideEnvironment&) = delete;
    ScopedWideEnvironment& operator=(const ScopedWideEnvironment&) = delete;

private:
    std::wstring _name;
    std::optional<std::wstring> _original;
};

} // namespace

TEST_F(TestCachePlacement, RelocatedDirectoryNameIncludesUserSid)
{
    const auto name = detail::relocatedDirectoryName().u8string();
    EXPECT_EQ(name.rfind("hipdnn-S-1-", 0), 0U) << name;
}

TEST_F(TestCachePlacement, JunctionsCountAsSymlinks)
{
    const auto target = makeDir("target");
    const auto junction = _dir / "junction";
    ASSERT_TRUE(makeJunction(target, junction));

    EXPECT_EQ(detail::leafOf(junction / "."), junction);
    EXPECT_EQ(checkDirectory(junction, false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(checkDirectory(junction / ".", false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(checkDirectory(junction, true), DirectoryState::DIRECTORY);
    EXPECT_EQ(createCacheDirectory(junction, false), DirectoryState::NOT_A_DIRECTORY);
    EXPECT_EQ(checkRelocatedDirectory(junction / "."), DirectoryState::NOT_A_DIRECTORY);

    auto inputs = inputsFor(junction);
    const auto explicitPlacement = resolvePlacement(inputs, alwaysLocal);
    ASSERT_TRUE(explicitPlacement.l1Root.has_value());
    EXPECT_EQ(*explicitPlacement.l1Root, junction);
    inputs.explicitRoot = false;
    EXPECT_FALSE(resolvePlacement(inputs, alwaysLocal).l1Root.has_value());
}

TEST_F(TestCachePlacement, PlacementInputsTempFallsBackToTmp)
{
    const auto tmp = makeDir("tmp");
    {
        const ScopedWideEnvironment temp(L"TEMP", nullptr);
        const ScopedWideEnvironment tmpVariable(L"TMP", tmp.c_str());
        EXPECT_EQ(placementInputsFromEnvironment(_dir, true).tmpDir, tmp.u8string());
    }
    {
        // An empty TEMP counts as unset, never as a path.
        const ScopedWideEnvironment temp(L"TEMP", L"");
        const ScopedWideEnvironment tmpVariable(L"TMP", nullptr);
        EXPECT_EQ(placementInputsFromEnvironment(_dir, true).tmpDir, "");
    }
    {
        // GetTempPathW never returns for a TMP longer than MAX_PATH in a long-path-aware
        // process, which this test binary is.
        auto deep = tmp;
        while(deep.native().size() <= MAX_PATH)
        {
            deep /= L"dddddddddd";
        }
        const ScopedWideEnvironment temp(L"TEMP", nullptr);
        const ScopedWideEnvironment tmpVariable(L"TMP", deep.c_str());
        EXPECT_EQ(placementInputsFromEnvironment(_dir, true).tmpDir, deep.u8string());
    }
    const ScopedWideEnvironment temp(L"TEMP", _dir.c_str());
    EXPECT_EQ(placementInputsFromEnvironment(_dir, true).tmpDir, _dir.u8string());
}

TEST_F(TestCachePlacement, UncPathsAreSharedWithoutAskingTheServer)
{
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(classifyFilesystem(L"\\\\hipdnn-unreachable.invalid\\share\\cache"),
              FilesystemKind::SHARED);
    EXPECT_EQ(classifyFilesystem(L"\\\\?\\UNC\\hipdnn-unreachable.invalid\\share\\cache"),
              FilesystemKind::SHARED);
    // Judged by name; looking for an existing ancestor first took seconds per server.
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(1));
}

#endif
