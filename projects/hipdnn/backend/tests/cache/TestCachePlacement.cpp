// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CachePlacement.hpp"

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <system_error>

#if defined(__linux__)
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
// Security APIs (Advapi32); <windows.h> must come first.
#include <aclapi.h>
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

#if defined(_WIN32)
struct LocalFreeDeleter
{
    void operator()(void* memory) const
    {
        LocalFree(memory);
    }
};

/// Adds an allow ACE granting Everyone write access to @p path's existing DACL.
bool grantEveryoneWrite(const std::filesystem::path& path)
{
    std::wstring name = path.native();
    PACL current = nullptr;
    PSECURITY_DESCRIPTOR rawDescriptor = nullptr;
    if(GetNamedSecurityInfoW(name.c_str(),
                             SE_FILE_OBJECT,
                             DACL_SECURITY_INFORMATION,
                             nullptr,
                             nullptr,
                             &current,
                             nullptr,
                             &rawDescriptor)
       != ERROR_SUCCESS)
    {
        return false;
    }
    const std::unique_ptr<void, LocalFreeDeleter> descriptor(rawDescriptor);

    std::array<BYTE, SECURITY_MAX_SID_SIZE> everyone{};
    auto sidSize = static_cast<DWORD>(everyone.size());
    if(CreateWellKnownSid(WinWorldSid, nullptr, everyone.data(), &sidSize) == FALSE)
    {
        return false;
    }
    EXPLICIT_ACCESSW access{};
    access.grfAccessPermissions = FILE_GENERIC_WRITE;
    access.grfAccessMode = GRANT_ACCESS;
    access.grfInheritance = NO_INHERITANCE;
    access.Trustee.TrusteeForm = TRUSTEE_IS_SID;
    access.Trustee.TrusteeType = TRUSTEE_IS_WELL_KNOWN_GROUP;
    access.Trustee.ptstrName = static_cast<LPWSTR>(static_cast<void*>(everyone.data()));

    PACL rawUpdated = nullptr;
    if(SetEntriesInAclW(1, &access, current, &rawUpdated) != ERROR_SUCCESS)
    {
        return false;
    }
    const std::unique_ptr<ACL, LocalFreeDeleter> updated(rawUpdated);
    return SetNamedSecurityInfoW(name.data(),
                                 SE_FILE_OBJECT,
                                 DACL_SECURITY_INFORMATION,
                                 nullptr,
                                 nullptr,
                                 updated.get(),
                                 nullptr)
           == ERROR_SUCCESS;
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
#if defined(_WIN32)
        // Everything the tests create below inherits this private DACL, whatever TEMP's is.
        ASSERT_TRUE(makeDirectoryPrivate(_dir));
#endif
    }

    void TearDown() override
    {
        std::error_code ignored;
        std::filesystem::remove_all(_dir, ignored);
    }

    /// Creates @p name under the test directory with owner-only access.
    std::filesystem::path makePrivateDir(const std::string& name) const
    {
        auto path = _dir / name;
        std::filesystem::create_directories(path);
        std::filesystem::permissions(path, std::filesystem::perms::owner_all);
        return path;
    }

    PlacementInputs inputsFor(const std::filesystem::path& root) const
    {
        PlacementInputs inputs;
        inputs.configuredRoot = root;
        inputs.explicitRoot = true;
        inputs.tmpDir = (_dir / "tmp").u8string();
        inputs.xdgRuntimeDir = (_dir / "xdg").u8string();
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

TEST_F(TestCachePlacement, CheckDirectoryTrustPrivate)
{
    const auto dir = makePrivateDir("private");
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::PRIVATE);
}

TEST_F(TestCachePlacement, CheckDirectoryTrustMissing)
{
    EXPECT_EQ(checkDirectoryTrust(_dir / "missing", false), DirectoryTrust::MISSING);
    EXPECT_EQ(checkDirectoryTrust(_dir / "missing" / "deeper", true), DirectoryTrust::MISSING);
}

TEST_F(TestCachePlacement, CheckDirectoryTrustRegularFileIsNotADirectory)
{
    const auto file = _dir / "file";
    std::ofstream(file) << "x";
    EXPECT_EQ(checkDirectoryTrust(file, false), DirectoryTrust::NOT_A_DIRECTORY);
    EXPECT_EQ(checkDirectoryTrust(file, true), DirectoryTrust::NOT_A_DIRECTORY);
}

TEST_F(TestCachePlacement, EnsurePrivateDirectoryCreatesMissingParents)
{
    const auto leaf = _dir / "x" / "y" / "z";
    EXPECT_EQ(ensurePrivateDirectory(leaf), DirectoryTrust::PRIVATE);
    EXPECT_TRUE(std::filesystem::is_directory(leaf));
    // Idempotent on an existing directory.
    EXPECT_EQ(ensurePrivateDirectory(leaf), DirectoryTrust::PRIVATE);
}

TEST_F(TestCachePlacement, EnsurePrivateDirectoryOnFileIsNotADirectory)
{
    const auto file = _dir / "file";
    std::ofstream(file) << "x";
    EXPECT_EQ(ensurePrivateDirectory(file), DirectoryTrust::NOT_A_DIRECTORY);
}

#if defined(__linux__)

TEST_F(TestCachePlacement, CheckDirectoryTrustLoose)
{
    const auto dir = makePrivateDir("loose");
    setMode(dir, 0777);
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::LOOSE);
    setMode(dir, 0720);
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::LOOSE);
    setMode(dir, 0702);
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::LOOSE);
    setMode(dir, 0755);
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::PRIVATE);
}

TEST_F(TestCachePlacement, CheckDirectoryTrustSymlink)
{
    const auto target = makePrivateDir("target");
    const auto link = _dir / "link";
    std::filesystem::create_directory_symlink(target, link);
    EXPECT_EQ(checkDirectoryTrust(link, false), DirectoryTrust::NOT_A_DIRECTORY);
    EXPECT_EQ(checkDirectoryTrust(link, true), DirectoryTrust::PRIVATE);

    const auto dangling = _dir / "dangling";
    std::filesystem::create_directory_symlink(_dir / "nowhere", dangling);
    EXPECT_EQ(checkDirectoryTrust(dangling, false), DirectoryTrust::NOT_A_DIRECTORY);
    EXPECT_EQ(checkDirectoryTrust(dangling, true), DirectoryTrust::MISSING);
}

TEST_F(TestCachePlacement, ForeignDirectoryIsForeign)
{
    if(isRoot())
    {
        GTEST_SKIP() << "every directory checked as root may be owned by root";
    }
    // "/" is owned by root, never by an unprivileged test user.
    EXPECT_EQ(checkDirectoryTrust("/", false), DirectoryTrust::FOREIGN);
    EXPECT_FALSE(makeDirectoryPrivate("/"));
}

TEST_F(TestCachePlacement, MakeDirectoryPrivateTightensOwnedDirectory)
{
    const auto dir = makePrivateDir("tighten");
    setMode(dir, 0777);
    EXPECT_TRUE(makeDirectoryPrivate(dir));
    EXPECT_EQ(modeOf(dir), static_cast<mode_t>(0700));
}

TEST_F(TestCachePlacement, MakeDirectoryPrivateRespectsSymlinkPolicy)
{
    const auto target = makePrivateDir("target");
    setMode(target, 0777);
    const auto link = _dir / "link";
    std::filesystem::create_directory_symlink(target, link);
    EXPECT_FALSE(makeDirectoryPrivate(link, false));
    EXPECT_EQ(modeOf(target), static_cast<mode_t>(0777));
    EXPECT_TRUE(makeDirectoryPrivate(link, true));
    EXPECT_EQ(modeOf(target), static_cast<mode_t>(0700));
}

TEST_F(TestCachePlacement, EnsurePrivateDirectoryCreatesMode0700)
{
    const auto leaf = _dir / "parent" / "leaf";
    EXPECT_EQ(ensurePrivateDirectory(leaf), DirectoryTrust::PRIVATE);
    EXPECT_EQ(modeOf(leaf), static_cast<mode_t>(0700));
}

TEST_F(TestCachePlacement, EnsurePrivateDirectoryTightensLooseDirectory)
{
    const auto dir = makePrivateDir("existing");
    setMode(dir, 0755);
    EXPECT_EQ(ensurePrivateDirectory(dir), DirectoryTrust::PRIVATE);
    EXPECT_EQ(modeOf(dir), static_cast<mode_t>(0755));

    setMode(dir, 0777);
    EXPECT_EQ(ensurePrivateDirectory(dir), DirectoryTrust::PRIVATE);
    EXPECT_EQ(modeOf(dir), static_cast<mode_t>(0700));
}

TEST_F(TestCachePlacement, EnsurePrivateDirectoryRejectsSymlinkUnlessAllowed)
{
    const auto target = makePrivateDir("target");
    const auto link = _dir / "link";
    std::filesystem::create_directory_symlink(target, link);
    EXPECT_EQ(ensurePrivateDirectory(link), DirectoryTrust::NOT_A_DIRECTORY);
    EXPECT_EQ(ensurePrivateDirectory(link, true), DirectoryTrust::PRIVATE);
}

#endif

TEST_F(TestCachePlacement, EmptyRootDisablesPersistence)
{
    const auto placement = resolvePlacement(inputsFor({}), alwaysLocal);
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.relocated);
    EXPECT_NE(placement.summary.find("disabled"), std::string::npos);
}

TEST_F(TestCachePlacement, LocalRootIsUsed)
{
    const auto root = makePrivateDir("root");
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
    const auto root = makePrivateDir("root");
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
    const auto root = makePrivateDir("root");
    auto inputs = inputsFor(root);
    inputs.secureExecution = true;
    const auto placement = resolvePlacement(inputs, alwaysLocal);
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.codeAllowed);
    EXPECT_NE(placement.summary.find("secure execution"), std::string::npos);
}

TEST_F(TestCachePlacement, SharedRootIsRelocatedToTmpDir)
{
    const auto root = makePrivateDir("shared");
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

TEST_F(TestCachePlacement, SharedRootWithoutCandidatesDisablesPersistence)
{
    const auto root = makePrivateDir("shared");
    auto inputs = inputsFor(root);
    inputs.tmpDir.clear();
    inputs.xdgRuntimeDir.clear();
    const auto placement = resolvePlacement(inputs, sharedOnly(root));
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.relocated);
    EXPECT_FALSE(placement.warnings.empty());
}

TEST_F(TestCachePlacement, SharedCandidateDisablesPersistence)
{
    const auto root = makePrivateDir("shared");
    const auto placement = resolvePlacement(inputsFor(root), alwaysShared);
    EXPECT_FALSE(placement.l1Root.has_value());
    const auto candidate = _dir / "tmp" / detail::relocatedDirectoryName();
    EXPECT_TRUE(containsText(placement.warnings, candidate.u8string()));
}

TEST_F(TestCachePlacement, KeepSharedL1UsesSharedRoot)
{
    const auto root = makePrivateDir("shared");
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
    {
        const ScopedEnvironmentVariableSetter tmpDir("TMPDIR", _dir.string());
        EXPECT_EQ(placementInputsFromEnvironment(_dir, true).tmpDir, _dir.string());
    }
    const ScopedEnvironmentVariableSetter xdg("XDG_RUNTIME_DIR", "/run/user/test");
    EXPECT_EQ(placementInputsFromEnvironment(_dir, true).xdgRuntimeDir, "/run/user/test");
}

TEST_F(TestCachePlacement, RelocatedDirectoryNameCarriesUid)
{
    EXPECT_EQ(detail::relocatedDirectoryName(), "hipdnn-" + std::to_string(::geteuid()));
}

TEST_F(TestCachePlacement, LooseRootIsTightened)
{
    const auto root = makePrivateDir("root");
    setMode(root, 0777);
    const auto placement = resolvePlacement(inputsFor(root), alwaysLocal);
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_TRUE(placement.codeAllowed);
    EXPECT_EQ(modeOf(root), static_cast<mode_t>(0700));
}

TEST_F(TestCachePlacement, SymlinkedRootFollowsExplicitRootPolicy)
{
    const auto target = makePrivateDir("target");
    const auto link = _dir / "link";
    std::filesystem::create_directory_symlink(target, link);

    auto inputs = inputsFor(link);
    const auto explicitPlacement = resolvePlacement(inputs, alwaysLocal);
    ASSERT_TRUE(explicitPlacement.l1Root.has_value());
    EXPECT_EQ(*explicitPlacement.l1Root, link);

    inputs.explicitRoot = false;
    const auto defaultPlacement = resolvePlacement(inputs, alwaysLocal);
    EXPECT_FALSE(defaultPlacement.l1Root.has_value());
}

TEST_F(TestCachePlacement, SharedRootFallsBackToXdgRuntimeDirWhenTmpCandidateIsSymlink)
{
    const auto root = makePrivateDir("shared");
    const auto decoy = makePrivateDir("decoy");
    std::filesystem::create_directories(_dir / "tmp");
    const auto squatted = _dir / "tmp" / detail::relocatedDirectoryName();
    std::filesystem::create_directory_symlink(decoy, squatted);

    const auto placement = resolvePlacement(inputsFor(root), sharedOnly(root));
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_EQ(*placement.l1Root, _dir / "xdg" / "hipdnn");
    EXPECT_TRUE(placement.relocated);
    EXPECT_TRUE(containsText(placement.warnings, squatted.u8string()));
    EXPECT_TRUE(containsText(placement.warnings, "uid " + std::to_string(::geteuid())));
}

TEST_F(TestCachePlacement, ResolvingAgainAfterTmpCandidateIsSquattedPicksXdgRuntimeDir)
{
    const auto root = makePrivateDir("shared");
    const auto inputs = inputsFor(root);
    const auto tmpCandidate = _dir / "tmp" / detail::relocatedDirectoryName();

    const auto first = resolvePlacement(inputs, sharedOnly(root));
    ASSERT_TRUE(first.l1Root.has_value());
    ASSERT_EQ(*first.l1Root, tmpCandidate);

    // Someone plants a symlink before the first write, so preparing the root fails...
    const auto decoy = makePrivateDir("decoy");
    std::filesystem::create_directories(_dir / "tmp");
    std::filesystem::create_directory_symlink(decoy, tmpCandidate);
    EXPECT_EQ(ensurePrivateDirectory(*first.l1Root), DirectoryTrust::NOT_A_DIRECTORY);

    // ...and resolving again skips the squatted name and falls back to $XDG_RUNTIME_DIR.
    const auto second = resolvePlacement(inputs, sharedOnly(root));
    ASSERT_TRUE(second.l1Root.has_value());
    EXPECT_EQ(*second.l1Root, _dir / "xdg" / "hipdnn");
    EXPECT_TRUE(second.relocated);
    EXPECT_TRUE(containsText(second.warnings, tmpCandidate.u8string()));
    EXPECT_EQ(ensurePrivateDirectory(*second.l1Root), DirectoryTrust::PRIVATE);
    EXPECT_EQ(modeOf(*second.l1Root), static_cast<mode_t>(0700));
}

TEST_F(TestCachePlacement, SharedRootWithNoUsableCandidateDisablesPersistence)
{
    const auto root = makePrivateDir("shared");
    const auto decoy = makePrivateDir("decoy");
    std::filesystem::create_directories(_dir / "tmp");
    std::filesystem::create_directories(_dir / "xdg");
    const auto tmpCandidate = _dir / "tmp" / detail::relocatedDirectoryName();
    const auto xdgCandidate = _dir / "xdg" / "hipdnn";
    std::filesystem::create_directory_symlink(decoy, tmpCandidate);
    std::filesystem::create_directory_symlink(decoy, xdgCandidate);

    const auto placement = resolvePlacement(inputsFor(root), sharedOnly(root));
    EXPECT_FALSE(placement.l1Root.has_value());
    EXPECT_FALSE(placement.relocated);
    EXPECT_TRUE(containsText(placement.warnings, tmpCandidate.u8string()));
    EXPECT_TRUE(containsText(placement.warnings, xdgCandidate.u8string()));
}

TEST_F(TestCachePlacement, ForeignRootDisablesPersistence)
{
    if(isRoot())
    {
        GTEST_SKIP() << "every directory checked as root may be owned by root";
    }
    const auto placement = resolvePlacement(inputsFor("/"), alwaysLocal);
    EXPECT_FALSE(placement.l1Root.has_value());
    // Usually "uid 0"; under a user namespace "/" may map to the overflow uid instead.
    EXPECT_TRUE(containsText(placement.warnings, "owned by uid "));
}

#endif

#if defined(_WIN32)

TEST_F(TestCachePlacement, WritableByOthersIsLooseUntilMadePrivate)
{
    const auto dir = makePrivateDir("loose");
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::PRIVATE);
    ASSERT_TRUE(grantEveryoneWrite(dir));
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::LOOSE);
    EXPECT_TRUE(makeDirectoryPrivate(dir));
    EXPECT_EQ(checkDirectoryTrust(dir, false), DirectoryTrust::PRIVATE);
}

TEST_F(TestCachePlacement, EnsurePrivateDirectoryMakesLooseDirectoryPrivate)
{
    const auto dir = makePrivateDir("loose");
    ASSERT_TRUE(grantEveryoneWrite(dir));
    EXPECT_EQ(ensurePrivateDirectory(dir), DirectoryTrust::PRIVATE);
}

TEST_F(TestCachePlacement, LooseRootIsMadePrivate)
{
    const auto root = makePrivateDir("root");
    ASSERT_TRUE(grantEveryoneWrite(root));
    const auto placement = resolvePlacement(inputsFor(root), alwaysLocal);
    ASSERT_TRUE(placement.l1Root.has_value());
    EXPECT_TRUE(placement.codeAllowed);
    EXPECT_EQ(checkDirectoryTrust(root, false), DirectoryTrust::PRIVATE);
}

TEST_F(TestCachePlacement, RelocatedDirectoryNameIsPerUser)
{
    const std::string prefix = "hipdnn-";
    const auto name = detail::relocatedDirectoryName().u8string();
    EXPECT_EQ(name.size(), prefix.size() + 16);
    EXPECT_EQ(name.compare(0, prefix.size(), prefix), 0);
    EXPECT_EQ(detail::relocatedDirectoryName(), detail::relocatedDirectoryName());
}

#endif
