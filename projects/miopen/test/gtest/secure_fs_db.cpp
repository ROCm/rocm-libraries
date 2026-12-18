// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>
#include <miopen/db.hpp>
#include <miopen/db_record.hpp>
#include <miopen/filesystem.hpp>
#include <miopen/lock_file.hpp>
#include <miopen/secure_fs.hpp>

#include <fstream>
#include <iomanip>
#include <ostream>
#include <random>
#include <sstream>
#include <string>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
struct DummyDbKey
{
    std::string key;
    void Serialize(std::ostream& s) const { s << key; }
    template <class Self, class F>
    static void VisitAll(Self&& self, F f)
    {
        f(self.key, "key");
    }
};

struct DummyDbValue
{
    std::string val;
    void Serialize(std::ostream& s) const { s << val; }
};
class CPU_SecureFsDb_NONE : public ::testing::TestWithParam<int>
{
protected:
    void SetUp() override
    {
        std::random_device rd;
        std::mt19937_64 gen(rd());
        std::ostringstream oss;
        oss << "run-" << std::hex << gen();
        temp_dir_ = miopen::GetUserScopedTempDir("miopen-test-secure-fs") / oss.str();
        std::error_code ec;
        miopen::fs::remove_all(temp_dir_, ec);
        ASSERT_TRUE(miopen::EnsureSecureDirectory(temp_dir_, true));
    }

    void TearDown() override
    {
        std::error_code ec;
        miopen::fs::remove_all(temp_dir_, ec);
    }

    miopen::fs::path temp_dir_;
};

TEST_P(CPU_SecureFsDb_NONE, UserScopedTempDirAndDirectoryPermissions)
{
    const auto dir = miopen::GetUserScopedTempDir("miopen-unit-test");
    EXPECT_FALSE(dir.empty());

#ifndef _WIN32
    const auto sub = temp_dir_ / "nested" / "dir";
    ASSERT_TRUE(miopen::EnsureSecureDirectory(sub, true));
    struct stat st
    {
    };
    ASSERT_EQ(::lstat(sub.c_str(), &st), 0);
    EXPECT_TRUE(S_ISDIR(st.st_mode));
    EXPECT_EQ(st.st_uid, ::geteuid());
    EXPECT_EQ(st.st_mode & 0077, 0);
#endif
}

#ifndef _WIN32
TEST_P(CPU_SecureFsDb_NONE, RejectsSymlinkInPlainTextDbAndVerifySecureFile)
{
    const auto target = temp_dir_ / "target.txt";
    {
        std::ofstream ofs(target);
        ofs << "key=val\n";
    }
    const auto link_path = temp_dir_ / "link.txt";
    miopen::fs::create_symlink(target, link_path);

    EXPECT_FALSE(miopen::VerifySecureFile(link_path));

    miopen::PlainTextDb db(miopen::DbKinds::FindDb, link_path, false);
    EXPECT_FALSE(db.FindRecord(DummyDbKey{"key"}).has_value());

    miopen::DbRecord rec(miopen::DbKinds::FindDb, DummyDbKey{"key"});
    rec.SetValues("id", DummyDbValue{"123"});
    EXPECT_FALSE(db.StoreRecord(rec));
}
#endif

TEST_P(CPU_SecureFsDb_NONE, PlainTextDbStoreUpdateFindRoundTrip)
{
    const auto db_path = temp_dir_ / "test.fdb.txt";
    miopen::PlainTextDb db(miopen::DbKinds::FindDb, db_path, false);

    miopen::DbRecord rec1(miopen::DbKinds::FindDb, DummyDbKey{"problem1"});
    rec1.SetValues("solverA", DummyDbValue{"1"});
    ASSERT_TRUE(db.StoreRecord(rec1));

    auto found1 = db.FindRecord(DummyDbKey{"problem1"});
    ASSERT_TRUE(found1.has_value());

    miopen::DbRecord rec2(miopen::DbKinds::FindDb, DummyDbKey{"problem1"});
    rec2.SetValues("solverB", DummyDbValue{"2"});
    ASSERT_TRUE(db.StoreRecord(rec2));

    auto found2 = db.FindRecord(DummyDbKey{"problem1"});
    ASSERT_TRUE(found2.has_value());
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_SecureFsDb_NONE, ::testing::Values(0));

} // namespace
