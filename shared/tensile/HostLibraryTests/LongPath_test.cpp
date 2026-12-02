/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// The Windows long-path conversion in Tensile/LongPath.hpp. verbatimForm and isVerbatim are plain
// string functions, so their tests run on every platform; the longPathSafe and isVerbatimPath
// tests are per platform. The long_path cases in rocblas-test cover opening the files end to end.

#include <gtest/gtest.h>

#include <Tensile/LongPath.hpp>

#include <cstddef>
#include <filesystem>
#include <string>

using Tensile::windowsMaxPath;
using Tensile::detail::isVerbatim;
using Tensile::detail::verbatimForm;

namespace
{
    // A drive path of exactly `length` characters.
    std::wstring drivePath(std::size_t length)
    {
        std::wstring path = L"C:\\";
        path.append(length - path.size(), L'a');
        return path;
    }

    const std::wstring longName(windowsMaxPath, L'a');
} // namespace

TEST(LongPathForm, PathBelowTheLimitIsUnchanged)
{
    const auto path = drivePath(windowsMaxPath - 1);
    EXPECT_EQ(verbatimForm(path), path);
}

TEST(LongPathForm, PathAtTheLimitGetsVerbatimPrefix)
{
    const auto path = drivePath(windowsMaxPath);
    EXPECT_EQ(verbatimForm(path), L"\\\\?\\" + path);
}

TEST(LongPathForm, NetworkPathGetsUncPrefix)
{
    EXPECT_EQ(verbatimForm(L"\\\\server\\share\\" + longName),
              L"\\\\?\\UNC\\server\\share\\" + longName);
}

TEST(LongPathForm, VerbatimPathIsUnchanged)
{
    const auto drive = L"\\\\?\\" + drivePath(windowsMaxPath);
    EXPECT_EQ(verbatimForm(drive), drive);
    const auto network = L"\\\\?\\UNC\\server\\share\\" + longName;
    EXPECT_EQ(verbatimForm(network), network);
}

TEST(LongPathForm, VerbatimPrefixIsRecognized)
{
    EXPECT_TRUE(isVerbatim(L"\\\\?\\C:\\a"));
    EXPECT_TRUE(isVerbatim(L"\\\\?\\UNC\\server\\share\\a"));
    EXPECT_FALSE(isVerbatim(L"C:\\a"));
    EXPECT_FALSE(isVerbatim(L"\\\\server\\share\\a"));
}

#ifdef _WIN32
namespace
{
    // The inputs here are ASCII, so widening each character matches the path conversion.
    std::wstring widen(std::string const& text)
    {
        return std::wstring(text.begin(), text.end());
    }

    std::wstring safeNative(std::string const& path)
    {
        return Tensile::longPathSafe(path).native();
    }
} // namespace

// Short paths come back exactly as given, not in their absolute, normalized form.
TEST(LongPathSafe, ShortPathIsUnchanged)
{
    // Normalizes to 259 characters with a backslash.
    const std::string drive = "C:/" + std::string(windowsMaxPath - 4, 'a');
    EXPECT_EQ(safeNative(drive), widen(drive));

    const std::string relative = "library/TensileLibrary.dat";
    if(std::filesystem::absolute(relative).native().size() >= windowsMaxPath)
        GTEST_SKIP() << "the working directory is too long for a short relative path";
    EXPECT_EQ(safeNative(relative), widen(relative));
}

TEST(LongPathSafe, LongPathGetsVerbatimPrefix)
{
    const std::string drive = "C:\\" + std::string(windowsMaxPath - 3, 'a');
    EXPECT_EQ(safeNative(drive), L"\\\\?\\" + widen(drive));
    EXPECT_TRUE(Tensile::isVerbatimPath(Tensile::longPathSafe(drive)));

    const std::string network = "\\\\server\\share\\" + std::string(windowsMaxPath, 'a');
    EXPECT_EQ(safeNative(network), L"\\\\?\\UNC\\" + widen(network.substr(2)));
    EXPECT_TRUE(Tensile::isVerbatimPath(Tensile::longPathSafe(network)));
}

// The \\?\ form is used verbatim by Windows, so separators and ".." are resolved first.
TEST(LongPathSafe, LongPathIsNormalized)
{
    const std::string name = std::string(windowsMaxPath, 'a');
    EXPECT_EQ(safeNative("C:/" + name + "/x/../TensileLibrary.dat"),
              L"\\\\?\\C:\\" + widen(name) + L"\\TensileLibrary.dat");
}

// The limit applies to the normalized path: a long string naming a short path is unchanged.
TEST(LongPathSafe, LimitAppliesAfterNormalizing)
{
    const std::string path = "C:\\a\\" + std::string(windowsMaxPath, 'b') + "\\..\\c.dat";
    EXPECT_EQ(safeNative(path), widen(path));
}

TEST(LongPathSafe, VerbatimPathIsUnchanged)
{
    const std::string path = "\\\\?\\C:\\" + std::string(windowsMaxPath, 'a');
    EXPECT_EQ(safeNative(path), widen(path));
    EXPECT_TRUE(Tensile::isVerbatimPath(std::filesystem::path(path)));
}
#else
// Off Windows there is no path limit, so longPathSafe() must not change a path and no path is
// treated as verbatim.
TEST(LongPathSafe, PathsAreUnchangedOffWindows)
{
    const std::string path
        = "/" + std::string(2 * windowsMaxPath, 'a') + "/../b/TensileLibrary.dat";
    EXPECT_EQ(Tensile::longPathSafe(path).native(), path);
    EXPECT_FALSE(Tensile::isVerbatimPath(std::filesystem::path("\\\\?\\C:\\a")));
}
#endif
