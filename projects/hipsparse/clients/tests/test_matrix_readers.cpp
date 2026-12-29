/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "utility.hpp"

#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <random>

class matrix_readers : public testing::TestWithParam<hipsparseIndexBase_t>
{
protected:
    fs::path path = fs::temp_directory_path()
                    / ("hipsparse-reader-" + std::to_string(std::random_device{}()) + ".bin");

    void TearDown() override
    {
        fs::remove(path);
    }

    void write_single_entry(const std::vector<int>& pattern)
    {
        std::ofstream file(path, std::ios::binary);
        const double  value = 2.5;
        file.write(reinterpret_cast<const char*>(pattern.data()), pattern.size() * sizeof(int));
        file.write(reinterpret_cast<const char*>(&value), sizeof(value));
        file.close();
        ASSERT_TRUE(file.good());
    }
};

TEST_P(matrix_readers, rejects_invalid_binary_structure)
{
    // Each file has a complete header, row offsets, one column and one value.
    const std::vector<std::vector<int>> patterns = {
        {1, 1, 1, 0, 1, 1}, // column == ncol
        {1, 1, 1, 0, 1, -1},
        {1, 1, 1, 0, 1, std::numeric_limits<int>::max()},
        {1, 1, 1, 1, 1, 0}, // nonzero initial offset
        {1, 1, 1, 0, 0, 0}, // final offset != nnz
        {3, 1, 1, 0, 1, 0, 1, 0}, // decreasing interior offsets
    };
    for(const auto& pattern : patterns)
    {
        SCOPED_TRACE(testing::PrintToString(pattern));
        ASSERT_NO_FATAL_FAILURE(write_single_entry(pattern));
        for(auto action : {HIPSPARSE_ACTION_SYMBOLIC, HIPSPARSE_ACTION_NUMERIC})
        {
            int                m, n, nnz;
            std::vector<int>   offsets, columns;
            std::vector<float> values;
            EXPECT_NE(
                read_bin_matrix(
                    path.string().c_str(), m, n, nnz, offsets, columns, values, GetParam(), action),
                0);
            EXPECT_TRUE(offsets.empty());
            EXPECT_TRUE(columns.empty());
            EXPECT_TRUE(values.empty());
        }
    }
}

TEST_P(matrix_readers, accepts_binary_empty_rows)
{
    ASSERT_NO_FATAL_FAILURE(write_single_entry({3, 1, 1, 0, 0, 1, 1, 0}));
    const int            base = GetParam();
    int                  m, n;
    int64_t              nnz;
    std::vector<int64_t> offsets;
    std::vector<int>     columns;
    std::vector<float>   values;
    ASSERT_EQ(
        read_bin_matrix(path.string().c_str(), m, n, nnz, offsets, columns, values, GetParam()), 0);
    EXPECT_EQ(nnz, 1);
    EXPECT_EQ(offsets, (std::vector<int64_t>{base, base, base + 1, base + 1}));
    EXPECT_EQ(columns, (std::vector<int>{base}));
    EXPECT_EQ(values, (std::vector<float>{2.5f}));
}

TEST_P(matrix_readers, real_matrix_with_complex_storage)
{
    path.replace_extension(".mtx");
    std::ofstream file(path);
    file << "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 2.5\n";
    file.close();
    ASSERT_TRUE(file.good());

    int                     m, n;
    int64_t                 nnz;
    std::vector<int>        rows, columns;
    std::vector<hipComplex> values;
    ASSERT_EQ(read_mtx_matrix(path.string().c_str(), m, n, nnz, rows, columns, values, GetParam()),
              0);
    ASSERT_EQ(values.size(), 1u);
    EXPECT_EQ(values[0].x, 2.5f);
    EXPECT_EQ(values[0].y, 0.0f);
}

TEST_P(matrix_readers, csc_preserves_lower_triangle)
{
    path.replace_extension(".mtx");
    std::ofstream file(path);
    file << "%%MatrixMarket matrix coordinate real general\n2 2 3\n1 1 1\n2 1 2\n2 2 1\n";
    file.close();
    ASSERT_TRUE(file.good());

    const int            base = GetParam();
    int                  m = 0, n = 0;
    int64_t              nnz;
    std::vector<int64_t> offsets;
    std::vector<int>     rows;
    std::vector<float>   values;
    ASSERT_TRUE(generate_csc_matrix(path.string(), m, n, nnz, offsets, rows, values, GetParam()));
    EXPECT_EQ(m, 2);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(nnz, 3);
    // Reinterpreting CSR as CSC would put the 2 above the diagonal, making a lower solve a no-op.
    EXPECT_EQ(offsets, (std::vector<int64_t>{base, base + 2, base + 3}));
    EXPECT_EQ(rows, (std::vector<int>{base, base + 1, base + 1}));
    EXPECT_EQ(values, (std::vector<float>{1, 2, 1}));
}

TEST_P(matrix_readers, symmetric_pattern_missing_diagonal)
{
    path.replace_extension(".mtx");
    std::ofstream file(path);
    file << "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 2\n2 1\n2 2\n";
    file.close();
    ASSERT_TRUE(file.good());

    const int          base = GetParam();
    int                m, n;
    int64_t            nnz;
    std::vector<int>   rows, columns;
    std::vector<float> values;
    ASSERT_EQ(read_mtx_matrix(path.string().c_str(),
                              m,
                              n,
                              nnz,
                              rows,
                              columns,
                              values,
                              GetParam(),
                              HIPSPARSE_ACTION_SYMBOLIC),
              0);
    EXPECT_EQ(m, 3);
    EXPECT_EQ(n, 3);
    EXPECT_EQ(nnz, 3);
    EXPECT_EQ(rows, (std::vector<int>{base, base + 1, base + 1}));
    EXPECT_EQ(columns, (std::vector<int>{base + 1, base, base + 1}));
}

INSTANTIATE_TEST_SUITE_P(pre_checkin,
                         matrix_readers,
                         testing::Values(HIPSPARSE_INDEX_BASE_ZERO, HIPSPARSE_INDEX_BASE_ONE));
