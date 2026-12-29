/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2024 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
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

#include "unit_conv_solver.hpp"

namespace {

auto GetConvTestCases(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    auto type_x = datatype;
    auto type_w = datatype;
    auto type_y = (datatype == miopenInt8) ? miopenInt32 : datatype;

    return std::vector{
        // clang-format off
        TestCase{{1, 16, 14, 14}, {48, 16, 5, 5}, {2, 2}, {1, 1}, {1, 1}, type_x, type_w, type_y},
        // Spatial-tiling numerical regressions (#18503): grid_size >= 32 and thread_length > 1024
        TestCase{{1, 2, 66, 34}, {32, 2, 3, 3}, {0, 0}, {1, 1}, {1, 1}, type_x, type_w, type_y},
        TestCase{{1, 2, 4, 34, 34}, {32, 2, 3, 3, 3}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, type_x, type_w, type_y},
        // clang-format on
    };
}

auto GetConvTestCasesFull(miopenDataType_t datatype)
{
    using TestCase = miopen::unit_tests::ConvTestCase;

    auto cases = std::vector<TestCase>{};

    if(datatype == miopenInt8)
    {
        auto type_x = datatype;
        auto type_w = datatype;
        auto type_y = miopenInt32;

        // clang-format off
        // Regression test for int8, issue unknown
        cases.emplace_back(TestCase{{256, 1024, 14, 14}, {256, 1024, 1, 1}, {0, 0}, {1, 1}, {1, 1}, type_x, type_w, type_y});
        // clang-format on
    }

    if(datatype == miopenHalf || datatype == miopenFloat)
    {
        // clang-format off
        // Regression test for https://github.com/ROCm/MIOpen/issues/3279
        cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 7, 7}}, {datatype, {1, 1, 1, 1}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
        // clang-format on
    }

    // clang-format off
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {2, 2}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {2, 2}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {3, 3}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {3, 3}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {3, 3}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {1, 1}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {2, 2}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {2, 2}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {2, 2}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {3, 3}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {3, 3}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {3, 3}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {1, 1}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {2, 2}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {2, 2}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {2, 2}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {3, 3}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{1, 1}, {3, 3}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{2, 2}, {3, 3}, {3, 3}}});

    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {2, 2}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {2, 2}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {2, 2}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {3, 3}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {3, 3}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {3, 3}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {1, 1}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {2, 2}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {2, 2}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {2, 2}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {3, 3}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {3, 3}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {3, 3}, {2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {1, 1}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {1, 1}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {2, 2}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {2, 2}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {2, 2}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {3, 3}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{1, 1}, {3, 3}, {3, 3}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{2, 2}, {3, 3}, {3, 3}}});

    if(datatype != miopenInt8) // Data is too small and will generate all zeroes
    {
        cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 1, 1}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    }
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 127, 127}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 1, 129, 129}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});

    if(datatype != miopenInt8) // Data is too small and will generate all zeroes
    {
        cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 1, 1}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    }
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 127, 127}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 1, 129, 129}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});

    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 1, 32, 32}}, {datatype, miopenTensorNCHW, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 1, 32, 32}}, {datatype, miopenTensorNCHW, {2, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 1, 32, 32}}, {datatype, miopenTensorNCHW, {4, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 1, 32, 32}}, {datatype, miopenTensorNCHW, {8, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 1, 32, 32}}, {datatype, miopenTensorNCHW, {16, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 16, 32, 32}}, {datatype, miopenTensorNCHW, {16, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 16}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 16, 32, 32}}, {datatype, miopenTensorNCHW, {4, 4, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 4}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 16, 32, 32}}, {datatype, miopenTensorNCHW, {8, 4, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 4}});
    if(datatype != miopenInt8) // Filter is too big
    {
        cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 16, 32, 32}}, {datatype, miopenTensorNCHW, {1, 16, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
        cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 16, 32, 32}}, {datatype, miopenTensorNCHW, {8, 16, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
        cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {64, 16, 32, 32}}, {datatype, miopenTensorNCHW, {64, 16, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    }

    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 1, 32, 32}}, {datatype, miopenTensorNHWC, {1, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 1, 32, 32}}, {datatype, miopenTensorNHWC, {2, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 1, 32, 32}}, {datatype, miopenTensorNHWC, {4, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 1, 32, 32}}, {datatype, miopenTensorNHWC, {8, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 1, 32, 32}}, {datatype, miopenTensorNHWC, {16, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 16, 32, 32}}, {datatype, miopenTensorNHWC, {16, 1, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 16}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 16, 32, 32}}, {datatype, miopenTensorNHWC, {4, 4, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 4}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 16, 32, 32}}, {datatype, miopenTensorNHWC, {8, 4, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}, 4}});
    if(datatype != miopenInt8) // Filter is too big
    {
        cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 16, 32, 32}}, {datatype, miopenTensorNHWC, {1, 16, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
        cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 16, 32, 32}}, {datatype, miopenTensorNHWC, {8, 16, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
        cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {64, 16, 32, 32}}, {datatype, miopenTensorNHWC, {64, 16, 3, 3}}, datatype, {{0, 0}, {1, 1}, {1, 1}}});
    }

    // Large spatial shapes to exercise FWD spatial tiling with large tensors
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {1, 3, 600, 600}}, {datatype, miopenTensorNCHW, {4, 3, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {1, 3, 600, 600}}, {datatype, miopenTensorNHWC, {4, 3, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNCHW, {8, 3, 200, 200}}, {datatype, miopenTensorNCHW, {4, 3, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNHWC, {8, 3, 200, 200}}, {datatype, miopenTensorNHWC, {4, 3, 3, 3}}, datatype, {{1, 1}, {1, 1}, {1, 1}}});

    // 3D coverage (NCDHW/NDHWC)
    const auto type_y_3d = (datatype == miopenInt8) ? miopenInt32 : datatype;
    // Plain 3x3x3
    cases.emplace_back(TestCase{{datatype, miopenTensorNCDHW, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNCDHW, {4, 4, 3, 3, 3}}, type_y_3d, {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNDHWC, {4, 4, 3, 3, 3}}, type_y_3d, {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}}});
    // Padding on all axes
    cases.emplace_back(TestCase{{datatype, miopenTensorNCDHW, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNCDHW, {4, 4, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNDHWC, {4, 4, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}});
    // Stride 2 on all axes
    cases.emplace_back(TestCase{{datatype, miopenTensorNCDHW, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNCDHW, {4, 4, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {2, 2, 2}, {1, 1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNDHWC, {4, 4, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {2, 2, 2}, {1, 1, 1}}});
    // Dilation 2 on all axes
    cases.emplace_back(TestCase{{datatype, miopenTensorNCDHW, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNCDHW, {4, 4, 3, 3, 3}}, type_y_3d, {{2, 2, 2}, {1, 1, 1}, {2, 2, 2}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {2, 4, 8, 16, 16}}, {datatype, miopenTensorNDHWC, {4, 4, 3, 3, 3}}, type_y_3d, {{2, 2, 2}, {1, 1, 1}, {2, 2, 2}}});
    // Grouped, g=4
    cases.emplace_back(TestCase{{datatype, miopenTensorNCDHW, {2, 8, 8, 16, 16}}, {datatype, miopenTensorNCDHW, {8, 2, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 4}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {2, 8, 8, 16, 16}}, {datatype, miopenTensorNDHWC, {8, 2, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 4}});
    // Batch-dominant
    cases.emplace_back(TestCase{{datatype, miopenTensorNCDHW, {8, 4, 4, 8, 8}}, {datatype, miopenTensorNCDHW, {8, 4, 3, 3, 3}}, type_y_3d, {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {8, 4, 4, 8, 8}}, {datatype, miopenTensorNDHWC, {8, 4, 3, 3, 3}}, type_y_3d, {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}}});
    // Large spatial extent
    cases.emplace_back(TestCase{{datatype, miopenTensorNCDHW, {2, 1, 34, 66, 66}}, {datatype, miopenTensorNCDHW, {1, 1, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}});
    cases.emplace_back(TestCase{{datatype, miopenTensorNDHWC, {2, 1, 34, 66, 66}}, {datatype, miopenTensorNDHWC, {1, 1, 3, 3, 3}}, type_y_3d, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}});
    // clang-format on

    return cases;
}

const auto& GetTestParams()
{
    static const auto params = [] {
        auto p = miopen::unit_tests::UnitTestConvSolverParams(Gpu::All);
        p.UseCpuRef(); // CPU verification
        return p;
    }();
    return params;
}

// Subbatch chunking test case (3D convolution triggering 2-chunk processing)
// MAX_GRID_SIZE = 16M, batch_chunk_size = 16M/k
// n=17, k=1000000: batch_chunk_size=16, n>16 triggers 2-chunk processing
auto GetSubbatchTestCase()
{
    using TestCase = miopen::unit_tests::ConvTestCase;
    return std::vector{
        // clang-format off
        TestCase{{17, 1, 1, 1, 1}, {1000000, 1, 1, 1, 1}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, miopenHalf},
        // clang-format on
    };
}

// Subbatch chunking test case for 2D convolution (triggering 2-chunk processing)
// MAX_GRID_SIZE = 16M, batch_chunk_size = 16M/k
// n=1678, k=10000: batch_chunk_size=1677, n>1677 triggers 2-chunk processing
// Using smaller k (10K) for faster weight allocation while still testing chunking
auto GetSubbatchTestCase2D()
{
    using TestCase = miopen::unit_tests::ConvTestCase;
    return std::vector{
        // clang-format off
        TestCase{{1678, 1, 1, 1}, {10000, 1, 1, 1}, {0, 0}, {1, 1}, {1, 1}, miopenHalf},
        // clang-format on
    };
}

// 3D int8 forward with int8_t output, both NCDHW and NDHWC layouts.
// C<=16 keeps num_add < int8_max=127 so the test data generator does not
// overflow the int8_t accumulator path.
auto GetConvTestCases3dInt8()
{
    using TestCase = miopen::unit_tests::ConvTestCase;
    using TDP      = miopen::unit_tests::TensorDescriptorParams;
    using CDP      = miopen::unit_tests::ConvolutionDescriptorParams;
    return std::vector{
        // clang-format off
        TestCase{{1, 16, 5, 14, 14}, {8, 16, 1, 1, 1}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, miopenInt8, miopenInt8, miopenInt8},
        TestCase{TDP{miopenInt8, miopenTensorNDHWC, {1, 16, 5, 14, 14}},
                 TDP{miopenInt8, miopenTensorNDHWC, {8, 16, 1, 1, 1}},
                 miopenInt8,
                 CDP{{0, 0, 0}, {1, 1, 1}, {1, 1, 1}}},
        // clang-format on
    };
}

} // namespace

using GPU_UnitTestConvSolverDirectNaiveFwd_FP16  = GPU_UnitTestConvSolverFwd_FP16;
using GPU_UnitTestConvSolverDirectNaiveFwd_BFP16 = GPU_UnitTestConvSolverFwd_BFP16;
using GPU_UnitTestConvSolverDirectNaiveFwd_FP32  = GPU_UnitTestConvSolverFwd_FP32;
using GPU_UnitTestConvSolverDirectNaiveFwd_I8    = GPU_UnitTestConvSolverFwd_I8;
using CPU_UnitTestConvSolverDirectNaiveDevApplicabilityFwd_NONE =
    CPU_UnitTestConvSolverDevApplicabilityFwd_NONE;

TEST_P(GPU_UnitTestConvSolverDirectNaiveFwd_I8, ConvDirectNaiveConvFwd)
{
    this->RunTest(miopen::solver::conv::ConvDirectNaiveConvFwd{});
};

TEST_P(GPU_UnitTestConvSolverDirectNaiveFwd_FP16, ConvDirectNaiveConvFwd)
{
    this->RunTest(miopen::solver::conv::ConvDirectNaiveConvFwd{});
};

TEST_P(GPU_UnitTestConvSolverDirectNaiveFwd_BFP16, ConvDirectNaiveConvFwd)
{
    this->RunTest(miopen::solver::conv::ConvDirectNaiveConvFwd{});
};

TEST_P(GPU_UnitTestConvSolverDirectNaiveFwd_FP32, ConvDirectNaiveConvFwd)
{
    this->RunTest(miopen::solver::conv::ConvDirectNaiveConvFwd{});
};

TEST_P(CPU_UnitTestConvSolverDirectNaiveDevApplicabilityFwd_NONE, ConvDirectNaiveConvFwd)
{
    this->RunTest(miopen::solver::conv::ConvDirectNaiveConvFwd{});
};

class GPU_UnitTestConvSolverDirectNaiveFwdSpatialTiling_FP16 : public ::testing::TestWithParam<int>
{
};

// Regression test for #18503: 3D forward conv with grid_size >= 32 and large spatial work per
// thread must enable spatial tiling (g_wk[1] > 1) and clamp gridDim.y to HIP maxGridSize[1].
TEST_P(GPU_UnitTestConvSolverDirectNaiveFwdSpatialTiling_FP16, SpatialTilingForLarge3DProblem)
{
    const miopen::ExecutionContext ctx{&get_handle()};
    const miopen::ConvolutionDescriptor conv_desc{
        3, miopenConvolution, miopenPaddingDefault, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, {0, 0, 0}};

    // Case 1: #18503 reproducer shape (grid_size = 256 >= 32, large per-thread spatial work).
    {
        const miopen::TensorDescriptor x_desc{miopenHalf, {1, 512, 7, 258, 258}};
        const miopen::TensorDescriptor w_desc{miopenHalf, {256, 512, 3, 3, 3}};
        const auto y_desc = conv_desc.GetForwardOutputTensor(x_desc, w_desc);
        const miopen::conv::ProblemDescription problem{
            x_desc, w_desc, y_desc, conv_desc, miopen::conv::Direction::Forward};

        const auto sol = miopen::solver::conv::ConvDirectNaiveConvFwd{}.GetSolution(ctx, problem);
        ASSERT_TRUE(sol.Succeeded());
        ASSERT_EQ(sol.construction_params.size(), 1u);
        EXPECT_GT(sol.construction_params[0].g_wk[1], 1u);
        EXPECT_LE(sol.construction_params[0].g_wk[1], 65535u);
    }

    // Case 2: thread_length > 65535 * 256 must clamp g_wk[1] to MAX_GRID_SIZE_Y (65535).
    {
        const miopen::TensorDescriptor x_desc{miopenHalf, {1, 64, 18, 1026, 1026}};
        const miopen::TensorDescriptor w_desc{miopenHalf, {64, 64, 3, 3, 3}};
        const auto y_desc = conv_desc.GetForwardOutputTensor(x_desc, w_desc);
        const miopen::conv::ProblemDescription problem{
            x_desc, w_desc, y_desc, conv_desc, miopen::conv::Direction::Forward};

        const auto sol = miopen::solver::conv::ConvDirectNaiveConvFwd{}.GetSolution(ctx, problem);
        ASSERT_TRUE(sol.Succeeded());
        ASSERT_EQ(sol.construction_params.size(), 1u);
        EXPECT_EQ(sol.construction_params[0].g_wk[1], 65535u);
    }
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverDirectNaiveFwdSpatialTiling_FP16,
                         ::testing::Values(0));

// Quick tests
INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverDirectNaiveFwd_I8,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases(miopenInt8))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverDirectNaiveFwd_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverDirectNaiveFwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(Quick,
                         GPU_UnitTestConvSolverDirectNaiveFwd_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases(miopenFloat))));

// Device applicability test
INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_UnitTestConvSolverDirectNaiveDevApplicabilityFwd_NONE,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(GetConvTestCases(miopenFloat)[0])));

// Standard tests
INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverDirectNaiveFwd_I8,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenInt8))));

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverDirectNaiveFwd_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenHalf))));

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverDirectNaiveFwd_BFP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenBFloat16))));

INSTANTIATE_TEST_SUITE_P(Standard,
                         GPU_UnitTestConvSolverDirectNaiveFwd_FP32,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCasesFull(miopenFloat))));

// Standard: Subbatch chunking test (tests 2-chunk processing to prevent grid dimension overflow)
INSTANTIATE_TEST_SUITE_P(StandardSubbatch,
                         GPU_UnitTestConvSolverDirectNaiveFwd_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetSubbatchTestCase())));

// Standard: Subbatch chunking test for 2D (tests 2-chunk processing to prevent grid dimension
// overflow)
INSTANTIATE_TEST_SUITE_P(StandardSubbatch2D,
                         GPU_UnitTestConvSolverDirectNaiveFwd_FP16,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetSubbatchTestCase2D())));

// Standard: 3D int8 fwd with int8_t output, NCDHW and NDHWC layouts
INSTANTIATE_TEST_SUITE_P(Standard3dInt8,
                         GPU_UnitTestConvSolverDirectNaiveFwd_I8,
                         testing::Combine(testing::Values(GetTestParams()),
                                          testing::Values(miopenConvolutionAlgoDirect),
                                          testing::ValuesIn(GetConvTestCases3dInt8())));
