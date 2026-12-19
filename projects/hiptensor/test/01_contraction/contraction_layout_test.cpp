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

// Binary (D = alpha * A * B + beta * C), scale (D = alpha * A * B, no C) and trinary
// (E = alpha * A * B * C + beta * D) contractions must read and write every tensor through
// its own modes and strides: permuted mode orders, packed column-major, packed row-major
// and padded layouts, operands in different layouts, and an additive input laid out
// differently from the output. Scale contractions set up their kernel arguments
// separately from binary ones, so they get the same layout cases, minus those about C.
// The YAML-driven contraction tests compare against hipTensor's CPU reference, which
// shares the library's mode normalization and stride handling, so a fault there goes
// unnoticed. The expected values here come from a plain loop over every index.
//
// C may also be in D's buffer (D in E's for a trinary contraction), as long as both store
// every element at the same offset.
//
// Inputs are small integers and alpha/beta are integers, so every product and partial
// sum is exact in f32 and the comparison is bit-exact. Output positions that no index
// maps to (the gaps of a padded layout) must keep their value, a sentinel unless the
// additive input is there.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"
#include "hiptensor_options.hpp"

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::DeviceBuffer;

    enum class Layout
    {
        Col, // packed, first mode fastest
        Row, // packed, last mode fastest
        Pad, // column-major with one unused element after every mode
        Default // strides = nullptr: the library's default packed layout
    };

    enum class Pattern
    {
        Canonical, // A[M,K]  B[N,K]  D[M,N]
        P1, // A, B and D interleave their mode groups
        P2, // A and B interleaved, D canonical
        P3, // A and B canonical, D interleaved
        P4, // B carries its contracted modes in reverse order
        P5, // A interleaved, B and D canonical
    };

    constexpr float sentinel   = -1000.0f;
    constexpr float alphaValue = 2.0f;
    constexpr float betaValue  = -1.0f;

    // Extents differ within each mode group, so no two modes of a group are interchangeable.
    constexpr int32_t mModes[] = {'a', 'b', 'c'};
    constexpr int32_t nModes[] = {'p', 'q', 'r'};
    constexpr int32_t kModes[] = {'x', 'y', 'z'};
    // Output modes carried by the third operand of a trinary contraction.
    constexpr int32_t sModes[] = {'s', 't'};

    int64_t extentOf(int32_t mode)
    {
        switch(mode)
        {
        case 'a':
            return 5;
        case 'b':
            return 3;
        case 'c':
            return 2;
        case 'p':
            return 4;
        case 'q':
            return 6;
        case 'r':
            return 3;
        case 'x':
            return 3;
        case 'y':
            return 4;
        case 'z':
            return 2;
        case 's':
            return 3;
        case 't':
            return 5;
        default:
            return 1;
        }
    }

    char const* toString(Layout layout)
    {
        switch(layout)
        {
        case Layout::Col:
            return "Col";
        case Layout::Row:
            return "Row";
        case Layout::Pad:
            return "Pad";
        case Layout::Default:
            return "Default";
        }
        return "";
    }

    char const* toString(Pattern pattern)
    {
        switch(pattern)
        {
        case Pattern::Canonical:
            return "Canonical";
        case Pattern::P1:
            return "P1";
        case Pattern::P2:
            return "P2";
        case Pattern::P3:
            return "P3";
        case Pattern::P4:
            return "P4";
        case Pattern::P5:
            return "P5";
        }
        return "";
    }

    struct HostTensor
    {
        std::vector<int32_t> modes;
        std::vector<int64_t> extents;
        std::vector<int64_t> strides;
        Layout               layout;
        std::vector<float>   data; // one past the largest offset, gaps included
    };

    std::vector<int64_t> stridesFor(Layout layout, std::vector<int64_t> const& extents)
    {
        std::vector<int64_t> strides(extents.size(), 1);
        bool                 colMajor = layout != Layout::Row;
        if(layout == Layout::Default)
        {
            colMajor = hiptensor::HiptensorOptions::instance()->isColMajorStrides();
        }

        if(colMajor)
        {
            int64_t const pad = layout == Layout::Pad ? 1 : 0;
            for(std::size_t i = 1; i < extents.size(); i++)
            {
                strides[i] = strides[i - 1] * (extents[i - 1] + pad);
            }
        }
        else
        {
            for(std::size_t i = extents.size() - 1; i > 0; i--)
            {
                strides[i - 1] = strides[i] * extents[i];
            }
        }
        return strides;
    }

    HostTensor makeTensor(std::vector<int32_t> const& modes, Layout layout)
    {
        HostTensor t;
        t.modes  = modes;
        t.layout = layout;
        for(auto mode : modes)
        {
            t.extents.push_back(extentOf(mode));
        }
        t.strides = stridesFor(layout, t.extents);

        int64_t span = 1;
        for(std::size_t i = 0; i < modes.size(); i++)
        {
            span += (t.extents[i] - 1) * t.strides[i];
        }
        t.data.assign(static_cast<std::size_t>(span), sentinel);
        return t;
    }

    // Fills every element, gaps included, so a read from a gap changes the result.
    void fillRandomIntegers(HostTensor& t, int lo, int hi, unsigned seed)
    {
        std::mt19937                       gen(seed);
        std::uniform_int_distribution<int> dist(lo, hi);
        for(auto& v : t.data)
        {
            v = static_cast<float>(dist(gen));
        }
    }

    // Advances idx[begin, end) like an odometer. Returns false after the last combination.
    bool nextIndex(std::vector<int64_t>&       idx,
                   std::vector<int64_t> const& extents,
                   std::size_t                 begin,
                   std::size_t                 end)
    {
        for(std::size_t i = begin; i < end; i++)
        {
            if(++idx[i] < extents[i])
            {
                return true;
            }
            idx[i] = 0;
        }
        return false;
    }

    // out = alpha * sum(product of factors) + beta * addend, summed over every mode the
    // factors carry and the output does not; without an addend (nullptr), out = alpha * sum.
    // Each offset is sum(index * stride) over the tensor's own modes.
    std::vector<float> reference(std::vector<HostTensor const*> const& factors,
                                 HostTensor const*                     addend,
                                 HostTensor const&                     out)
    {
        std::vector<int32_t> all = out.modes;
        for(auto const* f : factors)
        {
            for(auto mode : f->modes)
            {
                if(std::find(all.cbegin(), all.cend(), mode) == all.cend())
                {
                    all.push_back(mode);
                }
            }
        }
        auto const nOut = out.modes.size();

        std::vector<int64_t> extents;
        for(auto mode : all)
        {
            extents.push_back(extentOf(mode));
        }

        // Stride of each mode of `all` in one tensor, 0 where the tensor lacks the mode.
        auto strideTable = [&all](HostTensor const& t) {
            std::vector<int64_t> s(all.size(), 0);
            for(std::size_t g = 0; g < all.size(); g++)
            {
                for(std::size_t i = 0; i < t.modes.size(); i++)
                {
                    if(t.modes[i] == all[g])
                    {
                        s[g] = t.strides[i];
                    }
                }
            }
            return s;
        };
        std::vector<std::vector<int64_t>> factorStrides;
        for(auto const* f : factors)
        {
            factorStrides.push_back(strideTable(*f));
        }
        auto const addendStrides = addend ? strideTable(*addend) : std::vector<int64_t>{};
        auto const outStrides    = strideTable(out);

        auto offset = [](std::vector<int64_t> const& idx, std::vector<int64_t> const& s) {
            int64_t off = 0;
            for(std::size_t g = 0; g < idx.size(); g++)
            {
                off += idx[g] * s[g];
            }
            return static_cast<std::size_t>(off);
        };

        std::vector<float>   expected = out.data; // the gaps keep their values
        std::vector<int64_t> idx(all.size(), 0);
        do
        {
            double acc = 0.0;
            do
            {
                double product = 1.0;
                for(std::size_t f = 0; f < factors.size(); f++)
                {
                    product *= static_cast<double>(factors[f]->data[offset(idx, factorStrides[f])]);
                }
                acc += product;
            } while(nextIndex(idx, extents, nOut, all.size()));

            double const addendTerm
                = addend ? betaValue * static_cast<double>(addend->data[offset(idx, addendStrides)])
                         : 0.0;
            expected[offset(idx, outStrides)] = static_cast<float>(alphaValue * acc + addendTerm);
        } while(nextIndex(idx, extents, 0, nOut));

        return expected;
    }

    hiptensorTensorDescriptor_t descriptor(ApiObjects& api, HostTensor const& t)
    {
        return api.tensor(t.extents,
                          t.layout == Layout::Default ? std::vector<int64_t>{} : t.strides,
                          HIPTENSOR_R_32F);
    }

    // Bit-exact comparison of the whole output footprint, gaps included.
    void expectMatches(std::vector<float> const& result,
                       std::vector<float> const& expected,
                       std::string const&        name)
    {
        ASSERT_EQ(result.size(), expected.size());
        std::size_t        mismatches = 0;
        std::ostringstream firstMismatches;
        for(std::size_t i = 0; i < result.size(); i++)
        {
            if(result[i] != expected[i])
            {
                if(mismatches < 4)
                {
                    firstMismatches << " [offset " << i << ": got " << result[i] << ", expected "
                                    << expected[i] << "]";
                }
                mismatches++;
            }
        }
        EXPECT_EQ(mismatches, 0u) << name << ":" << firstMismatches.str();
    }

    // Creates the plan with HIPTENSOR_ALGO_DEFAULT, which runs every candidate kernel on
    // scratch buffers, and allocates the workspace it needs.
    void planAndWorkspace(ApiObjects&                             api,
                          hiptensorOperationDescriptor_t          op,
                          hiptensorPlan_t&                        plan,
                          uint64_t&                               workspaceSize,
                          std::unique_ptr<DeviceBuffer<uint8_t>>& workspace)
    {
        ASSERT_EQ(api.estimate(op, workspaceSize), HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(api.plan(op, plan, workspaceSize), HIPTENSOR_STATUS_SUCCESS);
        if(workspaceSize > 0)
        {
            workspace = std::make_unique<DeviceBuffer<uint8_t>>(
                std::vector<uint8_t>(static_cast<std::size_t>(workspaceSize), 0));
        }
    }

    // A device without contraction kernels for the compute type returns ARCH_MISMATCH; any other
    // status, NOT_SUPPORTED included, means the library refused a contraction it must accept, and
    // fails the test. Deliberately avoids printing the status name: CTest treats any output
    // containing the name of HIPTENSOR_STATUS_ARCH_MISMATCH as a skip of the whole binary.
    bool isSkipStatus(hiptensorStatus_t status)
    {
        return status == HIPTENSOR_STATUS_ARCH_MISMATCH;
    }

    // ---- Binary contraction ---------------------------------------------------------------

    struct LayoutCase
    {
        Pattern pattern;
        int     rank; // modes per group: |M| = |N| = |K| = rank
        Layout  layoutA;
        Layout  layoutB;
        Layout  layoutC;
        Layout  layoutD;
        bool    reverseModesC; // C carries D's modes in reverse order
        // Scale contraction D = alpha * A * B: no C is passed, so layoutC and
        // reverseModesC are unused.
        bool scale = false;
    };

    std::string caseName(LayoutCase const& c)
    {
        auto const partC = c.scale ? std::string()
                                   : std::string("_C") + toString(c.layoutC)
                                         + (c.reverseModesC ? "Reversed" : "");
        return std::string(toString(c.pattern)) + "_Rank" + std::to_string(c.rank) + "_A"
               + toString(c.layoutA) + "_B" + toString(c.layoutB) + partC + "_D"
               + toString(c.layoutD);
    }

    struct PatternModes
    {
        std::vector<int32_t> a;
        std::vector<int32_t> b;
        std::vector<int32_t> d;
    };

    PatternModes patternModes(Pattern pattern, int rank)
    {
        std::vector<int32_t> m(mModes, mModes + rank);
        std::vector<int32_t> n(nModes, nModes + rank);
        std::vector<int32_t> k(kModes, kModes + rank);

        auto concat = [](std::vector<int32_t> x, std::vector<int32_t> const& y) {
            x.insert(x.end(), y.cbegin(), y.cend());
            return x;
        };
        auto interleave = [](std::vector<int32_t> const& x, std::vector<int32_t> const& y) {
            std::vector<int32_t> r;
            for(std::size_t i = 0; i < x.size(); i++)
            {
                r.push_back(x[i]);
                r.push_back(y[i]);
            }
            return r;
        };
        std::vector<int32_t> kReversed(k.crbegin(), k.crend());

        switch(pattern)
        {
        case Pattern::P1:
            return {interleave(m, k), interleave(n, k), interleave(m, n)};
        case Pattern::P2:
            return {interleave(m, k), interleave(n, k), concat(m, n)};
        case Pattern::P3:
            return {concat(m, k), concat(n, k), interleave(m, n)};
        case Pattern::P4:
            return {concat(m, k), concat(n, kReversed), concat(m, n)};
        case Pattern::P5:
            return {interleave(m, k), concat(n, k), concat(m, n)};
        case Pattern::Canonical:
        default:
            return {concat(m, k), concat(n, k), concat(m, n)};
        }
    }

    std::vector<LayoutCase> layoutCases()
    {
        auto const col = Layout::Col;
        auto const row = Layout::Row;
        auto const pad = Layout::Pad;
        auto const def = Layout::Default;

        std::vector<LayoutCase> cases = {
            // Every tensor in the same layout.
            {Pattern::Canonical, 2, col, col, col, col, false},
            {Pattern::Canonical, 2, row, row, row, row, false},
            {Pattern::Canonical, 2, pad, pad, pad, pad, false},
            {Pattern::Canonical, 2, def, def, def, def, false},
            {Pattern::P1, 2, col, col, col, col, false},
            {Pattern::P1, 2, row, row, row, row, false},
            {Pattern::P1, 3, col, col, col, col, false},
            {Pattern::P2, 2, col, col, col, col, false},
            {Pattern::P3, 2, col, col, col, col, false},
            {Pattern::P4, 2, col, col, col, col, false},
            {Pattern::P5, 2, col, col, col, col, false},
        };

        for(auto pattern : {Pattern::Canonical, Pattern::P1})
        {
            // Operands in different layouts.
            cases.push_back({pattern, 2, col, row, col, col, false});
            cases.push_back({pattern, 2, pad, col, col, col, false});
            cases.push_back({pattern, 2, col, col, row, row, false});

            // C laid out differently from D.
            cases.push_back({pattern, 2, col, col, row, col, false});
            cases.push_back({pattern, 2, col, col, col, row, false});
            cases.push_back({pattern, 2, col, col, pad, col, false});
            cases.push_back({pattern, 2, col, col, col, col, true});
        }
        return cases;
    }

    // The binary cases above without C, minus those about C's own layout and modes.
    std::vector<LayoutCase> scaleLayoutCases()
    {
        auto const col = Layout::Col;
        auto const row = Layout::Row;
        auto const pad = Layout::Pad;
        auto const def = Layout::Default;

        // layoutC and reverseModesC are unused by scale cases.
        auto scale = [col](Pattern pattern, int rank, Layout a, Layout b, Layout d) {
            return LayoutCase{pattern, rank, a, b, col, d, false, true};
        };

        std::vector<LayoutCase> cases = {
            // Every tensor in the same layout.
            scale(Pattern::Canonical, 2, col, col, col),
            scale(Pattern::Canonical, 2, row, row, row),
            scale(Pattern::Canonical, 2, pad, pad, pad),
            scale(Pattern::Canonical, 2, def, def, def),
            scale(Pattern::P1, 2, col, col, col),
            scale(Pattern::P1, 2, row, row, row),
            scale(Pattern::P1, 3, col, col, col),
            scale(Pattern::P2, 2, col, col, col),
            scale(Pattern::P3, 2, col, col, col),
            scale(Pattern::P4, 2, col, col, col),
            scale(Pattern::P5, 2, col, col, col),
        };

        for(auto pattern : {Pattern::Canonical, Pattern::P1})
        {
            // Operands in different layouts.
            cases.push_back(scale(pattern, 2, col, row, col));
            cases.push_back(scale(pattern, 2, pad, col, col));
            cases.push_back(scale(pattern, 2, col, col, row));
        }
        return cases;
    }

    // Where the additive input is: C of a binary contraction, D of a trinary one.
    enum class AddendBuffer
    {
        Own,
        SharedWithOutput
    };

    // Contracts A and B, and C unless it is null, into D and compares D with the reference. A
    // call that must be refused has to leave D as it was. AddendBuffer::SharedWithOutput passes
    // D's pointer as C, so d.data has to hold C's elements.
    void contractAndCheck(HostTensor const&  a,
                          HostTensor const&  b,
                          HostTensor const*  c,
                          HostTensor const&  d,
                          std::string const& name,
                          AddendBuffer       bufferC        = AddendBuffer::Own,
                          hiptensorStatus_t  expectedStatus = HIPTENSOR_STATUS_SUCCESS)
    {
        auto const expected
            = expectedStatus == HIPTENSOR_STATUS_SUCCESS ? reference({&a, &b}, c, d) : d.data;

        ApiObjects                  api;
        auto const                  descD = descriptor(api, d);
        hiptensorTensorDescriptor_t descC = nullptr;
        if(c != nullptr)
        {
            descC = c == &d ? descD : descriptor(api, *c);
        }

        // A scale contraction gets no C: null descriptor, modes and beta.
        hiptensorOperationDescriptor_t op     = nullptr;
        auto                           status = hiptensorCreateContraction(api.handle,
                                                 &op,
                                                 descriptor(api, a),
                                                 a.modes.data(),
                                                 HIPTENSOR_OP_IDENTITY,
                                                 descriptor(api, b),
                                                 b.modes.data(),
                                                 HIPTENSOR_OP_IDENTITY,
                                                 descC,
                                                 c != nullptr ? c->modes.data() : nullptr,
                                                 HIPTENSOR_OP_IDENTITY,
                                                 descD,
                                                 d.modes.data(),
                                                 HIPTENSOR_COMPUTE_DESC_32F);
        api.keep(op);
        if(isSkipStatus(status))
        {
            GTEST_SKIP() << "This contraction is not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        hiptensorPlan_t                        plan          = nullptr;
        uint64_t                               workspaceSize = 0;
        std::unique_ptr<DeviceBuffer<uint8_t>> workspace;
        ASSERT_NO_FATAL_FAILURE(planAndWorkspace(api, op, plan, workspaceSize, workspace));

        DeviceBuffer<float>                  devA(a.data), devB(b.data), devD(d.data);
        std::unique_ptr<DeviceBuffer<float>> ownC;
        float const*                         ptrC = nullptr;
        if(bufferC == AddendBuffer::SharedWithOutput)
        {
            ptrC = devD.ptr;
        }
        else if(c != nullptr)
        {
            ownC = std::make_unique<DeviceBuffer<float>>(c->data);
            ptrC = ownC->ptr;
        }
        ASSERT_EQ(hiptensorContract(api.handle,
                                    plan,
                                    &alphaValue,
                                    devA.ptr,
                                    devB.ptr,
                                    c != nullptr ? &betaValue : nullptr,
                                    ptrC,
                                    devD.ptr,
                                    workspace ? workspace->ptr : nullptr,
                                    workspaceSize,
                                    nullptr),
                  expectedStatus);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        expectMatches(devD.read(), expected, name);
    }

    void runAndCheck(LayoutCase const& tc)
    {
        auto const modes = patternModes(tc.pattern, tc.rank);
        auto const modesC
            = tc.reverseModesC ? std::vector<int32_t>(modes.d.crbegin(), modes.d.crend()) : modes.d;

        auto a = makeTensor(modes.a, tc.layoutA);
        auto b = makeTensor(modes.b, tc.layoutB);
        auto c = makeTensor(modesC, tc.layoutC);
        auto d = makeTensor(modes.d, tc.layoutD);
        fillRandomIntegers(a, -3, 3, 1u);
        fillRandomIntegers(b, -3, 3, 2u);
        fillRandomIntegers(c, -4, 4, 3u);

        contractAndCheck(a, b, tc.scale ? nullptr : &c, d, caseName(tc));
    }

    // ---- C in D's buffer ------------------------------------------------------------------

    // The check is in the Composable Kernel backend, so these tests pin that backend.
    class SharedBufferContractionTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            fillRandomIntegers(mA, -3, 3, 1u);
            fillRandomIntegers(mB, -3, 3, 2u);
        }

        // D = alpha * A * B + beta * C with C in D's buffer.
        void contractInPlace(HostTensor        c,
                             HostTensor        d,
                             hiptensorStatus_t expectedStatus = HIPTENSOR_STATUS_SUCCESS)
        {
            fillRandomIntegers(c, -4, 4, 3u);
            d.data = c.data;
            contractAndCheck(
                mA, mB, &c, d, "C in D's buffer", AddendBuffer::SharedWithOutput, expectedStatus);
        }

        hiptensor_test::ScopedBackend mBackend{"ck"};

        HostTensor mA = makeTensor({'a', 'b', 'x', 'y'}, Layout::Col);
        HostTensor mB = makeTensor({'p', 'q', 'x', 'y'}, Layout::Col);
    };

    // ---- Trinary contraction --------------------------------------------------------------

    // E = alpha * A * B * C + beta * D, run as T = A * B, then E = alpha * T * C + beta * D.
    // M and S are output modes; K is contracted by the first step and N by the second.
    struct TrinaryCase
    {
        bool   interleaved; // A and E interleave their mode groups
        Layout layoutInputs; // A, B and C
        Layout layoutD;
        Layout layoutE;
    };

    std::string caseName(TrinaryCase const& c)
    {
        return std::string(c.interleaved ? "Interleaved" : "Canonical") + "_ABC"
               + toString(c.layoutInputs) + "_D" + toString(c.layoutD) + "_E" + toString(c.layoutE);
    }

    std::vector<TrinaryCase> trinaryCases()
    {
        auto const col = Layout::Col;
        auto const row = Layout::Row;
        return {
            {false, col, col, col},
            {true, col, col, col},
            {false, col, row, col},
            {true, col, row, col},
        };
    }

    // The trinary contractAndCheck: A, B and C, and D unless it is null, into E.
    // AddendBuffer::SharedWithOutput passes E's pointer as D, so e.data has to hold D's elements.
    void contractAndCheck(HostTensor const&  a,
                          HostTensor const&  b,
                          HostTensor const&  c,
                          HostTensor const*  d,
                          HostTensor const&  e,
                          std::string const& name,
                          AddendBuffer       bufferD        = AddendBuffer::Own,
                          hiptensorStatus_t  expectedStatus = HIPTENSOR_STATUS_SUCCESS)
    {
        auto const expected
            = expectedStatus == HIPTENSOR_STATUS_SUCCESS ? reference({&a, &b, &c}, d, e) : e.data;

        ApiObjects                  api;
        auto const                  descE = descriptor(api, e);
        hiptensorTensorDescriptor_t descD = nullptr;
        if(d != nullptr)
        {
            descD = d == &e ? descE : descriptor(api, *d);
        }

        hiptensorOperationDescriptor_t op     = nullptr;
        auto                           status = hiptensorCreateContractionTrinary(api.handle,
                                                        &op,
                                                        descriptor(api, a),
                                                        a.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descriptor(api, b),
                                                        b.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descriptor(api, c),
                                                        c.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descD,
                                                        d != nullptr ? d->modes.data() : nullptr,
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descE,
                                                        e.modes.data(),
                                                        HIPTENSOR_COMPUTE_DESC_32F);
        api.keep(op);
        if(isSkipStatus(status))
        {
            GTEST_SKIP() << "This contraction is not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        hiptensorPlan_t                        plan          = nullptr;
        uint64_t                               workspaceSize = 0;
        std::unique_ptr<DeviceBuffer<uint8_t>> workspace;
        ASSERT_NO_FATAL_FAILURE(planAndWorkspace(api, op, plan, workspaceSize, workspace));
        ASSERT_TRUE(workspace != nullptr); // holds the intermediate T

        DeviceBuffer<float>                  devA(a.data), devB(b.data), devC(c.data), devE(e.data);
        std::unique_ptr<DeviceBuffer<float>> ownD;
        float const*                         ptrD = nullptr;
        if(bufferD == AddendBuffer::SharedWithOutput)
        {
            ptrD = devE.ptr;
        }
        else if(d != nullptr)
        {
            ownD = std::make_unique<DeviceBuffer<float>>(d->data);
            ptrD = ownD->ptr;
        }
        ASSERT_EQ(hiptensorContractTrinary(api.handle,
                                           plan,
                                           &alphaValue,
                                           devA.ptr,
                                           devB.ptr,
                                           devC.ptr,
                                           d != nullptr ? &betaValue : nullptr,
                                           ptrD,
                                           devE.ptr,
                                           workspace->ptr,
                                           workspaceSize,
                                           nullptr),
                  expectedStatus);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        expectMatches(devE.read(), expected, name);
    }

    void runAndCheck(TrinaryCase const& tc)
    {
        auto const m = mModes;
        auto const k = kModes;
        auto const n = nModes;
        auto const s = sModes;

        // Canonical:   A[M,K]          B[N,K]  C[S,N]  E[M,S]
        // Interleaved: A[m0,k0,m1,k1]  B[K,N]  C[N,S]  E[m0,s0,m1,s1]
        std::vector<int32_t> modesA, modesB, modesC, modesE;
        if(tc.interleaved)
        {
            modesA = {m[0], k[0], m[1], k[1]};
            modesB = {k[0], k[1], n[0], n[1]};
            modesC = {n[0], n[1], s[0], s[1]};
            modesE = {m[0], s[0], m[1], s[1]};
        }
        else
        {
            modesA = {m[0], m[1], k[0], k[1]};
            modesB = {n[0], n[1], k[0], k[1]};
            modesC = {s[0], s[1], n[0], n[1]};
            modesE = {m[0], m[1], s[0], s[1]};
        }

        auto a = makeTensor(modesA, tc.layoutInputs);
        auto b = makeTensor(modesB, tc.layoutInputs);
        auto c = makeTensor(modesC, tc.layoutInputs);
        auto d = makeTensor(modesE, tc.layoutD);
        auto e = makeTensor(modesE, tc.layoutE);
        fillRandomIntegers(a, -3, 3, 4u);
        fillRandomIntegers(b, -3, 3, 5u);
        fillRandomIntegers(c, -3, 3, 6u);
        fillRandomIntegers(d, -4, 4, 7u);

        contractAndCheck(a, b, c, &d, e, caseName(tc));
    }

    // ---- D in E's buffer ------------------------------------------------------------------

    class TrinarySharedBufferContractionTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            fillRandomIntegers(mA, -3, 3, 4u);
            fillRandomIntegers(mB, -3, 3, 5u);
            fillRandomIntegers(mC, -3, 3, 6u);
        }

        // E = alpha * A * B * C + beta * D with D in E's buffer.
        void contractInPlace(HostTensor        d,
                             HostTensor        e,
                             hiptensorStatus_t expectedStatus = HIPTENSOR_STATUS_SUCCESS)
        {
            fillRandomIntegers(d, -4, 4, 7u);
            e.data = d.data;
            contractAndCheck(mA,
                             mB,
                             mC,
                             &d,
                             e,
                             "D in E's buffer",
                             AddendBuffer::SharedWithOutput,
                             expectedStatus);
        }

        hiptensor_test::ScopedBackend mBackend{"ck"};

        HostTensor mA = makeTensor({'a', 'b', 'x', 'y'}, Layout::Col);
        HostTensor mB = makeTensor({'p', 'q', 'x', 'y'}, Layout::Col);
        HostTensor mC = makeTensor({'s', 't', 'p', 'q'}, Layout::Col);
    };

    class ContractionLayoutTest : public ::testing::TestWithParam<LayoutCase>
    {
    };

    class TrinaryContractionLayoutTest : public ::testing::TestWithParam<TrinaryCase>
    {
    };
} // namespace

TEST_P(ContractionLayoutTest, MatchesIndependentReference)
{
    runAndCheck(GetParam());
}

INSTANTIATE_TEST_SUITE_P(ContractionLayout,
                         ContractionLayoutTest,
                         ::testing::ValuesIn(layoutCases()),
                         [](::testing::TestParamInfo<LayoutCase> const& info) {
                             return caseName(info.param);
                         });

INSTANTIATE_TEST_SUITE_P(ScaleContractionLayout,
                         ContractionLayoutTest,
                         ::testing::ValuesIn(scaleLayoutCases()),
                         [](::testing::TestParamInfo<LayoutCase> const& info) {
                             return caseName(info.param);
                         });

// The kernel would read elements of C that it has already overwritten with D.
TEST_F(SharedBufferContractionTest, DifferentStridesAreRefused)
{
    contractInPlace(makeTensor({'a', 'b', 'p', 'q'}, Layout::Row),
                    makeTensor({'a', 'b', 'p', 'q'}, Layout::Col),
                    HIPTENSOR_STATUS_NOT_SUPPORTED);
}

// C and D are one tensor, with one descriptor.
TEST_F(SharedBufferContractionTest, SameDescriptor)
{
    auto d = makeTensor({'a', 'b', 'p', 'q'}, Layout::Col);
    fillRandomIntegers(d, -4, 4, 3u);
    contractAndCheck(mA, mB, &d, d, "D as C", AddendBuffer::SharedWithOutput);
}

TEST_F(SharedBufferContractionTest, SamePaddedStrides)
{
    contractInPlace(makeTensor({'a', 'b', 'p', 'q'}, Layout::Pad),
                    makeTensor({'a', 'b', 'p', 'q'}, Layout::Pad));
}

// Row-major over the reversed modes gives each mode the stride it has in D.
TEST_F(SharedBufferContractionTest, SameStridesInAnotherModeOrder)
{
    contractInPlace(makeTensor({'q', 'p', 'b', 'a'}, Layout::Row),
                    makeTensor({'a', 'b', 'p', 'q'}, Layout::Col));
}

// The stride of a mode of extent 1 moves no element: u has stride 1 in C and 120 in D.
TEST_F(SharedBufferContractionTest, StrideOfUnitModeMayDiffer)
{
    mA = makeTensor({'a', 'u', 'x', 'y'}, Layout::Col);
    fillRandomIntegers(mA, -3, 3, 1u);
    contractInPlace(makeTensor({'u', 'a', 'p', 'q'}, Layout::Col),
                    makeTensor({'a', 'p', 'q', 'u'}, Layout::Col));
}

// A plan without C ignores the pointer, so it has no strides of C to compare.
TEST_F(SharedBufferContractionTest, PlanWithoutCIgnoresPointer)
{
    auto const d = makeTensor({'a', 'b', 'p', 'q'}, Layout::Col);
    contractAndCheck(mA, mB, nullptr, d, "No C", AddendBuffer::SharedWithOutput);
}

TEST_P(TrinaryContractionLayoutTest, MatchesIndependentReference)
{
    runAndCheck(GetParam());
}

INSTANTIATE_TEST_SUITE_P(TrinaryContractionLayout,
                         TrinaryContractionLayoutTest,
                         ::testing::ValuesIn(trinaryCases()),
                         [](::testing::TestParamInfo<TrinaryCase> const& info) {
                             return caseName(info.param);
                         });

// The second step would read elements of D that it has already overwritten with E.
TEST_F(TrinarySharedBufferContractionTest, DifferentStridesAreRefused)
{
    contractInPlace(makeTensor({'a', 'b', 's', 't'}, Layout::Row),
                    makeTensor({'a', 'b', 's', 't'}, Layout::Col),
                    HIPTENSOR_STATUS_NOT_SUPPORTED);
}

// D and E are one tensor, with one descriptor.
TEST_F(TrinarySharedBufferContractionTest, SameDescriptor)
{
    auto e = makeTensor({'a', 'b', 's', 't'}, Layout::Col);
    fillRandomIntegers(e, -4, 4, 7u);
    contractAndCheck(mA, mB, mC, &e, e, "E as D", AddendBuffer::SharedWithOutput);
}

// Row-major over the reversed modes gives each mode the stride it has in E.
TEST_F(TrinarySharedBufferContractionTest, SameStridesInAnotherModeOrder)
{
    contractInPlace(makeTensor({'t', 's', 'b', 'a'}, Layout::Row),
                    makeTensor({'a', 'b', 's', 't'}, Layout::Col));
}

// A plan without D ignores the pointer, so it has no strides of D to compare.
TEST_F(TrinarySharedBufferContractionTest, PlanWithoutDIgnoresPointer)
{
    auto const e = makeTensor({'a', 'b', 's', 't'}, Layout::Col);
    contractAndCheck(mA, mB, mC, nullptr, e, "No D", AddendBuffer::SharedWithOutput);
}
