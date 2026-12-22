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
    // scratch buffers, and allocates the workspace it needs. With declineIsSkip the test asks one
    // backend alone (HIPTENSOR_BACKEND_FALLBACK=0): a backend that is not built into the library,
    // or does not serve the contraction on this device, skips the test.
    void planAndWorkspace(ApiObjects&                             api,
                          hiptensorOperationDescriptor_t          op,
                          hiptensorPlan_t&                        plan,
                          uint64_t&                               workspaceSize,
                          std::unique_ptr<DeviceBuffer<uint8_t>>& workspace,
                          bool                                    declineIsSkip)
    {
        auto status = api.estimate(op, workspaceSize);
        if(status == HIPTENSOR_STATUS_SUCCESS)
        {
            status = api.plan(op, plan, workspaceSize);
        }
        if(declineIsSkip
           && (status == HIPTENSOR_STATUS_NOT_SUPPORTED
               || status == HIPTENSOR_STATUS_ARCH_MISMATCH))
        {
            GTEST_SKIP() << "The selected backend does not serve this contraction on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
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

    // The few things in which one run differs from another, so that a test names only those.
    struct RunOptions
    {
        AddendBuffer      addendBuffer   = AddendBuffer::Own;
        hiptensorStatus_t expectedStatus = HIPTENSOR_STATUS_SUCCESS;
        float             beta           = betaValue;
        bool              declineIsSkip  = false; // see planAndWorkspace
    };

    // One body for the binary and the trinary contraction, so that every test checks both in the
    // same way. Runs out = alpha * product(factors) + beta * addend and compares it with the
    // reference. Two factors run hiptensorContract (A, B, C, D), three run
    // hiptensorContractTrinary (A, B, C, D, E). A null addend gives a plan without one: null
    // descriptor, modes and beta. A call that must be refused has to leave the output as it was.
    // AddendBuffer::SharedWithOutput passes the output's pointer as the addend, so out.data has
    // to hold the addend's elements.
    void contractAndCheck(std::vector<HostTensor const*> const& factors,
                          HostTensor const*                     addend,
                          HostTensor const&                     out,
                          std::string const&                    name,
                          RunOptions const&                     options = {})
    {
        bool const trinary = factors.size() == 3;

        // The reference adds betaValue * addend; with a zero beta the result has no addend.
        auto const expected = options.expectedStatus == HIPTENSOR_STATUS_SUCCESS
                                  ? reference(factors, options.beta != 0.0f ? addend : nullptr, out)
                                  : out.data;

        ApiObjects                               api;
        auto const                               descOut = descriptor(api, out);
        std::vector<hiptensorTensorDescriptor_t> desc;
        for(auto const* factor : factors)
        {
            desc.push_back(descriptor(api, *factor));
        }
        hiptensorTensorDescriptor_t descAddend  = nullptr;
        int32_t const*              modesAddend = nullptr;
        if(addend != nullptr)
        {
            descAddend  = addend == &out ? descOut : descriptor(api, *addend);
            modesAddend = addend->modes.data();
        }

        hiptensorOperationDescriptor_t op = nullptr;
        auto status                       = trinary ? hiptensorCreateContractionTrinary(api.handle,
                                                                  &op,
                                                                  desc[0],
                                                                  factors[0]->modes.data(),
                                                                  HIPTENSOR_OP_IDENTITY,
                                                                  desc[1],
                                                                  factors[1]->modes.data(),
                                                                  HIPTENSOR_OP_IDENTITY,
                                                                  desc[2],
                                                                  factors[2]->modes.data(),
                                                                  HIPTENSOR_OP_IDENTITY,
                                                                  descAddend,
                                                                  modesAddend,
                                                                  HIPTENSOR_OP_IDENTITY,
                                                                  descOut,
                                                                  out.modes.data(),
                                                                  HIPTENSOR_COMPUTE_DESC_32F)
                                                    : hiptensorCreateContraction(api.handle,
                                                           &op,
                                                           desc[0],
                                                           factors[0]->modes.data(),
                                                           HIPTENSOR_OP_IDENTITY,
                                                           desc[1],
                                                           factors[1]->modes.data(),
                                                           HIPTENSOR_OP_IDENTITY,
                                                           descAddend,
                                                           modesAddend,
                                                           HIPTENSOR_OP_IDENTITY,
                                                           descOut,
                                                           out.modes.data(),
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
        ASSERT_NO_FATAL_FAILURE(
            planAndWorkspace(api, op, plan, workspaceSize, workspace, options.declineIsSkip));
        if(::testing::Test::IsSkipped())
        {
            return;
        }
        ASSERT_TRUE(!trinary || workspace != nullptr); // holds the intermediate T

        std::vector<std::unique_ptr<DeviceBuffer<float>>> dev;
        for(auto const* factor : factors)
        {
            dev.push_back(std::make_unique<DeviceBuffer<float>>(factor->data));
        }
        DeviceBuffer<float>                  devOut(out.data);
        std::unique_ptr<DeviceBuffer<float>> ownAddend;
        float const*                         ptrAddend = nullptr;
        if(options.addendBuffer == AddendBuffer::SharedWithOutput)
        {
            ptrAddend = devOut.ptr;
        }
        else if(addend != nullptr)
        {
            ownAddend = std::make_unique<DeviceBuffer<float>>(addend->data);
            ptrAddend = ownAddend->ptr;
        }

        float const* const beta         = addend != nullptr ? &options.beta : nullptr;
        void* const        workspacePtr = workspace ? workspace->ptr : nullptr;
        status                          = trinary ? hiptensorContractTrinary(api.handle,
                                                    plan,
                                                    &alphaValue,
                                                    dev[0]->ptr,
                                                    dev[1]->ptr,
                                                    dev[2]->ptr,
                                                    beta,
                                                    ptrAddend,
                                                    devOut.ptr,
                                                    workspacePtr,
                                                    workspaceSize,
                                                    nullptr)
                                                  : hiptensorContract(api.handle,
                                             plan,
                                             &alphaValue,
                                             dev[0]->ptr,
                                             dev[1]->ptr,
                                             beta,
                                             ptrAddend,
                                             devOut.ptr,
                                             workspacePtr,
                                             workspaceSize,
                                             nullptr);
        ASSERT_EQ(status, options.expectedStatus);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        expectMatches(devOut.read(), expected, name);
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

        contractAndCheck({&a, &b}, tc.scale ? nullptr : &c, d, caseName(tc));
    }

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

        contractAndCheck({&a, &b, &c}, &d, e, caseName(tc));
    }

    // ---- The additive input in the output's buffer ----------------------------------------

    // Names one run of a shared-buffer test, so that each test runs for both contractions on both
    // backends: C in D's buffer for a binary contraction, D in E's for a trinary one.
    struct SharedBufferCase
    {
        bool        trinary;
        char const* backend; // "ck" or "rocke"
    };

    std::string caseName(SharedBufferCase const& sc)
    {
        return std::string(sc.trinary ? "Trinary_" : "Binary_") + sc.backend;
    }

    // Shows that the check holds on every backend: it is above them, so each test runs on each
    // of them. Only the named backend is asked: one that does not serve the contraction skips
    // the test (declineIsSkip) instead of passing it on to the other backend, which would test
    // that other backend twice.
    class SharedBufferContractionTest : public ::testing::TestWithParam<SharedBufferCase>
    {
    protected:
        void SetUp() override
        {
            fillRandomIntegers(mA, -3, 3, 1u);
            fillRandomIntegers(mB, -3, 3, 2u);
            fillRandomIntegers(mC, -3, 3, 6u);
        }

        // A and B contract x and y. A trinary contraction also contracts p and q, with C.
        std::vector<int32_t> outModes() const
        {
            return GetParam().trinary ? std::vector<int32_t>{'a', 'b', 's', 't'}
                                      : std::vector<int32_t>{'a', 'b', 'p', 'q'};
        }

        HostTensor makeOut(Layout layout) const
        {
            return makeTensor(outModes(), layout);
        }

        // out = alpha * A * B (* C) + beta * addend; a null addend gives a plan without one.
        void contract(HostTensor const* addend, HostTensor const& out, RunOptions options)
        {
            options.declineIsSkip = true;
            std::vector<HostTensor const*> factors{&mA, &mB};
            if(GetParam().trinary)
            {
                factors.push_back(&mC);
            }
            contractAndCheck(factors, addend, out, caseName(GetParam()), options);
        }

        // The same with the addend in the output's buffer.
        void contractInPlace(HostTensor        addend,
                             HostTensor        out,
                             hiptensorStatus_t expectedStatus = HIPTENSOR_STATUS_SUCCESS,
                             float             beta           = betaValue)
        {
            fillRandomIntegers(addend, -4, 4, 3u);
            out.data = addend.data;
            contract(&addend,
                     out,
                     {.addendBuffer   = AddendBuffer::SharedWithOutput,
                      .expectedStatus = expectedStatus,
                      .beta           = beta});
        }

        hiptensor_test::ScopedBackend             mBackend{GetParam().backend};
        hiptensor_test::ScopedEnvironmentVariable mFallback{"HIPTENSOR_BACKEND_FALLBACK", "0"};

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

// The kernel would read elements of the addend that it has already overwritten with the output.
TEST_P(SharedBufferContractionTest, DifferentStridesAreRefused)
{
    contractInPlace(makeOut(Layout::Row), makeOut(Layout::Col), HIPTENSOR_STATUS_NOT_SUPPORTED);
}

// The addend and the output are one tensor, with one descriptor.
TEST_P(SharedBufferContractionTest, SameDescriptor)
{
    auto out = makeOut(Layout::Col);
    fillRandomIntegers(out, -4, 4, 3u);
    contract(&out, out, {.addendBuffer = AddendBuffer::SharedWithOutput});
}

TEST_P(SharedBufferContractionTest, SamePaddedStrides)
{
    contractInPlace(makeOut(Layout::Pad), makeOut(Layout::Pad));
}

// Row-major over the reversed modes gives each mode the stride it has in the output.
TEST_P(SharedBufferContractionTest, SameStridesInAnotherModeOrder)
{
    auto const modes = outModes();
    contractInPlace(makeTensor({modes.crbegin(), modes.crend()}, Layout::Row),
                    makeOut(Layout::Col));
}

// The stride of a mode of extent 1 moves no element: u is the first mode of the addend, with
// stride 1, and the last mode of the output.
TEST_P(SharedBufferContractionTest, StrideOfUnitModeMayDiffer)
{
    mA = makeTensor({'a', 'u', 'x', 'y'}, Layout::Col);
    fillRandomIntegers(mA, -3, 3, 1u);
    auto const modes = outModes();
    contractInPlace(makeTensor({'u', 'a', modes[2], modes[3]}, Layout::Col),
                    makeTensor({'a', modes[2], modes[3], 'u'}, Layout::Col));
}

// With a zero beta the addend does not take part in the result, so its strides may differ.
TEST_P(SharedBufferContractionTest, ZeroBetaAllowsDifferentStrides)
{
    contractInPlace(makeOut(Layout::Row), makeOut(Layout::Col), HIPTENSOR_STATUS_SUCCESS, 0.0f);
}

// A plan without an addend ignores the pointer, so it has no strides to compare.
TEST_P(SharedBufferContractionTest, PlanWithoutAddendIgnoresPointer)
{
    contract(nullptr, makeOut(Layout::Col), {.addendBuffer = AddendBuffer::SharedWithOutput});
}

INSTANTIATE_TEST_SUITE_P(SharedBuffer,
                         SharedBufferContractionTest,
                         ::testing::Values(SharedBufferCase{false, "ck"},
                                           SharedBufferCase{true, "ck"},
                                           SharedBufferCase{false, "rocke"},
                                           SharedBufferCase{true, "rocke"}),
                         [](::testing::TestParamInfo<SharedBufferCase> const& info) {
                             return caseName(info.param);
                         });
