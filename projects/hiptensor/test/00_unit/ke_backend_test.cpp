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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// The KE backend through the public API (HIPTENSOR_BACKEND=ke, no fallback), checked against loops
// in f64 over the stored inputs:
//  - permutations and elementwise binary and trinary operations of every data type row, every
//    unary and binary operator, ranks 1 to 8, inputs in their own mode orders, broadcast inputs and
//    padded strides, on the generic and the tiled kernel;
//  - reductions of every data type row and compute type, every reduction and unary operator,
//    every split of kept and reduced modes, split over workgroups or not;
//  - contractions of every data type row and compute type (operands rounded once to a 16-bit
//    compute type), complex data with conjugation, unary operators, M, N, K and batch modes in
//    every tensor's own order, C laid out unlike D, padding, and scale contractions (no C);
// an input whose scale is zero is not read (its buffer holds NaN), and the operations KE does not
// serve yet are declined.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "api_test_helpers.hpp"

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::ScopedEnvironmentVariable;

    // The kernel the last plan took (the KernelName of the plan's log line).
    std::mutex  gKernelMutex;
    std::string gLastKernel;
    // The source and candidate of the last KE selection ("KERNEL_RANK, ke-gemm-c1").
    std::string gLastSelection;

    void logCallback(int32_t, char const*, char const* msg)
    {
        std::string const line(msg);
        auto const        sel = line.find("KE selection: ");
        if(sel != std::string::npos)
        {
            auto const       begin = sel + 14;
            std::scoped_lock lock(gKernelMutex);
            gLastSelection = line.substr(begin, line.find(" (", begin) - begin);
        }
        auto const at = line.find("KernelName: ");
        if(at != std::string::npos)
        {
            auto const       begin = at + 12;
            std::scoped_lock lock(gKernelMutex);
            gLastKernel = line.substr(begin, line.find(',', begin) - begin);
        }
    }

    // Selects the KE backend without fallback for the whole test program, and records the kernel
    // of each plan.
    struct KeOnly : ::testing::Environment
    {
        void SetUp() override
        {
            hiptensorLoggerSetCallback(&logCallback);
            hiptensorLoggerSetMask(HIPTENSOR_LOG_LEVEL_HEURISTICS_TRACE);
#ifdef _WIN32
            _putenv_s("HIPTENSOR_BACKEND", "ke");
            _putenv_s("HIPTENSOR_BACKEND_FALLBACK", "0");
#else
            setenv("HIPTENSOR_BACKEND", "ke", 1);
            setenv("HIPTENSOR_BACKEND_FALLBACK", "0", 1);
#endif
        }
    };
    auto const* const gEnvironment = ::testing::AddGlobalTestEnvironment(new KeOnly);

    // Cases and elements checked by the test running now (printed at its end).
    int64_t gCases = 0, gElements = 0;

    // Prints the cases and elements each test checked.
    struct CheckCounter : ::testing::EmptyTestEventListener
    {
        void OnTestStart(::testing::TestInfo const&) override
        {
            gCases = gElements = 0;
        }
        void OnTestEnd(::testing::TestInfo const& info) override
        {
            if(gCases > 0)
            {
                std::printf("[   KE     ] %s: %lld cases, %lld elements checked\n",
                            info.name(),
                            static_cast<long long>(gCases),
                            static_cast<long long>(gElements));
            }
        }
    };
    bool const gCounter = [] {
        ::testing::UnitTest::GetInstance()->listeners().Append(new CheckCounter);
        return true;
    }();

    size_t sizeOf(hiptensorDataType_t type)
    {
        return type == HIPTENSOR_R_64F ? 8 : type == HIPTENSOR_R_32F ? 4 : 2;
    }

    // Unit roundoff of a storage type.
    double unitRoundoff(hiptensorDataType_t type)
    {
        switch(type)
        {
        case HIPTENSOR_R_16F:
            return std::ldexp(1.0, -11);
        case HIPTENSOR_R_16BF:
            return std::ldexp(1.0, -8);
        case HIPTENSOR_R_32F:
            return std::ldexp(1.0, -24);
        default:
            return std::ldexp(1.0, -53);
        }
    }

    // Spacing of the subnormal values of a storage type: the absolute error of a correct rounding
    // to it near zero is at most half of it.
    double subnormalSpacing(hiptensorDataType_t type)
    {
        switch(type)
        {
        case HIPTENSOR_R_16F:
            return std::ldexp(1.0, -24);
        case HIPTENSOR_R_16BF:
            return std::ldexp(1.0, -133);
        case HIPTENSOR_R_32F:
            return std::ldexp(1.0, -149);
        default:
            return std::ldexp(1.0, -1074);
        }
    }

    uint16_t floatToBf16(float x)
    {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        if((u & 0x7fffffffu) > 0x7f800000u)
        {
            return static_cast<uint16_t>((u >> 16) | 0x40u);
        }
        u += 0x7fffu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }

    // Element `i` of a raw buffer of `type`, as f64.
    double readElement(std::vector<uint8_t> const& raw, hiptensorDataType_t type, int64_t i)
    {
        switch(type)
        {
        case HIPTENSOR_R_16F:
        {
            _Float16 v;
            std::memcpy(&v, raw.data() + i * 2, 2);
            return static_cast<double>(v);
        }
        case HIPTENSOR_R_16BF:
        {
            uint16_t b;
            std::memcpy(&b, raw.data() + i * 2, 2);
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float    f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        case HIPTENSOR_R_32F:
        {
            float v;
            std::memcpy(&v, raw.data() + i * 4, 4);
            return v;
        }
        default:
        {
            double v;
            std::memcpy(&v, raw.data() + i * 8, 8);
            return v;
        }
        }
    }

    // Stores `x` (representable in `type`) into element `i`.
    void writeElement(std::vector<uint8_t>& raw, hiptensorDataType_t type, int64_t i, double x)
    {
        switch(type)
        {
        case HIPTENSOR_R_16F:
        {
            auto v = static_cast<_Float16>(x);
            std::memcpy(raw.data() + i * 2, &v, 2);
            break;
        }
        case HIPTENSOR_R_16BF:
        {
            auto b = floatToBf16(static_cast<float>(x));
            std::memcpy(raw.data() + i * 2, &b, 2);
            break;
        }
        case HIPTENSOR_R_32F:
        {
            auto v = static_cast<float>(x);
            std::memcpy(raw.data() + i * 4, &v, 4);
            break;
        }
        default:
            std::memcpy(raw.data() + i * 8, &x, 8);
            break;
        }
    }

    double unary(double x, hiptensorOperator_t op)
    {
        switch(op)
        {
        case HIPTENSOR_OP_SQRT:
            return std::sqrt(x);
        case HIPTENSOR_OP_RELU:
            return x > 0 ? x : 0;
        case HIPTENSOR_OP_RCP:
            return 1 / x;
        case HIPTENSOR_OP_SIGMOID:
            return 1 / (1 + std::exp(-x));
        case HIPTENSOR_OP_TANH:
            return std::tanh(x);
        case HIPTENSOR_OP_EXP:
            return std::exp(x);
        case HIPTENSOR_OP_LOG:
            return std::log(x);
        case HIPTENSOR_OP_ABS:
            return std::fabs(x);
        case HIPTENSOR_OP_NEG:
            return -x;
        case HIPTENSOR_OP_SIN:
            return std::sin(x);
        case HIPTENSOR_OP_COS:
            return std::cos(x);
        case HIPTENSOR_OP_TAN:
            return std::tan(x);
        case HIPTENSOR_OP_SINH:
            return std::sinh(x);
        case HIPTENSOR_OP_COSH:
            return std::cosh(x);
        case HIPTENSOR_OP_ASIN:
            return std::asin(x);
        case HIPTENSOR_OP_ACOS:
            return std::acos(x);
        case HIPTENSOR_OP_ATAN:
            return std::atan(x);
        case HIPTENSOR_OP_ASINH:
            return std::asinh(x);
        case HIPTENSOR_OP_ACOSH:
            return std::acosh(x);
        case HIPTENSOR_OP_ATANH:
            return std::atanh(x);
        case HIPTENSOR_OP_CEIL:
            return std::ceil(x);
        case HIPTENSOR_OP_FLOOR:
            return std::floor(x);
        default:
            return x;
        }
    }

    double binary(double a, double b, hiptensorOperator_t op)
    {
        switch(op)
        {
        case HIPTENSOR_OP_MUL:
            return a * b;
        case HIPTENSOR_OP_MAX:
            return std::fmax(a, b);
        case HIPTENSOR_OP_MIN:
            return std::fmin(a, b);
        default:
            return a + b;
        }
    }

    // The interval inputs of an operator are drawn from (inside its domain, away from poles).
    std::pair<double, double> domainOf(hiptensorOperator_t op)
    {
        switch(op)
        {
        case HIPTENSOR_OP_SQRT:
        case HIPTENSOR_OP_LOG:
        case HIPTENSOR_OP_RCP:
            return {0.25, 4.0};
        case HIPTENSOR_OP_ASIN:
        case HIPTENSOR_OP_ACOS:
        case HIPTENSOR_OP_ATANH:
            return {-0.9, 0.9};
        case HIPTENSOR_OP_ACOSH:
            return {1.1, 4.0};
        case HIPTENSOR_OP_TAN:
            return {-1.2, 1.2};
        default:
            return {-3.0, 3.0};
        }
    }

    constexpr hiptensorOperator_t kUnaryOps[]
        = {HIPTENSOR_OP_IDENTITY, HIPTENSOR_OP_SQRT,    HIPTENSOR_OP_RELU, HIPTENSOR_OP_CONJ,
           HIPTENSOR_OP_RCP,      HIPTENSOR_OP_SIGMOID, HIPTENSOR_OP_TANH, HIPTENSOR_OP_EXP,
           HIPTENSOR_OP_LOG,      HIPTENSOR_OP_ABS,     HIPTENSOR_OP_NEG,  HIPTENSOR_OP_SIN,
           HIPTENSOR_OP_COS,      HIPTENSOR_OP_TAN,     HIPTENSOR_OP_SINH, HIPTENSOR_OP_COSH,
           HIPTENSOR_OP_ASIN,     HIPTENSOR_OP_ACOS,    HIPTENSOR_OP_ATAN, HIPTENSOR_OP_ASINH,
           HIPTENSOR_OP_ACOSH,    HIPTENSOR_OP_ATANH,   HIPTENSOR_OP_CEIL, HIPTENSOR_OP_FLOOR};
    constexpr hiptensorOperator_t kBinaryOps[]
        = {HIPTENSOR_OP_ADD, HIPTENSOR_OP_MUL, HIPTENSOR_OP_MAX, HIPTENSOR_OP_MIN};

    // An elementwise operation of 1 (permutation), 2 (binary) or 3 (trinary) inputs.
    struct Case
    {
        int                  arity      = 1;
        hiptensorDataType_t  type       = HIPTENSOR_R_32F; // every tensor's
        hiptensorDataType_t  scalarType = HIPTENSOR_R_32F;
        std::vector<int64_t> extents; // the output's, in the output's mode order
        // per input: the output modes it has (indices into extents), in its own order
        std::vector<std::vector<int>>    inputModes;
        bool                             padded = false; // every tensor's strides padded
        std::vector<hiptensorOperator_t> ops; // per input
        hiptensorOperator_t              opAB = HIPTENSOR_OP_ADD, opABC = HIPTENSOR_OP_ADD;
        std::vector<double>              scales; // per input
        bool nanInZeroScaled = false; // inputs with a zero scale hold NaN
        // when set, the kernel the plan must take (a prefix of its name, e.g. "ke-ewt")
        std::string expectKernel;

        std::string describe() const
        {
            std::ostringstream s;
            s << "arity " << arity << " type " << type << " scalars " << scalarType << " extents [";
            for(auto e : extents)
            {
                s << e << " ";
            }
            s << "] padded " << padded << " opAB " << opAB << " opABC " << opABC;
            for(size_t i = 0; i < inputModes.size(); i++)
            {
                s << " | in" << i << " modes [";
                for(auto m : inputModes[i])
                {
                    s << m << " ";
                }
                s << "] op " << ops[i] << " scale " << scales[i];
            }
            return s.str();
        }
    };

    // Strides of a tensor of `extents`, packed or padded (each stride rounded up past the packed
    // one).
    std::vector<int64_t> stridesOf(std::vector<int64_t> const& extents, bool padded)
    {
        std::vector<int64_t> strides;
        int64_t              stride = 1;
        for(auto e : extents)
        {
            strides.push_back(stride);
            stride *= padded ? e + 3 : e;
        }
        return strides;
    }

    int64_t spanOf(std::vector<int64_t> const& extents, std::vector<int64_t> const& strides)
    {
        int64_t span = 1;
        for(size_t i = 0; i < extents.size(); i++)
        {
            if(extents[i] == 0)
            {
                return 0;
            }
            span += (extents[i] - 1) * strides[i];
        }
        return span;
    }

    // Runs `c` through the API: the plan status, and on success the maximum error relative to
    // the tolerance (pass when <= 1) and the elements checked.
    struct Outcome
    {
        hiptensorStatus_t planStatus = HIPTENSOR_STATUS_SUCCESS;
        std::string       kernel; // the plan's kernel
        std::string       selection; // KE's selection log: "<source>, <candidate>"
        double            worst   = 0;
        int64_t           checked = 0;
        std::string       firstBad;
    };

    Outcome run(Case const& c, uint32_t seed)
    {
        Outcome              outcome;
        ApiObjects           api;
        int const            nout = static_cast<int>(c.extents.size());
        std::vector<int32_t> outModes(nout);
        std::iota(outModes.begin(), outModes.end(), 'a');

        // tensors: inputs, then the output
        std::vector<std::vector<int64_t>> ext(c.arity + 1), str(c.arity + 1);
        std::vector<std::vector<int32_t>> modes(c.arity + 1);
        for(int i = 0; i < c.arity; i++)
        {
            for(int m : c.inputModes[i])
            {
                ext[i].push_back(c.extents[m]);
                modes[i].push_back(outModes[m]);
            }
            str[i] = stridesOf(ext[i], c.padded);
        }
        ext[c.arity]   = c.extents;
        modes[c.arity] = outModes;
        str[c.arity]   = stridesOf(c.extents, c.padded);

        std::vector<hiptensorTensorDescriptor_t> desc;
        for(int i = 0; i <= c.arity; i++)
        {
            desc.push_back(api.tensor(ext[i], str[i], c.type));
        }
        hiptensorComputeDescriptor_t const compute
            = c.scalarType == HIPTENSOR_R_64F    ? HIPTENSOR_COMPUTE_DESC_64F
              : c.scalarType == HIPTENSOR_R_16F  ? HIPTENSOR_COMPUTE_DESC_16F
              : c.scalarType == HIPTENSOR_R_16BF ? HIPTENSOR_COMPUTE_DESC_16BF
                                                 : HIPTENSOR_COMPUTE_DESC_32F;
        hiptensorOperationDescriptor_t op = nullptr;
        hiptensorStatus_t              created;
        if(c.arity == 1)
        {
            created = hiptensorCreatePermutation(api.handle,
                                                 &op,
                                                 desc[0],
                                                 modes[0].data(),
                                                 c.ops[0],
                                                 desc[1],
                                                 modes[1].data(),
                                                 compute);
        }
        else if(c.arity == 2)
        {
            created = hiptensorCreateElementwiseBinary(api.handle,
                                                       &op,
                                                       desc[0],
                                                       modes[0].data(),
                                                       c.ops[0],
                                                       desc[1],
                                                       modes[1].data(),
                                                       c.ops[1],
                                                       desc[2],
                                                       modes[2].data(),
                                                       c.opAB,
                                                       compute);
        }
        else
        {
            created = hiptensorCreateElementwiseTrinary(api.handle,
                                                        &op,
                                                        desc[0],
                                                        modes[0].data(),
                                                        c.ops[0],
                                                        desc[1],
                                                        modes[1].data(),
                                                        c.ops[1],
                                                        desc[2],
                                                        modes[2].data(),
                                                        c.ops[2],
                                                        desc[3],
                                                        modes[3].data(),
                                                        c.opAB,
                                                        c.opABC,
                                                        compute);
        }
        api.keep(op);
        if(created != HIPTENSOR_STATUS_SUCCESS)
        {
            outcome.planStatus = created;
            return outcome;
        }
        hiptensorPlan_t plan = nullptr;
        {
            std::scoped_lock lock(gKernelMutex);
            gLastKernel.clear();
        }
        outcome.planStatus = api.plan(op, plan);
        {
            std::scoped_lock lock(gKernelMutex);
            outcome.kernel = gLastKernel;
        }
        if(outcome.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return outcome;
        }

        // inputs: random values in the operator's domain, stored in the data type (padding
        // holds NaN, which must never be read)
        std::mt19937                      rng(seed);
        double const                      nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::vector<uint8_t>> host(c.arity + 1);
        std::vector<void*>                device(c.arity + 1, nullptr);
        for(int i = 0; i <= c.arity; i++)
        {
            int64_t const span = std::max<int64_t>(spanOf(ext[i], str[i]), 1);
            host[i].assign(span * sizeOf(c.type), 0);
            for(int64_t e = 0; e < span; e++)
            {
                writeElement(host[i], c.type, e, nan);
            }
            if(i < c.arity && !(c.nanInZeroScaled && c.scales[i] == 0))
            {
                auto const [lo, hi] = domainOf(c.ops[i]);
                std::uniform_real_distribution<double> dist(lo, hi);
                std::vector<int64_t>                   idx(ext[i].size(), 0);
                int64_t const                          total = hiptensor_test::elementCount(ext[i]);
                for(int64_t e = 0; e < total; e++)
                {
                    int64_t off = 0, rest = e;
                    for(size_t d = 0; d < ext[i].size(); d++)
                    {
                        off += (rest % ext[i][d]) * str[i][d];
                        rest /= ext[i][d];
                    }
                    writeElement(host[i], c.type, off, dist(rng));
                }
            }
            CHECK_HIP_ERROR(hipMalloc(&device[i], host[i].size()));
            CHECK_HIP_ERROR(
                hipMemcpy(device[i], host[i].data(), host[i].size(), hipMemcpyHostToDevice));
        }

        // scalars in the scalar type
        std::vector<std::vector<uint8_t>> scalar(3, std::vector<uint8_t>(8, 0));
        for(int i = 0; i < c.arity; i++)
        {
            writeElement(scalar[i], c.scalarType, 0, c.scales[i]);
        }
        hipStream_t       stream = nullptr;
        hiptensorStatus_t status;
        if(c.arity == 1)
        {
            status = hiptensorPermute(
                api.handle, plan, scalar[0].data(), device[0], device[1], stream);
        }
        else if(c.arity == 2)
        {
            status = hiptensorElementwiseBinaryExecute(api.handle,
                                                       plan,
                                                       scalar[0].data(),
                                                       device[0],
                                                       scalar[1].data(),
                                                       device[1],
                                                       device[2],
                                                       stream);
        }
        else
        {
            status = hiptensorElementwiseTrinaryExecute(api.handle,
                                                        plan,
                                                        scalar[0].data(),
                                                        device[0],
                                                        scalar[1].data(),
                                                        device[1],
                                                        scalar[2].data(),
                                                        device[2],
                                                        device[3],
                                                        stream);
        }
        EXPECT_EQ(status, HIPTENSOR_STATUS_SUCCESS) << c.describe();
        CHECK_HIP_ERROR(hipDeviceSynchronize());
        std::vector<uint8_t> result(host[c.arity].size());
        CHECK_HIP_ERROR(
            hipMemcpy(result.data(), device[c.arity], result.size(), hipMemcpyDeviceToHost));
        for(auto* p : device)
        {
            CHECK_HIP_ERROR(hipFree(p));
        }

        // the reference: f64 over the stored inputs and scalars
        bool const    f64   = c.type == HIPTENSOR_R_64F || c.scalarType == HIPTENSOR_R_64F;
        double const  uc    = f64 ? unitRoundoff(HIPTENSOR_R_64F) : unitRoundoff(HIPTENSOR_R_32F);
        double const  ud    = unitRoundoff(c.type);
        int64_t const total = hiptensor_test::elementCount(c.extents);
        for(int64_t e = 0; e < total; e++)
        {
            std::vector<int64_t> coord(nout);
            int64_t              rest = e, outOff = 0;
            for(int d = 0; d < nout; d++)
            {
                coord[d] = rest % c.extents[d];
                rest /= c.extents[d];
                outOff += coord[d] * str[c.arity][d];
            }
            double v[3] = {}, magnitude = 0;
            for(int i = 0; i < c.arity; i++)
            {
                double const s = readElement(scalar[i], c.scalarType, 0);
                if(s == 0)
                {
                    continue;
                }
                int64_t off = 0;
                for(size_t k = 0; k < c.inputModes[i].size(); k++)
                {
                    off += coord[c.inputModes[i][k]] * str[i][k];
                }
                v[i] = s * unary(readElement(host[i], c.type, off), c.ops[i]);
                magnitude += std::fabs(v[i]);
            }
            double ref = v[0];
            if(c.arity >= 2)
            {
                ref = binary(v[0], v[1], c.opAB);
            }
            if(c.arity == 3)
            {
                ref = binary(ref, v[2], c.opABC);
            }
            if(c.arity >= 2 && c.opAB == HIPTENSOR_OP_MUL)
            {
                magnitude = std::max(magnitude, std::fabs(v[0] * v[1]) + std::fabs(v[2]));
            }
            if(c.arity == 3 && c.opABC == HIPTENSOR_OP_MUL)
            {
                magnitude = std::max(magnitude, std::fabs(ref));
            }
            double const got = readElement(result, c.type, outOff);
            // one rounding to D, and a few roundings of the compute type (operators within a
            // few ulp)
            double const tol
                = 2 * ud * std::fabs(ref) + 64 * uc * magnitude + subnormalSpacing(c.type);
            double const err = std::isnan(got) ? std::numeric_limits<double>::infinity()
                                               : std::fabs(got - ref) / tol;
            if(err > outcome.worst)
            {
                outcome.worst = err;
                if(err > 1 && outcome.firstBad.empty())
                {
                    std::ostringstream s;
                    s << "element " << e << ": got " << got << ", expected " << ref;
                    outcome.firstBad = s.str();
                }
            }
            outcome.checked++;
        }
        // the output's padding is not written (still NaN)
        std::vector<bool> written(result.size() / sizeOf(c.type), false);
        for(int64_t e = 0; e < total; e++)
        {
            int64_t rest = e, outOff = 0;
            for(int d = 0; d < nout; d++)
            {
                outOff += (rest % c.extents[d]) * str[c.arity][d];
                rest /= c.extents[d];
            }
            written[outOff] = true;
        }
        for(size_t e = 0; e < written.size(); e++)
        {
            if(!written[e] && !std::isnan(readElement(result, c.type, e)))
            {
                outcome.worst    = std::numeric_limits<double>::infinity();
                outcome.firstBad = "padding element " + std::to_string(e) + " was written";
                break;
            }
        }
        return outcome;
    }

    // The data type rows of the API: tensors of one type, scalars of that type (or f32 for
    // 16-bit data).
    struct Row
    {
        hiptensorDataType_t type, scalarType;
    };
    constexpr Row kRows[] = {{HIPTENSOR_R_16F, HIPTENSOR_R_16F},
                             {HIPTENSOR_R_16F, HIPTENSOR_R_32F},
                             {HIPTENSOR_R_16BF, HIPTENSOR_R_16BF},
                             {HIPTENSOR_R_16BF, HIPTENSOR_R_32F},
                             {HIPTENSOR_R_32F, HIPTENSOR_R_32F},
                             {HIPTENSOR_R_64F, HIPTENSOR_R_64F}};

    // A random case: `rank` output modes of extents 1 to `maxExtent`, every input in a random
    // order of the output's modes, with `broadcast` inputs lacking one mode.
    Case randomCase(std::mt19937& rng, int arity, Row row, int rank, int maxExtent, bool broadcast)
    {
        Case c;
        c.arity      = arity;
        c.type       = row.type;
        c.scalarType = row.scalarType;
        std::uniform_int_distribution<int> ext(1, maxExtent);
        for(int d = 0; d < rank; d++)
        {
            c.extents.push_back(ext(rng));
        }
        c.padded = std::uniform_int_distribution<int>(0, 3)(rng) == 0;
        for(int i = 0; i < arity; i++)
        {
            std::vector<int> m(rank);
            std::iota(m.begin(), m.end(), 0);
            std::shuffle(m.begin(), m.end(), rng);
            // the permutation's input keeps every mode (A must carry B's modes in the API)
            if(broadcast && arity > 1 && rank > 1 && i == arity - 1)
            {
                m.pop_back();
            }
            c.inputModes.push_back(m);
            c.ops.push_back(HIPTENSOR_OP_IDENTITY);
            // scales exact in every scalar type
            c.scales.push_back(std::uniform_int_distribution<int>(1, 3)(rng)
                               * (std::uniform_int_distribution<int>(0, 1)(rng) ? 0.5 : -1.0));
        }
        c.opAB  = kBinaryOps[std::uniform_int_distribution<int>(0, 3)(rng)];
        c.opABC = kBinaryOps[std::uniform_int_distribution<int>(0, 3)(rng)];
        return c;
    }

    bool supportedOnDevice(ApiObjects& api, Row row)
    {
        return api.supports(row.type) && api.supports(row.scalarType);
    }

    void expectPass(Case const& c, uint32_t seed)
    {
        auto const outcome = run(c, seed);
        if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "HIPTENSOR_STATUS_ARCH_MISMATCH: no KE kernels for this device";
        }
        ASSERT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << c.describe();
        if(!c.expectKernel.empty())
        {
            EXPECT_EQ(outcome.kernel.rfind(c.expectKernel, 0), 0u)
                << c.describe() << "\nkernel: " << outcome.kernel;
        }
        gCases++;
        gElements += outcome.checked;
        EXPECT_LE(outcome.worst, 1.0) << c.describe() << "\n" << outcome.firstBad;
    }
} // namespace

// Every row, every arity, ranks 1 to 6, random mode orders, broadcasts and padding.
TEST(KeElementwise, MatchesLoopReference)
{
    std::mt19937 rng(20261229);
    ApiObjects   probe;
    for(auto const& row : kRows)
    {
        if(!supportedOnDevice(probe, row))
        {
            continue;
        }
        for(int arity = 1; arity <= 3; arity++)
        {
            for(int rank = 1; rank <= 6; rank++)
            {
                for(bool broadcast : {false, true})
                {
                    int const maxExtent = rank <= 2 ? 40 : rank <= 4 ? 9 : 5;
                    auto      c         = randomCase(rng, arity, row, rank, maxExtent, broadcast);
                    SCOPED_TRACE(c.describe());
                    expectPass(c, static_cast<uint32_t>(rng()));
                    if(HasFatalFailure() || IsSkipped())
                    {
                        return;
                    }
                }
            }
        }
    }
}

// Every unary operator on each input position, f32 and f64.
TEST(KeElementwise, UnaryOperators)
{
    std::mt19937 rng(7);
    ApiObjects   probe;
    for(auto row : {Row{HIPTENSOR_R_32F, HIPTENSOR_R_32F}, Row{HIPTENSOR_R_64F, HIPTENSOR_R_64F}})
    {
        if(!supportedOnDevice(probe, row))
        {
            continue;
        }
        for(auto op : kUnaryOps)
        {
            for(int arity = 1; arity <= 3; arity++)
            {
                auto c = randomCase(rng, arity, row, 3, 7, false);
                c.ops.assign(arity, HIPTENSOR_OP_IDENTITY);
                c.ops[static_cast<int>(op) % arity] = op;
                SCOPED_TRACE(c.describe());
                expectPass(c, static_cast<uint32_t>(rng()));
                if(HasFatalFailure() || IsSkipped())
                {
                    return;
                }
            }
        }
    }
}

// Every pair of binary operators of a trinary operation.
TEST(KeElementwise, BinaryOperators)
{
    std::mt19937 rng(11);
    for(auto opAB : kBinaryOps)
    {
        for(auto opABC : kBinaryOps)
        {
            auto c  = randomCase(rng, 3, {HIPTENSOR_R_32F, HIPTENSOR_R_32F}, 4, 6, false);
            c.opAB  = opAB;
            c.opABC = opABC;
            SCOPED_TRACE(c.describe());
            expectPass(c, static_cast<uint32_t>(rng()));
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
        }
        auto c = randomCase(rng, 2, {HIPTENSOR_R_16F, HIPTENSOR_R_32F}, 3, 9, true);
        c.opAB = opAB;
        SCOPED_TRACE(c.describe());
        expectPass(c, static_cast<uint32_t>(rng()));
    }
}

// An input whose scale is zero contributes zero and is not read: its buffer holds NaN.
TEST(KeElementwise, ZeroScalesDoNotReadTheirTensors)
{
    std::mt19937 rng(3);
    for(int arity = 2; arity <= 3; arity++)
    {
        for(int zero = 0; zero < arity; zero++)
        {
            auto c  = randomCase(rng, arity, {HIPTENSOR_R_32F, HIPTENSOR_R_32F}, 3, 8, false);
            c.opAB  = HIPTENSOR_OP_ADD;
            c.opABC = HIPTENSOR_OP_ADD;
            c.scales[zero]    = 0;
            c.nanInZeroScaled = true;
            SCOPED_TRACE(c.describe());
            expectPass(c, static_cast<uint32_t>(rng()));
        }
    }
}

// Shapes of the permutation benchmarks: transposes of the fastest mode, ranks 2 to 6, and a
// rank-8 tensor whose modes do not merge.
TEST(KeElementwise, PermutationShapes)
{
    struct Shape
    {
        std::vector<int64_t> extents;
        std::vector<int>     perm;
    };
    std::vector<Shape> const shapes = {{{1024, 768}, {1, 0}},
                                       {{96, 64, 80}, {2, 0, 1}},
                                       {{16, 32, 24, 20}, {0, 2, 3, 1}},
                                       {{8, 12, 16, 10, 6}, {0, 4, 1, 3, 2}},
                                       {{6, 8, 8, 6, 4, 4}, {0, 3, 1, 5, 2, 4}},
                                       {{3, 2, 4, 2, 3, 2, 2, 3}, {7, 6, 5, 4, 3, 2, 1, 0}}};
    for(auto row : kRows)
    {
        for(auto const& shape : shapes)
        {
            Case c;
            c.arity      = 1;
            c.type       = row.type;
            c.scalarType = row.scalarType;
            c.extents    = shape.extents;
            c.inputModes = {shape.perm};
            c.ops        = {HIPTENSOR_OP_IDENTITY};
            c.scales     = {1.5};
            ApiObjects probe;
            if(!supportedOnDevice(probe, row))
            {
                continue;
            }
            SCOPED_TRACE(c.describe());
            expectPass(c, 99);
        }
    }
}

// Layouts the tiled kernel serves (an input contiguous along another dimension than the output):
// ragged edges, staged and directly read inputs together, broadcasts, padding, zero-scaled staged
// inputs, and every row (f64 with its smaller tile).
TEST(KeElementwise, TiledLayouts)
{
    struct Layout
    {
        int                           arity;
        std::vector<int64_t>          extents;
        std::vector<std::vector<int>> inputModes;
        bool                          padded;
    };
    std::vector<Layout> const layouts = {
        {1, {200, 130}, {{1, 0}}, false},
        {1, {17, 300}, {{1, 0}}, true},
        {1, {70, 33, 50}, {{2, 0, 1}}, false},
        {1, {16, 5, 16, 3}, {{2, 1, 0, 3}}, true},
        {2, {96, 80}, {{1, 0}, {0, 1}}, false},
        {2, {65, 3, 129}, {{2, 1, 0}, {2, 0}}, false},
        {3, {40, 64, 6}, {{1, 0, 2}, {1, 0, 2}, {0, 1, 2}}, true},
        {3, {33, 31, 2}, {{1, 0, 2}, {0, 1, 2}, {1, 0}}, false},
    };
    ApiObjects   probe;
    std::mt19937 rng(5);
    for(auto row : kRows)
    {
        if(!supportedOnDevice(probe, row))
        {
            continue;
        }
        for(auto const& l : layouts)
        {
            Case c;
            c.arity        = l.arity;
            c.type         = row.type;
            c.scalarType   = row.scalarType;
            c.extents      = l.extents;
            c.inputModes   = l.inputModes;
            c.padded       = l.padded;
            c.expectKernel = "ke-ewt";
            for(int i = 0; i < l.arity; i++)
            {
                c.ops.push_back(i == 0 ? HIPTENSOR_OP_NEG : HIPTENSOR_OP_IDENTITY);
                c.scales.push_back(i == 1 ? -1.0 : 0.5);
            }
            c.opAB  = HIPTENSOR_OP_MAX;
            c.opABC = HIPTENSOR_OP_ADD;
            SCOPED_TRACE(c.describe());
            expectPass(c, static_cast<uint32_t>(rng()));
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
            // the staged input A scaled by zero is not read (its buffer holds NaN)
            if(l.arity > 1)
            {
                c.scales[0]       = 0;
                c.nanInZeroScaled = true;
                expectPass(c, static_cast<uint32_t>(rng()));
            }
        }
    }
}

// More than eight dimensions that do not merge: declined (no fallback).
TEST(KeElementwise, TooManyDimensionsDeclined)
{
    Case c;
    c.arity            = 1;
    c.extents          = {2, 2, 2, 2, 2, 2, 2, 2, 2};
    c.inputModes       = {{8, 7, 6, 5, 4, 3, 2, 1, 0}};
    c.ops              = {HIPTENSOR_OP_IDENTITY};
    c.scales           = {1};
    auto const outcome = run(c, 1);
    if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
    {
        GTEST_SKIP() << "HIPTENSOR_STATUS_ARCH_MISMATCH: no KE kernels for this device";
    }
    EXPECT_EQ(outcome.planStatus, HIPTENSOR_STATUS_NOT_SUPPORTED);
}

// --------------------------------------------------------------------------------- reductions
namespace
{
    // A reduction: D (and C, laid out like D) carries `kept` of A's modes, in that order.
    struct RedCase
    {
        hiptensorDataType_t          type    = HIPTENSOR_R_32F;
        hiptensorComputeDescriptor_t compute = HIPTENSOR_COMPUTE_DESC_32F;
        std::vector<int64_t>         extents; // A's, in A's mode order
        std::vector<int>             kept; // indices of A's modes D keeps, in D's order
        bool                         padded   = false;
        hiptensorOperator_t          opA      = HIPTENSOR_OP_IDENTITY;
        hiptensorOperator_t          opC      = HIPTENSOR_OP_IDENTITY;
        hiptensorOperator_t          opReduce = HIPTENSOR_OP_ADD;
        double                       alpha = 1.5, beta = -0.5;
        bool                         nanA = false, nanC = false; // fill with NaN
        int64_t                      nanAt = -1; // an element of A set to NaN
        // workspace: the default estimate (the plan may split) or none
        bool        workspace = true;
        std::string expectKernel;

        std::string describe() const
        {
            std::ostringstream s;
            s << "type " << type << " compute " << compute << " extents [";
            for(auto e : extents)
            {
                s << e << " ";
            }
            s << "] kept [";
            for(auto k : kept)
            {
                s << k << " ";
            }
            s << "] padded " << padded << " opA " << opA << " opC " << opC << " opReduce "
              << opReduce << " alpha " << alpha << " beta " << beta << " workspace " << workspace;
            return s.str();
        }
    };

    hiptensorDataType_t scalarTypeOf(hiptensorComputeDescriptor_t compute)
    {
        if(compute == HIPTENSOR_COMPUTE_DESC_64F)
        {
            return HIPTENSOR_R_64F;
        }
        if(compute == HIPTENSOR_COMPUTE_DESC_16F)
        {
            return HIPTENSOR_R_16F;
        }
        if(compute == HIPTENSOR_COMPUTE_DESC_16BF)
        {
            return HIPTENSOR_R_16BF;
        }
        return HIPTENSOR_R_32F;
    }

    double reduceStep(double a, double b, hiptensorOperator_t op)
    {
        switch(op)
        {
        case HIPTENSOR_OP_MUL:
            return a * b;
        case HIPTENSOR_OP_MAX:
            return (std::isnan(a) || std::isnan(b)) ? a + b : std::fmax(a, b);
        case HIPTENSOR_OP_MIN:
            return (std::isnan(a) || std::isnan(b)) ? a + b : std::fmin(a, b);
        default:
            return a + b;
        }
    }

    Outcome runReduction(RedCase const& c, uint32_t seed)
    {
        Outcome              outcome;
        ApiObjects           api;
        int const            rankA = static_cast<int>(c.extents.size());
        std::vector<int32_t> modeA(rankA), modeD;
        std::iota(modeA.begin(), modeA.end(), 'a');
        std::vector<int64_t> extD;
        for(int k : c.kept)
        {
            modeD.push_back(modeA[k]);
            extD.push_back(c.extents[k]);
        }
        auto const                     strA    = stridesOf(c.extents, c.padded);
        auto const                     strD    = stridesOf(extD, c.padded);
        auto                           dA      = api.tensor(c.extents, strA, c.type);
        auto                           dD      = api.tensor(extD, strD, c.type);
        hiptensorOperationDescriptor_t op      = nullptr;
        auto                           created = hiptensorCreateReduction(api.handle,
                                                &op,
                                                dA,
                                                modeA.data(),
                                                c.opA,
                                                dD,
                                                modeD.data(),
                                                c.opC,
                                                dD,
                                                modeD.data(),
                                                c.opReduce,
                                                c.compute);
        api.keep(op);
        if(created != HIPTENSOR_STATUS_SUCCESS)
        {
            outcome.planStatus = created;
            return outcome;
        }
        uint64_t workspace = 0;
        if(c.workspace)
        {
            EXPECT_EQ(api.estimate(op, workspace), HIPTENSOR_STATUS_SUCCESS);
        }
        hiptensorPlan_t plan = nullptr;
        {
            std::scoped_lock lock(gKernelMutex);
            gLastKernel.clear();
        }
        outcome.planStatus = api.plan(op, plan, workspace);
        {
            std::scoped_lock lock(gKernelMutex);
            outcome.kernel = gLastKernel;
        }
        if(outcome.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return outcome;
        }

        // A in the operator's domain (padding NaN), C likewise, D poisoned with NaN
        std::mt19937 rng(seed);
        double const nan  = std::numeric_limits<double>::quiet_NaN();
        auto         fill = [&](std::vector<int64_t> const& ext,
                        std::vector<int64_t> const& str,
                        hiptensorOperator_t         uop,
                        bool                        allNan) {
            int64_t const        span = std::max<int64_t>(spanOf(ext, str), 1);
            std::vector<uint8_t> raw(span * sizeOf(c.type));
            for(int64_t e = 0; e < span; e++)
            {
                writeElement(raw, c.type, e, nan);
            }
            if(!allNan)
            {
                auto [lo, hi] = domainOf(uop);
                if(c.opReduce == HIPTENSOR_OP_MUL && uop == HIPTENSOR_OP_IDENTITY)
                {
                    lo = 0.97, hi = 1.03; // products stay in range
                }
                std::uniform_real_distribution<double> dist(lo, hi);
                int64_t const                          total = hiptensor_test::elementCount(ext);
                for(int64_t e = 0; e < total; e++)
                {
                    int64_t off = 0, rest = e;
                    for(size_t d = 0; d < ext.size(); d++)
                    {
                        off += (rest % ext[d]) * str[d];
                        rest /= ext[d];
                    }
                    writeElement(raw, c.type, off, dist(rng));
                }
            }
            return raw;
        };
        auto hostA = fill(c.extents, strA, c.opA, c.nanA);
        if(c.nanAt >= 0)
        {
            writeElement(hostA, c.type, c.nanAt, nan);
        }
        auto hostC = fill(extD, strD, c.opC, c.nanC);
        auto hostD = fill(extD, strD, HIPTENSOR_OP_IDENTITY, true);

        void *devA = nullptr, *devC = nullptr, *devD = nullptr, *devW = nullptr;
        CHECK_HIP_ERROR(hipMalloc(&devA, hostA.size()));
        CHECK_HIP_ERROR(hipMalloc(&devC, hostC.size()));
        CHECK_HIP_ERROR(hipMalloc(&devD, hostD.size()));
        CHECK_HIP_ERROR(hipMemcpy(devA, hostA.data(), hostA.size(), hipMemcpyHostToDevice));
        CHECK_HIP_ERROR(hipMemcpy(devC, hostC.data(), hostC.size(), hipMemcpyHostToDevice));
        CHECK_HIP_ERROR(hipMemcpy(devD, hostD.data(), hostD.size(), hipMemcpyHostToDevice));
        if(workspace > 0)
        {
            CHECK_HIP_ERROR(hipMalloc(&devW, workspace));
        }
        auto const           scalarType = scalarTypeOf(c.compute);
        std::vector<uint8_t> alpha(8), beta(8);
        writeElement(alpha, scalarType, 0, c.alpha);
        writeElement(beta, scalarType, 0, c.beta);
        EXPECT_EQ(hiptensorReduce(api.handle,
                                  plan,
                                  alpha.data(),
                                  devA,
                                  beta.data(),
                                  devC,
                                  devD,
                                  devW,
                                  workspace,
                                  nullptr),
                  HIPTENSOR_STATUS_SUCCESS)
            << c.describe();
        CHECK_HIP_ERROR(hipDeviceSynchronize());
        std::vector<uint8_t> result(hostD.size());
        CHECK_HIP_ERROR(hipMemcpy(result.data(), devD, result.size(), hipMemcpyDeviceToHost));
        for(auto* ptr : {devA, devC, devD, devW})
        {
            if(ptr != nullptr)
            {
                CHECK_HIP_ERROR(hipFree(ptr));
            }
        }

        // the reference: f64 over the stored values
        double const     a  = readElement(alpha, scalarType, 0);
        double const     b  = readElement(beta, scalarType, 0);
        double const     uc = c.type == HIPTENSOR_R_64F ? unitRoundoff(HIPTENSOR_R_64F)
                                                        : unitRoundoff(HIPTENSOR_R_32F);
        double const     ud = unitRoundoff(c.type);
        std::vector<int> reduced;
        for(int m = 0; m < rankA; m++)
        {
            if(std::find(c.kept.begin(), c.kept.end(), m) == c.kept.end())
            {
                reduced.push_back(m);
            }
        }
        int64_t nRed = 1;
        for(int m : reduced)
        {
            nRed *= c.extents[m];
        }
        int64_t const nOut = hiptensor_test::elementCount(extD);
        for(int64_t o = 0; o < nOut; o++)
        {
            std::vector<int64_t> coord(rankA, 0);
            int64_t              rest = o, offD = 0;
            for(size_t k = 0; k < c.kept.size(); k++)
            {
                coord[c.kept[k]] = rest % extD[k];
                rest /= extD[k];
                offD += coord[c.kept[k]] * strD[k];
            }
            double acc    = c.opReduce == HIPTENSOR_OP_MUL   ? 1.0
                            : c.opReduce == HIPTENSOR_OP_MAX ? -INFINITY
                            : c.opReduce == HIPTENSOR_OP_MIN ? INFINITY
                                                             : 0.0;
            double sumAbs = 0;
            for(int64_t r = 0; r < nRed; r++)
            {
                int64_t rr = r;
                for(int m : reduced)
                {
                    coord[m] = rr % c.extents[m];
                    rr /= c.extents[m];
                }
                int64_t offA = 0;
                for(int m = 0; m < rankA; m++)
                {
                    offA += coord[m] * strA[m];
                }
                double const x = unary(readElement(hostA, c.type, offA), c.opA);
                acc            = reduceStep(acc, x, c.opReduce);
                sumAbs += std::fabs(x);
            }
            double ref = 0, magnitude = 0;
            if(a != 0)
            {
                ref       = a * acc;
                magnitude = std::fabs(a)
                            * (c.opReduce == HIPTENSOR_OP_ADD ? sumAbs * double(nRed + 4)
                                                              : std::fabs(acc) * double(nRed + 4));
            }
            if(b != 0)
            {
                double const t = b * unary(readElement(hostC, c.type, offD), c.opC);
                ref += t;
                magnitude += 4 * std::fabs(t);
            }
            double const got = readElement(result, c.type, offD);
            double const tol = 2 * ud * std::fabs(ref) + uc * magnitude + subnormalSpacing(c.type);
            double       err;
            if(std::isnan(ref))
            {
                err = std::isnan(got) ? 0 : std::numeric_limits<double>::infinity();
            }
            else
            {
                err = std::isnan(got) ? std::numeric_limits<double>::infinity()
                                      : std::fabs(got - ref) / tol;
            }
            if(err > outcome.worst)
            {
                outcome.worst = err;
                if(err > 1 && outcome.firstBad.empty())
                {
                    std::ostringstream s;
                    s << "output " << o << ": got " << got << ", expected " << ref;
                    outcome.firstBad = s.str();
                }
            }
            outcome.checked++;
        }
        return outcome;
    }

    void expectReductionPasses(RedCase const& c, uint32_t seed)
    {
        auto const outcome = runReduction(c, seed);
        if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "HIPTENSOR_STATUS_ARCH_MISMATCH: no KE kernels for this device";
        }
        ASSERT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << c.describe();
        if(!c.expectKernel.empty())
        {
            EXPECT_NE(outcome.kernel.find(c.expectKernel), std::string::npos)
                << c.describe() << "\nkernel: " << outcome.kernel;
        }
        gCases++;
        gElements += outcome.checked;
        EXPECT_LE(outcome.worst, 1.0) << c.describe() << "\n" << outcome.firstBad;
    }

    struct RedRow
    {
        hiptensorDataType_t          type;
        hiptensorComputeDescriptor_t compute;
    };
    constexpr RedRow kRedRows[] = {{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_16F},
                                   {HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F},
                                   {HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_16BF},
                                   {HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_32F},
                                   {HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                                   {HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F}};

    // A random reduction of rank `rank` (extents 1 to `maxExtent`), keeping a random subset of
    // A's modes in a random order.
    RedCase randomReduction(std::mt19937& rng, RedRow row, int rank, int maxExtent)
    {
        RedCase c;
        c.type    = row.type;
        c.compute = row.compute;
        std::uniform_int_distribution<int> ext(1, maxExtent);
        for(int d = 0; d < rank; d++)
        {
            c.extents.push_back(ext(rng));
        }
        for(int d = 0; d < rank; d++)
        {
            if(std::uniform_int_distribution<int>(0, 1)(rng))
            {
                c.kept.push_back(d);
            }
        }
        std::shuffle(c.kept.begin(), c.kept.end(), rng);
        c.padded   = std::uniform_int_distribution<int>(0, 3)(rng) == 0;
        c.opReduce = kBinaryOps[std::uniform_int_distribution<int>(0, 3)(rng)];
        return c;
    }
} // namespace

// Every row, ranks 1 to 6, random kept subsets (none, some, all) in random orders, every
// reduction operator, with the default workspace (the plan may split) and with none.
TEST(KeReduction, MatchesLoopReference)
{
    std::mt19937 rng(20261230);
    ApiObjects   probe;
    for(auto const& row : kRedRows)
    {
        if(!probe.supports(row.type))
        {
            continue;
        }
        for(int rank = 1; rank <= 6; rank++)
        {
            for(bool workspace : {true, false})
            {
                int const maxExtent = rank <= 2 ? 300 : rank <= 4 ? 12 : 6;
                auto      c         = randomReduction(rng, row, rank, maxExtent);
                c.workspace         = workspace;
                SCOPED_TRACE(c.describe());
                expectReductionPasses(c, static_cast<uint32_t>(rng()));
                if(HasFatalFailure() || IsSkipped())
                {
                    return;
                }
            }
        }
    }
}

// Few outputs over many reduced elements: split over workgroups with the default workspace and
// one launch without workspace; A's fastest mode reduced (groups of threads) or kept (a thread
// per output).
TEST(KeReduction, SplitAndDirect)
{
    struct Shape
    {
        std::vector<int64_t> extents;
        std::vector<int>     kept;
    };
    std::vector<Shape> const shapes
        = {{{1 << 20}, {}}, {{4096, 300}, {1}}, {{300, 4096}, {0}}, {{64, 8, 1000, 3}, {3, 1}}};
    std::mt19937 rng(17);
    for(auto row : {RedRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    RedRow{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F}})
    {
        for(auto const& shape : shapes)
        {
            for(auto op : kBinaryOps)
            {
                for(bool workspace : {true, false})
                {
                    RedCase c;
                    c.type         = row.type;
                    c.compute      = row.compute;
                    c.extents      = shape.extents;
                    c.kept         = shape.kept;
                    c.opReduce     = op;
                    c.workspace    = workspace;
                    c.expectKernel = workspace ? "ke-reduce|" : "|s1";
                    SCOPED_TRACE(c.describe());
                    expectReductionPasses(c, static_cast<uint32_t>(rng()));
                    if(HasFatalFailure() || IsSkipped())
                    {
                        return;
                    }
                }
            }
        }
    }
    // the first shape splits when it may
    RedCase c;
    c.extents          = shapes[0].extents;
    c.expectKernel     = "|s1";
    auto const outcome = runReduction(c, 1);
    ASSERT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(outcome.kernel.find("|s1"), std::string::npos)
        << "a reduction of 2^20 elements into one output should split; kernel " << outcome.kernel;
}

// A is not read when alpha is zero, nor C when beta is zero (their buffers hold NaN).
TEST(KeReduction, ZeroScalesDoNotReadTheirTensors)
{
    std::mt19937 rng(3);
    for(bool zeroAlpha : {true, false})
    {
        for(bool workspace : {true, false})
        {
            RedCase c;
            c.extents   = {200, 37, 5};
            c.kept      = {2, 0};
            c.workspace = workspace;
            if(zeroAlpha)
            {
                c.alpha = 0, c.nanA = true;
            }
            else
            {
                c.beta = 0, c.nanC = true;
            }
            SCOPED_TRACE(c.describe());
            expectReductionPasses(c, static_cast<uint32_t>(rng()));
        }
    }
}

// Every unary operator on A and on C, f32 and f64.
TEST(KeReduction, UnaryOperators)
{
    std::mt19937 rng(9);
    ApiObjects   probe;
    for(auto row : {RedRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    RedRow{HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F}})
    {
        if(!probe.supports(row.type))
        {
            continue;
        }
        for(auto op : kUnaryOps)
        {
            RedCase c;
            c.type     = row.type;
            c.compute  = row.compute;
            c.extents  = {33, 7, 9};
            c.kept     = {1};
            c.opA      = op;
            c.opC      = op;
            c.opReduce = HIPTENSOR_OP_ADD;
            SCOPED_TRACE(c.describe());
            expectReductionPasses(c, static_cast<uint32_t>(rng()));
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
        }
    }
}

// A NaN in A reaches D for every reduction operator (MAX and MIN propagate it).
TEST(KeReduction, NaNPropagates)
{
    for(auto op : kBinaryOps)
    {
        for(bool workspace : {true, false})
        {
            RedCase c;
            c.extents   = {1 << 16, 2};
            c.kept      = {1};
            c.opReduce  = op;
            c.workspace = workspace;
            c.nanAt     = 12345; // in output 0
            SCOPED_TRACE(c.describe());
            expectReductionPasses(c, 7);
        }
    }
}

// ------------------------------------------------------------------------------- contractions
namespace
{
    using cplx = std::complex<double>;

    bool isComplexType(hiptensorDataType_t type)
    {
        return type == HIPTENSOR_C_32F || type == HIPTENSOR_C_64F;
    }

    size_t elementSize(hiptensorDataType_t type)
    {
        return type == HIPTENSOR_C_64F ? 16 : type == HIPTENSOR_C_32F ? 8 : sizeOf(type);
    }

    cplx readValue(std::vector<uint8_t> const& raw, hiptensorDataType_t type, int64_t i)
    {
        if(type == HIPTENSOR_C_64F)
        {
            double v[2];
            std::memcpy(v, raw.data() + i * 16, 16);
            return {v[0], v[1]};
        }
        if(type == HIPTENSOR_C_32F)
        {
            float v[2];
            std::memcpy(v, raw.data() + i * 8, 8);
            return {v[0], v[1]};
        }
        return {readElement(raw, type, i), 0.0};
    }

    void writeValue(std::vector<uint8_t>& raw, hiptensorDataType_t type, int64_t i, cplx x)
    {
        if(type == HIPTENSOR_C_64F)
        {
            double v[2] = {x.real(), x.imag()};
            std::memcpy(raw.data() + i * 16, v, 16);
        }
        else if(type == HIPTENSOR_C_32F)
        {
            float v[2] = {static_cast<float>(x.real()), static_cast<float>(x.imag())};
            std::memcpy(raw.data() + i * 8, v, 8);
        }
        else
        {
            writeElement(raw, type, i, x.real());
        }
    }

    // An operand rounded once to a 16-bit compute type.
    double roundToCompute(double y, hiptensorComputeDescriptor_t compute)
    {
        if(compute == HIPTENSOR_COMPUTE_DESC_16F)
        {
            return static_cast<double>(static_cast<_Float16>(y));
        }
        if(compute == HIPTENSOR_COMPUTE_DESC_16BF)
        {
            uint32_t u = static_cast<uint32_t>(floatToBf16(static_cast<float>(y))) << 16;
            float    f;
            std::memcpy(&f, &u, 4);
            return f;
        }
        return y;
    }

    // The result of a unary operator on an element of 16-bit data, rounded to its type (the
    // operators of C and D).
    double roundOpResult(double y, hiptensorDataType_t type, hiptensorOperator_t op)
    {
        if(op == HIPTENSOR_OP_IDENTITY)
        {
            return y;
        }
        return type == HIPTENSOR_R_16F    ? roundToCompute(y, HIPTENSOR_COMPUTE_DESC_16F)
               : type == HIPTENSOR_R_16BF ? roundToCompute(y, HIPTENSOR_COMPUTE_DESC_16BF)
                                          : y;
    }

    // A contraction: modes 'a'.. (M), 'i'.. (N), 'p'.. (K); each tensor lists its
    // modes in its own order.
    struct ConCase
    {
        hiptensorDataType_t          type    = HIPTENSOR_R_32F;
        hiptensorComputeDescriptor_t compute = HIPTENSOR_COMPUTE_DESC_32F;
        std::map<int32_t, int64_t>   extent; // per mode
        std::vector<int32_t>         modesA, modesB, modesC, modesD;
        bool                         hasC   = true;
        bool                         padded = false;
        hiptensorOperator_t          opA = HIPTENSOR_OP_IDENTITY, opB = HIPTENSOR_OP_IDENTITY,
                            opC = HIPTENSOR_OP_IDENTITY;
        cplx alpha = {1.5, 0}, beta = {-0.5, 0};
        bool nanAB = false, nanC = false; // fill with NaN (their scale is zero)
        // the plan preference
        hiptensorAlgo_t      algo      = HIPTENSOR_ALGO_DEFAULT;
        int32_t              rank      = 0;
        hiptensorCacheMode_t cacheMode = HIPTENSOR_CACHE_MODE_PEDANTIC;

        std::string describe() const
        {
            std::ostringstream s;
            auto               list = [&](char const* name, std::vector<int32_t> const& m) {
                s << " " << name << "[";
                for(auto x : m)
                {
                    s << char(x) << extent.at(x) << " ";
                }
                s << "]";
            };
            s << "type " << type << " compute " << compute;
            list("A", modesA);
            list("B", modesB);
            if(hasC)
            {
                list("C", modesC);
            }
            list("D", modesD);
            s << " padded " << padded << " ops " << opA << "," << opB << "," << opC << " alpha "
              << alpha << " beta " << beta;
            return s.str();
        }
    };

    // `shared`: the API objects of earlier runs (their handle's plan cache), else new ones.
    Outcome runContraction(ConCase const& c, uint32_t seed, ApiObjects* shared = nullptr)
    {
        Outcome     outcome;
        ApiObjects  own;
        ApiObjects& api       = shared != nullptr ? *shared : own;
        auto        extentsOf = [&](std::vector<int32_t> const& modes) {
            std::vector<int64_t> e;
            for(auto m : modes)
            {
                e.push_back(c.extent.at(m));
            }
            return e;
        };
        auto const eA = extentsOf(c.modesA), eB = extentsOf(c.modesB), eC = extentsOf(c.modesC),
                   eD = extentsOf(c.modesD);
        auto const sA = stridesOf(eA, c.padded), sB = stridesOf(eB, c.padded),
                   sC = stridesOf(eC, c.padded), sD = stridesOf(eD, c.padded);
        auto dA = api.tensor(eA, sA, c.type), dB = api.tensor(eB, sB, c.type),
             dD                                = api.tensor(eD, sD, c.type);
        hiptensorTensorDescriptor_t    dC      = c.hasC ? api.tensor(eC, sC, c.type) : nullptr;
        hiptensorOperationDescriptor_t op      = nullptr;
        auto const                     created = hiptensorCreateContraction(api.handle,
                                                        &op,
                                                        dA,
                                                        c.modesA.data(),
                                                        c.opA,
                                                        dB,
                                                        c.modesB.data(),
                                                        c.opB,
                                                        dC,
                                                        c.hasC ? c.modesC.data() : nullptr,
                                                        c.opC,
                                                        dD,
                                                        c.modesD.data(),
                                                        c.compute);
        api.keep(op);
        if(created != HIPTENSOR_STATUS_SUCCESS)
        {
            outcome.planStatus = created;
            return outcome;
        }
        // the preference's default workspace estimate, as the API's users take it
        hiptensorPlanPreference_t pref = nullptr;
        CHECK_HIPTENSOR_ERROR(
            hiptensorCreatePlanPreference(api.handle, &pref, c.algo, HIPTENSOR_JIT_MODE_NONE));
        CHECK_HIPTENSOR_ERROR(hiptensorPlanPreferenceSetAttribute(
            api.handle, pref, HIPTENSOR_PLAN_PREFERENCE_KERNEL_RANK, &c.rank, sizeof(c.rank)));
        CHECK_HIPTENSOR_ERROR(
            hiptensorPlanPreferenceSetAttribute(api.handle,
                                                pref,
                                                HIPTENSOR_PLAN_PREFERENCE_CACHE_MODE,
                                                &c.cacheMode,
                                                sizeof(c.cacheMode)));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(hiptensorEstimateWorkspaceSize(
                      api.handle, op, pref, HIPTENSOR_WORKSPACE_DEFAULT, &workspaceSize),
                  HIPTENSOR_STATUS_SUCCESS);
        hiptensorPlan_t plan = nullptr;
        {
            std::scoped_lock lock(gKernelMutex);
            gLastKernel.clear();
            gLastSelection.clear();
        }
        outcome.planStatus = hiptensorCreatePlan(api.handle, &plan, op, pref, workspaceSize);
        static_cast<void>(hiptensorDestroyPlanPreference(pref));
        if(plan != nullptr)
        {
            api.plans.push_back(plan);
        }
        {
            std::scoped_lock lock(gKernelMutex);
            outcome.kernel    = gLastKernel;
            outcome.selection = gLastSelection;
        }
        if(outcome.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return outcome;
        }

        std::mt19937 rng(seed);
        double const nan     = std::numeric_limits<double>::quiet_NaN();
        bool const   complex = isComplexType(c.type);
        auto         fill    = [&](std::vector<int64_t> const& ext,
                        std::vector<int64_t> const& str,
                        hiptensorOperator_t         uop,
                        bool                        allNan) {
            int64_t const        span = std::max<int64_t>(spanOf(ext, str), 1);
            std::vector<uint8_t> raw(span * elementSize(c.type));
            for(int64_t e = 0; e < span; e++)
            {
                writeValue(raw, c.type, e, {nan, nan});
            }
            if(allNan)
            {
                return raw;
            }
            auto const [lo, hi] = domainOf(complex ? HIPTENSOR_OP_IDENTITY : uop);
            std::uniform_real_distribution<double> dist(lo, hi);
            int64_t const                          total = hiptensor_test::elementCount(ext);
            for(int64_t e = 0; e < total; e++)
            {
                int64_t off = 0, rest = e;
                for(size_t d = 0; d < ext.size(); d++)
                {
                    off += (rest % ext[d]) * str[d];
                    rest /= ext[d];
                }
                writeValue(raw, c.type, off, {dist(rng), complex ? dist(rng) : 0.0});
            }
            return raw;
        };
        auto hostA = fill(eA, sA, c.opA, c.nanAB);
        auto hostB = fill(eB, sB, c.opB, c.nanAB);
        auto hostC = c.hasC ? fill(eC, sC, c.opC, c.nanC) : std::vector<uint8_t>();
        auto hostD = fill(eD, sD, HIPTENSOR_OP_IDENTITY, true);

        // the workspace holds NaN: what the kernels read of it they wrote first
        std::vector<uint8_t> hostW(workspaceSize, 0xff);
        std::vector<void*>   dev;
        for(auto* h : {&hostA, &hostB, &hostC, &hostD, &hostW})
        {
            void* p = nullptr;
            if(!h->empty())
            {
                CHECK_HIP_ERROR(hipMalloc(&p, h->size()));
                CHECK_HIP_ERROR(hipMemcpy(p, h->data(), h->size(), hipMemcpyHostToDevice));
            }
            dev.push_back(p);
        }
        // scalars of the operation's scalar type
        hiptensorDataType_t const scalarType
            = c.type == HIPTENSOR_C_32F                 ? HIPTENSOR_C_32F
              : c.type == HIPTENSOR_C_64F               ? HIPTENSOR_C_64F
              : c.compute == HIPTENSOR_COMPUTE_DESC_64F ? HIPTENSOR_R_64F
              : (c.type == HIPTENSOR_R_64F && c.compute == HIPTENSOR_COMPUTE_DESC_32F)
                  ? HIPTENSOR_R_32F
              : c.compute == HIPTENSOR_COMPUTE_DESC_16F  ? HIPTENSOR_R_16F
              : c.compute == HIPTENSOR_COMPUTE_DESC_16BF ? HIPTENSOR_R_16BF
                                                         : HIPTENSOR_R_32F;
        std::vector<uint8_t> alpha(16), beta(16);
        writeValue(alpha, scalarType, 0, c.alpha);
        writeValue(beta, scalarType, 0, c.beta);
        EXPECT_EQ(hiptensorContract(api.handle,
                                    plan,
                                    alpha.data(),
                                    dev[0],
                                    dev[1],
                                    c.hasC ? beta.data() : nullptr,
                                    dev[2],
                                    dev[3],
                                    dev[4],
                                    workspaceSize,
                                    nullptr),
                  HIPTENSOR_STATUS_SUCCESS)
            << c.describe();
        CHECK_HIP_ERROR(hipDeviceSynchronize());
        std::vector<uint8_t> result(hostD.size());
        CHECK_HIP_ERROR(hipMemcpy(result.data(), dev[3], result.size(), hipMemcpyDeviceToHost));
        for(auto* p : dev)
        {
            if(p != nullptr)
            {
                CHECK_HIP_ERROR(hipFree(p));
            }
        }

        // the reference: complex f64 over the stored values
        cplx const a   = readValue(alpha, scalarType, 0);
        cplx const b   = c.hasC ? readValue(beta, scalarType, 0) : cplx(0, 0);
        bool const f64 = c.type == HIPTENSOR_R_64F || c.type == HIPTENSOR_C_64F
                         || c.compute == HIPTENSOR_COMPUTE_DESC_64F
                         || c.compute == HIPTENSOR_COMPUTE_DESC_C64F;
        double const uc = f64 ? unitRoundoff(HIPTENSOR_R_64F) : unitRoundoff(HIPTENSOR_R_32F);
        hiptensorDataType_t const realType = c.type == HIPTENSOR_C_32F   ? HIPTENSOR_R_32F
                                             : c.type == HIPTENSOR_C_64F ? HIPTENSOR_R_64F
                                                                         : c.type;
        double const              ud       = unitRoundoff(realType);
        std::vector<int32_t>      kModes;
        for(auto m : c.modesA)
        {
            if(std::find(c.modesD.begin(), c.modesD.end(), m) == c.modesD.end())
            {
                kModes.push_back(m);
            }
        }
        int64_t nK = 1;
        for(auto m : kModes)
        {
            nK *= c.extent.at(m);
        }
        // an element transformed by its operator; the operands of the products (not C) are
        // rounded once to a 16-bit compute type
        auto operand = [&](std::vector<uint8_t> const& raw,
                           int64_t                     off,
                           hiptensorOperator_t         uop,
                           bool                        product) {
            cplx x = readValue(raw, c.type, off);
            if(complex)
            {
                return uop == HIPTENSOR_OP_CONJ ? std::conj(x) : x;
            }
            double const y = unary(x.real(), uop);
            return cplx(product ? roundToCompute(y, c.compute) : roundOpResult(y, c.type, uop), 0);
        };
        int64_t const nOut = hiptensor_test::elementCount(eD);
        for(int64_t o = 0; o < nOut; o++)
        {
            std::map<int32_t, int64_t> idx;
            int64_t                    rest = o, offD = 0;
            for(size_t d = 0; d < c.modesD.size(); d++)
            {
                idx[c.modesD[d]] = rest % eD[d];
                rest /= eD[d];
                offD += idx[c.modesD[d]] * sD[d];
            }
            cplx   sum = 0;
            double S   = 0;
            if(a != cplx(0, 0))
            {
                for(int64_t r = 0; r < nK; r++)
                {
                    int64_t rr = r;
                    for(auto m : kModes)
                    {
                        idx[m] = rr % c.extent.at(m);
                        rr /= c.extent.at(m);
                    }
                    int64_t offA = 0, offB = 0;
                    for(size_t d = 0; d < c.modesA.size(); d++)
                    {
                        offA += idx[c.modesA[d]] * sA[d];
                    }
                    for(size_t d = 0; d < c.modesB.size(); d++)
                    {
                        offB += idx[c.modesB[d]] * sB[d];
                    }
                    cplx const x = operand(hostA, offA, c.opA, true),
                               y = operand(hostB, offB, c.opB, true);
                    sum += x * y;
                    S += std::abs(x) * std::abs(y);
                }
            }
            cplx   ref        = a != cplx(0, 0) ? a * sum : cplx(0, 0);
            double cMagnitude = 0;
            if(c.hasC && b != cplx(0, 0))
            {
                int64_t offC = 0;
                for(size_t d = 0; d < c.modesC.size(); d++)
                {
                    offC += idx[c.modesC[d]] * sC[d];
                }
                cplx const t = b * operand(hostC, offC, c.opC, false);
                ref += t;
                cMagnitude = std::abs(t);
            }
            cplx const   got = readValue(result, c.type, offD);
            double const tol = 4 * double(nK + 4) * uc * std::abs(a) * S + 2 * ud * std::abs(ref)
                               + 8 * uc * cMagnitude + 2 * subnormalSpacing(realType);
            double const err = (std::isnan(got.real()) || std::isnan(got.imag()))
                                   ? std::numeric_limits<double>::infinity()
                                   : std::abs(got - ref) / tol;
            if(err > outcome.worst)
            {
                outcome.worst = err;
                if(err > 1 && outcome.firstBad.empty())
                {
                    std::ostringstream s;
                    s << "output " << o << ": got " << got << ", expected " << ref;
                    outcome.firstBad = s.str();
                }
            }
            outcome.checked++;
        }
        return outcome;
    }

    // Plans and checks `c`; false when the device or the API refuses it (skipped).
    bool expectContractionPasses(ConCase const& c, uint32_t seed)
    {
        ApiObjects probe;
        if(!probe.supports(c.type))
        {
            return false; // no tensors of this data type on the device
        }
        auto const outcome = runContraction(c, seed);
        if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            return false; // no contractions of this compute type on the device
        }
        EXPECT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << c.describe();
        if(outcome.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return false;
        }
        EXPECT_TRUE(outcome.kernel.rfind("ke-gett", 0) == 0
                    || outcome.kernel.rfind("ke-gemm", 0) == 0)
            << c.describe() << "\nkernel: " << outcome.kernel;
        gCases++;
        gElements += outcome.checked;
        EXPECT_LE(outcome.worst, 1.0) << c.describe() << "\n" << outcome.firstBad;
        return true;
    }

    struct ConRow
    {
        hiptensorDataType_t          type;
        hiptensorComputeDescriptor_t compute;
    };
    constexpr ConRow kConRows[] = {{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_16F},
                                   {HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F},
                                   {HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_16BF},
                                   {HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_32F},
                                   {HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_16F},
                                   {HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_16BF},
                                   {HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                                   {HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_32F},
                                   {HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F},
                                   {HIPTENSOR_C_32F, HIPTENSOR_COMPUTE_DESC_C32F},
                                   {HIPTENSOR_C_64F, HIPTENSOR_COMPUTE_DESC_C64F}};

    // A random contraction: 1 to `maxModes` M and N modes and 0 to `maxModes` K modes of extents 2
    // to `maxExtent`, each tensor in a random order (C in D's order or its own). The API refuses
    // batch modes (shared by A, B and D), so there are none.
    ConCase randomContraction(std::mt19937& rng, ConRow row, int maxExtent, int maxModes = 3)
    {
        ConCase c;
        c.type    = row.type;
        c.compute = row.compute;
        auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
        std::vector<int32_t> m, n, k;
        for(int i = pick(1, maxModes); i > 0; i--)
        {
            m.push_back('a' + int(m.size()));
        }
        for(int i = pick(1, maxModes); i > 0; i--)
        {
            n.push_back('i' + int(n.size()));
        }
        for(int i = pick(0, maxModes); i > 0; i--)
        {
            k.push_back('p' + int(k.size()));
        }
        for(auto group : {&m, &n, &k})
        {
            for(auto x : *group)
            {
                c.extent[x] = pick(2, maxExtent);
            }
        }
        auto join = [](std::initializer_list<std::vector<int32_t> const*> parts) {
            std::vector<int32_t> out;
            for(auto* p : parts)
            {
                out.insert(out.end(), p->begin(), p->end());
            }
            return out;
        };
        c.modesA = join({&m, &k});
        c.modesB = join({&n, &k});
        c.modesD = join({&m, &n});
        std::shuffle(c.modesA.begin(), c.modesA.end(), rng);
        std::shuffle(c.modesB.begin(), c.modesB.end(), rng);
        std::shuffle(c.modesD.begin(), c.modesD.end(), rng);
        c.modesC = c.modesD;
        if(pick(0, 1))
        {
            std::shuffle(c.modesC.begin(), c.modesC.end(), rng);
        }
        c.hasC   = pick(0, 3) != 0;
        c.padded = pick(0, 3) == 0;
        if(isComplexType(c.type))
        {
            c.alpha = {1.5, -0.5};
            c.beta  = {-0.5, 0.25};
            c.opA   = pick(0, 1) ? HIPTENSOR_OP_CONJ : HIPTENSOR_OP_IDENTITY;
            c.opB   = pick(0, 1) ? HIPTENSOR_OP_CONJ : HIPTENSOR_OP_IDENTITY;
            c.opC   = pick(0, 1) ? HIPTENSOR_OP_CONJ : HIPTENSOR_OP_IDENTITY;
        }
        return c;
    }
} // namespace

// Every row, random M, N and K modes in random orders, with and without C, padded or not: small
// extents with up to three modes per group, and one mode per group with extents up to 130 (ragged
// edges of several tiles).
TEST(KeContraction, MatchesLoopReference)
{
    std::mt19937 rng(20261231);
    int          rows = 0;
    for(auto const& row : kConRows)
    {
        bool ran = false;
        for(int i = 0; i < 12; i++)
        {
            auto c = i < 8 ? randomContraction(rng, row, 5) : randomContraction(rng, row, 130, 1);
            SCOPED_TRACE(c.describe());
            ran = expectContractionPasses(c, static_cast<uint32_t>(rng())) || ran;
            if(HasFatalFailure())
            {
                return;
            }
        }
        rows += ran;
    }
    EXPECT_GT(rows, 0) << "no contraction row ran on this device";
}

// The doc's non-canonical patterns (interleaved K, permuted output, mismatched K order, one
// operand permuted) and the canonical one, at a medium size.
TEST(KeContraction, LayoutPatterns)
{
    // A, B, D mode orders over M = {a, b}, N = {i, j}, K = {p, q}
    struct Pattern
    {
        std::vector<int32_t> a, b, d;
    };
    std::vector<Pattern> const patterns = {
        {{'a', 'p', 'b', 'q'}, {'i', 'p', 'j', 'q'}, {'a', 'i', 'b', 'j'}}, // P1
        {{'a', 'p', 'b', 'q'}, {'i', 'p', 'j', 'q'}, {'a', 'b', 'i', 'j'}}, // P2
        {{'a', 'b', 'p', 'q'}, {'i', 'j', 'p', 'q'}, {'a', 'i', 'b', 'j'}}, // P3
        {{'a', 'b', 'p', 'q'}, {'i', 'j', 'q', 'p'}, {'a', 'b', 'i', 'j'}}, // P4
        {{'a', 'p', 'b', 'q'}, {'i', 'j', 'p', 'q'}, {'a', 'b', 'i', 'j'}}, // P5
        {{'a', 'b', 'p', 'q'}, {'i', 'j', 'p', 'q'}, {'a', 'b', 'i', 'j'}}, // canonical
    };
    std::mt19937 rng(4);
    for(auto row : {ConRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F}})
    {
        for(auto const& pattern : patterns)
        {
            ConCase c;
            c.type    = row.type;
            c.compute = row.compute;
            c.extent  = {{'a', 24}, {'b', 9}, {'i', 20}, {'j', 7}, {'p', 12}, {'q', 5}};
            c.modesA  = pattern.a;
            c.modesB  = pattern.b;
            c.modesD  = pattern.d;
            c.modesC  = pattern.d;
            SCOPED_TRACE(c.describe());
            expectContractionPasses(c, static_cast<uint32_t>(rng()));
        }
    }
}

// Every unary operator on A, B and C (f32 and f64; f16 and bf16 with a 32F compute type, which
// keeps the operators' results of A and B in f32 and rounds C's to its type), and zero scales
// whose tensors hold NaN.
TEST(KeContraction, OperatorsAndZeroScales)
{
    std::mt19937 rng(8);
    for(auto row : {ConRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F},
                    ConRow{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_32F}})
    {
        for(auto op : kUnaryOps)
        {
            auto c = randomContraction(rng, row, 6);
            c.hasC = true;
            c.opA  = op;
            c.opB  = op;
            c.opC  = op;
            SCOPED_TRACE(c.describe());
            expectContractionPasses(c, static_cast<uint32_t>(rng()));
        }
        for(bool zeroAlpha : {true, false})
        {
            auto c = randomContraction(rng, row, 6);
            c.hasC = true;
            if(zeroAlpha)
            {
                c.alpha = 0, c.nanAB = true;
            }
            else
            {
                c.beta = 0, c.nanC = true;
            }
            SCOPED_TRACE(c.describe());
            expectContractionPasses(c, static_cast<uint32_t>(rng()));
        }
    }
}

namespace
{
    // The base name of the device's architecture, e.g. "gfx942".
    std::string deviceArch()
    {
        int             device = 0;
        hipDeviceProp_t props{};
        CHECK_HIP_ERROR(hipGetDevice(&device));
        CHECK_HIP_ERROR(hipGetDeviceProperties(&props, device));
        std::string arch = props.gcnArchName;
        return arch.substr(0, arch.find(':'));
    }

    // The matrix-core family the kernels use on `arch` for a real contraction row: MFMA on gfx9
    // (gfx908: f16 and f32 operands only), WMMA for f16 and bf16 operands on gfx11 and gfx12 (not
    // gfx125x), FMAs otherwise. The operands are of the compute type when it is 16-bit, else of
    // the data's type.
    std::string atomFamily(std::string const& arch, ConRow row)
    {
        bool const f16
            = row.compute == HIPTENSOR_COMPUTE_DESC_16F
              || (row.type == HIPTENSOR_R_16F && row.compute == HIPTENSOR_COMPUTE_DESC_32F);
        bool const bf16
            = row.compute == HIPTENSOR_COMPUTE_DESC_16BF
              || (row.type == HIPTENSOR_R_16BF && row.compute == HIPTENSOR_COMPUTE_DESC_32F);
        bool const f32 = !f16 && !bf16 && row.type == HIPTENSOR_R_32F;
        if(arch == "gfx90a" || arch == "gfx942" || arch == "gfx950")
        {
            return "mfma";
        }
        if(arch == "gfx908")
        {
            return f16 || f32 ? "mfma" : "fma";
        }
        if((arch.rfind("gfx11", 0) == 0 || arch == "gfx1200" || arch == "gfx1201") && (f16 || bf16))
        {
            return "wmma";
        }
        return "fma";
    }
} // namespace

// Real contractions use the target's matrix cores: MFMA on gfx9 (gfx908: f16 and f32 only), WMMA
// for f16 and bf16 operands on gfx11 and gfx12 (not gfx125x), FMAs otherwise; the kernel name
// says which.
TEST(KeContraction, UsesTheMatrixCores)
{
    std::string const arch     = deviceArch();
    auto              expected = [&arch](hiptensorComputeDescriptor_t compute) {
        ConRow row{compute == HIPTENSOR_COMPUTE_DESC_16F    ? HIPTENSOR_R_16F
                                : compute == HIPTENSOR_COMPUTE_DESC_16BF ? HIPTENSOR_R_16BF
                                : compute == HIPTENSOR_COMPUTE_DESC_64F  ? HIPTENSOR_R_64F
                                                                         : HIPTENSOR_R_32F,
                   compute};
        return atomFamily(arch, row);
    };
    std::mt19937 rng(12);
    int          checked = 0;
    for(auto row : {ConRow{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_16F},
                    ConRow{HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_16BF},
                    ConRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F}})
    {
        ApiObjects probe;
        if(!probe.supports(row.type))
        {
            continue;
        }
        auto       c       = randomContraction(rng, row, 40, 1);
        auto const outcome = runContraction(c, static_cast<uint32_t>(rng()));
        if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            continue;
        }
        ASSERT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << c.describe();
        EXPECT_EQ(outcome.kernel.rfind("ke-gett|" + expected(row.compute) + "-", 0), 0u)
            << arch << ": " << c.describe() << "\nkernel: " << outcome.kernel;
        EXPECT_LE(outcome.worst, 1.0) << c.describe() << "\n" << outcome.firstBad;
        checked++;
    }
    EXPECT_GT(checked, 0);
}

// ------------------------------------------------------------------------- trinary contractions
namespace
{
    // A trinary contraction E = alpha opA(A) opB(B) opC(C) + beta opD(D): modes 'a'.. (A, E),
    // 'i'.. (B, E), 'u'.. (C, E), 'p'.. (A, B: contracted by the first step), 'r'.. (A, C) and
    // 'x'.. (B, C) (contracted by the second); each tensor lists its modes in its own order.
    struct TriCase
    {
        hiptensorDataType_t          type    = HIPTENSOR_R_32F;
        hiptensorComputeDescriptor_t compute = HIPTENSOR_COMPUTE_DESC_32F;
        std::map<int32_t, int64_t>   extent; // per mode
        std::vector<int32_t>         modesA, modesB, modesC, modesD, modesE;
        bool                         hasD   = true;
        bool                         padded = false;
        hiptensorOperator_t          opA = HIPTENSOR_OP_IDENTITY, opB = HIPTENSOR_OP_IDENTITY,
                            opC = HIPTENSOR_OP_IDENTITY, opD = HIPTENSOR_OP_IDENTITY;
        cplx alpha = {1.5, 0}, beta = {-0.5, 0};
        bool nanABC = false, nanD = false; // fill with NaN (their scale is zero)
        // the workspace: the default estimate, or that less one byte
        bool shortWorkspace = false;

        std::string describe() const
        {
            std::ostringstream s;
            auto               list = [&](char const* name, std::vector<int32_t> const& m) {
                s << " " << name << "[";
                for(auto x : m)
                {
                    s << char(x) << extent.at(x) << " ";
                }
                s << "]";
            };
            s << "type " << type << " compute " << compute;
            list("A", modesA);
            list("B", modesB);
            list("C", modesC);
            if(hasD)
            {
                list("D", modesD);
            }
            list("E", modesE);
            s << " padded " << padded << " ops " << opA << "," << opB << "," << opC << "," << opD
              << " alpha " << alpha << " beta " << beta;
            return s.str();
        }
    };

    bool hasMode(std::vector<int32_t> const& modes, int32_t m)
    {
        return std::find(modes.begin(), modes.end(), m) != modes.end();
    }

    Outcome runTrinary(TriCase const& c, uint32_t seed)
    {
        Outcome    outcome;
        ApiObjects api;
        auto       extentsOf = [&](std::vector<int32_t> const& modes) {
            std::vector<int64_t> e;
            for(auto m : modes)
            {
                e.push_back(c.extent.at(m));
            }
            return e;
        };
        auto const eA = extentsOf(c.modesA), eB = extentsOf(c.modesB), eC = extentsOf(c.modesC),
                   eD = extentsOf(c.modesD), eE = extentsOf(c.modesE);
        auto const sA = stridesOf(eA, c.padded), sB = stridesOf(eB, c.padded),
                   sC = stridesOf(eC, c.padded), sD = stridesOf(eD, c.padded),
                   sE = stridesOf(eE, c.padded);
        auto dA = api.tensor(eA, sA, c.type), dB = api.tensor(eB, sB, c.type),
             dC = api.tensor(eC, sC, c.type), dE = api.tensor(eE, sE, c.type);
        hiptensorTensorDescriptor_t    dD      = c.hasD ? api.tensor(eD, sD, c.type) : nullptr;
        hiptensorOperationDescriptor_t op      = nullptr;
        auto const                     created = hiptensorCreateContractionTrinary(api.handle,
                                                               &op,
                                                               dA,
                                                               c.modesA.data(),
                                                               c.opA,
                                                               dB,
                                                               c.modesB.data(),
                                                               c.opB,
                                                               dC,
                                                               c.modesC.data(),
                                                               c.opC,
                                                               dD,
                                                               c.hasD ? c.modesD.data() : nullptr,
                                                               c.opD,
                                                               dE,
                                                               c.modesE.data(),
                                                               c.compute);
        api.keep(op);
        if(created != HIPTENSOR_STATUS_SUCCESS)
        {
            outcome.planStatus = created;
            return outcome;
        }
        uint64_t workspace = 0;
        EXPECT_EQ(api.estimate(op, workspace), HIPTENSOR_STATUS_SUCCESS);
        hiptensorPlan_t plan = nullptr;
        {
            std::scoped_lock lock(gKernelMutex);
            gLastKernel.clear();
        }
        outcome.planStatus = api.plan(op, plan, workspace);
        {
            std::scoped_lock lock(gKernelMutex);
            outcome.kernel = gLastKernel;
        }
        if(outcome.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return outcome;
        }
        uint64_t planWorkspace = 0;
        EXPECT_EQ(hiptensorPlanGetAttribute(api.handle,
                                            plan,
                                            HIPTENSOR_PLAN_REQUIRED_WORKSPACE,
                                            &planWorkspace,
                                            sizeof(planWorkspace)),
                  HIPTENSOR_STATUS_SUCCESS);
        EXPECT_GT(planWorkspace, 0u) << c.describe();

        std::mt19937 rng(seed);
        double const nan     = std::numeric_limits<double>::quiet_NaN();
        bool const   complex = isComplexType(c.type);
        auto         fill    = [&](std::vector<int64_t> const& ext,
                        std::vector<int64_t> const& str,
                        hiptensorOperator_t         uop,
                        bool                        allNan) {
            int64_t const        span = std::max<int64_t>(spanOf(ext, str), 1);
            std::vector<uint8_t> raw(span * elementSize(c.type));
            for(int64_t e = 0; e < span; e++)
            {
                writeValue(raw, c.type, e, {nan, nan});
            }
            if(allNan)
            {
                return raw;
            }
            auto const [lo, hi] = domainOf(complex ? HIPTENSOR_OP_IDENTITY : uop);
            std::uniform_real_distribution<double> dist(lo, hi);
            int64_t const                          total = hiptensor_test::elementCount(ext);
            for(int64_t e = 0; e < total; e++)
            {
                int64_t off = 0, rest = e;
                for(size_t d = 0; d < ext.size(); d++)
                {
                    off += (rest % ext[d]) * str[d];
                    rest /= ext[d];
                }
                writeValue(raw, c.type, off, {dist(rng), complex ? dist(rng) : 0.0});
            }
            return raw;
        };
        auto hostA = fill(eA, sA, c.opA, c.nanABC);
        auto hostB = fill(eB, sB, c.opB, c.nanABC);
        auto hostC = fill(eC, sC, c.opC, c.nanABC);
        auto hostD = c.hasD ? fill(eD, sD, c.opD, c.nanD) : std::vector<uint8_t>();
        auto hostE = fill(eE, sE, HIPTENSOR_OP_IDENTITY, true);
        // the workspace holds NaN: the kernels write all of T before reading it
        std::vector<uint8_t> hostW(planWorkspace, 0xff);

        std::vector<void*> dev;
        for(auto* h : {&hostA, &hostB, &hostC, &hostD, &hostE, &hostW})
        {
            void* p = nullptr;
            if(!h->empty())
            {
                CHECK_HIP_ERROR(hipMalloc(&p, h->size()));
                CHECK_HIP_ERROR(hipMemcpy(p, h->data(), h->size(), hipMemcpyHostToDevice));
            }
            dev.push_back(p);
        }
        hiptensorDataType_t const scalarType
            = c.type == HIPTENSOR_C_32F                 ? HIPTENSOR_C_32F
              : c.type == HIPTENSOR_C_64F               ? HIPTENSOR_C_64F
              : c.compute == HIPTENSOR_COMPUTE_DESC_64F ? HIPTENSOR_R_64F
              : (c.type == HIPTENSOR_R_64F && c.compute == HIPTENSOR_COMPUTE_DESC_32F)
                  ? HIPTENSOR_R_32F
              : c.compute == HIPTENSOR_COMPUTE_DESC_16F  ? HIPTENSOR_R_16F
              : c.compute == HIPTENSOR_COMPUTE_DESC_16BF ? HIPTENSOR_R_16BF
                                                         : HIPTENSOR_R_32F;
        std::vector<uint8_t> alpha(16), beta(16);
        writeValue(alpha, scalarType, 0, c.alpha);
        writeValue(beta, scalarType, 0, c.beta);
        auto const executed = hiptensorContractTrinary(api.handle,
                                                       plan,
                                                       alpha.data(),
                                                       dev[0],
                                                       dev[1],
                                                       dev[2],
                                                       c.hasD ? beta.data() : nullptr,
                                                       dev[3],
                                                       dev[4],
                                                       dev[5],
                                                       planWorkspace - (c.shortWorkspace ? 1 : 0),
                                                       nullptr);
        CHECK_HIP_ERROR(hipDeviceSynchronize());
        std::vector<uint8_t> result(hostE.size());
        CHECK_HIP_ERROR(hipMemcpy(result.data(), dev[4], result.size(), hipMemcpyDeviceToHost));
        for(auto* p : dev)
        {
            if(p != nullptr)
            {
                CHECK_HIP_ERROR(hipFree(p));
            }
        }
        if(c.shortWorkspace)
        {
            EXPECT_EQ(executed, HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE) << c.describe();
            return outcome;
        }
        EXPECT_EQ(executed, HIPTENSOR_STATUS_SUCCESS) << c.describe();

        // the reference: complex f64 over the stored values, with T rounded to E's data type
        cplx const a   = readValue(alpha, scalarType, 0);
        cplx const b   = c.hasD ? readValue(beta, scalarType, 0) : cplx(0, 0);
        bool const f64 = c.type == HIPTENSOR_R_64F || c.type == HIPTENSOR_C_64F
                         || c.compute == HIPTENSOR_COMPUTE_DESC_64F
                         || c.compute == HIPTENSOR_COMPUTE_DESC_C64F;
        double const uc = f64 ? unitRoundoff(HIPTENSOR_R_64F) : unitRoundoff(HIPTENSOR_R_32F);
        hiptensorDataType_t const realType = c.type == HIPTENSOR_C_32F   ? HIPTENSOR_R_32F
                                             : c.type == HIPTENSOR_C_64F ? HIPTENSOR_R_64F
                                                                         : c.type;
        double const              ud       = unitRoundoff(realType);
        // the roundoff of an operand rounded to a 16-bit compute type
        double const ur = c.compute == HIPTENSOR_COMPUTE_DESC_16F ? unitRoundoff(HIPTENSOR_R_16F)
                          : c.compute == HIPTENSOR_COMPUTE_DESC_16BF
                              ? unitRoundoff(HIPTENSOR_R_16BF)
                              : 0.0;
        auto         operand = [&](std::vector<uint8_t> const& raw,
                           int64_t                     off,
                           hiptensorOperator_t         uop,
                           bool                        product) {
            cplx x = readValue(raw, c.type, off);
            if(complex)
            {
                return uop == HIPTENSOR_OP_CONJ ? std::conj(x) : x;
            }
            double const y = unary(x.real(), uop);
            return cplx(product ? roundToCompute(y, c.compute) : roundOpResult(y, c.type, uop), 0);
        };
        auto offsetOf = [](std::map<int32_t, int64_t>& idx,
                           std::vector<int32_t> const& modes,
                           std::vector<int64_t> const& strides) {
            int64_t off = 0;
            for(size_t d = 0; d < modes.size(); d++)
            {
                off += idx[modes[d]] * strides[d];
            }
            return off;
        };
        // walks every index of `modes`, setting them in `idx`
        auto forEach
            = [&](std::vector<int32_t> const& modes, std::map<int32_t, int64_t>& idx, auto&& body) {
                  int64_t n = 1;
                  for(auto m : modes)
                  {
                      n *= c.extent.at(m);
                  }
                  for(int64_t r = 0; r < n; r++)
                  {
                      int64_t rr = r;
                      for(auto m : modes)
                      {
                          idx[m] = rr % c.extent.at(m);
                          rr /= c.extent.at(m);
                      }
                      body(r);
                  }
                  return n;
              };

        // T = opA(A) opB(B) over the modes the first step contracts, packed over its modes (A's
        // that are not contracted, then B's that A has not), rounded to E's type
        auto contracted1 = [&](int32_t m) {
            return hasMode(c.modesA, m) && hasMode(c.modesB, m) && !hasMode(c.modesC, m)
                   && !hasMode(c.modesE, m);
        };
        std::vector<int32_t> tModes, k1Modes;
        for(auto m : c.modesA)
        {
            (contracted1(m) ? k1Modes : tModes).push_back(m);
        }
        for(auto m : c.modesB)
        {
            if(!hasMode(c.modesA, m))
            {
                tModes.push_back(m);
            }
        }
        std::vector<int64_t> sT;
        int64_t              stride = 1;
        for(auto m : tModes)
        {
            sT.push_back(stride);
            stride *= c.extent.at(m);
        }
        std::vector<cplx>   hostT(stride);
        std::vector<double> errT(stride); // a bound of |T - T on the device|
        if(a != cplx(0, 0))
        {
            std::map<int32_t, int64_t> idx;
            forEach(tModes, idx, [&](int64_t t) {
                cplx                 sum = 0;
                double               S   = 0;
                auto const           n1  = forEach(k1Modes, idx, [&](int64_t) {
                    cplx const x = operand(hostA, offsetOf(idx, c.modesA, sA), c.opA, true),
                               y = operand(hostB, offsetOf(idx, c.modesB, sB), c.opB, true);
                    sum += x * y;
                    S += std::abs(x) * std::abs(y);
                });
                std::vector<uint8_t> rounded(16);
                writeValue(rounded, c.type, 0, sum);
                hostT[t] = readValue(rounded, c.type, 0);
                errT[t]  = 4 * double(n1 + 4) * uc * S + 2 * (ud + ur) * std::abs(hostT[t])
                          + 2 * subnormalSpacing(realType);
            });
        }

        // E = alpha T opC(C) + beta opD(D) over the modes of T and C that E has not
        std::vector<int32_t> k2Modes;
        for(auto const* modes : {&std::as_const(tModes), &c.modesC})
        {
            for(auto m : *modes)
            {
                if(!hasMode(c.modesE, m) && !hasMode(k2Modes, m))
                {
                    k2Modes.push_back(m);
                }
            }
        }
        std::map<int32_t, int64_t> idx;
        forEach(c.modesE, idx, [&](int64_t o) {
            cplx    sum = 0;
            double  S = 0, carried = 0;
            int64_t n2 = 0;
            if(a != cplx(0, 0))
            {
                n2 = forEach(k2Modes, idx, [&](int64_t) {
                    auto const t = offsetOf(idx, tModes, sT);
                    cplx       x = hostT[t];
                    x            = complex ? x : cplx(roundToCompute(x.real(), c.compute), 0);
                    cplx const y = operand(hostC, offsetOf(idx, c.modesC, sC), c.opC, true);
                    sum += x * y;
                    S += std::abs(x) * std::abs(y);
                    carried += errT[t] * std::abs(y);
                });
            }
            cplx   ref        = a != cplx(0, 0) ? a * sum : cplx(0, 0);
            double dMagnitude = 0;
            if(c.hasD && b != cplx(0, 0))
            {
                cplx const t = b * operand(hostD, offsetOf(idx, c.modesD, sD), c.opD, false);
                ref += t;
                dMagnitude = std::abs(t);
            }
            cplx const   got = readValue(result, c.type, offsetOf(idx, c.modesE, sE));
            double const tol = 4 * double(n2 + 4) * uc * std::abs(a) * S + 2 * std::abs(a) * carried
                               + 2 * ud * std::abs(ref) + 8 * uc * dMagnitude
                               + 2 * subnormalSpacing(realType);
            double const err = (std::isnan(got.real()) || std::isnan(got.imag()))
                                   ? std::numeric_limits<double>::infinity()
                                   : std::abs(got - ref) / tol;
            if(err > outcome.worst)
            {
                outcome.worst = err;
                if(err > 1 && outcome.firstBad.empty())
                {
                    std::ostringstream s;
                    s << "output " << o << ": got " << got << ", expected " << ref;
                    outcome.firstBad = s.str();
                }
            }
            outcome.checked++;
        });
        return outcome;
    }

    // Plans and checks `c`; false when the device or the API refuses it (skipped).
    bool expectTrinaryPasses(TriCase const& c, uint32_t seed)
    {
        ApiObjects probe;
        if(!probe.supports(c.type))
        {
            return false;
        }
        auto const outcome = runTrinary(c, seed);
        if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            return false;
        }
        EXPECT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << c.describe();
        if(outcome.planStatus != HIPTENSOR_STATUS_SUCCESS)
        {
            return false;
        }
        EXPECT_EQ(outcome.kernel.rfind("ke-trinary[ke-gett|", 0), 0u)
            << c.describe() << "\nkernel: " << outcome.kernel;
        gCases++;
        gElements += outcome.checked;
        EXPECT_LE(outcome.worst, 1.0) << c.describe() << "\n" << outcome.firstBad;
        return true;
    }

    // A random trinary contraction: 1 to `maxModes` modes of extents 2 to `maxExtent` in each group
    // of E's modes (0 to `maxModes` of B's), none or one in each contracted group, each tensor in a random order (D in E's
    // order or its own). The API refuses batch modes, so there are none.
    TriCase randomTrinary(std::mt19937& rng, ConRow row, int maxExtent, int maxModes = 2)
    {
        TriCase c;
        c.type    = row.type;
        c.compute = row.compute;
        auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
        auto group = [&](char first, int count) {
            std::vector<int32_t> g;
            for(int i = 0; i < count; i++)
            {
                g.push_back(first + i);
                c.extent[first + i] = pick(2, maxExtent);
            }
            return g;
        };
        auto const m = group('a', pick(1, maxModes)), n = group('i', pick(0, maxModes)),
                   u  = group('u', pick(1, maxModes));
        auto const k1 = group('p', pick(0, 1)), kac = group('r', pick(0, 1));
        auto const kbc  = group('x', n.empty() && k1.empty() ? 1 : pick(0, 1));
        auto       join = [](std::initializer_list<std::vector<int32_t> const*> parts) {
            std::vector<int32_t> out;
            for(auto* p : parts)
            {
                out.insert(out.end(), p->begin(), p->end());
            }
            return out;
        };
        c.modesA = join({&m, &k1, &kac});
        c.modesB = join({&n, &k1, &kbc});
        c.modesC = join({&u, &kac, &kbc});
        c.modesE = join({&m, &n, &u});
        for(auto* modes : {&c.modesA, &c.modesB, &c.modesC, &c.modesE})
        {
            std::shuffle(modes->begin(), modes->end(), rng);
        }
        c.modesD = c.modesE;
        if(pick(0, 1))
        {
            std::shuffle(c.modesD.begin(), c.modesD.end(), rng);
        }
        c.hasD   = pick(0, 3) != 0;
        c.padded = pick(0, 3) == 0;
        if(isComplexType(c.type))
        {
            c.alpha = {1.5, -0.5};
            c.beta  = {-0.5, 0.25};
            for(auto* o : {&c.opA, &c.opB, &c.opC, &c.opD})
            {
                *o = pick(0, 1) ? HIPTENSOR_OP_CONJ : HIPTENSOR_OP_IDENTITY;
            }
        }
        return c;
    }
} // namespace

// Every row, random modes in random orders (small extents, and one mode per group of E with
// extents up to 40, over several tiles), with and without D, padded or not.
TEST(KeTrinary, MatchesLoopReference)
{
    std::mt19937 rng(20261230);
    int          rows = 0;
    for(auto const& row : kConRows)
    {
        bool ran = false;
        for(int i = 0; i < 8; i++)
        {
            auto c = i < 6 ? randomTrinary(rng, row, 5) : randomTrinary(rng, row, 40, 1);
            SCOPED_TRACE(c.describe());
            ran = expectTrinaryPasses(c, static_cast<uint32_t>(rng())) || ran;
            if(HasFatalFailure())
            {
                return;
            }
        }
        rows += ran;
    }
    EXPECT_GT(rows, 0) << "no trinary contraction row ran on this device";
}

// Every unary operator on A, B, C and D (f32 and f64), and zero scales whose tensors hold NaN.
TEST(KeTrinary, OperatorsAndZeroScales)
{
    std::mt19937 rng(16);
    for(auto row : {ConRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F}})
    {
        for(auto op : kUnaryOps)
        {
            auto c = randomTrinary(rng, row, 5);
            c.hasD = true;
            c.opA = c.opB = c.opC = c.opD = op;
            SCOPED_TRACE(c.describe());
            expectTrinaryPasses(c, static_cast<uint32_t>(rng()));
        }
        for(bool zeroAlpha : {true, false})
        {
            auto c = randomTrinary(rng, row, 5);
            c.hasD = true;
            if(zeroAlpha)
            {
                c.alpha = 0, c.nanABC = true;
            }
            else
            {
                c.beta = 0, c.nanD = true;
            }
            SCOPED_TRACE(c.describe());
            expectTrinaryPasses(c, static_cast<uint32_t>(rng()));
        }
    }
}

// The plan needs the intermediate's workspace: a plan without it is refused, and an execution
// with less is HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE.
TEST(KeTrinary, NeedsTheWorkspace)
{
    std::mt19937 rng(24);
    auto         c     = randomTrinary(rng, ConRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F}, 5);
    c.shortWorkspace   = true;
    auto const outcome = runTrinary(c, 1);
    if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
    {
        GTEST_SKIP() << "HIPTENSOR_STATUS_ARCH_MISMATCH: no f32 contractions on this device";
    }
    EXPECT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << c.describe();

    ApiObjects    api;
    int32_t const modeA[] = {'m', 'k'}, modeB[] = {'n', 'k'}, modeC[] = {'n', 'p'},
                  modeE[]                  = {'m', 'p'};
    auto                           dA      = api.tensor({8, 4}, {}, HIPTENSOR_R_32F);
    auto                           dB      = api.tensor({6, 4}, {}, HIPTENSOR_R_32F);
    auto                           dC      = api.tensor({6, 5}, {}, HIPTENSOR_R_32F);
    auto                           dE      = api.tensor({8, 5}, {}, HIPTENSOR_R_32F);
    hiptensorOperationDescriptor_t op      = nullptr;
    auto const                     created = hiptensorCreateContractionTrinary(api.handle,
                                                           &op,
                                                           dA,
                                                           modeA,
                                                           HIPTENSOR_OP_IDENTITY,
                                                           dB,
                                                           modeB,
                                                           HIPTENSOR_OP_IDENTITY,
                                                           dC,
                                                           modeC,
                                                           HIPTENSOR_OP_IDENTITY,
                                                           nullptr,
                                                           nullptr,
                                                           HIPTENSOR_OP_IDENTITY,
                                                           dE,
                                                           modeE,
                                                           HIPTENSOR_COMPUTE_DESC_32F);
    ASSERT_EQ(created, HIPTENSOR_STATUS_SUCCESS);
    api.keep(op);
    hiptensorPlan_t plan = nullptr;
    EXPECT_EQ(api.plan(op, plan, 0), HIPTENSOR_STATUS_NOT_SUPPORTED);
    uint64_t workspace = 0;
    ASSERT_EQ(api.estimate(op, workspace), HIPTENSOR_STATUS_SUCCESS);
    // T = A * B: m x n of f32
    EXPECT_GE(workspace, uint64_t(8 * 6 * 4));
    EXPECT_EQ(api.plan(op, plan, workspace), HIPTENSOR_STATUS_SUCCESS);
}

// ------------------------------------------------------------------------------ the GEMM route
namespace
{
    // A contraction with one mode per group: A{k, m} or A{m, k} (K or M fastest), B likewise,
    // C and D {m, n}.
    ConCase gemmCase(ConRow row, int64_t m, int64_t n, int64_t k, bool aAlongM, bool bAlongN)
    {
        ConCase c;
        c.type    = row.type;
        c.compute = row.compute;
        c.extent  = {{'a', m}, {'i', n}, {'p', k}};
        c.modesA  = aAlongM ? std::vector<int32_t>{'a', 'p'} : std::vector<int32_t>{'p', 'a'};
        c.modesB  = bAlongN ? std::vector<int32_t>{'i', 'p'} : std::vector<int32_t>{'p', 'i'};
        c.modesC = c.modesD = {'a', 'i'};
        return c;
    }

    // Plans and checks `c` like expectContractionPasses, and checks that the GEMM route serves it
    // with a kernel whose name contains each of `parts` where the device has an atom for the
    // operands (else the direct kernel).
    void expectGemm(ConCase const& c, ConRow row, std::vector<std::string> const& parts)
    {
        ApiObjects probe;
        if(!probe.supports(c.type))
        {
            return;
        }
        auto const outcome = runContraction(c, 99);
        if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            return;
        }
        ASSERT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << c.describe();
        std::string const family = atomFamily(deviceArch(), row);
        if(family == "fma")
        {
            EXPECT_EQ(outcome.kernel.rfind("ke-gett|", 0), 0u) << outcome.kernel;
        }
        else
        {
            EXPECT_EQ(outcome.kernel.rfind("ke-gemm|" + family + "-", 0), 0u)
                << c.describe() << "\nkernel: " << outcome.kernel;
            for(auto const& part : parts)
            {
                EXPECT_NE(outcome.kernel.find(part), std::string::npos)
                    << c.describe() << "\nkernel: " << outcome.kernel << "\nexpected: " << part;
            }
        }
        gCases++;
        gElements += outcome.checked;
        EXPECT_LE(outcome.worst, 1.0) << c.describe() << "\n" << outcome.firstBad;
    }

    constexpr ConRow kGemmRows[] = {{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_16F},
                                    {HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F},
                                    {HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_16BF},
                                    {HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_32F},
                                    {HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                                    {HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F},
                                    {HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_32F}};
} // namespace

// Matrices read in place along K or along M (N), with ragged edges, with and without C: every
// real row whose data are of the operand kind.
TEST(KeGemm, DirectOperands)
{
    std::mt19937 rng(31);
    for(auto row : kGemmRows)
    {
        for(int layout = 0; layout < 4; layout++)
        {
            auto c = gemmCase(row,
                              129 + layout * 61,
                              197 - layout * 23,
                              67 + layout * 40,
                              layout & 1,
                              layout & 2);
            c.hasC = layout != 3;
            SCOPED_TRACE(c.describe());
            expectGemm(c, row, {"|direct-direct|s"});
        }
    }
}

// Operands that are not matrices of the operand kind are packed first: several modes per group,
// an operator, f32 data with a 16-bit compute type.
TEST(KeGemm, PackedOperands)
{
    for(auto row : kGemmRows)
    {
        // M and N of two modes each that no tensor merges (A{m1, k, m0}, B{n0, k, n1})
        ConCase c;
        c.type    = row.type;
        c.compute = row.compute;
        c.extent  = {{'a', 23}, {'b', 9}, {'i', 17}, {'j', 13}, {'p', 150}};
        c.modesA  = {'b', 'p', 'a'};
        c.modesB  = {'i', 'p', 'j'};
        c.modesC  = {'a', 'b', 'i', 'j'};
        c.modesD  = {'j', 'a', 'i', 'b'};
        SCOPED_TRACE(c.describe());
        expectGemm(c, row, {"|pack-pack|"});
    }
    {
        ConRow const row{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F};
        auto         c = gemmCase(row, 160, 140, 120, false, true);
        c.opA          = HIPTENSOR_OP_RELU;
        SCOPED_TRACE(c.describe());
        expectGemm(c, row, {"|pack-direct|"});
    }
    // 16-bit data with operators and a 32F compute type: the operators' results stay in f32
    for(auto type : {HIPTENSOR_R_16F, HIPTENSOR_R_16BF})
    {
        ConRow const row{type, HIPTENSOR_COMPUTE_DESC_32F};
        auto         c = gemmCase(row, 150, 140, 130, false, false);
        c.opA          = HIPTENSOR_OP_SQRT;
        c.opB          = HIPTENSOR_OP_LOG;
        SCOPED_TRACE(c.describe());
        expectContractionPasses(c, 17);
    }
    for(auto compute : {HIPTENSOR_COMPUTE_DESC_16F, HIPTENSOR_COMPUTE_DESC_16BF})
    {
        ConRow const row{HIPTENSOR_R_32F, compute};
        auto         c = gemmCase(row, 150, 170, 130, true, false);
        c.opB          = HIPTENSOR_OP_SIGMOID;
        SCOPED_TRACE(c.describe());
        expectGemm(c, row, {"|pack-pack|"});
    }
}

// Few output tiles and a long K: the K range is split over workgroups and summed after.
TEST(KeGemm, SplitK)
{
    for(auto row : {ConRow{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F}})
    {
        auto c = gemmCase(row, 40, 33, 4001, false, false);
        SCOPED_TRACE(c.describe());
        expectGemm(c, row, {"|direct-direct|s", "|s"});
        ApiObjects probe;
        if(!probe.supports(c.type))
        {
            continue;
        }
        auto const outcome = runContraction(c, 5);
        if(outcome.planStatus == HIPTENSOR_STATUS_SUCCESS
           && outcome.kernel.rfind("ke-gemm", 0) == 0)
        {
            EXPECT_EQ(outcome.kernel.find("|s1|"), std::string::npos) << outcome.kernel;
        }
    }
}

// Zero scales whose tensors hold NaN, and padded strides (no 16-byte loads).
TEST(KeGemm, ZeroScalesAndPaddedStrides)
{
    for(auto row : {ConRow{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F},
                    ConRow{HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F}})
    {
        for(int which = 0; which < 3; which++)
        {
            auto c = gemmCase(row, 140, 130, 100, which == 1, which == 2);
            if(which == 0)
            {
                c.alpha = 0, c.nanAB = true;
            }
            else if(which == 1)
            {
                c.beta = 0, c.nanC = true;
            }
            else
            {
                c.padded = true;
            }
            SCOPED_TRACE(c.describe());
            expectGemm(c, row, {});
        }
    }
}

// ------------------------------------------------------------------------------- selection
namespace
{
    std::string sourceOf(Outcome const& o)
    {
        return o.selection.substr(0, o.selection.find(','));
    }

    std::string candidateOf(Outcome const& o)
    {
        auto const comma = o.selection.find(", ");
        return comma == std::string::npos ? std::string() : o.selection.substr(comma + 2);
    }
} // namespace

// KERNEL_RANK k takes the k-th candidate: each rank runs another kernel and matches the reference;
// a rank past the candidates is HIPTENSOR_STATUS_INVALID_VALUE.
TEST(KeSelection, KernelRankPicksEachCandidate)
{
    ConRow const          row{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_16F};
    ApiObjects            probe;
    auto                  c = gemmCase(row, 300, 280, 260, false, true);
    std::set<std::string> seen;
    int                   rank = 0;
    for(; rank < 16; rank++)
    {
        c.rank             = rank;
        auto const outcome = runContraction(c, 3);
        if(outcome.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "no f16 contractions on this device";
        }
        if(outcome.planStatus == HIPTENSOR_STATUS_INVALID_VALUE)
        {
            break;
        }
        ASSERT_EQ(outcome.planStatus, HIPTENSOR_STATUS_SUCCESS) << "rank " << rank;
        EXPECT_EQ(sourceOf(outcome), rank == 0 ? "DEFAULT" : "KERNEL_RANK") << outcome.selection;
        EXPECT_TRUE(seen.insert(candidateOf(outcome)).second) << outcome.selection;
        EXPECT_LE(outcome.worst, 1.0) << "rank " << rank << ": " << outcome.firstBad;
        gCases++;
        gElements += outcome.checked;
    }
    EXPECT_GE(rank, 2) << "the GEMM route and the direct kernel are candidates";
    EXPECT_LT(rank, 16);
}

// HIPTENSOR_ALGO_DEFAULT_PATIENT times the candidates and keeps the fastest in the handle's plan
// cache: later plans of the problem take it without timing, also from a plan cache file, unless
// the cache mode is NONE.
TEST(KeSelection, PatientSelectionIsCached)
{
    ConRow const row{HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_16F};
    ApiObjects   api;
    if(!api.supports(row.type))
    {
        GTEST_SKIP() << "no f16 tensors on this device";
    }
    auto c          = gemmCase(row, 320, 300, 280, true, false);
    c.algo          = HIPTENSOR_ALGO_DEFAULT_PATIENT;
    auto const tune = runContraction(c, 5, &api);
    if(tune.planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
    {
        GTEST_SKIP() << "no such contractions on this device";
    }
    ASSERT_EQ(tune.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(sourceOf(tune), "AUTOTUNE") << tune.selection;
    EXPECT_LE(tune.worst, 1.0) << tune.firstBad;

    c.algo           = HIPTENSOR_ALGO_DEFAULT;
    auto const again = runContraction(c, 6, &api);
    ASSERT_EQ(again.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(sourceOf(again), "PLAN_CACHE") << again.selection;
    EXPECT_EQ(candidateOf(again), candidateOf(tune));
    EXPECT_LE(again.worst, 1.0) << again.firstBad;

    c.cacheMode      = HIPTENSOR_CACHE_MODE_NONE;
    auto const fresh = runContraction(c, 7, &api);
    ASSERT_EQ(fresh.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(sourceOf(fresh), "DEFAULT") << fresh.selection;

    // the plan cache file carries the winner to another handle
    std::string const file = std::string(::testing::TempDir()) + "/ke_selection.plancache";
    ASSERT_EQ(hiptensorHandleWritePlanCacheToFile(api.handle, file.c_str()),
              HIPTENSOR_STATUS_SUCCESS);
    ApiObjects other;
    uint32_t   lines = 0;
    ASSERT_EQ(hiptensorHandleReadPlanCacheFromFile(other.handle, file.c_str(), &lines),
              HIPTENSOR_STATUS_SUCCESS);
    EXPECT_GE(lines, 1u);
    c.cacheMode     = HIPTENSOR_CACHE_MODE_PEDANTIC;
    auto const read = runContraction(c, 8, &other);
    ASSERT_EQ(read.planStatus, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(sourceOf(read), "PLAN_CACHE") << read.selection;
    EXPECT_EQ(candidateOf(read), candidateOf(tune));
    std::remove(file.c_str());
    gCases += 4;
}
