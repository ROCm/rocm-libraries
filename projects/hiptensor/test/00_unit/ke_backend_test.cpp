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

// The KE backend through the public API (HIPTENSOR_BACKEND=ke, no fallback): permutations and
// elementwise binary and trinary operations of every data type row, every unary and binary
// operator, ranks 1 to 8, inputs in their own mode orders, broadcast inputs and padded strides,
// checked against loops in f64 over the stored inputs. An input whose scale is zero is not read
// (its buffer holds NaN), and the operations KE does not serve yet are declined.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "api_test_helpers.hpp"

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::ScopedEnvironmentVariable;

    // The kernel the last plan took (the KernelName of the plan's log line).
    std::mutex  gKernelMutex;
    std::string gLastKernel;

    void logCallback(int32_t, char const*, char const* msg)
    {
        std::string const line(msg);
        auto const        at = line.find("KernelName: ");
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

// Contractions and reductions are not served by KE yet: declined, and served by the fallback
// backend when it is on.
TEST(KeElementwise, ReductionsDeclinedAndFallBack)
{
    ApiObjects                     api;
    int32_t const                  modeA[] = {'a', 'b'}, modeD[] = {'a'};
    auto                           dA = api.tensor({8, 4}, {}, HIPTENSOR_R_32F);
    auto                           dD = api.tensor({8}, {}, HIPTENSOR_R_32F);
    hiptensorOperationDescriptor_t op = nullptr;
    ASSERT_EQ(hiptensorCreateReduction(api.handle,
                                       &op,
                                       dA,
                                       modeA,
                                       HIPTENSOR_OP_IDENTITY,
                                       dD,
                                       modeD,
                                       HIPTENSOR_OP_IDENTITY,
                                       dD,
                                       modeD,
                                       HIPTENSOR_OP_ADD,
                                       HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    api.keep(op);
    hiptensorPlan_t plan   = nullptr;
    auto            status = api.plan(op, plan);
    if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
    {
        GTEST_SKIP() << "HIPTENSOR_STATUS_ARCH_MISMATCH: no KE kernels for this device";
    }
    EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
    ScopedEnvironmentVariable fallback("HIPTENSOR_BACKEND_FALLBACK", "1");
    EXPECT_EQ(api.plan(op, plan), HIPTENSOR_STATUS_SUCCESS);
}
