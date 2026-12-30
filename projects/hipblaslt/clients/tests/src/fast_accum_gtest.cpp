// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// HIPBLASLT_MATMUL_DESC_FAST_ACCUM on gfx1250 8-bit float GEMM, with and without MX scales.
//
//   FAST_ACCUM 1                              Default      no tag in the kernel name
//   FAST_ACCUM 0, uniform summation order 0   FlipNegate   _WHPFN   (random signs per wave)
//   FAST_ACCUM 0, uniform summation order 1   DoubleStep   _WHPDS  (deterministic)
//
// The tests check what the launched kernel computes as well as its name: exact products, the
// one-sided rounding error the precise modes remove, run-to-run repeatability, uniform rows, that
// an algo is refused under settings other than its own, and that other types ignore the attribute.

#include "scoped_env.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt_float8.h>

#include "../../../library/src/amd_detail/rocblaslt/src/include/rocblaslt_adaptive_sm_controller.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace
{
    constexpr size_t kWorkspace = size_t(32) << 20;

    struct Setting
    {
        int8_t      fastAccum;
        int32_t     uniformOrder;
        const char* variant;
        bool        random = false; // draws new signs for every launch
    };

    constexpr Setting kFast{1, 1, "default"};
    constexpr Setting kFastAnyOrder{1, 0, "default"};
    constexpr Setting kFlipNegate{0, 0, "flipnegate", true};
    constexpr Setting kDoubleStep{0, 1, "doublestep"};
    constexpr Setting kSettings[] = {kFastAnyOrder, kFast, kFlipNegate, kDoubleStep};

    std::string describe(const Setting& s)
    {
        return "fast_accum " + std::to_string(s.fastAccum) + ", uniform order "
               + std::to_string(s.uniformOrder);
    }

    std::string tagOf(const std::string& name)
    {
        const auto at = name.find("_WHP");
        if(at == std::string::npos)
            return "";
        return name.substr(at, name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ", at + 1) - at);
    }

    // Whether the kernel of this name belongs to the variant that s selects.
    bool serves(const std::string& name, const Setting& s)
    {
        return tagOf(name) == (s.fastAccum ? "" : s.uniformOrder ? "_WHPDS" : "_WHPFN");
    }

    struct Operands
    {
        hipDataType a, b;
        bool        mx;
        const char* name;
    };

    // One problem: op(A) is M x K, op(B) is K x N, D is M x N.
    class Gemm
    {
    public:
        Gemm(const Operands& types,
             int64_t         m,
             int64_t         n,
             int64_t         k,
             hipDataType     typeD  = HIP_R_32F,
             bool            transA = true,
             bool            transB = false)
            : m(m)
            , n(n)
            , k(k)
            , typeD(typeD)
            , transA(transA)
            , transB(transB)
        {
            ok(hipblasLtCreate(&handle));
            ok(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
            set(HIPBLASLT_MATMUL_DESC_TRANSA, transA ? HIPBLAS_OP_T : HIPBLAS_OP_N);
            set(HIPBLASLT_MATMUL_DESC_TRANSB, transB ? HIPBLAS_OP_T : HIPBLAS_OP_N);
            ok(hipblasLtMatrixLayoutCreate(
                &layoutA, types.a, transA ? k : m, transA ? m : k, transA ? k : m));
            ok(hipblasLtMatrixLayoutCreate(
                &layoutB, types.b, transB ? n : k, transB ? k : n, transB ? n : k));
            ok(hipblasLtMatrixLayoutCreate(&layoutD, typeD, m, n, m));
            ok(hipblasLtMatmulPreferenceCreate(&pref));
            ok(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                     HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &kWorkspace,
                                                     sizeof(kWorkspace)));
            // Room for 4-byte elements in every buffer.
            alloc(&dA, m * k * 4);
            alloc(&dB, n * k * 4);
            alloc(&dD, m * n * 4);
            alloc(&work, kWorkspace);
            if(types.mx)
            {
                // Every scale is 2^0 until uploadScales.
                const auto mode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                alloc(&scaleA, m * k);
                alloc(&scaleB, n * k);
                EXPECT_EQ(hipMemset(scaleA, 127, m * k), hipSuccess);
                EXPECT_EQ(hipMemset(scaleB, 127, n * k), hipSuccess);
                set(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, mode);
                set(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, mode);
                set(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, scaleA);
                set(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, scaleB);
            }
        }

        ~Gemm()
        {
            for(void* p : {dA, dB, dD, work, scaleA, scaleB})
                static_cast<void>(hipFree(p));
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            for(auto layout : {layoutA, layoutB, layoutD})
                if(layout)
                    hipblasLtMatrixLayoutDestroy(layout);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            if(handle)
                hipblasLtDestroy(handle);
        }

        Gemm(const Gemm&)            = delete;
        Gemm& operator=(const Gemm&) = delete;

        void allowStreamK()
        {
            set(HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                int32_t(HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO));
        }

        void apply(const Setting& s)
        {
            set(HIPBLASLT_MATMUL_DESC_FAST_ACCUM, s.fastAccum);
            set(HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT, s.uniformOrder);
        }

        bool query(hipblasLtMatmulAlgo_t& algo)
        {
            hipblasLtMatmulHeuristicResult_t result{};
            int                              count = 0;
            ok(hipblasLtMatmulAlgoGetHeuristic(
                handle, desc, layoutA, layoutB, layoutD, layoutD, pref, 1, &result, &count));
            algo = result.algo;
            return count == 1;
        }

        std::vector<hipblasLtMatmulAlgo_t> queryAll()
        {
            std::vector<hipblasLtMatmulHeuristicResult_t> results(8192);
            int                                           count = 0;
            ok(hipblasLtMatmulAlgoGetHeuristic(handle,
                                               desc,
                                               layoutA,
                                               layoutB,
                                               layoutD,
                                               layoutD,
                                               pref,
                                               static_cast<int>(results.size()),
                                               results.data(),
                                               &count));
            std::vector<hipblasLtMatmulAlgo_t> algos;
            for(int i = 0; i < count; ++i)
                if(results[i].workspaceSize <= kWorkspace)
                    algos.push_back(results[i].algo);
            return algos;
        }

        std::string kernelName(hipblasLtMatmulAlgo_t& algo)
        {
            return hipblaslt_ext::getKernelNameFromAlgo(handle, algo);
        }

        // D = alpha * op(A) * B + beta * D
        hipblasStatus_t launch(const hipblasLtMatmulAlgo_t& algo, float alpha = 1, float beta = 0)
        {
            const auto status = hipblasLtMatmul(handle,
                                                desc,
                                                &alpha,
                                                dA,
                                                layoutA,
                                                dB,
                                                layoutB,
                                                &beta,
                                                dD,
                                                layoutD,
                                                dD,
                                                layoutD,
                                                &algo,
                                                work,
                                                kWorkspace,
                                                nullptr);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            return status;
        }

        // Selects and launches through the C++ interface, and returns the name of the kernel, empty
        // if there is none. One query runs for each order in preferences, and the algo of the last
        // one launches; -1 leaves the order to the descriptor. setAgain: the problem is set once
        // more between the query and the launch, as for new buffers.
        std::string launchCpp(const std::vector<int32_t>& preferences = {-1}, bool setAgain = false)
        {
            float               one = 1, zero = 0;
            hipblaslt_ext::Gemm gemm(
                handle, desc, &one, dA, layoutA, dB, layoutB, &zero, dD, layoutD, dD, layoutD);
            hipblaslt_ext::GemmPreference preference;
            preference.setMaxWorkspaceBytes(kWorkspace);
            std::vector<hipblasLtMatmulHeuristicResult_t> found;
            for(int32_t order : preferences)
            {
                preference.setUniformSummationOrder(order);
                if(gemm.algoGetHeuristic(1, preference, found) != HIPBLAS_STATUS_SUCCESS
                   || found.empty())
                    return "";
            }
            if(setAgain)
                ok(gemm.setProblem(
                    desc, &one, dA, layoutA, dB, layoutB, &zero, dD, layoutD, dD, layoutD));
            gemm.setMaxWorkspaceBytes(kWorkspace);
            ok(gemm.initialize(found[0].algo, work));
            ok(gemm.run(nullptr));
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            return gemm.getKernelName();
        }

        // Launches the gemms as one group and returns the name of the kernel, empty if there is
        // none. userArgs: the arguments come from device memory that the caller fills. preferences:
        // see launchCpp.
        static std::string launchGroup(const std::vector<Gemm*>&   gemms,
                                       bool                        userArgs,
                                       const std::vector<int32_t>& preferences = {-1})
        {
            float                                one = 1, zero = 0;
            std::vector<hipblasLtMatmulDesc_t>   desc;
            std::vector<hipblasLtMatrixLayout_t> layoutA, layoutB, layoutD;
            std::vector<void*>                   alpha, beta, dA, dB, dD;
            for(Gemm* g : gemms)
            {
                desc.push_back(g->desc);
                layoutA.push_back(g->layoutA);
                layoutB.push_back(g->layoutB);
                layoutD.push_back(g->layoutD);
                alpha.push_back(&one);
                beta.push_back(&zero);
                dA.push_back(g->dA);
                dB.push_back(g->dB);
                dD.push_back(g->dD);
            }
            hipblaslt_ext::GroupedGemm group(gemms[0]->handle,
                                             desc,
                                             alpha,
                                             dA,
                                             layoutA,
                                             dB,
                                             layoutB,
                                             beta,
                                             dD,
                                             layoutD,
                                             dD,
                                             layoutD);
            hipblaslt_ext::GemmPreference preference;
            preference.setMaxWorkspaceBytes(kWorkspace);
            std::vector<hipblasLtMatmulHeuristicResult_t> found;
            for(int32_t order : preferences)
            {
                preference.setUniformSummationOrder(order);
                if(group.algoGetHeuristic(1, preference, found) != HIPBLAS_STATUS_SUCCESS
                   || found.empty())
                    return "";
            }
            group.setMaxWorkspaceBytes(kWorkspace);
            ok(group.initialize(found[0].algo, gemms[0]->work, userArgs));
            if(userArgs)
            {
                const size_t         bytes = gemms.size() * sizeof(hipblaslt_ext::UserArguments);
                std::vector<uint8_t> host(bytes);
                void*                device = nullptr;
                ok(group.getDefaultValueForDeviceUserArguments(host.data()));
                alloc(&device, bytes);
                EXPECT_EQ(hipMemcpy(device, host.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
                ok(group.run(device, nullptr));
                EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
                static_cast<void>(hipFree(device));
            }
            else
                ok(group.run(nullptr));
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            return group.getKernelName();
        }

        // Both operands with K innermost; stored as this problem's transposes need.
        void upload(std::vector<uint8_t> a, std::vector<uint8_t> b)
        {
            const auto kOutermost = [this](std::vector<uint8_t>& x, int64_t rows) {
                std::vector<uint8_t> out(x.size());
                for(int64_t i = 0; i < rows; ++i)
                    for(int64_t l = 0; l < k; ++l)
                        out[l * rows + i] = x[i * k + l];
                x.swap(out);
            };
            if(!transA)
                kOutermost(a, m);
            if(transB)
                kOutermost(b, n);
            EXPECT_EQ(hipMemcpy(dA, a.data(), a.size(), hipMemcpyHostToDevice), hipSuccess);
            EXPECT_EQ(hipMemcpy(dB, b.data(), b.size(), hipMemcpyHostToDevice), hipSuccess);
        }

        // Biased exponents, one per 32 values of K, with K innermost. The kernels read them in groups
        // of four K blocks: [K block / 4][row][K block % 4]. K must be a multiple of 128.
        void uploadScales(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b)
        {
            const auto send = [this](void* to, const std::vector<uint8_t>& x, int64_t rows) {
                const int64_t        blocks = k / 32;
                std::vector<uint8_t> out(x.size());
                for(int64_t i = 0; i < rows; ++i)
                    for(int64_t q = 0; q < blocks; ++q)
                        out[(q / 4 * rows + i) * 4 + q % 4] = x[i * blocks + q];
                EXPECT_EQ(hipMemcpy(to, out.data(), out.size(), hipMemcpyHostToDevice),
                          hipSuccess);
            };
            send(scaleA, a, m);
            send(scaleB, b, n);
        }

        void fillD(float value)
        {
            std::vector<uint8_t> bytes;
            for(int64_t i = 0; i < m * n; ++i)
            {
                uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                if(typeD == HIP_R_16BF)
                    bits >>= 16;
                else if(typeD == HIP_R_16F) // value is zero or a normal FP16 number
                    bits = value == 0 ? 0
                                      : ((bits >> 16) & 0x8000)
                                            | ((((bits >> 23) & 0xFF) - 112) << 10)
                                            | ((bits >> 13) & 0x3FF);
                const auto* p = reinterpret_cast<const uint8_t*>(&bits);
                bytes.insert(bytes.end(), p, p + (typeD == HIP_R_32F ? 4 : 2));
            }
            EXPECT_EQ(hipMemcpy(dD, bytes.data(), bytes.size(), hipMemcpyHostToDevice), hipSuccess);
        }

        std::vector<float> download() const
        {
            std::vector<float> out(m * n);
            if(typeD == HIP_R_32F)
            {
                EXPECT_EQ(hipMemcpy(out.data(), dD, out.size() * 4, hipMemcpyDeviceToHost),
                          hipSuccess);
                return out;
            }
            std::vector<uint16_t> raw(m * n);
            EXPECT_EQ(hipMemcpy(raw.data(), dD, raw.size() * 2, hipMemcpyDeviceToHost), hipSuccess);
            for(size_t i = 0; i < raw.size(); ++i)
                if(typeD == HIP_R_16BF)
                {
                    const uint32_t bits = uint32_t(raw[i]) << 16;
                    std::memcpy(&out[i], &bits, sizeof(bits));
                }
                else
                {
                    const int   e = (raw[i] >> 10) & 31, f = raw[i] & 1023;
                    const float v = e ? std::ldexp(1024.0f + f, e - 25) : std::ldexp(float(f), -24);
                    out[i]        = raw[i] & 0x8000 ? -v : v;
                }
            return out;
        }

        const int64_t     m, n, k;
        const hipDataType typeD;
        const bool        transA, transB;

    private:
        static void ok(hipblasStatus_t status)
        {
            EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        }
        static void alloc(void** p, size_t bytes)
        {
            EXPECT_EQ(hipMalloc(p, bytes), hipSuccess);
        }
        template <typename T>
        void set(hipblasLtMatmulDescAttributes_t attribute, const T& value)
        {
            ok(hipblasLtMatmulDescSetAttribute(desc, attribute, &value, sizeof(value)));
        }

        hipblasLtHandle_t           handle  = nullptr;
        hipblasLtMatmulDesc_t       desc    = nullptr;
        hipblasLtMatrixLayout_t     layoutA = nullptr, layoutB = nullptr, layoutD = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        void *dA = nullptr, *dB = nullptr, *dD = nullptr, *work = nullptr, *scaleA = nullptr,
             *scaleB = nullptr;
    };

    uint8_t encode(hipDataType type, float value)
    {
        uint8_t bits;
        if(type == HIP_R_8F_E4M3)
            reinterpret_cast<hipblaslt_f8&>(bits) = hipblaslt_f8(value);
        else
            reinterpret_cast<hipblaslt_bf8&>(bits) = hipblaslt_bf8(value);
        return bits;
    }

    double decode(hipDataType type, uint8_t bits)
    {
        return type == HIP_R_8F_E4M3
                   ? static_cast<float>(reinterpret_cast<const hipblaslt_f8&>(bits))
                   : static_cast<float>(reinterpret_cast<const hipblaslt_bf8&>(bits));
    }

    // Integers -2..2, exact in both formats.
    std::vector<uint8_t> smallIntegers(hipDataType type, int64_t size, int64_t stride)
    {
        std::vector<uint8_t> out(size);
        for(int64_t i = 0; i < size; ++i)
            out[i] = encode(type, static_cast<float>((i * stride + i / 13) % 5 - 2));
        return out;
    }

    // Positive values spread over [2^-6, 2), so that long sums round at nearly every step.
    std::vector<uint8_t> positiveValues(hipDataType type, int64_t size, uint32_t seed)
    {
        const bool           e4  = type == HIP_R_8F_E4M3;
        const int            low = e4 ? 1 << 3 : 9 << 2, high = e4 ? 8 << 3 : 16 << 2;
        std::vector<uint8_t> out(size);
        for(auto& bits : out)
        {
            seed = seed * 1664525u + 1013904223u;
            bits = static_cast<uint8_t>(low + (seed >> 16) % (high - low));
        }
        return out;
    }

    // op(A) * B in double, which holds every partial sum of these tests exactly.
    std::vector<double> exactProduct(const Operands&             types,
                                     const std::vector<uint8_t>& a,
                                     const std::vector<uint8_t>& b,
                                     int64_t                     m,
                                     int64_t                     n,
                                     int64_t                     k,
                                     const std::vector<uint8_t>& scaleA = {},
                                     const std::vector<uint8_t>& scaleB = {})
    {
        std::vector<float> fa(a.size()), fb(b.size());
        for(size_t i = 0; i < a.size(); ++i)
            fa[i] = static_cast<float>(decode(types.a, a[i]));
        for(size_t i = 0; i < b.size(); ++i)
            fb[i] = static_cast<float>(decode(types.b, b[i]));
        if(!scaleA.empty())
        {
            for(size_t i = 0; i < a.size(); ++i)
                fa[i] = std::ldexp(fa[i], scaleA[i / 32] - 127);
            for(size_t i = 0; i < b.size(); ++i)
                fb[i] = std::ldexp(fb[i], scaleB[i / 32] - 127);
        }
        std::vector<double> out(m * n);
#pragma omp parallel for
        for(int64_t j = 0; j < n; ++j)
            for(int64_t i = 0; i < m; ++i)
            {
                double sum = 0;
                for(int64_t l = 0; l < k; ++l)
                    sum += double(fa[i * k + l]) * fb[j * k + l];
                out[j * m + i] = sum;
            }
        return out;
    }

    // Block scales 2^-2 .. 2^2, different for neighbouring blocks and rows.
    std::vector<uint8_t> variedScales(int64_t size, int64_t stride)
    {
        std::vector<uint8_t> out(size);
        for(int64_t i = 0; i < size; ++i)
            out[i] = static_cast<uint8_t>(125 + (i * stride + i / 11) % 5);
        return out;
    }

    bool deviceIs(const std::string& arch)
    {
        hipDeviceProp_t props;
        if(hipGetDeviceProperties(&props, 0) != hipSuccess)
            return false;
        const std::string name = props.gcnArchName;
        return name.substr(0, name.find(':')) == arch;
    }

    // Not gfx1250-strict: it has only the Default kernels.
    bool onGfx1250()
    {
        return deviceIs("gfx1250");
    }

    class FastAccum : public ::testing::TestWithParam<Operands>
    {
    protected:
        void SetUp() override
        {
            if(!onGfx1250())
                GTEST_SKIP() << "FAST_ACCUM has no variants on this device";
        }

        // Queries under s and checks that the kernel to launch is the one s selects.
        static void find(Gemm& gemm, const Setting& s, hipblasLtMatmulAlgo_t& algo)
        {
            gemm.apply(s);
            ASSERT_TRUE(gemm.query(algo)) << "no kernel";
            const std::string name = gemm.kernelName(algo);
            ASSERT_FALSE(name.empty());
            ASSERT_TRUE(serves(name, s)) << name;
        }

        static void checkExact(const Operands& types,
                               int64_t         m,
                               int64_t         n,
                               int64_t         k,
                               hipDataType     typeD,
                               float           alpha,
                               float           beta)
        {
            SCOPED_TRACE("M " + std::to_string(m) + " N " + std::to_string(n) + " K "
                         + std::to_string(k) + " D type " + std::to_string(typeD) + " alpha "
                         + std::to_string(alpha) + " beta " + std::to_string(beta));
            Gemm       gemm(types, m, n, k, typeD);
            const auto a = smallIntegers(types.a, m * k, 7), b = smallIntegers(types.b, n * k, 3);
            const auto product = exactProduct(types, a, b, m, n, k);
            gemm.upload(a, b);
            for(const Setting& s : kSettings)
            {
                SCOPED_TRACE(describe(s));
                hipblasLtMatmulAlgo_t algo;
                ASSERT_NO_FATAL_FAILURE(find(gemm, s, algo));
                constexpr float kOldD = 3;
                gemm.fillD(kOldD);
                ASSERT_EQ(gemm.launch(algo, alpha, beta), HIPBLAS_STATUS_SUCCESS);
                const auto d   = gemm.download();
                int        bad = 0;
                for(size_t i = 0; i < d.size(); ++i)
                {
                    const double expected = alpha * product[i] + beta * kOldD;
                    if(d[i] != expected && bad++ < 3)
                        ADD_FAILURE() << "D(" << i % m << ", " << i / m << ") is " << d[i]
                                      << ", expected " << expected;
                }
                EXPECT_EQ(bad, 0);
            }
        }
    };

    // Sizes below, at and just past the wave tile, and K with every kind of tail.
    TEST_P(FastAccum, smoke_ExactProductForEverySize)
    {
        const Operands& types = GetParam();
        for(const auto& [m, n, k] : {std::array<int64_t, 3>{1, 1, 32},
                                     {16, 16, 128},
                                     {33, 17, 96},
                                     {96, 80, 256},
                                     {127, 65, 992},
                                     {300, 200, 4128}})
            ASSERT_NO_FATAL_FAILURE(checkExact(types, m, n, k, HIP_R_32F, 1, 0));
        if(!types.mx) // MX scales cover blocks of 32
            for(int64_t k : {1, 2, 31, 129, 1001})
                ASSERT_NO_FATAL_FAILURE(checkExact(types, 33, 17, k, HIP_R_32F, 1, 0));
    }

    // Every block has its own scale, so a scale applied to the wrong block changes the result.
    // Few tiles and a long K: StreamK gives each tile to many workgroups, and each one must set up
    // and restore the signs of its own part of K. 40032 leaves parts of different lengths.
    TEST_P(FastAccum, smoke_ExactProductWithTilesSplitAlongK)
    {
        for(const auto& [m, n, k] :
            {std::array<int64_t, 3>{48, 64, 65536}, {48, 64, 40032}, {96, 128, 40032}})
            ASSERT_NO_FATAL_FAILURE(checkExact(GetParam(), m, n, k, HIP_R_32F, 1, 0));
    }

    TEST_P(FastAccum, smoke_ExactProductWithVariedScales)
    {
        const Operands& types = GetParam();
        if(!types.mx)
            GTEST_SKIP() << "no block scales";
        for(const auto& [m, n, k] :
            {std::array<int64_t, 3>{16, 16, 128}, {33, 17, 256}, {127, 65, 1024}, {300, 200, 4096}})
        {
            SCOPED_TRACE("M " + std::to_string(m) + " N " + std::to_string(n) + " K "
                         + std::to_string(k));
            Gemm       gemm(types, m, n, k);
            const auto a = smallIntegers(types.a, m * k, 7), b = smallIntegers(types.b, n * k, 3);
            const auto sa = variedScales(m * k / 32, 3), sb = variedScales(n * k / 32, 7);
            const auto product = exactProduct(types, a, b, m, n, k, sa, sb);
            gemm.upload(a, b);
            gemm.uploadScales(sa, sb);
            for(const Setting& s : kSettings)
            {
                SCOPED_TRACE(describe(s));
                hipblasLtMatmulAlgo_t algo;
                ASSERT_NO_FATAL_FAILURE(find(gemm, s, algo));
                ASSERT_EQ(gemm.launch(algo), HIPBLAS_STATUS_SUCCESS);
                const auto d   = gemm.download();
                int        bad = 0;
                for(size_t i = 0; i < d.size(); ++i)
                    bad += d[i] != product[i];
                EXPECT_EQ(bad, 0) << "wrong elements";
            }
        }
    }

    // DoubleStep holds twice the sum until the end, so it has half the range of the other kernels: a
    // partial sum of 2^127 overflows. The documentation of the attribute states this limit.
    TEST_P(FastAccum, smoke_DoubleStepOverflowsAtHalfTheRange)
    {
        const Operands& types = GetParam();
        if(!types.mx)
            GTEST_SKIP() << "products without block scales are too small";
        constexpr int64_t m = 16, n = 16, k = 256;
        for(const bool cancel : {false, true})
            for(const int exponent : {126, 127})
            {
                SCOPED_TRACE("partial sum 2^" + std::to_string(exponent)
                             + (cancel ? ", cancelled by the next K step" : ""));
                Gemm                 gemm(types, m, n, k);
                std::vector<uint8_t> a(m * k, encode(types.a, 0)), b(n * k, encode(types.b, 0));
                a[0] = encode(types.a, 1);
                b[0] = b[128] = encode(types.b, 1);
                if(cancel)
                    a[128] = encode(types.a, -1);
                gemm.upload(a, b);
                gemm.uploadScales(
                    std::vector<uint8_t>(m * k / 32, static_cast<uint8_t>(127 + 63)),
                    std::vector<uint8_t>(n * k / 32, static_cast<uint8_t>(127 + exponent - 63)));
                for(const Setting& s : kSettings)
                {
                    SCOPED_TRACE(describe(s));
                    hipblasLtMatmulAlgo_t algo;
                    ASSERT_NO_FATAL_FAILURE(find(gemm, s, algo));
                    ASSERT_EQ(gemm.launch(algo), HIPBLAS_STATUS_SUCCESS);
                    const auto d          = gemm.download();
                    const bool doubleStep = !s.fastAccum && s.uniformOrder;
                    if(doubleStep && exponent == 127)
                        EXPECT_FALSE(std::isfinite(d[0])) << d[0];
                    else
                        EXPECT_EQ(d[0], cancel ? 0.0f : std::ldexp(1.0f, exponent));
                    for(size_t i = 1; i < d.size(); ++i)
                        ASSERT_EQ(d[i], 0) << "element " << i;
                }
            }
    }

    // DoubleStep leaves -2 * A * B in the accumulator, so alpha and beta must see it corrected.
    TEST_P(FastAccum, smoke_ExactProductWithAlphaAndBeta)
    {
        for(const auto& [alpha, beta] :
            {std::pair{1.f, 1.f}, {2.f, 0.f}, {-1.f, 0.f}, {-0.5f, -2.f}, {0.f, 2.f}})
            ASSERT_NO_FATAL_FAILURE(checkExact(GetParam(), 96, 80, 256, HIP_R_32F, alpha, beta));
    }

    // |D| stays below 256, exact in BF16 and FP16.
    TEST_P(FastAccum, smoke_ExactProductForEveryOutputType)
    {
        const Operands& types = GetParam();
        if(types.mx && types.a == HIP_R_8F_E5M2 && types.b == HIP_R_8F_E5M2)
            GTEST_SKIP() << "MXBF8 x MXBF8 has kernels only for FP32 output";
        for(auto typeD : {HIP_R_16BF, HIP_R_16F})
            for(float beta : {0.f, 1.f})
                ASSERT_NO_FATAL_FAILURE(checkExact(types, 96, 80, 32, typeD, 1, beta));
    }

    // The default accumulation rounds every step the same way, so products of one sign leave a
    // one-sided error. The precise variants must cancel most of it, for either sign. This holds
    // for values within a few binades: products far below the last bit of the sum round by almost a whole
    // step in the negated passes, so data that spans the full exponent range is not covered here.
    TEST_P(FastAccum, smoke_PreciseVariantsRemoveOneSidedError)
    {
        const Operands&   types = GetParam();
        constexpr int64_t m = 96, n = 80, k = 65536;
        Gemm              gemm(types, m, n, k);
        auto              a = positiveValues(types.a, m * k, 1);
        const auto        b = positiveValues(types.b, n * k, 2);
        std::vector<uint8_t> sa, sb;
        if(types.mx)
        {
            sa = variedScales(m * k / 32, 3);
            sb = variedScales(n * k / 32, 7);
            gemm.uploadScales(sa, sb);
        }
        auto exact = exactProduct(types, a, b, m, n, k, sa, sb);
        for(const char* sign : {"positive", "negative"})
        {
            SCOPED_TRACE(std::string(sign) + " products");
            gemm.upload(a, b);
            double defaultError = 0;
            for(const Setting& s : {kFast, kFlipNegate, kDoubleStep})
            {
                SCOPED_TRACE(describe(s));
                hipblasLtMatmulAlgo_t algo;
                ASSERT_NO_FATAL_FAILURE(find(gemm, s, algo));
                ASSERT_EQ(gemm.launch(algo), HIPBLAS_STATUS_SUCCESS);
                const auto d    = gemm.download();
                double     mean = 0; // signed, relative
                for(size_t i = 0; i < d.size(); ++i)
                    mean += (d[i] - exact[i]) / exact[i] / d.size();
                RecordProperty(std::string("ppm_") + sign + "_" + s.variant,
                               std::to_string(mean * 1e6));
                if(s.fastAccum)
                    defaultError = std::abs(mean);
                else
                    EXPECT_LT(std::abs(mean), defaultError / 4);
            }
            for(auto& bits : a)
                bits ^= 0x80;
            for(auto& value : exact)
                value = -value;
        }
    }

    // The default and DoubleStep kernels repeat bit for bit. FlipNegate draws new signs for every
    // launch; if it ever repeats over all of these, its random source is not working.
    TEST_P(FastAccum, smoke_RepeatabilityMatchesTheVariant)
    {
        const Operands&   types = GetParam();
        constexpr int64_t m = 256, n = 256, k = 16384;
        Gemm              gemm(types, m, n, k);
        gemm.upload(positiveValues(types.a, m * k, 3), positiveValues(types.b, n * k, 4));
        for(const Setting& s : {kFast, kFlipNegate, kDoubleStep})
        {
            SCOPED_TRACE(describe(s));
            hipblasLtMatmulAlgo_t algo;
            ASSERT_NO_FATAL_FAILURE(find(gemm, s, algo));
            std::vector<float> first;
            int                changed = 0;
            for(int run = 0; run < 6; ++run)
            {
                ASSERT_EQ(gemm.launch(algo), HIPBLAS_STATUS_SUCCESS);
                const auto d = gemm.download();
                if(first.empty())
                    first = d;
                changed += d != first;
            }
            if(s.random)
                EXPECT_GT(changed, 0) << "six launches drew the same signs";
            else
                EXPECT_EQ(changed, 0);
        }
    }

    // Under a uniform summation order, equal rows of op(A) must give bitwise equal rows of D. StreamK
    // has its own split of K for this, which the host selects at launch. The first size has more
    // tiles than workgroups; the others split every tile along K, the last one into unequal parts.
    TEST_P(FastAccum, smoke_DoubleStepKeepsRowsUniform)
    {
        const Operands& types = GetParam();
        for(const auto& [m, n, k] :
            {std::array<int64_t, 3>{4096, 1024, 1024},
             {517, 131, 8192},
             {48, 64, 65536},
             {96, 128, 40032}})
        {
            SCOPED_TRACE("M " + std::to_string(m) + " N " + std::to_string(n) + " K "
                         + std::to_string(k));
            Gemm gemm(types, m, n, k);
            auto a = positiveValues(types.a, m * k, 5);
            for(int64_t i = 1; i < m; ++i)
                std::copy_n(a.begin(), k, a.begin() + i * k);
            gemm.upload(a, positiveValues(types.b, n * k, 6));
            hipblasLtMatmulAlgo_t algo;
            ASSERT_NO_FATAL_FAILURE(find(gemm, kDoubleStep, algo));
            ASSERT_EQ(gemm.launch(algo), HIPBLAS_STATUS_SUCCESS);
            const auto d   = gemm.download();
            int        bad = 0;
            for(int64_t j = 0; j < n; ++j)
                for(int64_t i = 1; i < m; ++i)
                    bad += d[j * m + i] != d[j * m];
            EXPECT_EQ(bad, 0);
        }
    }

    TEST_P(FastAccum, smoke_RefusesAlgoFoundUnderOtherSettings)
    {
        const Operands& types = GetParam();
        Gemm            gemm(types, 96, 80, 256);
        gemm.upload(smallIntegers(types.a, 96 * 256, 7), smallIntegers(types.b, 80 * 256, 3));
        for(const Setting& found : {kFast, kFlipNegate, kDoubleStep})
        {
            hipblasLtMatmulAlgo_t algo;
            ASSERT_NO_FATAL_FAILURE(find(gemm, found, algo));
            for(const Setting& run : {kFast, kFlipNegate, kDoubleStep})
            {
                gemm.apply(run);
                EXPECT_EQ(gemm.launch(algo),
                          serves(gemm.kernelName(algo), run) ? HIPBLAS_STATUS_SUCCESS
                                                             : HIPBLAS_STATUS_INVALID_VALUE)
                    << "found with " << describe(found) << ", launched with " << describe(run);
            }
        }
    }

    // The same when the launch re-selects the algo for another compute unit count: re-selection must
    // not replace the algo before it is checked. Needs HIPBLASLT_ADAPTIVE_SM_COUNT_FORCE.
    TEST_P(FastAccum, smoke_RefusesAlgoFoundUnderOtherSettingsAtAnotherLaunchHint)
    {
        const auto config = rocblaslt::adaptive_sm::Config::fromEnv();
        if(!config.force)
            GTEST_SKIP() << "set HIPBLASLT_ADAPTIVE_SM_COUNT_FORCE";
        const Operands& types = GetParam();
        Gemm            gemm(types, 96, 80, 256);
        gemm.allowStreamK();
        gemm.upload(smallIntegers(types.a, 96 * 256, 7), smallIntegers(types.b, 80 * 256, 3));
        for(const Setting& found : {kFast, kFlipNegate, kDoubleStep})
        {
            hipblasLtMatmulAlgo_t algo;
            ASSERT_NO_FATAL_FAILURE(find(gemm, found, algo));
            uint32_t hint = 0;
            ASSERT_TRUE(rocblaslt::adaptive_sm::algoTag(algo.data, &hint));
            rocblaslt::adaptive_sm::tagAlgo(algo.data, config.force ^ 1);
            for(const Setting& run : {kFast, kFlipNegate, kDoubleStep})
            {
                gemm.apply(run);
                EXPECT_EQ(gemm.launch(algo),
                          serves(gemm.kernelName(algo), run) ? HIPBLAS_STATUS_SUCCESS
                                                             : HIPBLAS_STATUS_INVALID_VALUE)
                    << "found with " << describe(found) << ", launched with " << describe(run);
            }
        }
    }

    // The handle asks for a uniform order by default on this device. A descriptor that sets 0 must
    // still win when the kernel is selected through the C++ interface.
    TEST_P(FastAccum, smoke_CppInterfaceFollowsTheDescriptor)
    {
        const Operands& types = GetParam();
        Gemm            gemm(types, 96, 80, 256);
        gemm.upload(smallIntegers(types.a, 96 * 256, 7), smallIntegers(types.b, 80 * 256, 3));
        for(const Setting& s : kSettings)
        {
            SCOPED_TRACE(describe(s));
            gemm.apply(s);
            const std::string name = gemm.launchCpp();
            ASSERT_FALSE(name.empty()) << "no kernel";
            EXPECT_TRUE(serves(name, s)) << name;
        }
    }

    // A preference of 0 or 1 overrides the descriptor's order for its own query only: a later query
    // that leaves the order to the descriptor gets it back.
    TEST_P(FastAccum, smoke_PreferenceOverridesTheDescriptorForOneQuery)
    {
        const Operands& types = GetParam();
        Gemm            gemm(types, 96, 80, 256);
        gemm.upload(smallIntegers(types.a, 96 * 256, 7), smallIntegers(types.b, 80 * 256, 3));
        for(const Setting& s : {kFlipNegate, kDoubleStep})
        {
            gemm.apply(s);
            for(const Setting& other : {kFlipNegate, kDoubleStep})
            {
                SCOPED_TRACE(describe(s) + ", preference " + std::to_string(other.uniformOrder));
                for(bool setAgain : {false, true})
                {
                    const std::string name = gemm.launchCpp({other.uniformOrder}, setAgain);
                    EXPECT_TRUE(!name.empty() && serves(name, other)) << name;
                }
                const std::string name = gemm.launchCpp({other.uniformOrder, -1});
                EXPECT_TRUE(!name.empty() && serves(name, s)) << name;
            }
        }
    }

    TEST_P(FastAccum, smoke_PreferenceOverridesAGroupForOneQuery)
    {
        const Operands&                    types = GetParam();
        std::vector<std::unique_ptr<Gemm>> owned;
        std::vector<Gemm*>                 gemms;
        for(int64_t size : {272, 528})
        {
            owned.push_back(std::make_unique<Gemm>(types, size, size + 16, 256));
            gemms.push_back(owned.back().get());
            gemms.back()->upload(smallIntegers(types.a, size * 256, 7),
                                 smallIntegers(types.b, (size + 16) * 256, 3));
        }
        for(const auto& settings : {std::array{kFlipNegate, kFlipNegate},
                                    std::array{kFlipNegate, kDoubleStep},
                                    std::array{kDoubleStep, kFlipNegate}})
        {
            bool uniform = false;
            for(size_t i = 0; i < gemms.size(); ++i)
            {
                gemms[i]->apply(settings[i]);
                uniform |= settings[i].uniformOrder != 0;
            }
            for(const Setting& other : {kFlipNegate, kDoubleStep})
            {
                SCOPED_TRACE(describe(settings[0]) + "; " + describe(settings[1]) + ", preference "
                             + std::to_string(other.uniformOrder));
                std::string name = Gemm::launchGroup(gemms, false, {other.uniformOrder});
                if(name.empty())
                    GTEST_SKIP() << "the library has no kernel for groups of this type";
                EXPECT_TRUE(serves(name, other)) << name;
                name = Gemm::launchGroup(gemms, false, {other.uniformOrder, -1});
                EXPECT_TRUE(!name.empty() && serves(name, uniform ? kDoubleStep : kFlipNegate))
                    << name;
            }
        }
    }

    // One launch runs one variant for a whole group: the one that meets every member's request.
    TEST_P(FastAccum, smoke_GroupRunsOneVariant)
    {
        const Operands&   types = GetParam();
        constexpr int64_t k     = 4096;
        for(bool userArgs : {false, true})
        {
            if(userArgs && types.mx)
                continue; // UserArguments has no block scale pointers
            SCOPED_TRACE(userArgs ? "arguments in device memory" : "arguments from the host");
            std::vector<std::unique_ptr<Gemm>> owned;
            std::vector<Gemm*>                 gemms;
            for(int64_t size : {272, 528, 144})
            {
                owned.push_back(std::make_unique<Gemm>(types, size, size + 16, k));
                gemms.push_back(owned.back().get());
                gemms.back()->upload(positiveValues(types.a, size * k, 3),
                                     positiveValues(types.b, (size + 16) * k, 4));
            }
            const auto run = [&](const std::array<Setting, 3>& settings, const Setting& expected) {
                for(size_t i = 0; i < gemms.size(); ++i)
                {
                    gemms[i]->apply(settings[i]);
                    gemms[i]->fillD(77);
                }
                const std::string name = Gemm::launchGroup(gemms, userArgs);
                EXPECT_TRUE(name.empty() || serves(name, expected)) << name;
                std::vector<std::vector<float>> d;
                if(!name.empty())
                    for(Gemm* g : gemms)
                        d.push_back(g->download());
                return d;
            };
            const auto fast = run({kFast, kFast, kFast}, kFast);
            if(fast.empty())
                GTEST_SKIP() << "the library has no kernel for groups of this type";
            EXPECT_EQ(run({kFast, kFastAnyOrder, kFast}, kFast), fast);
            for(const auto& settings : {std::array{kFlipNegate, kFlipNegate, kFlipNegate},
                                        std::array{kFastAnyOrder, kFastAnyOrder, kFlipNegate},
                                        std::array{kFlipNegate, kFastAnyOrder, kFastAnyOrder}})
            {
                const auto d = run(settings, kFlipNegate);
                ASSERT_EQ(d.size(), fast.size());
                for(size_t i = 0; i < d.size(); ++i)
                    EXPECT_NE(d[i], fast[i]) << "gemm " << i << " ran Default";
            }
            const auto precise = run({kDoubleStep, kDoubleStep, kDoubleStep}, kDoubleStep);
            ASSERT_EQ(precise.size(), fast.size());
            EXPECT_NE(precise, fast);
            for(const auto& settings : {std::array{kFastAnyOrder, kFlipNegate, kDoubleStep},
                                        std::array{kFast, kFastAnyOrder, kFlipNegate}})
                EXPECT_EQ(run(settings, kDoubleStep), precise);
            EXPECT_EQ(run({kFast, kFast, kFast}, kFast), fast);
        }
    }

    // Every kernel the library offers, not only the best ranked one: right variant, exact product,
    // and for FP32 output the one-sided error and the repeatability of its variant.
    TEST_P(FastAccum, nightly_EveryKernel)
    {
        const Operands&   types = GetParam();
        constexpr int64_t m = 261, n = 133, kLong = 16384;
        const auto        longA      = positiveValues(types.a, m * kLong, 7);
        const auto        longB      = positiveValues(types.b, n * kLong, 8);
        const auto        longExact  = exactProduct(types, longA, longB, m, n, kLong);
        int               checked[3] = {}, failed = 0;
        const auto        fail = [&](const std::string& what, const std::string& name) {
            if(failed++ < 20)
                ADD_FAILURE() << what << ": " << name;
        };
        for(auto typeD : {HIP_R_32F, HIP_R_16BF, HIP_R_16F})
            for(int trans = 0; trans < (types.mx ? 1 : 4); ++trans)
            {
                const bool transA = !(trans & 1), transB = trans & 2;
                SCOPED_TRACE("D type " + std::to_string(typeD) + (transA ? " T" : " N")
                             + (transB ? "T" : "N"));
                // |D| has to stay exact in a 16-bit output.
                const int64_t k = typeD == HIP_R_32F ? 992 : 32;
                const auto    a = smallIntegers(types.a, m * k, 7);
                const auto    b = smallIntegers(types.b, n * k, 3);
                const auto    exact = exactProduct(types, a, b, m, n, k);
                Gemm          gemm(types, m, n, k, typeD, transA, transB);
                gemm.upload(a, b);
                const bool rounds = typeD == HIP_R_32F;
                Gemm       longGemm(types, m, n, rounds ? kLong : 32, typeD, transA, transB);
                if(rounds)
                    longGemm.upload(longA, longB);

                double defaultError = 0;
                int    mode         = 0;
                for(const Setting& s : {kFastAnyOrder, kFlipNegate, kDoubleStep})
                {
                    SCOPED_TRACE(describe(s));
                    gemm.apply(s);
                    for(auto& algo : gemm.queryAll())
                    {
                        const std::string name = gemm.kernelName(algo);
                        if(!serves(name, s))
                            fail("wrong variant", name);
                        gemm.fillD(77);
                        if(gemm.launch(algo) != HIPBLAS_STATUS_SUCCESS)
                        {
                            fail("launch failed", name);
                            continue;
                        }
                        const auto d = gemm.download();
                        if(!std::equal(d.begin(), d.end(), exact.begin(), [](float x, double y) {
                               return x == y;
                           }))
                            fail("wrong product", name);
                        ++checked[mode];
                    }
                    if(rounds)
                    {
                        longGemm.apply(s);
                        for(auto& algo : longGemm.queryAll())
                        {
                            const std::string name = longGemm.kernelName(algo);
                            if(longGemm.launch(algo) != HIPBLAS_STATUS_SUCCESS)
                            {
                                fail("long launch failed", name);
                                continue;
                            }
                            const auto d    = longGemm.download();
                            double     mean = 0;
                            for(size_t i = 0; i < d.size(); ++i)
                                mean += (d[i] - longExact[i]) / longExact[i] / d.size();
                            if(s.fastAccum)
                                defaultError = std::max(defaultError, std::abs(mean));
                            else if(!(std::abs(mean) < defaultError / 4))
                                fail("one-sided error " + std::to_string(mean * 1e6)
                                         + " ppm, default " + std::to_string(defaultError * 1e6),
                                     name);
                            if(!s.random)
                            {
                                EXPECT_EQ(longGemm.launch(algo), HIPBLAS_STATUS_SUCCESS);
                                if(longGemm.download() != d)
                                    fail("not repeatable", name);
                            }
                        }
                    }
                    ++mode;
                }
            }
        RecordProperty("kernels_default", checked[0]);
        RecordProperty("kernels_flipnegate", checked[1]);
        RecordProperty("kernels_doublestep", checked[2]);
        EXPECT_EQ(failed, 0);
        EXPECT_GT(checked[1], 0);
        EXPECT_GT(checked[2], 0);
    }

    constexpr Operands kEightBitFloats[] = {
        {HIP_R_8F_E4M3, HIP_R_8F_E4M3, false, "F8F8"},
        {HIP_R_8F_E5M2, HIP_R_8F_E5M2, false, "B8B8"},
        {HIP_R_8F_E4M3, HIP_R_8F_E5M2, false, "F8B8"},
        {HIP_R_8F_E5M2, HIP_R_8F_E4M3, false, "B8F8"},
        {HIP_R_8F_E4M3, HIP_R_8F_E4M3, true, "MXF8F8"},
        {HIP_R_8F_E5M2, HIP_R_8F_E5M2, true, "MXB8B8"},
        {HIP_R_8F_E4M3, HIP_R_8F_E5M2, true, "MXF8B8"},
        {HIP_R_8F_E5M2, HIP_R_8F_E4M3, true, "MXB8F8"},
    };

    INSTANTIATE_TEST_SUITE_P(EightBitFloats, FastAccum, ::testing::ValuesIn(kEightBitFloats), [](const auto& info) {
        return std::string(info.param.name);
    });

    // gfx1250-strict has only the Default kernels, and they serve FAST_ACCUM 0 too.
    class FastAccumStrict : public ::testing::TestWithParam<Operands>
    {
    };

    TEST_P(FastAccumStrict, smoke_DefaultKernelServesPreciseRequests)
    {
        if(!deviceIs("gfx1250-strict"))
            GTEST_SKIP() << "only for gfx1250-strict";
        Gemm gemm(GetParam(), 96, 80, 256);
        for(const Setting& s : {kFlipNegate, kDoubleStep})
        {
            hipblasLtMatmulAlgo_t algo;
            gemm.apply(s);
            ASSERT_TRUE(gemm.query(algo)) << "no kernel for " << describe(s);
            const std::string name = gemm.kernelName(algo);
            EXPECT_FALSE(name.empty());
            EXPECT_EQ(tagOf(name), "") << name;
            EXPECT_EQ(gemm.launch(algo), HIPBLAS_STATUS_SUCCESS) << describe(s);
        }
    }

    // The launch still works there, so one line in the log tells that the setting has no effect. A
    // gfx1250 library that was built without the precise kernels gives the same report.
    TEST_P(FastAccumStrict, smoke_ReportsOnceThatTheSettingHasNoEffect)
    {
        Gemm                  gemm(GetParam(), 96, 80, 256);
        hipblasLtMatmulAlgo_t precise;
        gemm.apply(kDoubleStep);
        if(!deviceIs("gfx1250-strict")
           && !(onGfx1250() && gemm.query(precise) && tagOf(gemm.kernelName(precise)).empty()))
            GTEST_SKIP() << "the library has the precise kernels, or the device never has them";

        // The logger reads its environment once per process and the report comes once per process,
        // so the launches run in a new copy of this binary.
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        const test_env::ScopedEnv level("HIPBLASLT_LOG_LEVEL", "1");
        const test_env::ScopedEnv mask("HIPBLASLT_LOG_MASK", nullptr);
        const test_env::ScopedEnv file("HIPBLASLT_LOG_FILE", nullptr);

        const std::string marker   = "FAST_ACCUM 0 starts here";
        const std::string report   = "FAST_ACCUM 0 has no effect";
        const auto        launches = [&] {
            bool good = true;
            for(const Setting& s : {kFast, kDoubleStep, kFlipNegate, kDoubleStep})
            {
                if(s.fastAccum == 0 && good)
                    std::cerr << marker << std::endl;
                hipblasLtMatmulAlgo_t algo;
                gemm.apply(s);
                good = good && gemm.query(algo) && gemm.launch(algo) == HIPBLAS_STATUS_SUCCESS;
            }
            std::exit(good ? 0 : 1);
        };
        const auto reportedOnceAfterTheMarker = [&](const std::string& log) {
            const auto first = log.find(report);
            return first != std::string::npos && log.find(marker) < first
                   && log.find(report, first + 1) == std::string::npos;
        };
        EXPECT_EXIT(launches(),
                    ::testing::ExitedWithCode(0),
                    ::testing::Truly(reportedOnceAfterTheMarker));
    }

    INSTANTIATE_TEST_SUITE_P(EightBitFloats,
                             FastAccumStrict,
                             ::testing::ValuesIn(kEightBitFloats),
                             [](const auto& info) { return std::string(info.param.name); });

    // Types without variants: the attribute changes neither the kernel nor what may be launched.
    class FastAccumIgnored : public ::testing::TestWithParam<Operands>
    {
    };

    TEST_P(FastAccumIgnored, smoke_SameKernelForEverySetting)
    {
        Gemm gemm(GetParam(), 96, 80, 256);
        int  compared = 0;
        for(int32_t uniformOrder : {0, 1})
        {
            hipblasLtMatmulAlgo_t fast, precise;
            gemm.apply({1, uniformOrder, ""});
            if(!gemm.query(fast))
                continue;
            ++compared;
            gemm.apply({0, uniformOrder, ""});
            ASSERT_TRUE(gemm.query(precise)) << "no kernel";
            const std::string name = gemm.kernelName(fast);
            EXPECT_EQ(tagOf(name), "") << name;
            EXPECT_EQ(name, gemm.kernelName(precise));
            EXPECT_EQ(gemm.launch(fast), HIPBLAS_STATUS_SUCCESS);
        }
        if(onGfx1250())
            EXPECT_EQ(compared, 2);
        else if(!compared)
            GTEST_SKIP() << "this device has no kernel for these types";
    }

    INSTANTIATE_TEST_SUITE_P(OtherTypes,
                             FastAccumIgnored,
                             ::testing::Values(Operands{HIP_R_16BF, HIP_R_16BF, false, "BF16"},
                                               Operands{HIP_R_8F_E4M3, HIP_R_4F_E2M1, true, "MXF8F4"}),
                             [](const auto& info) { return std::string(info.param.name); });
}
