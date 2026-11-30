// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The near-die MXFP6 GEMM reads the closer memory only when its operands sit in a
// physically contiguous allocation. SameResultAsOrdinaryAllocation checks that
// this allocation returns the same result as an ordinary buffer. KernelTimes
// reports the time of each registered kernel.
//
// The suite name starts with "stress" so the large-memory tier runs it. A normal
// PR run does not: the allocation is 64 GiB + 2 MiB, and it is skipped unless the
// GPU is gfx950 chip 0x75a0 or 0x75a3, the driver is amdgpu 6.19 or newer, and less
// than 2 GiB of device memory is in use.
//
// NearDieTransform_pre_checkin feeds the GEMM the operands hipblasLtMatrixTransform
// places, in ordinary allocations. It allocates 3860 MiB of device memory: the
// placed A, B and A scales (2052, 1028 and 92 MiB), their sources (192, 192 and
// 8 MiB), B's scales (8 MiB), D (32 MiB) and the workspace (256 MiB). The images
// makeImages returns hold 6004 MiB of host memory. The test skips on the same device
// and driver conditions.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include "mxDataGen.hpp"
#include "mx_tile128x4.hpp"

#include <Tensile/hip/HipHardware.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    constexpr int64_t kM          = 4096;
    constexpr int64_t kN          = 4096;
    constexpr int64_t kK          = 65536;
    constexpr int64_t kKBlocks    = kK / 32;
    constexpr int     kCold       = 200;
    constexpr int     kHot        = 500;
    constexpr size_t  kWorkspace  = 256ull << 20;
    constexpr int64_t kArenaBytes = (64ll << 30) + (2ll << 20);
    constexpr int64_t kCleanBelow = 2ll << 30;
    constexpr int64_t kSlotAlign  = 512ll << 20;
    constexpr int64_t kArenaLimit = 32ll << 30;

    float       kAlpha = 1.f;
    float       kBeta  = 0.f;

    // Bytes of device memory in use, or -1 when the file cannot be read.
    int64_t vramUsed(hipDeviceProp_t const& prop)
    {
        char path[160];
        std::snprintf(path,
                      sizeof(path),
                      "/sys/bus/pci/devices/%04x:%02x:%02x.0/mem_info_vram_used",
                      prop.pciDomainID,
                      prop.pciBusID,
                      prop.pciDeviceID);
        FILE* f = std::fopen(path, "r");
        if(!f)
            return -1;
        long long used = -1;
        if(std::fscanf(f, "%lld", &used) != 1)
            used = -1;
        std::fclose(f);
        return used;
    }

    struct Arena
    {
        void*   raw  = nullptr;
        char*   base = nullptr;
        int64_t next = 0;

        ~Arena()
        {
            if(raw)
                static_cast<void>(hipFree(raw));
        }

        // 512 MiB aligned, so bits 21 and 28 of an offset match the arena.
        char* slot(int64_t bytes)
        {
            int64_t const off = (next + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
            if(off + bytes > kArenaLimit)
                return nullptr;
            next = off + bytes;
            return base + off;
        }
    };

    struct Owned
    {
        std::vector<void*> ptrs;
        ~Owned()
        {
            for(void* p : ptrs)
                if(p)
                    static_cast<void>(hipFree(p));
        }
        void* alloc(size_t bytes)
        {
            void* p = nullptr;
            if(hipMalloc(&p, bytes) != hipSuccess)
                return nullptr;
            ptrs.push_back(p);
            return p;
        }
    };

    bool upload(void* dst, void const* src, size_t bytes)
    {
        return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) == hipSuccess;
    }

    // Skips unless this device and driver select the near-die kernels. GTEST_SKIP and
    // ASSERT_* return from here only, so the caller must return when IsSkipped() or
    // HasFatalFailure().
    void requireNearDie(hipDeviceProp_t& prop, int& chip)
    {
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count < 1)
            GTEST_SKIP() << "No GPU available";
        int device = 0;
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&prop, device), hipSuccess);
        if(std::string(prop.gcnArchName).rfind("gfx950", 0) != 0)
            GTEST_SKIP() << "The near-die kernels are registered for gfx950 only";
        ASSERT_EQ(hipDeviceGetAttribute(&chip, hipDeviceAttributePciChipId, device), hipSuccess);
        if(chip != 0x75a0 && chip != 0x75a3)
            GTEST_SKIP() << "The near-die kernels are registered for chips 0x75a0 and 0x75a3 only";
        if(!TensileLite::hip::page24RuleHolds(TensileLite::hip::amdgpuModuleVersion()))
            GTEST_SKIP() << "The near-die kernels are selected on amdgpu 6.19 and newer";
    }

    // Skips as requireNearDie does, and unless the contiguous allocation succeeds.
    void openArena(Arena& arena, int& chip)
    {
        hipDeviceProp_t prop{};
        requireNearDie(prop, chip);
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;
        int64_t const used = vramUsed(prop);
        if(used < 0)
            GTEST_SKIP() << "Could not read device memory in use";
        if(used >= kCleanBelow)
            GTEST_SKIP() << "Device memory in use is " << (used >> 20)
                         << " MiB; the contiguous allocation needs under 2 GiB";

        if(hipExtMallocWithFlags(
               &arena.raw, static_cast<size_t>(kArenaBytes), hipDeviceMallocContiguous)
               != hipSuccess
           || !arena.raw)
            GTEST_SKIP() << "The contiguous allocation failed";
        if(reinterpret_cast<uintptr_t>(arena.raw) % (2u << 20) != 0)
            GTEST_SKIP() << "The contiguous allocation is not aligned to 2 MiB";
        arena.base = static_cast<char*>(arena.raw);
    }

    struct Guard
    {
        hipblasLtHandle_t handle;
        hipStream_t       stream;
        ~Guard()
        {
            if(stream)
                static_cast<void>(hipStreamDestroy(stream));
            if(handle)
                hipblasLtDestroy(handle);
        }
    };

    struct Images
    {
        std::vector<uint8_t> nearA;
        std::vector<uint8_t> nearB;
        std::vector<uint8_t> nearScaleA;
        std::vector<uint8_t> scaleB;
        std::vector<uint8_t> groupedA;
        std::vector<uint8_t> groupedB;
        std::vector<uint8_t> groupedScaleA;
        std::vector<uint8_t> planarA;
        std::vector<uint8_t> planarB;
        // Dequantized values, index k + row * K.
        std::vector<float> refA;
        std::vector<float> refB;
    };

    // trig_float, the same fill hipblaslt-bench uses. A constant byte pattern,
    // and zeros in particular, skips real multiply work and reports a higher rate.
    Images makeImages(hipDataType type)
    {
        size_t const         packed  = static_cast<size_t>(kM) * kK * 6 / 8;
        size_t const         nScales = static_cast<size_t>(kM * kKBlocks);
        std::vector<uint8_t> rawA(packed);
        std::vector<uint8_t> rawB(packed);
        std::vector<uint8_t> scalesA(nScales);
        std::vector<uint8_t> scalesB(nScales);
        Images               out;
        out.refA = generateMXInput(type,
                                   HIP_R_8F_UE8M0,
                                   rawA.data(),
                                   scalesA.data(),
                                   kK,
                                   kM,
                                   kK,
                                   true,
                                   32,
                                   1,
                                   true,
                                   MXScaleLayout::None,
                                   "trig_float");
        out.refB = generateMXInput(type,
                                   HIP_R_8F_UE8M0,
                                   rawB.data(),
                                   scalesB.data(),
                                   kK,
                                   kN,
                                   kK,
                                   false,
                                   32,
                                   1,
                                   false,
                                   MXScaleLayout::None,
                                   "trig_float");
        {
            std::vector<uint8_t> placed(mx_tile128x4::placedFp6Bytes(kM, false), 0);
            mx_tile128x4::placeFp6Data(placed.data(), rawA.data(), kM, kK, false);
            out.nearA = std::move(placed);
        }
        {
            std::vector<uint8_t> placed(mx_tile128x4::placedFp6Bytes(kN, true), 0);
            mx_tile128x4::placeFp6Data(placed.data(), rawB.data(), kN, kK, true);
            out.nearB = std::move(placed);
        }
        out.nearScaleA = mx_tile128x4::placeScales(scalesA, kKBlocks);
        out.scaleB     = mx_tile128x4::shuffleScales(scalesB, kN, kKBlocks);
        out.groupedA.resize(packed);
        out.groupedB.resize(packed);
        mx_tile128x4::tileFp6Data(
            out.groupedA.data(), rawA.data(), kM, kK, mx_tile128x4::TileOrder::P48);
        mx_tile128x4::tileFp6Data(
            out.groupedB.data(), rawB.data(), kN, kK, mx_tile128x4::TileOrder::P48);
        out.groupedScaleA = mx_tile128x4::shuffleScales(scalesA, kM, kKBlocks);
        out.planarA.resize(packed);
        mx_tile128x4::tileFp6Data(
            out.planarA.data(), rawA.data(), kM, kK, mx_tile128x4::TileOrder::P16);
        out.planarB = std::move(rawB);
        return out;
    }

    struct Timed
    {
        double                us = -1;
        std::string           name;
        std::vector<uint16_t> d;
    };

    // One GEMM, timed as the mean of kHot launches after kCold warmup launches.
    // The clock is the host clock around the queued launches, with no flush.
    Timed timeGemm(hipblasLtHandle_t            handle,
                   hipStream_t                  stream,
                   void*                        workspace,
                   void*                        a,
                   void*                        b,
                   void*                        scaleA,
                   void*                        scaleB,
                   void*                        d,
                   hipblasLtOrder_t             orderA,
                   hipblasLtOrder_t             orderB,
                   hipblasLtMatmulMatrixScale_t scaleAMode,
                   hipblasLtMatmulMatrixScale_t scaleBMode,
                   hipDataType                  type = HIP_R_6F_E2M3,
                   int                          cold = kCold,
                   int                          hot  = kHot,
                   bool                         copyOut = true)
    {
        Timed out;
        hipblaslt_ext::GemmProblemType problem(HIPBLAS_OP_T,
                                               HIPBLAS_OP_N,
                                               type,
                                               type,
                                               HIP_R_16BF,
                                               HIP_R_16BF,
                                               HIPBLAS_COMPUTE_32F);
        problem.setOrderA(orderA);
        problem.setOrderB(orderB);
        hipblaslt_ext::GemmEpilogue epilogue;
        epilogue.setScalingAType(scaleAMode);
        epilogue.setScalingBType(scaleBMode);
        hipblaslt_ext::GemmInputs inputs;
        inputs.setA(a);
        inputs.setB(b);
        inputs.setC(d);
        inputs.setD(d);
        inputs.setAlpha(&kAlpha);
        inputs.setBeta(&kBeta);
        inputs.setScaleA(scaleA);
        inputs.setScaleB(scaleB);

        hipblaslt_ext::Gemm gemm(handle,
                                 HIPBLAS_OP_T,
                                 HIPBLAS_OP_N,
                                 type,
                                 type,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIPBLAS_COMPUTE_32F);
        hipblaslt_ext::GemmPreference preference;
        preference.setMaxWorkspaceBytes(kWorkspace);
        preference.setUniformSummationOrder(1);
        std::vector<hipblasLtMatmulHeuristicResult_t> picks;
        if(gemm.setProblem(kM,
                           kN,
                           kK,
                           1,
                           kK,
                           kK,
                           kM,
                           kM,
                           kK * kM,
                           kK * kN,
                           kM * kN,
                           kM * kN,
                           epilogue,
                           inputs,
                           problem)
               != HIPBLAS_STATUS_SUCCESS
           || gemm.algoGetHeuristic(1, preference, picks) != HIPBLAS_STATUS_SUCCESS
           || picks.empty())
        {
            ADD_FAILURE() << "no GEMM for orders " << int(orderA) << " and " << int(orderB);
            return out;
        }
        out.name = hipblaslt_ext::getSolutionNameFromAlgo(handle, picks[0].algo);
        size_t workspaceBytes = 0;
        if(gemm.isAlgoSupported(picks[0].algo, workspaceBytes) != HIPBLAS_STATUS_SUCCESS
           || workspaceBytes > kWorkspace
           || gemm.initialize(picks[0].algo, workspace) != HIPBLAS_STATUS_SUCCESS)
        {
            ADD_FAILURE() << out.name << " could not be initialized";
            return out;
        }
        for(int i = 0; i < cold; ++i)
        {
            if(gemm.run(stream) != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << out.name << " failed during warmup";
                return out;
            }
        }
        if(hipStreamSynchronize(stream) != hipSuccess)
        {
            ADD_FAILURE() << out.name << " warmup did not finish";
            return out;
        }
        auto const t0 = std::chrono::steady_clock::now();
        for(int i = 0; i < hot; ++i)
        {
            if(gemm.run(stream) != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << out.name << " failed during timing";
                return out;
            }
        }
        if(hipStreamSynchronize(stream) != hipSuccess)
        {
            ADD_FAILURE() << out.name << " timed run did not finish";
            return out;
        }
        out.us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                     .count()
                 / hot;
        if(!copyOut)
            return out;
        out.d.resize(static_cast<size_t>(kM * kN));
        if(hipMemcpy(out.d.data(), d, out.d.size() * sizeof(uint16_t), hipMemcpyDeviceToHost)
           != hipSuccess)
            ADD_FAILURE() << out.name << " result copy failed";
        return out;
    }

    float bf16ToFloat(uint16_t bits)
    {
        uint32_t wide  = static_cast<uint32_t>(bits) << 16;
        float    value = 0.f;
        std::memcpy(&value, &wide, sizeof(value));
        return value;
    }

    int mismatchCount(std::vector<uint16_t> const& x, std::vector<uint16_t> const& y)
    {
        int count = 0;
        for(size_t i = 0; i < x.size(); ++i)
            count += x[i] != y[i];
        return count;
    }

    // 56 points against a double dot of the dequantized inputs. Checking every
    // output on the host is a full GEMM of this shape.
    void checkSample(char const*                 typeName,
                     char const*                 kernel,
                     std::vector<float> const&   a,
                     std::vector<float> const&   b,
                     std::vector<uint16_t> const& d)
    {
        int64_t const rows[] = {0, 1, 16, 31, 128, 255, 1024, 4095};
        int64_t const cols[] = {0, 1, 17, 64, 256, 1023, 4095};
        double        maxRel = 0;
        int           nans   = 0;
        for(int64_t m : rows)
            for(int64_t n : cols)
            {
                double dot = 0;
                for(int64_t k = 0; k < kK; ++k)
                    dot += static_cast<double>(a[static_cast<size_t>(k + m * kK)])
                           * static_cast<double>(b[static_cast<size_t>(k + n * kK)]);
                float const got = bf16ToFloat(d[static_cast<size_t>(m + n * kM)]);
                if(!std::isfinite(got) || !std::isfinite(dot))
                    ++nans;
                double const denom = std::max(std::abs(dot), 1.0);
                maxRel = std::max(maxRel, std::abs(static_cast<double>(got) - dot) / denom);
            }
        EXPECT_EQ(nans, 0) << typeName << " " << kernel;
        // bf16 keeps about three decimal digits, so a long fp32 sum still fits.
        EXPECT_LT(maxRel, 1e-2) << typeName << " " << kernel << " max relative error " << maxRel;
    }

    // One hipblasLtMatrixTransform from `src` in order `from` to `dst` in order `to`, both
    // 4096 columns of `m` packed rows, and `expected`, the host image `dst` must then hold.
    struct Placement
    {
        char const*                 what;
        hipDataType                 type;
        uint64_t                    m;
        hipblasLtOrder_t            from;
        hipblasLtOrder_t            to;
        int32_t                     scaleMode;
        void const*                 src;
        void*                       dst;
        std::vector<uint8_t> const* expected;
    };

    // The descriptor and the layouts a client passes to hipblasLtMatrixTransform for p.
    struct TransformArgs
    {
        hipblasLtMatrixTransformDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t        from = nullptr;
        hipblasLtMatrixLayout_t        to   = nullptr;

        explicit TransformArgs(Placement const& p)
        {
            EXPECT_EQ(hipblasLtMatrixTransformDescCreate(&desc, HIP_R_32F), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixTransformDescSetAttribute(
                          desc,
                          HIPBLASLT_MATRIX_TRANSFORM_DESC_C_SCALE_MODE_EXT,
                          &p.scaleMode,
                          sizeof(p.scaleMode)),
                      HIPBLAS_STATUS_SUCCESS);
            from = layout(p, p.from);
            to   = layout(p, p.to);
        }

        ~TransformArgs()
        {
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(from), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(to), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixTransformDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
        }

        static hipblasLtMatrixLayout_t layout(Placement const& p, hipblasLtOrder_t order)
        {
            hipblasLtMatrixLayout_t l{};
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&l, p.type, p.m, kM, static_cast<int64_t>(p.m)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          l, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
                      HIPBLAS_STATUS_SUCCESS);
            return l;
        }
    };

    // The descriptor and the layouts a client passes to hipblasLtMatmul for the near-die
    // GEMM: transposed A in order 107 with scale mode 1020, B in order 108 with scale mode
    // 1018, bf16 D.
    struct NearDieMatmulArgs
    {
        hipblasLtMatmulDesc_t   desc = nullptr;
        hipblasLtMatrixLayout_t a    = nullptr;
        hipblasLtMatrixLayout_t b    = nullptr;
        hipblasLtMatrixLayout_t d    = nullptr;

        NearDieMatmulArgs(void* scaleA, void* scaleB)
        {
            EXPECT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            auto set = [&](hipblasLtMatmulDescAttributes_t attr, auto const& value) {
                EXPECT_EQ(hipblasLtMatmulDescSetAttribute(desc, attr, &value, sizeof(value)),
                          HIPBLAS_STATUS_SUCCESS);
            };
            set(HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLAS_OP_T);
            set(HIPBLASLT_MATMUL_DESC_TRANSB, HIPBLAS_OP_N);
            set(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE,
                HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT);
            set(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE,
                HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT);
            set(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, scaleA);
            set(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, scaleB);
            a = layout(HIP_R_6F_E2M3, kK, kM, HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT);
            b = layout(HIP_R_6F_E2M3, kK, kN, HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT);
            d = layout(HIP_R_16BF, kM, kN, HIPBLASLT_ORDER_COL);
        }

        ~NearDieMatmulArgs()
        {
            for(auto* l : {a, b, d})
                EXPECT_EQ(hipblasLtMatrixLayoutDestroy(l), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
        }

        static hipblasLtMatrixLayout_t
            layout(hipDataType type, int64_t rows, int64_t cols, hipblasLtOrder_t order)
        {
            hipblasLtMatrixLayout_t l{};
            EXPECT_EQ(hipblasLtMatrixLayoutCreate(&l, type, rows, cols, rows),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          l, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
                      HIPBLAS_STATUS_SUCCESS);
            return l;
        }
    };
} // namespace

// One launch is enough: the check is that the contiguous allocation and an
// ordinary buffer return the same result and select the expected kernels.
TEST(stress_near_die_arena, SameResultAsOrdinaryAllocation)
{
    Arena arena;
    int   chip = 0;
    openArena(arena, chip);
    if(IsSkipped() || HasFatalFailure())
        return;

    Images const images = makeImages(HIP_R_6F_E2M3);
    char* const  slotA  = arena.slot(static_cast<int64_t>(images.nearA.size()));
    char* const  slotB  = arena.slot(static_cast<int64_t>(images.nearB.size()));
    char* const  slotSA = arena.slot(static_cast<int64_t>(images.nearScaleA.size()));
    char* const  slotSB = arena.slot(static_cast<int64_t>(images.scaleB.size()));
    ASSERT_NE(slotA, nullptr);
    ASSERT_NE(slotB, nullptr);
    ASSERT_NE(slotSA, nullptr);
    ASSERT_NE(slotSB, nullptr);

    Owned ordinary;
    void* plainA  = ordinary.alloc(images.nearA.size());
    void* plainB  = ordinary.alloc(images.nearB.size());
    void* plainSA = ordinary.alloc(images.nearScaleA.size());
    void* plainSB = ordinary.alloc(images.scaleB.size());
    void* groupA  = ordinary.alloc(images.groupedA.size());
    void* groupB  = ordinary.alloc(images.groupedB.size());
    void* groupSA = ordinary.alloc(images.groupedScaleA.size());
    void* groupSB = ordinary.alloc(images.scaleB.size());
    void* dNear   = ordinary.alloc(static_cast<size_t>(kM * kN) * sizeof(uint16_t));
    void* dPlain  = ordinary.alloc(static_cast<size_t>(kM * kN) * sizeof(uint16_t));
    void* dGroup  = ordinary.alloc(static_cast<size_t>(kM * kN) * sizeof(uint16_t));
    void* ws      = ordinary.alloc(kWorkspace);
    if(!plainA || !plainB || !plainSA || !plainSB || !groupA || !groupB || !groupSA || !groupSB
       || !dNear || !dPlain || !dGroup || !ws)
        GTEST_SKIP() << "An ordinary device allocation failed";

    ASSERT_TRUE(upload(slotA, images.nearA.data(), images.nearA.size()));
    ASSERT_TRUE(upload(slotB, images.nearB.data(), images.nearB.size()));
    ASSERT_TRUE(upload(slotSA, images.nearScaleA.data(), images.nearScaleA.size()));
    ASSERT_TRUE(upload(slotSB, images.scaleB.data(), images.scaleB.size()));
    ASSERT_TRUE(upload(plainA, images.nearA.data(), images.nearA.size()));
    ASSERT_TRUE(upload(plainB, images.nearB.data(), images.nearB.size()));
    ASSERT_TRUE(upload(plainSA, images.nearScaleA.data(), images.nearScaleA.size()));
    ASSERT_TRUE(upload(plainSB, images.scaleB.data(), images.scaleB.size()));
    ASSERT_TRUE(upload(groupA, images.groupedA.data(), images.groupedA.size()));
    ASSERT_TRUE(upload(groupB, images.groupedB.data(), images.groupedB.size()));
    ASSERT_TRUE(upload(groupSA, images.groupedScaleA.data(), images.groupedScaleA.size()));
    ASSERT_TRUE(upload(groupSB, images.scaleB.data(), images.scaleB.size()));

    hipblasLtHandle_t handle = nullptr;
    hipStream_t       stream = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    Guard guard{handle, stream};

    auto const tile = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
    auto const placedScale = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT;
    Timed const near        = timeGemm(handle,
                              stream,
                              ws,
                              slotA,
                              slotB,
                              slotSA,
                              slotSB,
                              dNear,
                              HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT,
                              HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT,
                              placedScale,
                              tile,
                              HIP_R_6F_E2M3,
                              0,
                              1);
    Timed const plain       = timeGemm(handle,
                               stream,
                               ws,
                               plainA,
                               plainB,
                               plainSA,
                               plainSB,
                               dPlain,
                               HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT,
                               HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT,
                               placedScale,
                               tile,
                               HIP_R_6F_E2M3,
                               0,
                               1);
    Timed const grouped     = timeGemm(handle,
                                 stream,
                                 ws,
                                 groupA,
                                 groupB,
                                 groupSA,
                                 groupSB,
                                 dGroup,
                                 HIPBLASLT_ORDER_COL256_R128_P48_EXT,
                                 HIPBLASLT_ORDER_COL256_R128_P48_EXT,
                                 tile,
                                 tile,
                                 HIP_R_6F_E2M3,
                                 0,
                                 1);
    if(HasFailure())
        return;

    EXPECT_NE(near.name.find("ka941ce3864"), std::string::npos) << near.name;
    EXPECT_NE(plain.name.find("ka941ce3864"), std::string::npos) << plain.name;
    EXPECT_NE(grouped.name.find("k067cdb88d0"), std::string::npos) << grouped.name;
    ASSERT_EQ(near.d.size(), plain.d.size());
    auto const mismatch = std::mismatch(near.d.begin(), near.d.end(), plain.d.begin());
    EXPECT_EQ(mismatch.first, near.d.end())
        << "contiguous and ordinary results differ at index "
        << (mismatch.first - near.d.begin());
    EXPECT_GT(std::count_if(near.d.begin(),
                            near.d.end(),
                            [](uint16_t v) { return v != 0; }),
              0)
        << "the result is all zeros";
}

// 1000 cold and 1000 hot launches, host clock around the batch, no flush. The
// near-die kernel's operands sit in the contiguous allocation. The other two
// kernels use ordinary allocations. Both 6-bit types.
TEST(stress_near_die_arena, KernelTimes)
{
    Arena arena;
    int   chip = 0;
    openArena(arena, chip);
    if(IsSkipped() || HasFatalFailure())
        return;

    Images images = makeImages(HIP_R_6F_E2M3);
    char* const  slotA  = arena.slot(static_cast<int64_t>(images.nearA.size()));
    char* const  slotB  = arena.slot(static_cast<int64_t>(images.nearB.size()));
    char* const  slotSA = arena.slot(static_cast<int64_t>(images.nearScaleA.size()));
    char* const  slotSB = arena.slot(static_cast<int64_t>(images.scaleB.size()));
    ASSERT_NE(slotA, nullptr);
    ASSERT_NE(slotB, nullptr);
    ASSERT_NE(slotSA, nullptr);
    ASSERT_NE(slotSB, nullptr);

    Owned ordinary;
    void* groupA  = ordinary.alloc(images.groupedA.size());
    void* groupB  = ordinary.alloc(images.groupedB.size());
    void* groupSA = ordinary.alloc(images.groupedScaleA.size());
    void* groupSB = ordinary.alloc(images.scaleB.size());
    void* planA   = ordinary.alloc(images.planarA.size());
    void* planB   = ordinary.alloc(images.planarB.size());
    void* dGroup  = ordinary.alloc(static_cast<size_t>(kM * kN) * sizeof(uint16_t));
    void* dPlan   = ordinary.alloc(static_cast<size_t>(kM * kN) * sizeof(uint16_t));
    void* dNear   = ordinary.alloc(static_cast<size_t>(kM * kN) * sizeof(uint16_t));
    void* ws      = ordinary.alloc(kWorkspace);
    if(!groupA || !groupB || !groupSA || !groupSB || !planA || !planB || !dGroup || !dPlan
       || !dNear || !ws)
        GTEST_SKIP() << "An ordinary device allocation failed";

    auto uploadAll = [&](Images const& img) {
        ASSERT_TRUE(upload(slotA, img.nearA.data(), img.nearA.size()));
        ASSERT_TRUE(upload(slotB, img.nearB.data(), img.nearB.size()));
        ASSERT_TRUE(upload(slotSA, img.nearScaleA.data(), img.nearScaleA.size()));
        ASSERT_TRUE(upload(slotSB, img.scaleB.data(), img.scaleB.size()));
        ASSERT_TRUE(upload(groupA, img.groupedA.data(), img.groupedA.size()));
        ASSERT_TRUE(upload(groupB, img.groupedB.data(), img.groupedB.size()));
        ASSERT_TRUE(upload(groupSA, img.groupedScaleA.data(), img.groupedScaleA.size()));
        ASSERT_TRUE(upload(groupSB, img.scaleB.data(), img.scaleB.size()));
        ASSERT_TRUE(upload(planA, img.planarA.data(), img.planarA.size()));
        ASSERT_TRUE(upload(planB, img.planarB.data(), img.planarB.size()));
    };

    hipblasLtHandle_t handle = nullptr;
    hipStream_t       stream = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    Guard guard{handle, stream};

    auto const tile        = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT;
    auto const placedScale = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT;
    constexpr int kTableCold = 1000;
    constexpr int kTableHot  = 1000;

    std::printf("amdgpu %s  chip 0x%x  cold %d  hot %d  trig_float  no flush\n",
                TensileLite::hip::amdgpuModuleVersion().c_str(),
                chip,
                kTableCold,
                kTableHot);
    std::printf("%-12s %-6s %6s %6s %6s %7s %7s %7s %7s %9s %8s\n",
                "kernel",
                "type",
                "M",
                "N",
                "K",
                "orderA",
                "orderB",
                "scaleA",
                "scaleB",
                "time_us",
                "tflops");

    auto report = [&](char const*  typeName,
                      char const*  expect,
                      int          orderA,
                      char const*  orderB,
                      int          scaleA,
                      int          scaleB,
                      Timed const& timed) {
        EXPECT_NE(timed.name.find(expect), std::string::npos) << timed.name;
        double const tflops = 2.0 * kM * kN * kK / (timed.us * 1e-6) / 1e12;
        char const*  stem   = "kernel";
        if(timed.name.find("k067cdb88d0") != std::string::npos)
            stem = "k067cdb88d0";
        else if(timed.name.find("kd2977a1791") != std::string::npos)
            stem = "kd2977a1791";
        else if(timed.name.find("ka941ce3864") != std::string::npos)
            stem = "ka941ce3864";
        std::printf("%-12s %-6s %6lld %6lld %6lld %7d %7s %7d %7d %9.3f %8.1f\n",
                    stem,
                    typeName,
                    static_cast<long long>(kM),
                    static_cast<long long>(kN),
                    static_cast<long long>(kK),
                    orderA,
                    orderB,
                    scaleA,
                    scaleB,
                    timed.us,
                    tflops);
    };

    for(auto const type : {HIP_R_6F_E2M3, HIP_R_6F_E3M2})
    {
        if(type != HIP_R_6F_E2M3)
            images = makeImages(type);
        uploadAll(images);
        if(HasFailure())
            return;
        char const* const typeName = type == HIP_R_6F_E2M3 ? "f6_r" : "bf6_r";
        Timed const       grouped  = timeGemm(handle,
                                       stream,
                                       ws,
                                       groupA,
                                       groupB,
                                       groupSA,
                                       groupSB,
                                       dGroup,
                                       HIPBLASLT_ORDER_COL256_R128_P48_EXT,
                                       HIPBLASLT_ORDER_COL256_R128_P48_EXT,
                                       tile,
                                       tile,
                                       type,
                                       kTableCold,
                                       kTableHot,
                                       true);
        Timed const       planar   = timeGemm(handle,
                                      stream,
                                      ws,
                                      planA,
                                      planB,
                                      groupSA,
                                      groupSB,
                                      dPlan,
                                      HIPBLASLT_ORDER_COL256_R128_P16_EXT,
                                      HIPBLASLT_ORDER_COL,
                                      tile,
                                      tile,
                                      type,
                                      kTableCold,
                                      kTableHot,
                                      true);
        Timed const       near     = timeGemm(handle,
                                    stream,
                                    ws,
                                    slotA,
                                    slotB,
                                    slotSA,
                                    slotSB,
                                    dNear,
                                    HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT,
                                    HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT,
                                    placedScale,
                                    tile,
                                    type,
                                    kTableCold,
                                    kTableHot,
                                    true);
        if(HasFailure())
            return;
        report(typeName, "k067cdb88d0", 105, "105", 1018, 1018, grouped);
        report(typeName, "kd2977a1791", 106, "column", 1018, 1018, planar);
        report(typeName, "ka941ce3864", 107, "108", 1020, 1018, near);
        EXPECT_EQ(mismatchCount(grouped.d, planar.d), 0) << typeName;
        EXPECT_EQ(mismatchCount(grouped.d, near.d), 0) << typeName;
        ASSERT_EQ(images.refA.size(), static_cast<size_t>(kM * kK));
        ASSERT_EQ(images.refB.size(), static_cast<size_t>(kN * kK));
        checkSample(typeName, "48-byte", images.refA, images.refB, grouped.d);
        checkSample(typeName, "16-byte", images.refA, images.refB, planar.d);
        checkSample(typeName, "near-die", images.refA, images.refB, near.d);
    }
}

// The client sequence: hipblasLtMatrixTransform places A (order 107), B (order 108) and A's
// scales (scale mode 1020) from the 48-byte tiles and the 128x4 scales, and hipblasLtMatmul
// then multiplies the buffers it wrote. Each placed buffer must equal the mx_tile128x4 host
// image byte for byte, and D must match the dot product of the unplaced values.
TEST(NearDieTransform_pre_checkin, GemmReadsTheTransformOutput)
{
    hipDeviceProp_t prop{};
    int             chip = 0;
    requireNearDie(prop, chip);
    if(IsSkipped() || HasFatalFailure())
        return;

    Images const images = makeImages(HIP_R_6F_E2M3);

    Owned owned;
    void* tiledA  = owned.alloc(images.groupedA.size());
    void* tiledB  = owned.alloc(images.groupedB.size());
    void* tiledSA = owned.alloc(images.groupedScaleA.size());
    void* scaleB  = owned.alloc(images.scaleB.size());
    void* nearA   = owned.alloc(images.nearA.size());
    void* nearB   = owned.alloc(images.nearB.size());
    void* nearSA  = owned.alloc(images.nearScaleA.size());
    void* d       = owned.alloc(static_cast<size_t>(kM * kN) * sizeof(uint16_t));
    void* ws      = owned.alloc(kWorkspace);
    if(!tiledA || !tiledB || !tiledSA || !scaleB || !nearA || !nearB || !nearSA || !d || !ws)
        GTEST_SKIP() << "A device allocation failed";
    ASSERT_TRUE(upload(tiledA, images.groupedA.data(), images.groupedA.size()));
    ASSERT_TRUE(upload(tiledB, images.groupedB.data(), images.groupedB.size()));
    ASSERT_TRUE(upload(tiledSA, images.groupedScaleA.data(), images.groupedScaleA.size()));
    ASSERT_TRUE(upload(scaleB, images.scaleB.data(), images.scaleB.size()));

    hipblasLtHandle_t handle = nullptr;
    hipStream_t       stream = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    Guard guard{handle, stream};

    auto const      placedScale  = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_PAGE24_EXT;
    auto const      scalar       = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    auto const      p48          = HIPBLASLT_ORDER_COL256_R128_P48_EXT;
    Placement const placements[] = {
        {"A, order 107",
         HIP_R_6F_E2M3,
         kK,
         p48,
         HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_EXT,
         scalar,
         tiledA,
         nearA,
         &images.nearA},
        {"B, order 108",
         HIP_R_6F_E2M3,
         kK,
         p48,
         HIPBLASLT_ORDER_COL256_R128_P48_PAGE24_SPLIT_EXT,
         scalar,
         tiledB,
         nearB,
         &images.nearB},
        {"A scales, scale mode 1020",
         HIP_R_8F_UE8M0,
         kKBlocks,
         HIPBLASLT_ORDER_COL,
         HIPBLASLT_ORDER_COL,
         placedScale,
         tiledSA,
         nearSA,
         &images.nearScaleA},
    };
    std::vector<uint8_t> placed;
    for(Placement const& p : placements)
    {
        // The host image is zero where nothing is placed.
        ASSERT_EQ(hipMemsetAsync(p.dst, 0, p.expected->size(), stream), hipSuccess);
        // The client rearranges one ordinary MXFP6 operand, or A's scales, into the layout
        // the near-die GEMM reads.
        TransformArgs const   args(p);
        hipblasStatus_t const status = hipblasLtMatrixTransform(handle,
                                                                args.desc,
                                                                nullptr,
                                                                p.src,
                                                                args.from,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                p.dst,
                                                                args.to,
                                                                stream);
        ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS) << p.what;
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        placed.resize(p.expected->size());
        ASSERT_EQ(hipMemcpy(placed.data(), p.dst, placed.size(), hipMemcpyDeviceToHost),
                  hipSuccess);
        auto const first = static_cast<size_t>(
            std::mismatch(placed.begin(), placed.end(), p.expected->begin()).first
            - placed.begin());
        EXPECT_EQ(first, placed.size()) << p.what << ": first byte that differs from mx_tile128x4";
    }
    placed = {};

    // The client multiplies the buffers the transform wrote: A, B and A's scales. With no
    // algo, hipblasLtMatmul picks the kernel for beta 0 itself.
    NearDieMatmulArgs const args(nearSA, scaleB);
    float const             alpha = 1.f;
    float const             beta  = 0.f;
    ASSERT_EQ(hipblasLtMatmul(handle,
                              args.desc,
                              &alpha,
                              nearA,
                              args.a,
                              nearB,
                              args.b,
                              &beta,
                              d,
                              args.d,
                              d,
                              args.d,
                              nullptr,
                              ws,
                              kWorkspace,
                              stream),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    std::vector<uint16_t> result(static_cast<size_t>(kM * kN));
    ASSERT_EQ(hipMemcpy(result.data(), d, result.size() * sizeof(uint16_t), hipMemcpyDeviceToHost),
              hipSuccess);
    checkSample("f6_r", "near-die, transformed", images.refA, images.refB, result);
}
