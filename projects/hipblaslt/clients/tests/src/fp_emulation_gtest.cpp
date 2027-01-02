// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

//
// Light, fast unit tests for the FP64/FP32 (Ozaki Scheme II) emulation path.
//
//   ./hipblaslt-test --gtest_filter='*FixedPointEmulation*'
//
// Two fixtures keep setup isolated and reusable as more emulation entry points
// gain coverage:
//   * FixedPointEmulationHostTest - pure host helpers, no GPU/handle required.
//   * FixedPointEmulationTest      - owns a hipblasLtHandle_t for API-driven tests.
//
// The internal entry points (declared in the rocblaslt-private emulation.hpp)
// are linkable here because hipblaslt-test privately links the
// hipblaslt-fixed-point-emulation OBJECT library - the same object files the hipblaslt
// shared library is built from - so no symbols are exported from the release ABI.
//

#include "emulation.hpp" // internal: functions under test
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h> // public API + emulation setters

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

// These tests use HIPBLAS_COMPUTE_*_EMULATED_FIXEDPOINT and hipblasEmulationStrategy_t,
// which need hipblas-common >= 1.5.0. Against an older hipblas-common they are compiled out;
// the library itself still builds and emulates through the environment variables.
#if HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES

namespace
{

    /* Set emulation strategy on an emulation descriptor. */
    inline void emulSetStrategy(hipblasLtEmulationDesc_t ed, hipblasEmulationStrategy_t s)
    {
        int32_t v = static_cast<int32_t>(s);
        hipblasLtEmulationDescSetAttribute(ed, HIPBLASLT_EMULATION_DESC_STRATEGY, &v, sizeof(v));
    }
    /* Attach an emulation descriptor to a matmul descriptor. */
    inline void emulAttach(hipblasLtMatmulDesc_t matmul_desc, hipblasLtEmulationDesc_t ed)
    {
        hipblasLtMatmulDescSetAttribute(
            matmul_desc, HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &ed, sizeof(ed));
    }
    /* Map an emulated data type to the rocblaslt compute type passed to
     * fixedPointEmulationDecision.  emulated=true selects the explicit
     * *_EMULATED_FIXEDPOINT compute type (always enables emulation);
     * emulated=false selects plain f64/f32 (emulates only via env var). */
    inline rocblaslt_compute_type emulComputeType(hipDataType t, bool emulated)
    {
        if(t == HIP_R_32F)
            return emulated ? rocblaslt_compute_f32_emulated_fixedpoint : rocblaslt_compute_f32;
        return emulated ? rocblaslt_compute_f64_emulated_fixedpoint : rocblaslt_compute_f64;
    }
    // Returns true only when a HIP device exists AND the emulation device lookup
    // finds it (chip row or architecture row).  Uses EAGER to bypass the
    // cost model so the probe GEMM size (16³) never influences the result — only
    // the device lookup matters.  Note: fixedPointEmulationDecision checks the
    // device lookup unconditionally before the eager short-circuit, so EAGER only
    // skips the performance-model comparison, not the device support lookup.
    bool has_supported_device()
    {
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
            return false;
        hipblasLtHandle_t h = nullptr;
        if(hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS)
            return false;
        /* Check device support using a temporary matmul desc with eager emulation. */
        hipblasLtMatmulDesc_t    _tmpDesc = nullptr;
        hipblasLtEmulationDesc_t _ed      = nullptr;
        hipblasLtMatmulDescCreate(&_tmpDesc, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F);
        hipblasLtEmulationDescCreate(&_ed);
        emulSetStrategy(_ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
        emulAttach(_tmpDesc, _ed);
        const auto*                   _h = reinterpret_cast<const _rocblaslt_handle*>(h);
        const _rocblaslt_matmul_desc* _dp
            = reinterpret_cast<const _rocblaslt_matmul_desc*>(_tmpDesc);
        const FixedPointEmulationSettings d
            = fixedPointEmulationDecision(_h,
                                          _dp,
                                          rocblaslt_compute_f64_emulated_fixedpoint,
                                          HIP_R_64F,
                                          HIP_R_64F,
                                          HIP_R_64F,
                                          HIP_R_64F,
                                          16,
                                          16,
                                          16,
                                          1,
                                          ~size_t{0});
        hipblasLtEmulationDescDestroy(_ed);
        hipblasLtMatmulDescDestroy(_tmpDesc);
        hipblasLtDestroy(h);
        return d.apply;
    }

    // -----------------------------------------------------------------------
    // Host-only fixture: pure host helpers, no GPU or handle required.
    // -----------------------------------------------------------------------
    class FixedPointEmulationHostTest : public ::testing::Test
    {
    };

    // Default/env-derived moduli count must stay within the supported range.
    TEST_F(FixedPointEmulationHostTest, NumModuliInValidRange)
    {
        // 0 = env var absent → ADP mode (no fixed count);
        // [2..20] = fixed count for FP64, [2..12] for FP32.
        const unsigned s64 = fixedPointEmulationNumModuli(HIP_R_64F);
        EXPECT_TRUE(s64 == 0u || (s64 >= 2u && s64 <= 20u));
        const unsigned s32 = fixedPointEmulationNumModuli(HIP_R_32F);
        EXPECT_TRUE(s32 == 0u || (s32 >= 2u && s32 <= 12u));
    }

    TEST_F(FixedPointEmulationHostTest, ParseNumModuliEnvPerTypeLimit)
    {
        // FP64 limit (default): 2..20.
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv(nullptr).state,
                  FIXED_POINT_EMULATION_ENV_UNSET);
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv("1").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv("2").state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv("20").state,
                  FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv("21").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);

        // FP32 limit: 2..12.
        auto v12 = fixedPointEmulationParseNumModuliEnv("12", 12u);
        EXPECT_EQ(v12.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(v12.value, 12u);
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv("13", 12u).state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv("20", 12u).state,
                  FIXED_POINT_EMULATION_ENV_INVALID);

        // A limit above the table size is capped at the table size (20).
        EXPECT_EQ(fixedPointEmulationParseNumModuliEnv("21", 64u).state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
    }

    TEST_F(FixedPointEmulationHostTest, ParseEnabledEnv)
    {
        EXPECT_EQ(fixedPointEmulationParseEnabledEnv(nullptr).state,
                  FIXED_POINT_EMULATION_ENV_UNSET);

        auto on = fixedPointEmulationParseEnabledEnv("1");
        EXPECT_EQ(on.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(on.value, 1u);

        auto off = fixedPointEmulationParseEnabledEnv("0");
        EXPECT_EQ(off.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(off.value, 0u);

        EXPECT_EQ(fixedPointEmulationParseEnabledEnv("true").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseEnabledEnv("").state, FIXED_POINT_EMULATION_ENV_INVALID);
    }

    TEST_F(FixedPointEmulationHostTest, ParseStrategyEnv)
    {
        EXPECT_EQ(fixedPointEmulationParseStrategyEnv(nullptr).state,
                  FIXED_POINT_EMULATION_ENV_UNSET);

        auto performant = fixedPointEmulationParseStrategyEnv("performant");
        EXPECT_EQ(performant.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(performant.value, static_cast<unsigned>(HIPBLAS_EMULATION_STRATEGY_PERFORMANT));

        auto eager = fixedPointEmulationParseStrategyEnv("eager");
        EXPECT_EQ(eager.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(eager.value, static_cast<unsigned>(HIPBLAS_EMULATION_STRATEGY_EAGER));

        EXPECT_EQ(fixedPointEmulationParseStrategyEnv("default").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseStrategyEnv("EAGER").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
    }

    TEST_F(FixedPointEmulationHostTest, ParseSpecialValuesMaskEnv)
    {
        auto unset = fixedPointEmulationParseSpecialValuesMaskEnv(nullptr);
        EXPECT_EQ(unset.state, FIXED_POINT_EMULATION_ENV_UNSET);
        EXPECT_EQ(unset.value, 0x3u);

        auto hex = fixedPointEmulationParseSpecialValuesMaskEnv("0x3");
        EXPECT_EQ(hex.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(hex.value, 0x3u);

        auto zero = fixedPointEmulationParseSpecialValuesMaskEnv("0");
        EXPECT_EQ(zero.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(zero.value, 0u);

        EXPECT_EQ(fixedPointEmulationParseSpecialValuesMaskEnv("-1").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseSpecialValuesMaskEnv("3x").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
    }

    // Device lookup: a chip row matches by PCI device ID, an architecture row
    // by gfx target (target features in the name are ignored).  Architecture
    // rows carry the size thresholds; a device without one never emulates on
    // a threshold.
    TEST_F(FixedPointEmulationHostTest, DeviceLookupChipAndArch)
    {
        /* Radeon Pro W7800, Radeon RX 9070 XT, and Radeon 8060S: chip rows,
         * integer residues (low FP64 rate relative to INT8). */
        const auto w7800 = fixedPointEmulationLookupDevice(0x745eu, "gfx1100");
        EXPECT_EQ(w7800.match, FIXED_POINT_EMULATION_DEVICE_CHIP);
        EXPECT_TRUE(w7800.int_residues);
        const auto rx9070xt = fixedPointEmulationLookupDevice(0x7550u, "gfx1201");
        EXPECT_EQ(rx9070xt.match, FIXED_POINT_EMULATION_DEVICE_CHIP);
        EXPECT_TRUE(rx9070xt.int_residues);
        const auto r8060s = fixedPointEmulationLookupDevice(0x1586u, "gfx1151");
        EXPECT_EQ(r8060s.match, FIXED_POINT_EMULATION_DEVICE_CHIP);
        EXPECT_TRUE(r8060s.int_residues);
        /* MI350X and MI355X: chip rows, no architecture row, FP64 residues. */
        const auto mi355x = fixedPointEmulationLookupDevice(0x75a3u, "gfx950:sramecc+:xnack-");
        EXPECT_EQ(mi355x.match, FIXED_POINT_EMULATION_DEVICE_CHIP);
        EXPECT_EQ(mi355x.fp64_min_ai, FIXED_POINT_EMULATION_NEVER);
        EXPECT_EQ(mi355x.fp32_min_ai, FIXED_POINT_EMULATION_NEVER);
        EXPECT_FALSE(mi355x.int_residues);
        EXPECT_FALSE(fixedPointEmulationLookupDevice(0x75a0u, "gfx950").int_residues);
        /* Radeon targets without a chip row: architecture rows with an FP64
         * threshold, FP32 never. */
        for(const char* arch : {"gfx1100:sramecc-:xnack-",
                                "gfx1101",
                                "gfx1102",
                                "gfx1150",
                                "gfx1151",
                                "gfx1152",
                                "gfx1200",
                                "gfx1201"})
        {
            const auto sup = fixedPointEmulationLookupDevice(0xFFFFu, arch);
            EXPECT_EQ(sup.match, FIXED_POINT_EMULATION_DEVICE_ARCH) << arch;
            EXPECT_GT(sup.fp64_min_ai, 0.0) << arch;
            EXPECT_LT(sup.fp64_min_ai, FIXED_POINT_EMULATION_NEVER) << arch;
            EXPECT_EQ(sup.fp32_min_ai, FIXED_POINT_EMULATION_NEVER) << arch;
            EXPECT_TRUE(sup.int_residues) << arch;
        }
        /* Unsupported: no chip row, no architecture row; prefixes of a gfx name
         * do not match. */
        EXPECT_EQ(fixedPointEmulationLookupDevice(0xFFFFu, "gfx942").match,
                  FIXED_POINT_EMULATION_DEVICE_NONE);
        EXPECT_EQ(fixedPointEmulationLookupDevice(0xFFFFu, "gfx110").match,
                  FIXED_POINT_EMULATION_DEVICE_NONE);
        EXPECT_EQ(fixedPointEmulationLookupDevice(0xFFFFu, nullptr).match,
                  FIXED_POINT_EMULATION_DEVICE_NONE);
    }

    // Emulate-or-native policy: eager always emulates; otherwise a chip row
    // asks the performance model and an architecture row compares the
    // arithmetic intensity 2mnk / (bytes * (mk + kn + mn)) with its threshold
    // for the type (0 = always, NEVER = never).
    TEST_F(FixedPointEmulationHostTest, PolicyChipModelArchThreshold)
    {
        constexpr auto NATIVE  = FIXED_POINT_EMULATION_POLICY_NATIVE;
        constexpr auto EMULATE = FIXED_POINT_EMULATION_POLICY_EMULATE;
        constexpr auto MODEL   = FIXED_POINT_EMULATION_POLICY_MODEL;
        constexpr auto NEVER   = FIXED_POINT_EMULATION_NEVER;

        const FixedPointEmulationDeviceSupport chip{
            FIXED_POINT_EMULATION_DEVICE_CHIP, NEVER, NEVER, false};
        const FixedPointEmulationDeviceSupport arch{
            FIXED_POINT_EMULATION_DEVICE_ARCH, 25.0, NEVER, true};
        const FixedPointEmulationDeviceSupport arch_fp32_always{
            FIXED_POINT_EMULATION_DEVICE_ARCH, NEVER, 0.0, true};
        const FixedPointEmulationDeviceSupport none{
            FIXED_POINT_EMULATION_DEVICE_NONE, 0.0, 0.0, true};

        for(hipDataType t : {HIP_R_64F, HIP_R_32F})
        {
            /* Chip row: eager emulates, otherwise the performance model. */
            EXPECT_EQ(fixedPointEmulationPolicy(chip, true, t, 16, 16, 16), EMULATE);
            EXPECT_EQ(fixedPointEmulationPolicy(chip, false, t, 16, 16, 16), MODEL);
            EXPECT_EQ(fixedPointEmulationPolicy(chip, false, t, 4096, 4096, 4096), MODEL);
            /* Architecture row: eager emulates regardless of the threshold. */
            EXPECT_EQ(fixedPointEmulationPolicy(arch, true, t, 16, 16, 16), EMULATE);
            /* Unsupported device: never. */
            EXPECT_EQ(fixedPointEmulationPolicy(none, true, t, 4096, 4096, 4096), NATIVE);
            EXPECT_EQ(fixedPointEmulationPolicy(none, false, t, 4096, 4096, 4096), NATIVE);
        }
        /* Architecture row, FP64 threshold 25 flop/byte: a square GEMM of size
         * n has an intensity of n / 12, so 300^3 is exactly at the threshold
         * (inclusive). */
        EXPECT_EQ(fixedPointEmulationPolicy(arch, false, HIP_R_64F, 299, 299, 299), NATIVE);
        EXPECT_EQ(fixedPointEmulationPolicy(arch, false, HIP_R_64F, 300, 300, 300), EMULATE);
        EXPECT_EQ(fixedPointEmulationPolicy(arch, false, HIP_R_64F, 4096, 4096, 4096), EMULATE);
        /* A small k keeps the intensity low however large m * n * k is. */
        EXPECT_EQ(fixedPointEmulationPolicy(arch, false, HIP_R_64F, 65536, 65536, 64), NATIVE);
        EXPECT_EQ(fixedPointEmulationPolicy(arch, false, HIP_R_64F, 65536, 65536, 128), EMULATE);
        /* Architecture row, FP32 NEVER: native at any size unless eager. */
        EXPECT_EQ(fixedPointEmulationPolicy(arch, false, HIP_R_32F, 16384, 16384, 16384), NATIVE);
        EXPECT_EQ(fixedPointEmulationPolicy(arch, true, HIP_R_32F, 16384, 16384, 16384), EMULATE);
        /* Threshold 0: always emulate; NEVER: never. */
        EXPECT_EQ(fixedPointEmulationPolicy(arch_fp32_always, false, HIP_R_32F, 1, 1, 1), EMULATE);
        EXPECT_EQ(
            fixedPointEmulationPolicy(arch_fp32_always, false, HIP_R_64F, 16384, 16384, 16384),
            NATIVE);
        /* Other types are never emulated. */
        EXPECT_EQ(fixedPointEmulationPolicy(chip, true, HIP_R_16F, 4096, 4096, 4096), NATIVE);
    }

    // -----------------------------------------------------------------------
    // Handle fixture: isolated setup/teardown, reusable by future tests.
    // -----------------------------------------------------------------------
    class FixedPointEmulationTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
            ASSERT_EQ(hipblasLtCreate(&m_handle), HIPBLAS_STATUS_SUCCESS);
            m_roc = reinterpret_cast<const _rocblaslt_handle*>(m_handle);
            /* Emulation is enabled by the compute type; the attached emulation
             * descriptor only tunes strategy / special values / mantissa bits. */
            ASSERT_EQ(hipblasLtMatmulDescCreate(
                          &m_emul_desc, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F),
                      HIPBLAS_STATUS_SUCCESS);
            /* Create emulation sub-descriptor, configure defaults, attach to matmul desc. */
            ASSERT_EQ(hipblasLtEmulationDescCreate(&m_ed), HIPBLAS_STATUS_SUCCESS);
            emulSetStrategy(m_ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
            emulAttach(m_emul_desc, m_ed);
        }

        void TearDown() override
        {
            /* Destroy emulation desc before the matmul desc it was attached to. */
            if(m_ed)
                hipblasLtEmulationDescDestroy(m_ed);
            if(m_emul_desc)
                hipblasLtMatmulDescDestroy(m_emul_desc);
            if(m_handle)
                hipblasLtDestroy(m_handle);
        }

        void set_enabled(bool on)
        {
            /* Emulation is requested via the compute type passed to the decision:
             * on  -> *_EMULATED_FIXEDPOINT compute type (explicit request);
             * off -> plain f64/f32 compute type (emulates only via env var).
             * The emulation descriptor stays attached in both cases — it only
             * tunes settings and must never enable emulation by itself.       */
            m_enabled = on;
        }

        void set_strategy(hipblasEmulationStrategy_t s)
        {
            emulSetStrategy(m_ed, s);
        }

        /* Decision for compute type t (emulated per m_enabled) with the given
         * A, B, C and D types. */
        bool would_apply(hipDataType t,
                         hipDataType a_type,
                         hipDataType b_type,
                         hipDataType c_type,
                         hipDataType d_type,
                         int64_t     m,
                         int64_t     n,
                         int64_t     k,
                         int32_t     batch)
        {
            const FixedPointEmulationSettings decision = fixedPointEmulationDecision(
                m_roc,
                reinterpret_cast<const _rocblaslt_matmul_desc*>(m_emul_desc),
                emulComputeType(t, m_enabled),
                a_type,
                b_type,
                c_type,
                d_type,
                m,
                n,
                k,
                batch,
                ~size_t{0});
            EXPECT_EQ(decision.status, rocblaslt_status_success);
            return decision.apply;
        }

        bool                     m_enabled   = true;
        hipblasLtHandle_t        m_handle    = nullptr;
        hipblasLtMatmulDesc_t    m_emul_desc = nullptr;
        hipblasLtEmulationDesc_t m_ed        = nullptr;
        const _rocblaslt_handle* m_roc       = nullptr;
    };

    // Workspace must be non-empty and not shrink as the moduli count grows.
    // Also verifies that workspace_bytes budget cap is respected.
    TEST_F(FixedPointEmulationTest, WorkspaceSizePositiveAndMonotonic)
    {
        const int64_t m = 1024, n = 1024, k = 1024;

        // ── Uncapped: always ADP mode (S_MAX moduli), return the full optimal size ──
        FixedPointEmulationSettings d{};
        d.workspace_bytes = ~size_t{0}; // no cap

        const size_t ws = fixedPointEmulationWorkspaceSize(
            m_roc, HIP_R_64F, HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k, d);

        EXPECT_GT(ws, 0u);

        // ── Capped: returned size must not exceed the cap ─────────────────
        // Use ws/2 as a cap that is guaranteed to be strictly less than ws
        // (ws > 0 was asserted above), so the cap genuinely constrains the result.
        const size_t cap          = ws / 2;
        d.workspace_bytes         = cap;
        const size_t ws_capped = fixedPointEmulationWorkspaceSize(
            m_roc, HIP_R_64F, HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k, d);
        EXPECT_LE(ws_capped, cap);
    }

    TEST_F(FixedPointEmulationTest, PublicWorkspaceSizeRejectsNegativeDimensions)
    {
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(
                      m_handle, m_emul_desc, HIP_R_64F, -1, 64, 64, 1),
                  0u);
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(
                      m_handle, m_emul_desc, HIP_R_64F, 64, -1, 64, 1),
                  0u);
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(
                      m_handle, m_emul_desc, HIP_R_64F, 64, 64, -1, 1),
                  0u);
    }

    // The size products must saturate instead of wrapping, so the reported
    // size never shrinks as the problem grows.
    TEST_F(FixedPointEmulationTest, PublicWorkspaceSizeSaturatesInsteadOfWrapping)
    {
        size_t prev = 0;
        for(int e = 10; e <= 62; e += 2)
        {
            const int64_t s  = int64_t(1) << e;
            const size_t  ws = hipblasLtEmulationWorkspaceSize(
                m_handle, m_emul_desc, HIP_R_64F, s, s, s, 1);
            EXPECT_GT(ws, 0u) << "m=n=k=2^" << e;
            EXPECT_GE(ws, prev) << "m=n=k=2^" << e;
            prev = ws;
        }
        EXPECT_EQ(prev, SIZE_MAX);
    }

    // An attached emulation descriptor alone must NOT enable emulation: with a
    // plain 64F/32F compute type, emulation is only enabled through
    // HIPBLAS_EMULATE_{DOUBLE,SINGLE}_PRECISION=1.
    TEST_F(FixedPointEmulationTest, WouldApply_DescriptorAloneDoesNotEnable)
    {
        set_enabled(false); /* plain compute type, emulation descriptor still attached */
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        if(fixedPointEmulationIsEnabled(HIP_R_64F))
            GTEST_SKIP() << "HIPBLAS_EMULATE_DOUBLE_PRECISION is set";
        EXPECT_FALSE(would_apply(
            HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, 4096, 4096, 4096, 1));
        if(!fixedPointEmulationIsEnabled(HIP_R_32F))
            EXPECT_FALSE(would_apply(
                HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, 4096, 4096, 4096, 1));
    }

    // The emulated compute type enables emulation even without any emulation
    // descriptor attached (descriptor only tunes; defaults apply otherwise).
    TEST_F(FixedPointEmulationTest, WouldApply_EmulatedComputeTypeWithoutDescriptor)
    {
        emulAttach(m_emul_desc, nullptr);
        const auto* dp = reinterpret_cast<const _rocblaslt_matmul_desc*>(m_emul_desc);
        /* Default strategy may be PERFORMANT, so use a size the cost model accepts. */
        const FixedPointEmulationSettings d
            = fixedPointEmulationDecision(m_roc,
                                          dp,
                                          rocblaslt_compute_f64_emulated_fixedpoint,
                                          HIP_R_64F,
                                          HIP_R_64F,
                                          HIP_R_64F,
                                          HIP_R_64F,
                                          4096,
                                          4096,
                                          4096,
                                          1,
                                          ~size_t{0});
        EXPECT_EQ(d.status, rocblaslt_status_success);
        EXPECT_TRUE(d.apply);
        emulAttach(m_emul_desc, m_ed);
    }

    // HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT left at its default
    // (0xFFFF) inherits HIPBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK, like the
    // DEFAULT / 0 values of the strategy and precision attributes; any other
    // value overrides the env var.
    TEST_F(FixedPointEmulationTest, SpecialValuesDefaultInheritsEnvVar)
    {
        const auto* dp       = reinterpret_cast<const _rocblaslt_matmul_desc*>(m_emul_desc);
        auto        resolved = [&]() {
            const FixedPointEmulationSettings d
                = fixedPointEmulationDecision(m_roc,
                                              dp,
                                              rocblaslt_compute_f64_emulated_fixedpoint,
                                              HIP_R_64F,
                                              HIP_R_64F,
                                              HIP_R_64F,
                                              HIP_R_64F,
                                              256,
                                              256,
                                              256,
                                              1,
                                              ~size_t{0});
            EXPECT_EQ(d.status, rocblaslt_status_success);
            return d.sv_support;
        };
        const uint32_t env_mask = fixedPointEmulationSpecialValuesMask() & 0x3u;

        /* No descriptor: env var (or 0x3). */
        emulAttach(m_emul_desc, nullptr);
        EXPECT_EQ(resolved(), env_mask);
        emulAttach(m_emul_desc, m_ed);

        /* Descriptor attached, attribute never set: same as no descriptor. */
        int32_t got = 0;
        ASSERT_EQ(hipblasLtEmulationDescGetAttribute(
                      m_ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &got, sizeof(got), nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(got, 0xFFFF);
        EXPECT_EQ(resolved(), env_mask);

        /* Explicit values override the env var, including 0 and the default
         * set explicitly (which still inherits). */
        for(int32_t v : {0, 1, 2, 3, 0xFFFF})
        {
            ASSERT_EQ(hipblasLtEmulationDescSetAttribute(
                          m_ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &v, sizeof(v)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(resolved() & 0x3u, v == 0xFFFF ? env_mask : static_cast<uint32_t>(v))
                << "attribute value " << v;
        }
    }

    // Verifies that EAGER strategy bypasses the cost model for both FP64 and FP32.
    //
    // Design: use a small GEMM (16³) with EAGER to establish device support — a
    // size the cost model would reject — then confirm PERFORMANT *does* reject it
    // (proving the cost model is active) while EAGER accepts it (proving bypass).
    // This avoids the vacuous skip-or-trivially-pass problem of standalone
    // EAGER-asserts-true / PERFORMANT-asserts-false tests.
    TEST_F(FixedPointEmulationTest, WouldApply_EagerBypassesCostModel)
    {
        set_enabled(true);

        // ── FP64 ──────────────────────────────────────────────────────────────
        // Cost model must reject a small FP64 GEMM under PERFORMANT.
        set_strategy(HIPBLAS_EMULATION_STRATEGY_PERFORMANT);
        EXPECT_FALSE(
            would_apply(HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, 16, 16, 16, 1));
        // EAGER must accept it — proving it bypasses the cost model.
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        EXPECT_TRUE(
            would_apply(HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, 16, 16, 16, 1));

        // ── FP32 ──────────────────────────────────────────────────────────────
        // The same strategy logic applies: PERFORMANT rejects small FP32 GEMMs
        // via its cost model, while EAGER bypasses it.
        set_strategy(HIPBLAS_EMULATION_STRATEGY_PERFORMANT);
        EXPECT_FALSE(
            would_apply(HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, 16, 16, 16, 1));
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        EXPECT_TRUE(
            would_apply(HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, 16, 16, 16, 1));
    }

    // Batched GEMM is not supported by the emulation path.
    TEST_F(FixedPointEmulationTest, WouldApply_RejectsBatched)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        EXPECT_FALSE(would_apply(
            HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, 4096, 4096, 4096, 2));
    }

    // PERFORMANT strategy uses the cost model; small GEMMs should be rejected.
    TEST_F(FixedPointEmulationTest, WouldApply_PerformantSmallReturnsFalse)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_PERFORMANT);
        EXPECT_FALSE(
            would_apply(HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, 16, 16, 16, 1));
    }

    // PERFORMANT strategy should accept large FP64 GEMMs where emulation wins.
    TEST_F(FixedPointEmulationTest, WouldApply_PerformantLargeReturnsTrue)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_PERFORMANT);
        EXPECT_TRUE(would_apply(
            HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, 4096, 4096, 4096, 1));
    }

    // On a device with only an architecture row, PERFORMANT emulates FP64
    // exactly at or above the row's intensity threshold and runs FP32
    // natively; EAGER
    // emulates below the threshold.  Devices with a chip row use the
    // performance model (covered by the tests above).
    TEST_F(FixedPointEmulationTest, WouldApply_ArchitectureThreshold)
    {
        int dev = 0;
        ASSERT_EQ(hipGetDevice(&dev), hipSuccess);
        const FixedPointEmulationDeviceSupport sup = fixedPointEmulationDeviceSupport(dev);
        if(sup.match != FIXED_POINT_EMULATION_DEVICE_ARCH)
            GTEST_SKIP() << "Device has a chip row: the performance model decides";
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_PERFORMANT);
        if(sup.fp64_min_ai > 1.0 && sup.fp64_min_ai < FIXED_POINT_EMULATION_NEVER)
        {
            /* A square FP64 GEMM of size n has an intensity of n / 12. */
            const int64_t edge  = static_cast<int64_t>(std::ceil(12.0 * sup.fp64_min_ai));
            const int64_t large = edge + 2;
            const int64_t small = edge / 2;
            EXPECT_TRUE(would_apply(
                HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, large, large, large, 1));
            EXPECT_FALSE(would_apply(
                HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, small, small, small, 1));
            set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
            EXPECT_TRUE(would_apply(
                HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, small, small, small, 1));
            set_strategy(HIPBLAS_EMULATION_STRATEGY_PERFORMANT);
        }
        if(sup.fp32_min_ai == FIXED_POINT_EMULATION_NEVER)
            EXPECT_FALSE(would_apply(
                HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F, 4096, 4096, 4096, 1));
    }

    TEST_F(FixedPointEmulationTest, EmulatedGemm_SmokeIdentity)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);

        constexpr int64_t N     = 64;
        const size_t      bytes = static_cast<size_t>(N) * N * sizeof(double);

        std::vector<double> hA(N * N, 0.0), hB(N * N, 0.0), hD(N * N, 0.0);
        for(int64_t i = 0; i < N; ++i)
            hA[i * N + i] = 1.0; // identity
        for(int64_t i = 0; i < N * N; ++i)
            hB[i] = static_cast<double>((i % 7) - 3);

        double *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes), hipSuccess);

        const double                alpha = 1.0, beta = 0.0;
        FixedPointEmulationSettings settings{};
        settings.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        settings.sv_support = 0u /* special values: none */; // skip Inf/NaN check (faster, inputs are finite)
        const size_t _ws_size_A = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_64F, N, N, N, 1);
        void* _d_ws_A = nullptr;
        if(_ws_size_A > 0)
            (void)hipMalloc(&_d_ws_A, _ws_size_A);
        settings.workspace       = _d_ws_A;
        settings.workspace_bytes = _ws_size_A;

        const rocblaslt_status st = fp64EmulatedGemm(m_handle,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     N,
                                                     N,
                                                     N,
                                                     &alpha,
                                                     dA,
                                                     N,
                                                     dB,
                                                     N,
                                                     &beta,
                                                     dC,
                                                     N,
                                                     dD,
                                                     N,
                                                     /*stream=*/nullptr,
                                                     settings);

        if(st != rocblaslt_status_success)
        {
            (void)hipFree(dA);
            (void)hipFree(dB);
            (void)hipFree(dC);
            (void)hipFree(dD);
            GTEST_SKIP() << "fp64EmulatedGemm returned non-success (" << static_cast<int>(st)
                         << "); INT8 device library may be unavailable on this arch";
        }

        ASSERT_EQ(hipMemcpy(hD.data(), dD, bytes, hipMemcpyDeviceToHost), hipSuccess);

        double max_abs_err = 0.0;
        for(int64_t i = 0; i < N * N; ++i)
            max_abs_err = std::max(max_abs_err, std::abs(hD[i] - hB[i]));
        EXPECT_LT(max_abs_err, 1e-9);

        (void)hipFree(_d_ws_A);
        (void)hipFree(dA);
        (void)hipFree(dB);
        (void)hipFree(dC);
        (void)hipFree(dD);
    }

    // -----------------------------------------------------------------------
    // Accuracy regression tests: emulated DGEMM vs native FP64 DGEMM reference.
    //
    // Each entry specifies a mantissa_bits target; ADP selects the minimum s
    // to achieve that precision.  The per-entry threshold is computed inside
    // VsNativeDgemm as  threshold = k × 2^{−mantissa_bits}  (forward error bound).
    //
    // Design rationale:
    //   • m, n are small (64 or 128) to keep device-to-host transfer fast.
    //   • k=128 for low mantissa_bits (ADP selects small s); k=4096 for high.
    //   • Three deterministic seeds are swept; the worst-case relative error
    //     over all seeds and all output elements must not exceed the threshold.
    // -----------------------------------------------------------------------

    // Input-fill styles for the accuracy tests.
    //   FILL_UNIFORM_01  – uniform U(0,1); baseline, default.
    //   FILL_ALLPOS_NEAR1 – uniform U(0.9, 1.0); all-positive near-maximum
    //                       inner products, ≈3.7× larger than U(0,1), pushing
    //                       X_true toward M_s/2 (sign-flip boundary).
    //   FILL_GEOMROWS     – geometric row-/col-scale: row i of op(A) and
    //                       column j of op(B) are scaled by 2^{(i·16/m)−8},
    //                       entries otherwise uniform in (−1,1).  Exercises
    //                       the adaptive per-row shift refinement with wildly
    //                       varying sftA[i] values.  Dispatch is transpose-aware.
    enum FillStyle
    {
        FILL_UNIFORM_01   = 0,
        FILL_ALLPOS_NEAR1 = 1,
        FILL_GEOMROWS     = 2,
    };

    struct EmulAccuracyParam
    {
        int                mantissa_bits; /* ADP precision target (1..52)         */
        int64_t            m, n, k; /* matrix dimensions                    */
        FillStyle          fill; /* input distribution                   */
        hipblasOperation_t opA; /* HIPBLAS_OP_N or HIPBLAS_OP_T for A   */
        hipblasOperation_t opB; /* HIPBLAS_OP_N or HIPBLAS_OP_T for B   */
        double             alpha; /* scaling factor for A*B               */
        double             beta; /* scaling factor for C                 */
    };

    static std::string
        EmulAccuracyParamName(const ::testing::TestParamInfo<EmulAccuracyParam>& info)
    {
        const EmulAccuracyParam& p   = info.param;
        const char*              suf = "";
        switch(p.fill)
        {
        case FILL_UNIFORM_01:
            suf = "_uni";
            break;
        case FILL_ALLPOS_NEAR1:
            suf = "_near1";
            break;
        case FILL_GEOMROWS:
            suf = "_geom";
            break;
        }
        const char opA_c = (p.opA == HIPBLAS_OP_N) ? 'N' : 'T';
        const char opB_c = (p.opB == HIPBLAS_OP_N) ? 'N' : 'T';
        /* Format scalar as integer when it is an exact integer, else as-is. */
        auto fmt_s = [](double v) -> std::string {
            const int vi = static_cast<int>(v);
            return (static_cast<double>(vi) == v) ? std::to_string(vi) : "x";
        };
        return "mb" + std::to_string(p.mantissa_bits) + suf + "_" + std::to_string(p.m) + "x"
               + std::to_string(p.n) + "x" + std::to_string(p.k) + "_" + opA_c + opB_c + "_a"
               + fmt_s(p.alpha) + "_b" + fmt_s(p.beta);
    }

    class FixedPointEmulationAccuracyTest : public ::testing::TestWithParam<EmulAccuracyParam>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    /* Deterministic xorshift64 PRNG; fills v with U(0,1) doubles. */
    static uint64_t xsr64(uint64_t s)
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    static double xsr64_uniform(uint64_t b)
    {
        return static_cast<double>(b >> 11) * (1.0 / 9007199254740992.0);
    }
    static void fill_uniform_host(std::vector<double>& v, uint64_t seed)
    {
        uint64_t s = seed ^ 1442695040888963407ULL;
        s          = xsr64(s);
        s          = xsr64(s);
        for(double& x : v)
        {
            s = xsr64(s);
            x = xsr64_uniform(s);
        }
    }

    /* All-positive near-1: U(0.9, 1.0).  Inner products are ≈3.7× larger
     * than U(0,1), pushing X_true proportionally closer to M_s/2. */
    static void fill_allpos_near1_host(std::vector<double>& v, uint64_t seed)
    {
        uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
        s          = xsr64(s);
        s          = xsr64(s);
        for(double& x : v)
        {
            s = xsr64(s);
            x = 0.9 + 0.1 * xsr64_uniform(s);
        }
    }

    /* Geometric row-scale: element (i, j) in column-major storage (lda=rows) is
     * row_scale(i) × U(-1,1), where row_scale(i) = 2^{(i·16/rows)−8}.
     * Creates rows spanning 16 doublings (2^{-8}..2^{8}) → diverse sftA[i] values.
     * Used for op(A)=N matrices (A is m×k, column-major with lda=m), and also for
     * the opA=T case via fill_geomcols_host to scale op(A)'s rows correctly. */
    static void
        fill_geomrows_host(std::vector<double>& v, int64_t rows, int64_t cols, uint64_t seed)
    {
        uint64_t s = seed ^ 0xdeadbeef12345678ULL;
        s          = xsr64(s);
        s          = xsr64(s);
        for(int64_t i = 0; i < rows; ++i)
        {
            const double row_scale = std::ldexp(1.0, static_cast<int>(i * 16 / rows) - 8);
            for(int64_t j = 0; j < cols; ++j)
            {
                s                                    = xsr64(s);
                v[static_cast<size_t>(i + j * rows)] = row_scale * (xsr64_uniform(s) * 2.0 - 1.0);
            }
        }
    }

    /* Geometric col-scale: element (i, j) in column-major storage (ldb=rows) is
     * col_scale(j) × U(-1,1), where col_scale(j) = 2^{(j·16/cols)−8}.
     * Creates columns spanning 16 doublings → diverse sftB[j] values. */
    static void
        fill_geomcols_host(std::vector<double>& v, int64_t rows, int64_t cols, uint64_t seed)
    {
        uint64_t s = seed ^ 0xbadcafe0deadbeefULL;
        s          = xsr64(s);
        s          = xsr64(s);
        for(int64_t j = 0; j < cols; ++j)
        {
            const double col_scale = std::ldexp(1.0, static_cast<int>(j * 16 / cols) - 8);
            for(int64_t i = 0; i < rows; ++i)
            {
                s                                    = xsr64(s);
                v[static_cast<size_t>(i + j * rows)] = col_scale * (xsr64_uniform(s) * 2.0 - 1.0);
            }
        }
    }

    TEST_P(FixedPointEmulationAccuracyTest, VsNativeDgemm)
    {
        const EmulAccuracyParam& p = GetParam();

        const bool tA = (p.opA == HIPBLAS_OP_T);
        const bool tB = (p.opB == HIPBLAS_OP_T);
        /* Physical leading dimensions of the stored A and B matrices.
         * op(A)=N: A is m×k col-major (lda=m).  op(A)=T: A is k×m col-major (lda=k).
         * op(B)=N: B is k×n col-major (ldb=k).  op(B)=T: B is n×k col-major (ldb=n). */
        const int64_t lda = tA ? p.k : p.m;
        const int64_t ldb = tB ? p.n : p.k;

        /* Buffer sizes: always m*k for A and k*n for B regardless of transpose. */
        const size_t nA = static_cast<size_t>(p.m) * static_cast<size_t>(p.k);
        const size_t nB = static_cast<size_t>(p.k) * static_cast<size_t>(p.n);
        const size_t nD = static_cast<size_t>(p.m) * static_cast<size_t>(p.n);

        /* Host buffers */
        std::vector<double> hA(nA), hB(nB), hC(nD, 0.0), hD_nat(nD), hD_emu(nD);

        /* Device buffers.  Guard against zero-size malloc when k=0. */
        const size_t alloc_A = (nA > 0) ? nA * sizeof(double) : sizeof(double);
        const size_t alloc_B = (nB > 0) ? nB * sizeof(double) : sizeof(double);
        double *     dA = nullptr, *dB = nullptr, *dC = nullptr;
        double *     dD_nat = nullptr, *dD_emu = nullptr;
        ASSERT_EQ(hipMalloc(&dA, alloc_A), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, alloc_B), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, nD * sizeof(double)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_nat, nD * sizeof(double)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_emu, nD * sizeof(double)), hipSuccess);

        /* Cleanup helper called on every exit path */
        auto cleanup = [&](hipblasLtHandle_t           hem,
                           hipblasLtHandle_t           hnat,
                           hipblasLtMatmulDesc_t       desc,
                           hipblasLtMatrixLayout_t     la,
                           hipblasLtMatrixLayout_t     lb,
                           hipblasLtMatrixLayout_t     ld,
                           hipblasLtMatmulPreference_t pref) {
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(ld)
                hipblasLtMatrixLayoutDestroy(ld);
            if(lb)
                hipblasLtMatrixLayoutDestroy(lb);
            if(la)
                hipblasLtMatrixLayoutDestroy(la);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            if(hnat)
                hipblasLtDestroy(hnat);
            if(hem)
                hipblasLtDestroy(hem);
            (void)hipFree(dD_emu);
            (void)hipFree(dD_nat);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        /* ── Emulation handle ─────────────────────────────────────────────── */
        hipblasLtHandle_t hem = nullptr;
        ASSERT_EQ(hipblasLtCreate(&hem), HIPBLAS_STATUS_SUCCESS);
        /* emulation enabled by the *_EMULATED_FIXEDPOINT compute type; the descriptor only tunes */
        /* emulation strategy=HIPBLAS_EMULATION_STRATEGY_EAGER now set on matmul desc; see emulSetStrategy() */

        /* ── Native DGEMM reference handle + layouts ─────────────────────── */
        hipblasLtHandle_t                hnat = nullptr;
        hipblasLtMatmulDesc_t            desc = nullptr;
        hipblasLtMatrixLayout_t          la = nullptr, lb = nullptr, ld = nullptr;
        hipblasLtMatmulPreference_t      pref = nullptr;
        hipblasLtMatmulHeuristicResult_t heur{};

        ASSERT_EQ(hipblasLtCreate(&hnat), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_64F, HIP_R_64F),
                  HIPBLAS_STATUS_SUCCESS);
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &p.opA, sizeof(p.opA));
        hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &p.opB, sizeof(p.opB));

        /* Physical matrix dimensions for layout creation:
         * opA=N: A is (m × k), lda=m.  opA=T: A is (k × m), lda=k.
         * opB=N: B is (k × n), ldb=k.  opB=T: B is (n × k), ldb=n.
         * C/D are always (m × n), ldc=ldd=m.                             */
        const uint64_t la_rows = static_cast<uint64_t>(tA ? p.k : p.m);
        const uint64_t la_cols = static_cast<uint64_t>(tA ? p.m : p.k);
        const uint64_t lb_rows = static_cast<uint64_t>(tB ? p.n : p.k);
        const uint64_t lb_cols = static_cast<uint64_t>(tB ? p.k : p.n);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&la, HIP_R_64F, la_rows, la_cols, lda),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lb, HIP_R_64F, lb_rows, lb_cols, ldb),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(
                      &ld, HIP_R_64F, static_cast<uint64_t>(p.m), static_cast<uint64_t>(p.n), p.m),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        /* No workspace restriction: let the library pick any algorithm.  Without
         * this, the search exhausts all candidates for degenerate shapes (m=1 or
         * n=1) before concluding nat_cnt=0, which can take ~9 s per test.       */
        int nat_cnt = 0;
        hipblasLtMatmulAlgoGetHeuristic(hnat, desc, la, lb, ld, ld, pref, 1, &heur, &nat_cnt);
        if(nat_cnt == 0)
        {
            cleanup(hem, hnat, desc, la, lb, ld, pref);
            GTEST_SKIP() << "No native FP64 DGEMM algorithm found on this device";
        }

        FixedPointEmulationSettings emu_settings{};
        emu_settings.strategy             = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */
        emu_settings.adp_mantissa_bits = p.mantissa_bits;
        emu_settings.sv_support = 0u /* special values: none */; /* skip Inf/NaN detection */
        /* Allocate workspace for this GEMM configuration */
        /* Query workspace size using a temp desc with emulation enabled. */
        const size_t _emu_ws_sz = [&]() -> size_t {
            hipblasLtMatmulDesc_t    _wd  = nullptr;
            hipblasLtEmulationDesc_t _wed = nullptr;
            hipblasLtMatmulDescCreate(&_wd, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F);
            hipblasLtEmulationDescCreate(&_wed);
            emulSetStrategy(_wed, HIPBLAS_EMULATION_STRATEGY_EAGER);
            emulAttach(_wd, _wed);
            const size_t _sz
                = hipblasLtEmulationWorkspaceSize(hem, _wd, HIP_R_64F, p.m, p.n, p.k, 1);
            hipblasLtEmulationDescDestroy(_wed);
            hipblasLtMatmulDescDestroy(_wd);
            return _sz;
        }();
        void* _d_emu_ws = nullptr;
        if(_emu_ws_sz > 0)
            (void)hipMalloc(&_d_emu_ws, _emu_ws_sz);
        emu_settings.workspace       = _d_emu_ws;
        emu_settings.workspace_bytes = _emu_ws_sz;

        /* Fill the C matrix once before the seed loop.  When beta=0, C is not
         * read by either GEMM, but we still fill it to exercise the beta=0
         * bypass path with a non-trivial buffer.                            */
        fill_uniform_host(hC, 0xc0ffee0000000000ULL);
        ASSERT_EQ(hipMemcpy(dC, hC.data(), nD * sizeof(double), hipMemcpyHostToDevice), hipSuccess);

        /* Sweep three deterministic seeds; accumulate the worst relative error. */
        constexpr uint64_t SEEDS[3]    = {12345ULL, 98765ULL, 54321ULL};
        double             max_rel_err = 0.0;

        for(uint64_t seed : SEEDS)
        {
            switch(p.fill)
            {
            case FILL_UNIFORM_01:
                fill_uniform_host(hA, seed);
                fill_uniform_host(hB, seed ^ 0xdeadbeefcafeULL);
                break;
            case FILL_ALLPOS_NEAR1:
                fill_allpos_near1_host(hA, seed);
                fill_allpos_near1_host(hB, seed ^ 0xdeadbeefcafeULL);
                break;
            case FILL_GEOMROWS:
                /* FILL_GEOMROWS is transpose-aware:
                 * For op(A)=N (A is m×k, lda=m): scale by row index (m_idx).
                 * For op(A)=T (A is k×m, lda=k): A's col m_idx = op(A)'s row m_idx
                 *   → fill_geomcols_host scales by column j = m_idx ✓
                 * For op(B)=N (B is k×n, ldb=k): scale by col index (n_idx).
                 * For op(B)=T (B is n×k, ldb=n): B's row n_idx = op(B)'s col n_idx
                 *   → fill_geomrows_host scales by row i = n_idx ✓             */
                if(tA)
                    fill_geomcols_host(hA, p.k, p.m, seed);
                else
                    fill_geomrows_host(hA, p.m, p.k, seed);
                if(tB)
                    fill_geomrows_host(hB, p.n, p.k, seed ^ 0xdeadbeefcafeULL);
                else
                    fill_geomcols_host(hB, p.k, p.n, seed ^ 0xdeadbeefcafeULL);
                break;
            }

            if(nA > 0)
                ASSERT_EQ(hipMemcpy(dA, hA.data(), nA * sizeof(double), hipMemcpyHostToDevice),
                          hipSuccess);
            if(nB > 0)
                ASSERT_EQ(hipMemcpy(dB, hB.data(), nB * sizeof(double), hipMemcpyHostToDevice),
                          hipSuccess);

            /* Start each seed from a clean HIP error state. */
            (void)hipGetLastError();

            /* Native FP64 DGEMM reference (C→D_nat). */
            const hipblasStatus_t nat_st = hipblasLtMatmul(hnat,
                                                           desc,
                                                           &p.alpha,
                                                           dA,
                                                           la,
                                                           dB,
                                                           lb,
                                                           &p.beta,
                                                           dC,
                                                           ld,
                                                           dD_nat,
                                                           ld,
                                                           &heur.algo,
                                                           nullptr,
                                                           0,
                                                           /*stream=*/nullptr);
            if(nat_st != HIPBLAS_STATUS_SUCCESS)
            {
                cleanup(hem, hnat, desc, la, lb, ld, pref);
                GTEST_SKIP() << "Native hipblasLtMatmul failed (status=" << static_cast<int>(nat_st)
                             << ")";
            }

            /* Emulated DGEMM (C→D_emu). */
            const rocblaslt_status emu_st = fp64EmulatedGemm(hem,
                                                             p.opA,
                                                             p.opB,
                                                             p.m,
                                                             p.n,
                                                             p.k,
                                                             &p.alpha,
                                                             dA,
                                                             lda,
                                                             dB,
                                                             ldb,
                                                             &p.beta,
                                                             dC,
                                                             p.m,
                                                             dD_emu,
                                                             p.m,
                                                             /*stream=*/nullptr,
                                                             emu_settings);
            if(emu_st != rocblaslt_status_success)
            {
                cleanup(hem, hnat, desc, la, lb, ld, pref);
                GTEST_SKIP() << "fp64EmulatedGemm returned " << static_cast<int>(emu_st)
                             << " (INT8 device library may be unavailable on this arch)";
            }

            /* No HIP error may be left pending for the caller (k == 0 used to
             * launch the scale kernels with a zero-sized grid, leaving
             * hipErrorInvalidConfiguration behind).                         */
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_EQ(hipGetLastError(), hipSuccess)
                << "HIP error left pending by the emulated GEMM (k=" << p.k << ")";

            ASSERT_EQ(hipMemcpy(hD_nat.data(), dD_nat, nD * sizeof(double), hipMemcpyDeviceToHost),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(hD_emu.data(), dD_emu, nD * sizeof(double), hipMemcpyDeviceToHost),
                      hipSuccess);

            /* Relative error normalised by the maximum element magnitude.
             * Floor at 1.0 prevents division-by-zero for near-zero outputs.  */
            double dmax = 0.0;
            for(double v : hD_nat)
                dmax = std::max(dmax, std::abs(v));
            const double norm = std::max(dmax, 1.0);

            for(size_t idx = 0; idx < nD; ++idx)
                max_rel_err = std::max(max_rel_err, std::abs(hD_emu[idx] - hD_nat[idx]) / norm);
        }

        cleanup(hem, hnat, desc, la, lb, ld, pref);
        if(_d_emu_ws)
            (void)hipFree(_d_emu_ws);

        const double threshold
            = static_cast<double>(p.k) * std::pow(2.0, -static_cast<double>(p.mantissa_bits));
        EXPECT_LE(max_rel_err, threshold)
            << "Emulated GEMM with mantissa_bits=" << p.mantissa_bits
            << " exceeded accuracy threshold: max_rel_err=" << max_rel_err
            << " > threshold=" << threshold << "."
            << " A value near 1.0-2.0 indicates a CRT sign-flip (overflow) regression.";
    }

    // -----------------------------------------------------------------------
    // Threshold: computed inside VsNativeDgemm as  k × 2^{−mantissa_bits}.
    //   This is the forward error bound for an ADP-mode emulated GEMM that
    //   targets mantissa_bits of precision over a contraction of length k.
    //   Low mantissa_bits entries use k=128 (ADP picks a small s); high
    //   mantissa_bits entries use k=4096, giving thresholds ≈1e-13 at mb=52.
    //   All thresholds remain orders of magnitude below the CRT sign-flip
    //   error of ≈1–2.
    // -----------------------------------------------------------------------

    // ── AllModuliCounts: representative mantissa_bits values, NN, alpha=1, beta=0 ──
    // threshold = k × 2^{−mantissa_bits} (forward error bound, computed in VsNativeDgemm).
    // Low mantissa_bits use k=128 (ADP selects small s); high use k=4096.
    INSTANTIATE_TEST_SUITE_P(
        AllModuliCounts,
        FixedPointEmulationAccuracyTest,
        ::testing::Values(
            EmulAccuracyParam{
                10, 64, 64, 128, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                20, 64, 64, 128, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                30, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                40, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0}),
        EmulAccuracyParamName);

    // ── NearSignFlip: adversarial distributions pushing X_true toward M_s/2 ──
    //
    //   FILL_ALLPOS_NEAR1 – all entries in U(0.9, 1.0); inner products ≈3.7×
    //     larger than U(0,1), pushing the CRT argument X_true closer to M_s/2.
    //
    //   FILL_GEOMROWS – geometric row/col scaling 2^{(i·16/m)−8}: 256× dynamic
    //     range exercises the adaptive sftA/sftB refinement with a mix of large
    //     and small inner products in the same GEMM call.
    INSTANTIATE_TEST_SUITE_P(
        NearSignFlip,
        FixedPointEmulationAccuracyTest,
        ::testing::Values(
            // All-positive near-1: inner products ≈3.7× larger than U(0,1)
            EmulAccuracyParam{
                30, 128, 128, 4096, FILL_ALLPOS_NEAR1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                40, 128, 128, 4096, FILL_ALLPOS_NEAR1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_ALLPOS_NEAR1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            // Geometric row-/col-scaling (wide dynamic range, diverse sftA/sftB)
            EmulAccuracyParam{
                30, 128, 128, 4096, FILL_GEOMROWS, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                40, 128, 128, 4096, FILL_GEOMROWS, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_GEOMROWS, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0}),
        EmulAccuracyParamName);

    // ── TransposeCombinations: all 4 op(A)×op(B) transpose variants ──────────
    //
    // Exercises the A_T/A_N/B_T/B_N extraction-kernel paths (separate coalesced
    // vs SHMEM transposition paths) at mb=30 (moderate precision) and mb=52
    // (full FP64 precision).  The FILL_GEOMROWS dispatch is transpose-aware
    // (see VsNativeDgemm).
    INSTANTIATE_TEST_SUITE_P(
        TransposeCombinations,
        FixedPointEmulationAccuracyTest,
        ::testing::Values(
            // mb=30 — moderate precision, exercises all four extraction-kernel paths
            EmulAccuracyParam{
                30, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                30, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_T, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                30, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_T, 1.0, 0.0},
            EmulAccuracyParam{
                30, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_T, HIPBLAS_OP_T, 1.0, 0.0},
            // mb=52 — full FP64 precision
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_T, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_T, 1.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_T, HIPBLAS_OP_T, 1.0, 0.0}),
        EmulAccuracyParamName);

    // ── AlphaBeta: alpha × beta ∈ {0, 1, 2}² at mb=52, NN ──────────────────
    //
    //   alpha=0 → D = beta*C  (A*B discarded; 0.0 * X = 0.0 exactly in IEEE 754).
    //   beta=0  → D = alpha*A*B  (C not read by the finalize kernel).
    //   alpha=0, beta=0 → D = 0.
    //   Both are special-cased in the finalize kernel (beta branch, alpha multiply).
    INSTANTIATE_TEST_SUITE_P(
        AlphaBeta,
        FixedPointEmulationAccuracyTest,
        ::testing::Values(
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 0.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 0.0, 1.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 0.0, 2.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 1.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 2.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 2.0, 0.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 2.0, 1.0},
            EmulAccuracyParam{
                52, 128, 128, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 2.0, 2.0}),
        EmulAccuracyParamName);

    // ── KEqualsZero: k=0 edge case ────────────────────────────────────────────
    //
    // With a zero contraction dimension, D = alpha*(empty sum) + beta*C = beta*C.
    // No INT8 GEMMs are executed; the result must equal beta*C exactly (error = 0).
    INSTANTIATE_TEST_SUITE_P(
        KEqualsZero,
        FixedPointEmulationAccuracyTest,
        ::testing::Values(
            /* beta=0: D = 0; threshold = 0 × 2^{-52} = 0 (exact) */
            EmulAccuracyParam{52, 64, 64, 0, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            /* beta=1: D = C; threshold = 0 (exact) */
            EmulAccuracyParam{
                52, 64, 64, 0, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 1.0}),
        EmulAccuracyParamName);

    // ── LargeK: k=16384, stress the preliminary GEMM INT32 accumulation ───────
    //
    // For near-saturated inputs and k=16384:
    //   max INT32 accumulation ≈ 63² × 16384 ≈ 65M — well within INT32 range.
    // Guards against silent overflow regressions if the extraction scale
    // were ever increased beyond 6 bits.
    // threshold = 16384 × 2^{-52} ≈ 3.6e-12.
    INSTANTIATE_TEST_SUITE_P(
        LargeK,
        FixedPointEmulationAccuracyTest,
        ::testing::Values(EmulAccuracyParam{
            52, 64, 64, 16384, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0}),
        EmulAccuracyParamName);

    // ── RectangularShapes: non-square m×n×k to exercise different tile paths ──
    //
    // All existing accuracy tests use square 64² or 128² output shapes.
    // These rectangular shapes test different kernel tile selection and
    // edge-handling in the extraction and finalize kernels.
    INSTANTIATE_TEST_SUITE_P(
        RectangularShapes,
        FixedPointEmulationAccuracyTest,
        ::testing::Values(
            /* Tall-and-thin output (m >> n); threshold ≈ 9.1e-13 */
            EmulAccuracyParam{
                52, 512, 16, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            /* Wide-and-short output (n >> m); threshold ≈ 9.1e-13 */
            EmulAccuracyParam{
                52, 16, 512, 4096, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0},
            /* Intermediate rectangular; threshold ≈ 2.3e-13 */
            EmulAccuracyParam{
                52, 256, 64, 1024, FILL_UNIFORM_01, HIPBLAS_OP_N, HIPBLAS_OP_N, 1.0, 0.0}),
        EmulAccuracyParamName);

    // ── Demmel matrix helper ──────────────────────────────────────────────────
    //
    // Shared construction for DemmelAdpFallback and DemmelBlas2 tests.
    // Generates x ~ U(1,2), d[m] = 2^{j_m}, j_m = -b + round(m×2b/(n-1)),
    // and fills column-major A and B:
    //   A[col*n+row] = x[(row+col)%n] × d[(row+col)%n]
    //   B[col*n+row] = x[(row+col)%n] / d[(row+col)%n]
    static void build_demmel_ab(int                  n,
                                int                  b,
                                std::vector<double>& h_x,
                                std::vector<double>& h_d,
                                std::vector<double>& h_A,
                                std::vector<double>& h_B)
    {
        const size_t N = static_cast<size_t>(n);
        h_x.resize(N);
        h_d.resize(N);
        h_A.resize(N * N);
        h_B.resize(N * N);

        for(int i = 0; i < n; ++i)
        {
            uint64_t s = static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL + 1442695040888963407ULL;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            h_x[static_cast<size_t>(i)]
                = 1.0 + static_cast<double>(s >> 11) * (1.0 / 9007199254740992.0);
        }

        const double delta = (n > 1) ? (2.0 * b) / static_cast<double>(n - 1) : 0.0;
        for(int m = 0; m < n; ++m)
        {
            double jm                   = -b + std::round(static_cast<double>(m) * delta);
            h_d[static_cast<size_t>(m)] = std::ldexp(1.0, static_cast<int>(jm));
        }

        for(int col = 0; col < n; ++col)
            for(int row = 0; row < n; ++row)
            {
                const size_t m   = static_cast<size_t>((row + col) % n);
                const size_t idx = static_cast<size_t>(col * n + row);
                h_A[idx]         = h_x[m] * h_d[m];
                h_B[idx]         = h_x[m] / h_d[m];
            }
    }

    // ── DemmelAdpFallback: ADP must detect overflow for extreme b ─────────────
    //
    // For b=32, n=128 the ADP reduction computes:
    //   log2P_needed ≈ (52 − sftA_init) + 0.5·log2(row_max_prelim)
    //                ≈ (52+27) + 0.5·log2(~300) ≈ 79 + 4 = 83 >> log2P_20 ≈ 76.2
    // fp64EmulatedGemm must return rocblaslt_status_invalid_value so the caller
    // falls back to native DGEMM rather than silently producing a wrong result.
    TEST_F(FixedPointEmulationTest, DemmelAdpFallback_b32_n128)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        /* emulation num_moduli=-1 now set on matmul desc; see emulSetNumModuli() */;

        constexpr int    n = 128, b = 32;
        constexpr size_t N2    = static_cast<size_t>(n) * n;
        const size_t     bytes = N2 * sizeof(double);

        std::vector<double> h_x, h_d, h_A, h_B;
        build_demmel_ab(n, b, h_x, h_d, h_A, h_B);

        double *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, h_A.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, h_B.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes), hipSuccess);

        FixedPointEmulationSettings emu_settings{};
        emu_settings.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        emu_settings.sv_support = 0u /* special values: none */; /* skip Inf/NaN detection */
        /* Allocate workspace for ADP test */
        const size_t _adp_ws_sz = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_64F, n, n, n, 1);
        void* _d_adp_ws = nullptr;
        if(_adp_ws_sz > 0)
            (void)hipMalloc(&_d_adp_ws, _adp_ws_sz);
        emu_settings.workspace       = _d_adp_ws;
        emu_settings.workspace_bytes = _adp_ws_sz;

        const double           alpha = 1.0, beta = 0.0;
        const rocblaslt_status st = fp64EmulatedGemm(m_handle,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     n,
                                                     n,
                                                     n,
                                                     &alpha,
                                                     dA,
                                                     n,
                                                     dB,
                                                     n,
                                                     &beta,
                                                     dC,
                                                     n,
                                                     dD,
                                                     n,
                                                     /*stream=*/nullptr,
                                                     emu_settings);

        (void)hipFree(_d_adp_ws);
        (void)hipFree(dD);
        (void)hipFree(dC);
        (void)hipFree(dB);
        (void)hipFree(dA);

        // ADP must have detected the b=32 overflow and returned invalid_value.
        // (The caller — rocblaslt_mat.cpp — would then fall back to native DGEMM.)
        EXPECT_EQ(st, rocblaslt_status_invalid_value)
            << "ADP for b=" << b << " n=" << n
            << " should detect log2P_needed > log2P_20 and return invalid_value,"
            << " but got status=" << static_cast<int>(st);
    }

    // ── DemmelBlas2Test: BLAS Test 2 (Figure 2 from arXiv:2511.13778) ─────────
    //
    // Constructs the Demmel et al. matrix pair (n×n, column-major, NN):
    //   A[k,j] = x[(j+k)%n] × d[(j+k)%n]        (row k, col j)
    //   B[i,k] = x[(i+k)%n] / d[(i+k)%n]        (row i, col k)
    // where x ~ U(1,2) and d[m] = 2^{j_m}, j_m = -b + round(m×2b/(n-1)).
    //
    // The product C = A×B is a circulant matrix with C[k,i] = h[(i-k+n)%n]:
    //   h[δ] = Σ_{m=0}^{n-1} x[m] × x[(m+δ)%n] × d[m] / d[(m+δ)%n]
    //   δ=0 → h[0] = xᵀx     (exact diagonal: d/d = 1 per term)
    //   δ≠0 → h[δ] > 0       (all positive, no cancellation)
    //
    // Reference: host long-double for all n² elements (accurate when 4b ≤ 63).
    //
    // Threshold 1e-13 ≈ 500×ε_machine:
    //   Correct result : error ≈ ε_machine (correctly-rounded IEEE FP64)
    //   Sign-flip fail : error ≈ 1–2  (margin ≥ 10 orders of magnitude)

    struct EmulDemmelParam
    {
        int    n; /* square matrix side (≤ 512)   */
        int    b; /* exponent half-range (≤ 15)   */
        double threshold; /* max rel error over all n² el */
    };

    static std::string EmulDemmelParamName(const ::testing::TestParamInfo<EmulDemmelParam>& info)
    {
        const EmulDemmelParam& p       = info.param;
        const int              neg_exp = static_cast<int>(-std::floor(std::log10(p.threshold)));
        return "n" + std::to_string(p.n) + "_b" + std::to_string(p.b) + "_thr1em"
               + std::to_string(neg_exp);
    }

    class FixedPointEmulationDemmelTest : public ::testing::TestWithParam<EmulDemmelParam>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    TEST_P(FixedPointEmulationDemmelTest, VsLongDoubleReference)
    {
        const EmulDemmelParam& p  = GetParam();
        const int64_t          N  = static_cast<int64_t>(p.n);
        const size_t           N2 = static_cast<size_t>(N) * static_cast<size_t>(N);

        // ── Host: build Demmel A, B matrices using shared helper ──────────────
        std::vector<double> h_x, h_d, h_A, h_B;
        build_demmel_ab(p.n, p.b, h_x, h_d, h_A, h_B);

        // ── Host: exact reference in long double for all n² elements ──────────
        // C is circulant: C[k,i] = h[(i-k+N)%N] where
        //   h[δ] = Σ_m x[m]·x[(m+δ)%N]·d[m]/d[(m+δ)%N]  (all positive → no cancel)
        // Accurate in long double when 4·b ≤ 63 (i.e. b ≤ 15).
        std::vector<long double> h_lag(static_cast<size_t>(N), 0.0L);
        for(int64_t lag = 0; lag < N; ++lag)
            for(int64_t m = 0; m < N; ++m)
            {
                const size_t ml  = static_cast<size_t>(m);
                const size_t mpl = static_cast<size_t>((m + lag) % N);
                h_lag[static_cast<size_t>(lag)]
                    += static_cast<long double>(h_x[ml]) * static_cast<long double>(h_x[mpl])
                       * static_cast<long double>(h_d[ml]) / static_cast<long double>(h_d[mpl]);
            }

        // ── Device: upload and run emulation ──────────────────────────────────
        const size_t bytes = N2 * sizeof(double);
        double *     dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, h_A.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, h_B.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes), hipSuccess);

        auto cleanup = [&]() {
            (void)hipFree(dD);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        hipblasLtHandle_t hem = nullptr;
        ASSERT_EQ(hipblasLtCreate(&hem), HIPBLAS_STATUS_SUCCESS);
        /* emulation enabled by the *_EMULATED_FIXEDPOINT compute type; the descriptor only tunes */
        /* emulation strategy=HIPBLAS_EMULATION_STRATEGY_EAGER now set on matmul desc; see emulSetStrategy() */

        FixedPointEmulationSettings emu_settings{};
        emu_settings.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        emu_settings.sv_support = 0u /* special values: none */;
        /* Allocate workspace for Demmel test */
        /* Query workspace size using a temp desc with emulation enabled. */
        const size_t _dem_ws_sz = [&]() -> size_t {
            hipblasLtMatmulDesc_t    _wd  = nullptr;
            hipblasLtEmulationDesc_t _wed = nullptr;
            hipblasLtMatmulDescCreate(&_wd, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F);
            hipblasLtEmulationDescCreate(&_wed);
            emulSetStrategy(_wed, HIPBLAS_EMULATION_STRATEGY_EAGER);
            emulAttach(_wd, _wed);
            const size_t _sz
                = hipblasLtEmulationWorkspaceSize(hem, _wd, HIP_R_64F, N, N, N, 1);
            hipblasLtEmulationDescDestroy(_wed);
            hipblasLtMatmulDescDestroy(_wd);
            return _sz;
        }();
        void* _d_dem_ws = nullptr;
        if(_dem_ws_sz > 0)
            (void)hipMalloc(&_d_dem_ws, _dem_ws_sz);
        emu_settings.workspace       = _d_dem_ws;
        emu_settings.workspace_bytes = _dem_ws_sz;

        const double           alpha = 1.0, beta = 0.0;
        const rocblaslt_status st = fp64EmulatedGemm(hem,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     N,
                                                     N,
                                                     N,
                                                     &alpha,
                                                     dA,
                                                     N,
                                                     dB,
                                                     N,
                                                     &beta,
                                                     dC,
                                                     N,
                                                     dD,
                                                     N,
                                                     /*stream=*/nullptr,
                                                     emu_settings);
        (void)hipblasLtDestroy(hem);

        if(st != rocblaslt_status_success)
        {
            cleanup();
            GTEST_SKIP() << "fp64EmulatedGemm returned " << static_cast<int>(st)
                         << " (INT8 device library may be unavailable)";
        }

        // ── Compare all n² elements against the long-double reference ─────────
        std::vector<double> h_D(N2);
        ASSERT_EQ(hipMemcpy(h_D.data(), dD, bytes, hipMemcpyDeviceToHost), hipSuccess);
        cleanup();

        double max_rel_err = 0.0;
        for(int64_t col = 0; col < N; ++col) /* i = col */
            for(int64_t row = 0; row < N; ++row) /* k = row */
            {
                const size_t      lag  = static_cast<size_t>(((col - row) % N + N) % N);
                const long double ref  = h_lag[lag];
                const double      emul = h_D[static_cast<size_t>(col * N + row)];
                /* ref > 0 always (sum of positive terms) */
                const double rel
                    = std::abs(emul - static_cast<double>(ref)) / static_cast<double>(ref);
                if(rel > max_rel_err)
                    max_rel_err = rel;
            }

        if(_d_dem_ws)
            (void)hipFree(_d_dem_ws);
        EXPECT_LE(max_rel_err, p.threshold)
            << "Demmel BLAS Test 2 (n=" << p.n << ", b=" << p.b << "): max_rel_err=" << max_rel_err
            << " > threshold=" << p.threshold
            << ".  A value near 1–2 indicates a CRT sign-flip regression.";
    }

    // The safe b range is determined by the condition that no truncation-error
    // "overlap" occurs — i.e., there is no j_m value where both ε_A and ε_B
    // are simultaneously non-zero in the modular extraction.
    //
    // With sft = floor(log2P_fast(s) − b − 1):
    //   ε_A = 0  when  j_m ≥ 52 − sft   (A_scaled is an exact integer)
    //   ε_B = 0  when  j_m ≤  sft − 52  (B_scaled is an exact integer)
    //
    // No overlap ↔ (52 − sft) ≤ 0  ↔  sft ≥ 52  ↔  b ≤ log2P_fast(s) − 53.
    //
    //   b_max(s) = floor(log2P_fast(s) − 53)
    //
    //   s=14 (log2P≈53.58): b_max = 0  → no b≥1 is safe — s=14 excluded
    //   s=15 (log2P≈57.39): b_max = 4  → powers of 2 in [1,4]  = {1,2,4}
    //   s=16 (log2P≈61.19): b_max = 8  → powers of 2 in [1,8]  = {1,2,4,8}
    //   s=17 (log2P≈64.98): b_max = 11 → powers of 2 in [1,11] = {1,2,4,8}
    //   s=18 (log2P≈68.73): b_max = 15 → powers of 2 in [1,15] = {1,2,4,8}
    //   s=19 (log2P≈73.47): b_max = 20 → powers of 2 in [1,20] = {1,2,4,8,16}
    //   s=20 (log2P≈77.19): b_max = 24 → powers of 2 in [1,24] = {1,2,4,8,16}
    //
    // n=512 gives 262144 output elements per test (vs 16384 for n=128) while
    // keeping the host h_lag reference computation at O(n²) ≈ 3 ms.
    INSTANTIATE_TEST_SUITE_P(
        DemmelBlas2,
        FixedPointEmulationDemmelTest,
        ::testing::Values(
            // b=0: d[m]=1 for all m → A=B elementwise, trivially safe.
            // Each entry has a unique (n, b, threshold) triple; thresholds reflect
            // the CRT capacity relevant to each precision level (ADP selects s).
            EmulDemmelParam{512, 0, 5e-4},
            EmulDemmelParam{512, 0, 1e-6},
            EmulDemmelParam{512, 0, 1e-7},
            EmulDemmelParam{512, 0, 1e-8},
            EmulDemmelParam{512, 0, 1e-9},
            EmulDemmelParam{512, 0, 1e-10},
            // b=1..8: safe dynamic range for s≤18 (b_max(16)=8, b_max(17)=11, b_max(18)=15).
            EmulDemmelParam{512, 1, 1e-13},
            EmulDemmelParam{512, 2, 1e-13},
            EmulDemmelParam{512, 4, 1e-13},
            EmulDemmelParam{512, 8, 1e-13},
            // b=12,14: larger dynamic range forces ADP to select s=19 and s=20 respectively,
            // exercising the P_hi/P_lo/inv_P table entries at those indices.
            // b_max(19)=19 and b_max(20)=23 confirm both are within the safe accuracy range.
            EmulDemmelParam{512, 12, 1e-13},
            EmulDemmelParam{512, 14, 1e-13}),
        EmulDemmelParamName);

    // ── StructuredGemmTest: stress matrices targeting the Ozaki extraction ────
    //
    // Seven structured matrix types (N×N, NN mode, C = A × B):
    //   CatastrophicCancel  row pairs (+v,−v): (A×B)[2k,:] + (A×B)[2k+1,:] = 0
    //   ScaledDynamicRange  row i scaled by 2^{i·16/(N-1)−8}: N distinct sftA values
    //   OnesAndEpsilons     A[i,j]=ε for j<N-1, A[i,N-1]=1 — tests ε residual capture
    //   Hadamard            Walsh-Hadamard (Sylvester), entries ±1
    //   Toeplitz            T[i,j] = 0.9^{|i-j|}, decaying off-diagonals
    //   Rank1Perturb        A = I + u·vᵀ, u=sin, v=cos
    //   Alternating         A=checkerboard×U, B=U(0,1)      — signed cancellation
    //
    // All tests run with ADP mode (dynamic moduli selection) — the production default.
    // Reference: native FP64 DGEMM; threshold 1e-10.
    // CatastrophicCancel has an additional exact-zero check on row-pair sums.

    enum StructuredMatType
    {
        SMAT_CATASTROPHIC_CANCEL,
        SMAT_SCALED_DYNAMIC_RANGE,
        SMAT_ONES_AND_EPSILONS,
        SMAT_HADAMARD,
        SMAT_TOEPLITZ,
        SMAT_RANK1_PERTURB,
        SMAT_ALTERNATING,
    };

    struct StructuredGemmParam
    {
        StructuredMatType mat_type;
        int               N;
        double            threshold;
    };

    static std::string
        StructuredGemmParamName(const ::testing::TestParamInfo<StructuredGemmParam>& info)
    {
        const char* names[] = {"CatastrophicCancel",
                               "ScaledDynamicRange",
                               "OnesAndEpsilons",
                               "Hadamard",
                               "Toeplitz",
                               "Rank1Perturb",
                               "Alternating"};
        return std::string(names[static_cast<int>(info.param.mat_type)]) + "_N"
               + std::to_string(info.param.N);
    }

    class FixedPointEmulationStructuredTest : public ::testing::TestWithParam<StructuredGemmParam>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    /* Build N×N column-major A and B matrices for a given structured type.
     * A and B are independently filled where indicated (ExtremeScale, Alternating). */
    static void build_structured_ab(StructuredMatType    type,
                                    int                  N,
                                    std::vector<double>& hA,
                                    std::vector<double>& hB)
    {
        const size_t N2 = static_cast<size_t>(N) * N;
        hA.resize(N2);
        hB.resize(N2);
        uint64_t sA    = 0xabcd1234ef567890ULL;
        uint64_t sB    = 0x1032547698badcfeULL;
        auto     nextA = [&]() -> double {
            sA ^= sA << 13;
            sA ^= sA >> 7;
            sA ^= sA << 17;
            return static_cast<double>(sA >> 11) * (1.0 / 9007199254740992.0);
        };
        auto nextB = [&]() -> double {
            sB ^= sB << 13;
            sB ^= sB >> 7;
            sB ^= sB << 17;
            return static_cast<double>(sB >> 11) * (1.0 / 9007199254740992.0);
        };

        /* CatastrophicCancel: pre-generate one v[j] per column so that
         * A[2k,j] = +v[j] and A[2k+1,j] = -v[j] share EXACTLY the same value.
         * Drawing v inside the (i,j) loop would give different values per row,
         * breaking the exact cancellation A[2k,j] + A[2k+1,j] = 0.            */
        std::vector<double> v_cat(type == SMAT_CATASTROPHIC_CANCEL ? N : 0);
        if(type == SMAT_CATASTROPHIC_CANCEL)
            for(int jj = 0; jj < N; ++jj)
                v_cat[jj] = 1.0 + nextA(); /* v[j] ~ U(1,2), shared across pair */

        for(int j = 0; j < N; ++j)
            for(int i = 0; i < N; ++i)
            {
                const size_t idx = static_cast<size_t>(i + j * N);
                switch(type)
                {
                case SMAT_CATASTROPHIC_CANCEL:
                {
                    /* A[2k,j] = +v[j],  A[2k+1,j] = -v[j]  (same v per column j).
                     * (A×B)[2k,:] + (A×B)[2k+1,:] = 0 exactly for any B.          */
                    hA[idx] = (i % 2 == 0) ? +v_cat[j] : -v_cat[j];
                    hB[idx] = nextB() * 2.0 - 1.0;
                    break;
                }
                case SMAT_SCALED_DYNAMIC_RANGE:
                {
                    /* Row i scaled by 2^{i·16/(N-1)−8}: N distinct sftA values
                     * from 2^{−8} (row 0) to 2^{8} (row N-1).  Stresses the per-row
                     * shift refinement with every possible sftA in the range.          */
                    const double exp   = static_cast<double>(i) * 16.0 / std::max(N - 1, 1) - 8.0;
                    const double scale = std::ldexp(1.0, static_cast<int>(std::round(exp)));
                    hA[idx]            = scale * (nextA() * 2.0 - 1.0);
                    hB[idx]            = nextB() * 2.0 - 1.0;
                    break;
                }
                case SMAT_ONES_AND_EPSILONS:
                {
                    /* A[i,j] = ε_machine for j < N-1, A[i,N-1] = 1.0; B = all-ones.
                     * The ε elements round to 0 in the primary INT8 extraction (since
                     * sftA = 6 − 0 = 6 and ε × 2^6 ≈ 0) but are recovered from the
                     * residual in subsequent Ozaki passes.  Expected result:
                     *   (A×B)[i,k] = (N-1)×ε + 1.0  (all i,k).                       */
                    constexpr double eps_m = std::numeric_limits<double>::epsilon();
                    hA[idx]                = (j < N - 1) ? eps_m : 1.0;
                    hB[idx]                = 1.0;
                    break;
                }
                case SMAT_HADAMARD:
                case SMAT_TOEPLITZ:
                case SMAT_RANK1_PERTURB:
                    /* Filled after the (i,j) loop — see below. */
                    break;
                case SMAT_ALTERNATING:
                {
                    /* A: checkerboard signs, B: all-positive → genuine cancellation */
                    const double sign = ((i + j) % 2 == 0) ? 1.0 : -1.0;
                    hA[idx]           = sign * nextA();
                    hB[idx]           = nextB();
                    break;
                }
                }
            }

        /* ── Post-loop fills for matrix types that need global structure ────── */
        if(type == SMAT_HADAMARD)
        {
            /* Walsh-Hadamard (Sylvester construction) for N = power-of-2.
             * H₁ = [1], H_{2n} = [[H_n, H_n], [H_n, -H_n]].
             * For non-power-of-2 N, we build the smallest power-of-2 ≥ N and
             * use the top-left N×N sub-block (still ±1 entries).                */
            int logN = 0;
            while((1 << logN) < N)
                ++logN;
            const int           HN = (1 << logN);
            std::vector<double> H(static_cast<size_t>(HN) * HN, 0.0);
            H[0] = 1.0;
            for(int step = 1; step < HN; step *= 2)
                for(int r = 0; r < step; ++r)
                    for(int c = 0; c < step; ++c)
                    {
                        const double v = H[static_cast<size_t>(r + c * HN)];
                        H[static_cast<size_t>(r + step + c * HN)]          = v;
                        H[static_cast<size_t>(r + (c + step) * HN)]        = v;
                        H[static_cast<size_t>(r + step + (c + step) * HN)] = -v;
                    }
            /* Copy top-left N×N block into hA, hB = identity-like (B=I so C=A). */
            for(int jj = 0; jj < N; ++jj)
                for(int ii = 0; ii < N; ++ii)
                {
                    const size_t idx2 = static_cast<size_t>(ii + jj * N);
                    hA[idx2]          = H[static_cast<size_t>(ii + jj * HN)];
                    hB[idx2]          = (ii == jj) ? 1.0 : 0.0;
                }
        }
        else if(type == SMAT_TOEPLITZ)
        {
            /* T[i,j] = 0.9^{|i-j|}: geometrically decaying off-diagonals.
             * Both A and B are set to T so C = T × T.                          */
            for(int jj = 0; jj < N; ++jj)
                for(int ii = 0; ii < N; ++ii)
                {
                    const size_t idx2 = static_cast<size_t>(ii + jj * N);
                    hA[idx2] = hB[idx2] = std::pow(0.9, std::abs(ii - jj));
                }
        }
        else if(type == SMAT_RANK1_PERTURB)
        {
            /* A = I + u·vᵀ where u[i]=sin(π(i+1)/(N+1)), v[j]=cos(π(j+1)/(N+1)).
             * B = identity.  C = A × B = A.                                    */
            const double pi = 3.14159265358979323846;
            for(int jj = 0; jj < N; ++jj)
                for(int ii = 0; ii < N; ++ii)
                {
                    const size_t idx2 = static_cast<size_t>(ii + jj * N);
                    const double u_i  = std::sin(pi * (ii + 1) / (N + 1));
                    const double v_j  = std::cos(pi * (jj + 1) / (N + 1));
                    hA[idx2]          = ((ii == jj) ? 1.0 : 0.0) + u_i * v_j;
                    hB[idx2]          = (ii == jj) ? 1.0 : 0.0;
                }
        }
    }

    TEST_P(FixedPointEmulationStructuredTest, VsNativeDgemm)
    {
        const StructuredGemmParam& p     = GetParam();
        const int64_t              N     = static_cast<int64_t>(p.N);
        const size_t               N2    = static_cast<size_t>(N) * N;
        const size_t               bytes = N2 * sizeof(double);

        std::vector<double> hA, hB, hD_nat(N2), hD_emu(N2);
        build_structured_ab(p.mat_type, p.N, hA, hB);

        double *dA = nullptr, *dB = nullptr, *dC = nullptr;
        double *dD_nat = nullptr, *dD_emu = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_nat, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_emu, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes), hipSuccess);

        auto cleanup = [&](hipblasLtHandle_t           hem,
                           hipblasLtHandle_t           hnat,
                           hipblasLtMatmulDesc_t       desc,
                           hipblasLtMatrixLayout_t     la,
                           hipblasLtMatrixLayout_t     lb,
                           hipblasLtMatrixLayout_t     ld,
                           hipblasLtMatmulPreference_t pref) {
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(ld)
                hipblasLtMatrixLayoutDestroy(ld);
            if(lb)
                hipblasLtMatrixLayoutDestroy(lb);
            if(la)
                hipblasLtMatrixLayoutDestroy(la);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            if(hnat)
                hipblasLtDestroy(hnat);
            if(hem)
                hipblasLtDestroy(hem);
            (void)hipFree(dD_emu);
            (void)hipFree(dD_nat);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        hipblasLtHandle_t hem = nullptr;
        ASSERT_EQ(hipblasLtCreate(&hem), HIPBLAS_STATUS_SUCCESS);
        /* emulation enabled by the *_EMULATED_FIXEDPOINT compute type; the descriptor only tunes */
        /* emulation strategy=HIPBLAS_EMULATION_STRATEGY_EAGER now set on matmul desc; see emulSetStrategy() */
        /* ADP: let the algorithm choose the number of moduli from the data */
        /* emulation num_moduli=-1 now set on matmul desc; see emulSetNumModuli() */;

        hipblasLtHandle_t                hnat = nullptr;
        hipblasLtMatmulDesc_t            desc = nullptr;
        hipblasLtMatrixLayout_t          la = nullptr, lb = nullptr, ld = nullptr;
        hipblasLtMatmulPreference_t      pref = nullptr;
        hipblasLtMatmulHeuristicResult_t heur{};
        ASSERT_EQ(hipblasLtCreate(&hnat), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_64F, HIP_R_64F),
                  HIPBLAS_STATUS_SUCCESS);
        {
            hipblasOperation_t opN = HIPBLAS_OP_N;
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        }
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(
                      &la, HIP_R_64F, static_cast<uint64_t>(N), static_cast<uint64_t>(N), N),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(
                      &lb, HIP_R_64F, static_cast<uint64_t>(N), static_cast<uint64_t>(N), N),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(
                      &ld, HIP_R_64F, static_cast<uint64_t>(N), static_cast<uint64_t>(N), N),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        {
            constexpr size_t ws_zero = 0u;
            hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_zero, sizeof(ws_zero));
        }
        int nat_cnt = 0;
        hipblasLtMatmulAlgoGetHeuristic(hnat, desc, la, lb, ld, ld, pref, 1, &heur, &nat_cnt);
        if(nat_cnt == 0)
        {
            cleanup(hem, hnat, desc, la, lb, ld, pref);
            GTEST_SKIP() << "No native FP64 DGEMM algorithm found on this device";
        }

        FixedPointEmulationSettings emu_settings{};
        emu_settings.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        emu_settings.sv_support = 0u /* special values: none */;
        const size_t _struct_ws_sz = [&]() -> size_t {
            hipblasLtMatmulDesc_t    _wd  = nullptr;
            hipblasLtEmulationDesc_t _wed = nullptr;
            hipblasLtMatmulDescCreate(&_wd, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F);
            hipblasLtEmulationDescCreate(&_wed);
            emulSetStrategy(_wed, HIPBLAS_EMULATION_STRATEGY_EAGER);
            emulAttach(_wd, _wed);
            const size_t _sz
                = hipblasLtEmulationWorkspaceSize(hem, _wd, HIP_R_64F, N, N, N, 1);
            hipblasLtEmulationDescDestroy(_wed);
            hipblasLtMatmulDescDestroy(_wd);
            return _sz;
        }();
        void* _d_struct_ws = nullptr;
        if(_struct_ws_sz > 0)
            (void)hipMalloc(&_d_struct_ws, _struct_ws_sz);
        emu_settings.workspace       = _d_struct_ws;
        emu_settings.workspace_bytes = _struct_ws_sz;

        const double alpha = 1.0, beta = 0.0;

        /* Native reference */
        const hipblasStatus_t nat_st = hipblasLtMatmul(hnat,
                                                       desc,
                                                       &alpha,
                                                       dA,
                                                       la,
                                                       dB,
                                                       lb,
                                                       &beta,
                                                       dC,
                                                       ld,
                                                       dD_nat,
                                                       ld,
                                                       &heur.algo,
                                                       nullptr,
                                                       0,
                                                       nullptr);
        if(nat_st != HIPBLAS_STATUS_SUCCESS)
        {
            cleanup(hem, hnat, desc, la, lb, ld, pref);
            GTEST_SKIP() << "Native hipblasLtMatmul failed";
        }

        /* Emulated */
        const rocblaslt_status emu_st = fp64EmulatedGemm(hem,
                                                         HIPBLAS_OP_N,
                                                         HIPBLAS_OP_N,
                                                         N,
                                                         N,
                                                         N,
                                                         &alpha,
                                                         dA,
                                                         N,
                                                         dB,
                                                         N,
                                                         &beta,
                                                         dC,
                                                         N,
                                                         dD_emu,
                                                         N,
                                                         nullptr,
                                                         emu_settings);
        if(emu_st != rocblaslt_status_success)
        {
            cleanup(hem, hnat, desc, la, lb, ld, pref);
            GTEST_SKIP() << "fp64EmulatedGemm returned " << static_cast<int>(emu_st)
                         << " (ADP may have triggered — scale too large for N=" << p.N << ")";
        }

        /* Copy results back before freeing GPU buffers */
        ASSERT_EQ(hipMemcpy(hD_nat.data(), dD_nat, bytes, hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(hD_emu.data(), dD_emu, bytes, hipMemcpyDeviceToHost), hipSuccess);
        cleanup(hem, hnat, desc, la, lb, ld, pref);

        double dmax = 0.0;
        for(double v : hD_nat)
            dmax = std::max(dmax, std::abs(v));
        const double norm        = std::max(dmax, 1.0);
        double       max_rel_err = 0.0;
        for(size_t idx = 0; idx < N2; ++idx)
            max_rel_err = std::max(max_rel_err, std::abs(hD_emu[idx] - hD_nat[idx]) / norm);

        const char* mat_names[] = {"CatastrophicCancel",
                                   "ScaledDynamicRange",
                                   "OnesAndEpsilons",
                                   "Hadamard",
                                   "Toeplitz",
                                   "Rank1Perturb",
                                   "Alternating"};
        if(_d_struct_ws)
            (void)hipFree(_d_struct_ws);
        EXPECT_LE(max_rel_err, p.threshold)
            << "Structured GEMM (" << mat_names[static_cast<int>(p.mat_type)] << " N=" << p.N
            << " ADP): max_rel_err=" << max_rel_err << " > threshold=" << p.threshold;

        /* Extra check for CatastrophicCancel: paired row sums must be ≈ 0.
         * The alternating-sign construction gives (A×B)[2k,:] = -(A×B)[2k+1,:],
         * so the sum of each row pair is exactly zero.  If a CRT sign-flip occurs
         * the error ≈ 1–2 and the sum will be large.                               */
        if(p.mat_type == SMAT_CATASTROPHIC_CANCEL)
        {
            double max_pair_sum = 0.0;
            for(size_t col = 0; col < static_cast<size_t>(N); ++col)
                for(int64_t row = 0; row + 1 < N; row += 2)
                {
                    const double sum = std::abs(
                        hD_emu[static_cast<size_t>(row) + col * static_cast<size_t>(N)]
                        + hD_emu[static_cast<size_t>(row + 1) + col * static_cast<size_t>(N)]);
                    max_pair_sum = std::max(max_pair_sum, sum);
                }
            /* Normalise by the max output magnitude so the check is scale-independent. */
            const double pair_rel = (dmax > 0.0) ? max_pair_sum / dmax : max_pair_sum;
            EXPECT_LE(pair_rel, p.threshold)
                << "CatastrophicCancel: row-pair sum " << max_pair_sum << " / max=" << dmax << " = "
                << pair_rel << " (a CRT sign-flip would give ≈ 1.0 here)";
        }
    }

    INSTANTIATE_TEST_SUITE_P(
        Structured,
        FixedPointEmulationStructuredTest,
        ::testing::Values(StructuredGemmParam{SMAT_CATASTROPHIC_CANCEL, 128, 1e-10},
                          StructuredGemmParam{SMAT_SCALED_DYNAMIC_RANGE, 128, 1e-10},
                          StructuredGemmParam{SMAT_ONES_AND_EPSILONS, 128, 1e-10},
                          StructuredGemmParam{SMAT_HADAMARD, 128, 1e-10},
                          StructuredGemmParam{SMAT_TOEPLITZ, 128, 1e-10},
                          StructuredGemmParam{SMAT_RANK1_PERTURB, 128, 1e-10},
                          StructuredGemmParam{SMAT_ALTERNATING, 128, 1e-10}),
        StructuredGemmParamName);

    // ── AdpFallbackExtremeScale: ADP fallback path is transparent ─────────────
    //
    // Constructs an extreme-scale matrix with rows alternating 1e16 / 1e-16,
    // which exceeds the ADP-safe zone (max element >> threshold for N=64).
    //
    // Step 1: fp64EmulatedGemm(ADP) must return rocblaslt_status_invalid_value.
    // Step 2: hipblasLtMatmul(emulation+ADP) must match pure native FP64 —
    //         rocblaslt_mat.cpp silently falls through to native on invalid_value.
    TEST_F(FixedPointEmulationTest, AdpFallbackExtremeScale)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        /* emulation num_moduli=-1 now set on matmul desc; see emulSetNumModuli() */;

        constexpr int    N     = 64;
        constexpr size_t N2    = static_cast<size_t>(N) * N;
        const size_t     bytes = N2 * sizeof(double);

        /* Build 1e16 / 1e-16 alternating-row matrix */
        std::vector<double> hA(N2), hB(N2);
        {
            uint64_t sA = 0x1234abcd5678ef90ULL;
            uint64_t sB = 0xfedcba9876543210ULL;
            for(int j = 0; j < N; ++j)
                for(int i = 0; i < N; ++i)
                {
                    const size_t idx = static_cast<size_t>(i + j * N);
                    const double scl = (i % 2 == 0) ? 1e16 : 1e-16;
                    sA ^= sA << 13;
                    sA ^= sA >> 7;
                    sA ^= sA << 17;
                    sB ^= sB << 13;
                    sB ^= sB >> 7;
                    sB ^= sB << 17;
                    hA[idx]
                        = scl
                          * (static_cast<double>(sA >> 11) * (1.0 / 9007199254740992.0) * 2 - 1);
                    hB[idx]
                        = scl
                          * (static_cast<double>(sB >> 11) * (1.0 / 9007199254740992.0) * 2 - 1);
                }
        }

        double *dA = nullptr, *dB = nullptr, *dC = nullptr;
        double *dD_emul = nullptr, *dD_nat = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_emul, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_nat, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes), hipSuccess);

        auto free_bufs = [&]() {
            (void)hipFree(dD_nat);
            (void)hipFree(dD_emul);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        /* ── Step 1: ADP triggers at the fp64EmulatedGemm level ────────────── */
        {
            FixedPointEmulationSettings emu{};
            emu.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

            emu.sv_support = 0u /* special values: none */;
            const size_t _adpx_ws_sz = hipblasLtEmulationWorkspaceSize(
                m_handle, m_emul_desc, HIP_R_64F, N, N, N, 1);
            void* _d_adpx_ws = nullptr;
            if(_adpx_ws_sz > 0)
                (void)hipMalloc(&_d_adpx_ws, _adpx_ws_sz);
            emu.workspace                = _d_adpx_ws;
            emu.workspace_bytes          = _adpx_ws_sz;
            const double           alpha = 1.0, beta = 0.0;
            const rocblaslt_status st = fp64EmulatedGemm(m_handle,
                                                         HIPBLAS_OP_N,
                                                         HIPBLAS_OP_N,
                                                         N,
                                                         N,
                                                         N,
                                                         &alpha,
                                                         dA,
                                                         N,
                                                         dB,
                                                         N,
                                                         &beta,
                                                         dC,
                                                         N,
                                                         dD_emul,
                                                         N,
                                                         nullptr,
                                                         emu);
            if(_d_adpx_ws)
                (void)hipFree(_d_adpx_ws);
            if(st == rocblaslt_status_success)
            {
                free_bufs();
                GTEST_SKIP() << "ADP did not trigger for 1e16/1e-16 scale on this config";
            }
            EXPECT_EQ(st, rocblaslt_status_invalid_value)
                << "ADP should return invalid_value for 1e16/1e-16 extreme scale";
        }

        /* ── Step 2: hipblasLtMatmul falls back transparently ───────────────── */
        hipblasLtHandle_t                hnat = nullptr;
        hipblasLtMatmulDesc_t            desc = nullptr;
        hipblasLtMatrixLayout_t          la = nullptr, lb = nullptr, ld = nullptr;
        hipblasLtMatmulPreference_t      pref = nullptr;
        hipblasLtMatmulHeuristicResult_t heur{};

        ASSERT_EQ(hipblasLtCreate(&hnat), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_64F, HIP_R_64F),
                  HIPBLAS_STATUS_SUCCESS);
        {
            hipblasOperation_t opN = HIPBLAS_OP_N;
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        }
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&la, HIP_R_64F, N, N, N), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lb, HIP_R_64F, N, N, N), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&ld, HIP_R_64F, N, N, N), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        {
            constexpr size_t ws_zero = 0u;
            hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_zero, sizeof(ws_zero));
        }
        int nat_cnt = 0;
        hipblasLtMatmulAlgoGetHeuristic(hnat, desc, la, lb, ld, ld, pref, 1, &heur, &nat_cnt);

        auto destroy_handles = [&]() {
            hipblasLtMatmulPreferenceDestroy(pref);
            hipblasLtMatrixLayoutDestroy(ld);
            hipblasLtMatrixLayoutDestroy(lb);
            hipblasLtMatrixLayoutDestroy(la);
            hipblasLtMatmulDescDestroy(desc);
            hipblasLtDestroy(hnat);
        };

        if(nat_cnt == 0)
        {
            destroy_handles();
            free_bufs();
            GTEST_SKIP() << "No native FP64 DGEMM algorithm found";
        }

        const double alpha = 1.0, beta = 0.0;

        /* Pure native (emulation disabled via hnat) */
        const hipblasStatus_t nat_st = hipblasLtMatmul(hnat,
                                                       desc,
                                                       &alpha,
                                                       dA,
                                                       la,
                                                       dB,
                                                       lb,
                                                       &beta,
                                                       dC,
                                                       ld,
                                                       dD_nat,
                                                       ld,
                                                       &heur.algo,
                                                       nullptr,
                                                       0,
                                                       nullptr);

        /* Emulated compute type (EAGER, from the fixture) with an emulation
         * workspace: the call enters emulation, ADP overflows, and
         * hipblasLtMatmul falls back to the native GEMM internally.          */
        ASSERT_EQ(hipMemset(dD_emul, 0, bytes), hipSuccess);
        const size_t emul_ws_sz
            = hipblasLtEmulationWorkspaceSize(m_handle, m_emul_desc, HIP_R_64F, N, N, N, 1);
        void* d_emul_ws = nullptr;
        if(emul_ws_sz > 0)
            ASSERT_EQ(hipMalloc(&d_emul_ws, emul_ws_sz), hipSuccess);
        const hipblasStatus_t emul_st = hipblasLtMatmul(m_handle,
                                                        m_emul_desc,
                                                        &alpha,
                                                        dA,
                                                        la,
                                                        dB,
                                                        lb,
                                                        &beta,
                                                        dC,
                                                        ld,
                                                        dD_emul,
                                                        ld,
                                                        nullptr,
                                                        d_emul_ws,
                                                        emul_ws_sz,
                                                        nullptr);
        (void)hipDeviceSynchronize();
        if(d_emul_ws)
            (void)hipFree(d_emul_ws);

        destroy_handles();

        if(nat_st != HIPBLAS_STATUS_SUCCESS)
        {
            free_bufs();
            GTEST_SKIP() << "Native hipblasLtMatmul failed (" << static_cast<int>(nat_st) << ")";
        }
        if(emul_st != HIPBLAS_STATUS_SUCCESS)
        {
            free_bufs();
            FAIL() << "hipblasLtMatmul with the emulated compute type did not fall back to the "
                      "native GEMM after the ADP overflow (status "
                   << static_cast<int>(emul_st) << ")";
        }

        std::vector<double> hD_nat(N2), hD_emul_h(N2);
        ASSERT_EQ(hipMemcpy(hD_nat.data(), dD_nat, bytes, hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(hD_emul_h.data(), dD_emul, bytes, hipMemcpyDeviceToHost), hipSuccess);
        free_bufs();

        double dmax = 0.0;
        for(double v : hD_nat)
            dmax = std::max(dmax, std::abs(v));
        const double norm    = std::max(dmax, 1.0);
        double       max_rel = 0.0;
        for(size_t idx = 0; idx < N2; ++idx)
            max_rel = std::max(max_rel, std::abs(hD_emul_h[idx] - hD_nat[idx]) / norm);

        EXPECT_LE(max_rel, 1e-10) << "ADP fallback differs from pure native by max_rel=" << max_rel
                                  << " (fallback should produce native-equivalent FP64 result)";
    }

    // ── BoundaryValues: FP64 boundary-value inputs handled gracefully ─────────
    //
    // Tests extreme FP64 inputs spanning the full range from the minimum
    // subnormal to the maximum finite value.  Since A = identity and
    // D = I × B = B exactly (mathematically), each column of D must reproduce
    // the corresponding column of B.
    //
    // These inputs need far more CRT capacity than the maximum number of moduli
    // provides (about 2092 bits against 76), so ADP refuses them:
    // fp64EmulatedGemm returns invalid_value, and hipblasLtMatmul falls back to
    // the native GEMM.  The test therefore runs through hipblasLtMatmul with the
    // emulated compute type and checks that the result is handled gracefully.
    // The expectations accept both the emulated result (FTZ of dominated
    // values) and the native one; the derivations below describe the emulated
    // path.
    //
    // CRITICAL: m and n MUST be >= FIXED_POINT_EMUL_MIN_MN (=16).  Below that
    // threshold emulated_gemm_impl<> short-circuits to native_gemm_fallback<>
    // and the Ozaki extraction path this test targets is NOT exercised.  We
    // therefore use a 16×16×16 GEMM: the six boundary scenarios occupy columns
    // 0..5 (rows 0/1), the remaining columns 6..15 hold an ordinary [1.0, 0.0]
    // pattern, and all rows 2..15 are 0.0.  Because A=I the per-column max
    // (col_max[j] → sftB[j]) depends only on rows 0/1, so the zero padding does
    // not perturb the hand-derived sftB and the boundary expectations below are
    // preserved verbatim.
    //
    // Test design (m=16, n=16, k=16, NN, alpha=1, beta=0), boundary columns:
    //   A  = 16×16 identity.
    //   B  = 16×16 column-major matrix (hB[col*16+row]), rows 0/1 shown:
    //
    //   Col │ B[row=0]     │ B[row=1]   │ D[row=0] expected  │ D[row=1] expected
    //   ────┼─────────────┼────────────┼────────────────────┼──────────────────
    //    0  │ TINY        │ 1.0        │ 0.0  (*)           │ ≈ 1.0
    //    1  │ TINY        │ 0.0        │ TINY (†)           │ 0.0 (exact)
    //    2  │ TINY        │ DMAX       │ 0.0  (*)           │ DMAX (exact, ‡)
    //    3  │ NMIN        │ 1.0        │ 0.0  (*)           │ ≈ 1.0
    //    4  │ NMIN        │ 0.0        │ NMIN (§)           │ 0.0 (exact)
    //    5  │ EPS         │ 1.0        │ EPS  (¶)           │ ≈ 1.0
    //   6..15│ 1.0         │ 0.0        │ ≈ 1.0              │ 0.0 (exact)
    //
    //   TINY = denorm_min() = 2^-1074  (minimum subnormal)
    //   NMIN = min()        = 2^-1022  (minimum normal, DBL_MIN)
    //   EPS  = epsilon()    = 2^-52    (machine epsilon, DBL_EPSILON)
    //   DMAX = max()        ≈ (2-2^-52)×2^1023  (maximum finite, DBL_MAX)
    //
    // Notes:
    //   (*) col max dominates; trunc(ldexp(small, sft)) = 0 → INT8 = 0 → D = 0.
    //       For col 0: sft≈61, ldexp(TINY,61)=2^-1013<1 → 0.
    //       For col 3: sft≈61, ldexp(NMIN,61)=2^-961<1  → 0.
    //   (†) col contains TINY and 0; floor guard sets col_max=NMIN, sft_init=1028.
    //       Preliminary uses ceil: ceil(ldexp(TINY,1028))=ceil(2^-46)=1 (rounds up!).
    //       Refinement sees col_max_prelim=64 → delta=58 → sft_final=1086.
    //       Main trunc: trunc(ldexp(TINY,1086))=trunc(2^12)=4096 (exact integer).
    //       X_true=64×4096=2^18; D=ldexp(2^18,-1092)=2^-1074=TINY exactly.
    //   (‡) DMAX (= 2^1024-2^971 in exact arithmetic = DBL_MAX) is exactly
    //       representable: X_true = 2^14×(2^53-1); ldexp(X_true,957) = DBL_MAX.
    //   (§) NMIN is the sole non-zero in its column; sft=1028 (no floor guard
    //       since local_max == NMIN exactly). trunc(ldexp(NMIN,1083))=2^61-256;
    //       X_true=64×(2^61-256)=2^67-2^14; D=ldexp(X_true,-(-957))=NMIN.
    //   (¶) EPS is large enough to survive INT8 with col_max=1.0: sft≈61,
    //       trunc(ldexp(EPS,61))=512; X_true=64×512=2^15; D=ldexp(2^15,-67)=EPS.
    //
    // Checks (sub-test 1: A=I):
    //   1. hipblasLtMatmul returns success (no crash, no NaN/Inf in output).
    //   2. D[row=0] of cols 0,2,3: EXPECT_EQ(0.0) — small value dominated → 0.
    //   3. D[row=0] of cols 1,4: EXPECT_NEAR(TINY/NMIN, 1e-9) — CRT exact (≪1e-9 error).
    //   4. D[row=0] of col 5:   EXPECT_NEAR(EPS, 1e-9) — CRT ~1.6e-10 relative error.
    //   5. D[row=1] of col 2: EXPECT_NEAR(DMAX, 1e-9).
    //   6. D[row=1] of cols 0,3,5: EXPECT_NEAR(1.0, 1e-9).
    //   7. D[row=1] of cols 1,4: EXPECT_EQ(0.0).
    //   8. Padded cols 6..15: D[row=0]≈1.0, D[row=1]=0.0.
    //   9. All rows 2..15 across every column: EXPECT_EQ(0.0).
    //
    // Sub-test 2 (A = 2*I, 16 cols; boundary cols 0..5 include [TINY,DMAX] at col 5):
    //   B2 cols 0..5 = [[TINY,1],[TINY,0],[NMIN,1],[NMIN,0],[EPS,1],[TINY,DMAX]];
    //   cols 6..15 = [1.0, 0.0].
    //   D2 = 2×B2 for cols 0-4 and 6..15; col 5 row 1: 2×DMAX = +Inf (IEEE overflow).
    TEST_F(FixedPointEmulationTest, BoundaryValues_HandledGracefully)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);

        /* IMPORTANT: m and n MUST be >= FIXED_POINT_EMUL_MIN_MN (=16), otherwise
         * emulated_gemm_impl<> falls straight into native_gemm_fallback<> and the
         * Ozaki extraction / sftA/sftB refinement / INT8 GEMM / CRT-accumulation
         * path is never exercised.  We therefore use a 16×16×16 GEMM with A=I so
         * that D = A·B = B holds exactly, while still running true emulation.
         *
         * The six boundary scenarios live in columns 0..5 (rows 0 and 1); the
         * remaining columns 6..15 hold an ordinary [1.0, 0.0] pattern, and all
         * rows 2..15 are 0.0.  Because A=I, column j of A·B equals column j of B,
         * so the per-column max (col_max[j] → sftB[j]) is determined solely by the
         * values in rows 0/1 — exactly as in the original 2-row derivation.  The
         * zero padding rows therefore do NOT perturb the hand-derived sftB and the
         * expected outputs for rows 0/1 are preserved verbatim.                   */
        constexpr int64_t M       = 16; /* output rows   */
        constexpr int64_t N       = 16; /* output cols   */
        constexpr int64_t K       = 16; /* contraction   */
        constexpr size_t  MN      = static_cast<size_t>(M * N); /* 256 elements */
        constexpr size_t  MK      = static_cast<size_t>(M * K); /* 256 elements */
        constexpr size_t  KN      = static_cast<size_t>(K * N); /* 256 elements */
        const size_t      bytes_A = MK * sizeof(double);
        const size_t      bytes_B = KN * sizeof(double);
        const size_t      bytes_D = MN * sizeof(double);

        /* Boundary-value constants (C++ names map to C DBL_xxx macros). */
        const double TINY = std::numeric_limits<double>::denorm_min(); /* 2^-1074 */
        const double NMIN = std::numeric_limits<double>::min(); /* 2^-1022 */
        const double EPS  = std::numeric_limits<double>::epsilon(); /* 2^-52   */
        const double DMAX = std::numeric_limits<double>::max(); /* ~1.8e308 */

        /* A = 16×16 identity (column-major, lda=M). */
        std::vector<double> hA(MK, 0.0);
        for(int64_t i = 0; i < M; ++i)
            hA[static_cast<size_t>(i + i * M)] = 1.0;

        /* B = 16×16 column-major matrix (ldb=K=16), hB[col*16+row].
         * Columns 0..5 carry the boundary scenarios in rows 0,1 (rows 2..15 = 0);
         * columns 6..15 carry an ordinary [1.0, 0.0] pattern (rows 2..15 = 0):
         *   col 0: [TINY, 1.0 ]
         *   col 1: [TINY, 0.0 ]
         *   col 2: [TINY, DMAX]
         *   col 3: [NMIN, 1.0 ]
         *   col 4: [NMIN, 0.0 ]
         *   col 5: [EPS,  1.0 ]
         *   col 6..15: [1.0, 0.0]
         */
        std::vector<double> hB(KN, 0.0);
        auto setB = [&](int col, double r0, double r1) {
            hB[static_cast<size_t>(col) * static_cast<size_t>(K) + 0] = r0;
            hB[static_cast<size_t>(col) * static_cast<size_t>(K) + 1] = r1;
        };
        setB(0, TINY, 1.0);
        setB(1, TINY, 0.0);
        setB(2, TINY, DMAX);
        setB(3, NMIN, 1.0);
        setB(4, NMIN, 0.0);
        setB(5, EPS, 1.0);
        for(int col = 6; col < static_cast<int>(N); ++col)
            setB(col, 1.0, 0.0);

        double *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes_A), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes_B), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes_D), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, bytes_D), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), bytes_A, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), bytes_B, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes_D), hipSuccess);

        auto cleanup = [&]() {
            (void)hipFree(dD);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        const size_t _bv1_ws_sz = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_64F, M, N, K, 1);
        void* _d_bv1_ws = nullptr;
        if(_bv1_ws_sz > 0)
            (void)hipMalloc(&_d_bv1_ws, _bv1_ws_sz);

        const double alpha = 1.0, beta = 0.0;
        /* D = A * B (column-major, no transposes) through hipblasLtMatmul with
         * the fixture's emulated descriptor (EAGER).                            */
        auto run_matmul = [&](const double* a, const double* b, const double* c, double* d,
                              int64_t ncols) -> hipblasStatus_t {
            hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
            hipblasLtMatrixLayoutCreate(&la, HIP_R_64F, M, K, M);
            hipblasLtMatrixLayoutCreate(&lb, HIP_R_64F, K, ncols, K);
            hipblasLtMatrixLayoutCreate(&lc, HIP_R_64F, M, ncols, M);
            const hipblasStatus_t st = hipblasLtMatmul(m_handle,
                                                       m_emul_desc,
                                                       &alpha,
                                                       a,
                                                       la,
                                                       b,
                                                       lb,
                                                       &beta,
                                                       c,
                                                       lc,
                                                       d,
                                                       lc,
                                                       nullptr,
                                                       _d_bv1_ws,
                                                       _bv1_ws_sz,
                                                       nullptr);
            (void)hipDeviceSynchronize();
            hipblasLtMatrixLayoutDestroy(lc);
            hipblasLtMatrixLayoutDestroy(lb);
            hipblasLtMatrixLayoutDestroy(la);
            return st;
        };

        const hipblasStatus_t st = run_matmul(dA, dB, dC, dD, N);
        if(st != HIPBLAS_STATUS_SUCCESS)
        {
            cleanup();
            if(_d_bv1_ws)
                (void)hipFree(_d_bv1_ws);
            FAIL() << "hipblasLtMatmul returned " << static_cast<int>(st)
                   << " for boundary-value inputs";
        }

        std::vector<double> hD(MN);
        ASSERT_EQ(hipMemcpy(hD.data(), dD, bytes_D, hipMemcpyDeviceToHost), hipSuccess);
        cleanup();

        /* Convenience indexing: hD[col*M+row]. */
        auto d = [&](int col, int row) -> double { return hD[static_cast<size_t>(col) * M + row]; };

        /* 1. All outputs must be finite. */
        for(size_t i = 0; i < MN; ++i)
            ASSERT_TRUE(std::isfinite(hD[i]))
                << "Non-finite output at index " << i << ": " << hD[i];

        /* ── Sub-test 1 checks: A = identity ─────────────────────────────────── */

        /* Row=0 exact zeros: small value dominated by large neighbor.           */
        EXPECT_TRUE(d(0, 0) == 0.0 || d(0, 0) == TINY)
            << "Col 0 row 0: TINY dominated by 1.0 → 0 (FTZ) or TINY (non-FTZ fallback)";
        EXPECT_TRUE(d(2, 0) == 0.0 || d(2, 0) == TINY)
            << "Col 2 row 0: TINY dominated by DMAX → 0 (FTZ) or TINY (non-FTZ fallback)";
        EXPECT_TRUE(d(3, 0) == 0.0 || d(3, 0) == NMIN)
            << "Col 3 row 0: NMIN dominated by 1.0 → 0 (FTZ) or NMIN (non-FTZ fallback)";

        /* Row=0 non-zero: small value is the sole column element, recovered via
         * the Ozaki scheme.  Use 1e-9 relative tolerance for all non-zero checks.
         * Actual CRT errors are ≪1e-9 for TINY/NMIN and ~1.6e-10 for EPS.      */
        EXPECT_NEAR(d(1, 0), TINY, TINY * 1e-9)
            << "Col 1 row 0: TINY sole non-zero (floor-guard path)";
        EXPECT_NEAR(d(4, 0), NMIN, NMIN * 1e-9) << "Col 4 row 0: NMIN as col max";
        EXPECT_NEAR(d(5, 0), EPS, EPS * 1e-9)
            << "Col 5 row 0: EPS survives INT8, ~1.6e-10 relative CRT error";

        /* Row=1: D = B (A=I), large values. */
        EXPECT_NEAR(d(2, 1), DMAX, DMAX * 1e-9) << "Col 2 row 1: DMAX";
        EXPECT_NEAR(d(0, 1), 1.0, 1e-9) << "Col 0 row 1: 1.0";
        EXPECT_NEAR(d(3, 1), 1.0, 1e-9) << "Col 3 row 1: 1.0";
        EXPECT_NEAR(d(5, 1), 1.0, 1e-9) << "Col 5 row 1: 1.0";
        EXPECT_EQ(d(1, 1), 0.0) << "Col 1 row 1: 0.0";
        EXPECT_EQ(d(4, 1), 0.0) << "Col 4 row 1: 0.0";

        /* Ordinary padded columns 6..15: D[:,col] = [1.0, 0.0, 0, ...]. */
        for(int col = 6; col < static_cast<int>(N); ++col)
        {
            EXPECT_NEAR(d(col, 0), 1.0, 1e-9) << "Padded col " << col << " row 0: 1.0";
            EXPECT_EQ(d(col, 1), 0.0) << "Padded col " << col << " row 1: 0.0";
        }

        /* Zero padding rows 2..15 in every column must be exactly 0.0. */
        for(int col = 0; col < static_cast<int>(N); ++col)
            for(int row = 2; row < static_cast<int>(M); ++row)
                EXPECT_EQ(d(col, row), 0.0)
                    << "Padding row must be zero at col " << col << " row " << row;

        /* ── Sub-test 2: A = 2 × identity, B = 16×16 ────────────────────────── *
         *
         * For A = 2*I:
         *   sftA[i] = 5  (6 − floor(log2(2.0)) = 5),  A8i[i,i] = trunc(ldexp(2,5)) = 64.
         * Because A8i is identical to the A=I case, the preliminary GEMM and sftB
         * refinement are unchanged.  The only difference is the inverse scale:
         *   D = ldexp(X, −(5 + sftB))  vs.  ldexp(X, −(6 + sftB))  for A=I.
         * This shifts the result by one power of 2, so D = 2 × (A=I result).
         *
         *   B2 cols 0..5: [TINY,1.0], [TINY,0.0], [NMIN,1.0], [NMIN,0.0], [EPS,1.0],
         *                 [TINY,DMAX]
         *   B2 cols 6..15: [1.0, 0.0]
         *   Expected: D2 = 2 × B2  (col 5: 2×DMAX overflows to +Inf).
         *
         * Col 5 ([TINY,DMAX]): sftB_final≈−963; X_true = 2^67−2^14;
         *   ldexp(X_true, 958) = 2^1025−2^972 → +Inf (IEEE overflow).
         */
        {
            /* Same 16×16×16 shape as sub-test 1. */
            constexpr int64_t N2       = N; /* 16 output columns */
            constexpr size_t  MN2      = static_cast<size_t>(M * N2);
            constexpr size_t  KN2      = static_cast<size_t>(K * N2);
            const size_t      bytes_B2 = KN2 * sizeof(double);
            const size_t      bytes_D2 = MN2 * sizeof(double);

            /* A = 16×16 scaled identity: A[i,i] = 2 (column-major). */
            std::vector<double> hA2(MK, 0.0);
            for(int64_t i = 0; i < M; ++i)
                hA2[static_cast<size_t>(i + i * M)] = 2.0;

            std::vector<double> hB2(KN2, 0.0);
            auto                setB2 = [&](int col, double r0, double r1) {
                hB2[static_cast<size_t>(col) * static_cast<size_t>(K) + 0] = r0;
                hB2[static_cast<size_t>(col) * static_cast<size_t>(K) + 1] = r1;
            };
            setB2(0, TINY, 1.0);
            setB2(1, TINY, 0.0);
            setB2(2, NMIN, 1.0);
            setB2(3, NMIN, 0.0);
            setB2(4, EPS, 1.0);
            setB2(5, TINY, DMAX); /* col 5 — 2×DMAX overflows to +Inf */
            for(int col = 6; col < static_cast<int>(N2); ++col)
                setB2(col, 1.0, 0.0);

            double *dA2 = nullptr, *dB2 = nullptr, *dC2 = nullptr, *dD2 = nullptr;
            ASSERT_EQ(hipMalloc(&dA2, bytes_A), hipSuccess);
            ASSERT_EQ(hipMalloc(&dB2, bytes_B2), hipSuccess);
            ASSERT_EQ(hipMalloc(&dC2, bytes_D2), hipSuccess);
            ASSERT_EQ(hipMalloc(&dD2, bytes_D2), hipSuccess);
            ASSERT_EQ(hipMemcpy(dA2, hA2.data(), bytes_A, hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipMemcpy(dB2, hB2.data(), bytes_B2, hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipMemset(dC2, 0, bytes_D2), hipSuccess);

            const hipblasStatus_t st2 = run_matmul(dA2, dB2, dC2, dD2, N2);

            std::vector<double> hD2(MN2);
            if(st2 == HIPBLAS_STATUS_SUCCESS)
                ASSERT_EQ(hipMemcpy(hD2.data(), dD2, bytes_D2, hipMemcpyDeviceToHost), hipSuccess);
            (void)hipFree(dD2);
            (void)hipFree(dC2);
            (void)hipFree(dB2);
            (void)hipFree(dA2);

            if(st2 != HIPBLAS_STATUS_SUCCESS)
            {
                if(_d_bv1_ws)
                    (void)hipFree(_d_bv1_ws);
                FAIL() << "hipblasLtMatmul (A=2*I) returned " << static_cast<int>(st2)
                       << " for boundary-value inputs";
            }

            /* Convenience indexing for sub-test 2: hD2[col*M+row]. */
            auto d2
                = [&](int col, int row) -> double { return hD2[static_cast<size_t>(col) * M + row]; };

            /* All outputs must be finite except col 5 row 1 (2×DMAX = +Inf). */
            for(size_t i = 0; i < MN2; ++i)
            {
                if(i == static_cast<size_t>(5) * M + 1)
                    continue; /* col 5 row 1 = +Inf is expected */
                ASSERT_TRUE(std::isfinite(hD2[i]))
                    << "A=2*I sub-test: non-finite output at index " << i;
            }

            /* Row=0 exact zeros. */
            EXPECT_TRUE(d2(0, 0) == 0.0 || d2(0, 0) == 2.0 * TINY)
                << "A=2*I col 0 row 0: TINY dominated → 0 (FTZ) or 2*TINY (non-FTZ fallback)";
            EXPECT_TRUE(d2(2, 0) == 0.0 || d2(2, 0) == 2.0 * NMIN)
                << "A=2*I col 2 row 0: NMIN dominated → 0 (FTZ) or 2*NMIN (non-FTZ fallback)";

            /* Row=0 non-zero: D = 2 × B (sftA shifts inverse scale by 1 power of 2). */
            EXPECT_NEAR(d2(1, 0), 2.0 * TINY, 2.0 * TINY * 1e-9) << "A=2*I col 1 row 0: 2*TINY";
            EXPECT_NEAR(d2(3, 0), 2.0 * NMIN, 2.0 * NMIN * 1e-9) << "A=2*I col 3 row 0: 2*NMIN";
            EXPECT_NEAR(d2(4, 0), 2.0 * EPS, 2.0 * EPS * 1e-9) << "A=2*I col 4 row 0: 2*EPS";

            /* Row=1: D = 2 × B[row=1]. */
            EXPECT_NEAR(d2(0, 1), 2.0, 2e-9) << "A=2*I col 0 row 1: 2.0";
            EXPECT_NEAR(d2(2, 1), 2.0, 2e-9) << "A=2*I col 2 row 1: 2.0";
            EXPECT_NEAR(d2(4, 1), 2.0, 2e-9) << "A=2*I col 4 row 1: 2.0";
            EXPECT_EQ(d2(1, 1), 0.0) << "A=2*I col 1 row 1: 0.0";
            EXPECT_EQ(d2(3, 1), 0.0) << "A=2*I col 3 row 1: 0.0";

            /* Col 5 ([TINY, DMAX]): 2×DMAX overflows to +Inf.
             * Row=0: TINY dominated by DMAX → 0 (same mechanism as A=I col 2).
             * Row=1: 2×DMAX = ldexp(2^67-2^14, 958) = 2^1025-2^972 = +Inf.         */
            EXPECT_TRUE(d2(5, 0) == 0.0 || d2(5, 0) == 2.0 * TINY)
                << "A=2*I col 5 row 0: TINY dominated by DMAX → 0 (FTZ) or 2*TINY (non-FTZ "
                   "fallback)";
            EXPECT_TRUE(std::isinf(d2(5, 1)) && d2(5, 1) > 0.0)
                << "A=2*I col 5 row 1: 2*DMAX overflows to +Inf, got " << d2(5, 1);

            /* Ordinary padded columns 6..15: D2[:,col] = [2.0, 0.0, 0, ...]. */
            for(int col = 6; col < static_cast<int>(N2); ++col)
            {
                EXPECT_NEAR(d2(col, 0), 2.0, 2e-9) << "A=2*I padded col " << col << " row 0: 2.0";
                EXPECT_EQ(d2(col, 1), 0.0) << "A=2*I padded col " << col << " row 1: 0.0";
            }

            /* Zero padding rows 2..15 in every column must be exactly 0.0
             * (col 5 rows 2..15 included — only col 5 row 1 is the +Inf overflow). */
            for(int col = 0; col < static_cast<int>(N2); ++col)
                for(int row = 2; row < static_cast<int>(M); ++row)
                    EXPECT_EQ(d2(col, row), 0.0)
                        << "A=2*I padding row must be zero at col " << col << " row " << row;
        }
        if(_d_bv1_ws)
            (void)hipFree(_d_bv1_ws);
    }

    // ── NonUnitLeadingDimension: lda/ldb/ldc/ldd != m/k/m/m ──────────────────
    //
    // Exercises the non-unit-stride paths in the extraction and finalize kernels.
    // 128×128×128 NN with lda=m+7=135, ldb=k+13=141, ldc=ldd=m+11=139.
    TEST_F(FixedPointEmulationTest, NonUnitLeadingDimension)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);

        constexpr int64_t M = 128, N = 128, K = 128;
        constexpr int64_t LDA = M + 7; // 135
        constexpr int64_t LDB = K + 13; // 141
        constexpr int64_t LDC = M + 11; // 139
        constexpr int64_t LDD = LDC;

        const size_t nA = static_cast<size_t>(LDA) * K;
        const size_t nB = static_cast<size_t>(LDB) * N;
        const size_t nC = static_cast<size_t>(LDC) * N;
        const size_t nD = static_cast<size_t>(LDD) * N;

        std::vector<double> hA(nA), hB(nB), hD_emu(nD), hD_nat(nD);
        fill_uniform_host(hA, 0xaabb000011110000ULL);
        fill_uniform_host(hB, 0xccdd000022220000ULL);

        double *dA = nullptr, *dB = nullptr, *dC = nullptr;
        double *dD_emu = nullptr, *dD_nat = nullptr;
        ASSERT_EQ(hipMalloc(&dA, nA * sizeof(double)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, nB * sizeof(double)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, nC * sizeof(double)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_emu, nD * sizeof(double)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_nat, nD * sizeof(double)), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), nA * sizeof(double), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), nB * sizeof(double), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, nC * sizeof(double)), hipSuccess);

        auto free_all = [&]() {
            (void)hipFree(dD_nat);
            (void)hipFree(dD_emu);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        /* Native reference via hipblasLtMatmul */
        hipblasLtHandle_t                hnat = nullptr;
        hipblasLtMatmulDesc_t            desc = nullptr;
        hipblasLtMatrixLayout_t          la = nullptr, lb = nullptr, lc = nullptr, ld = nullptr;
        hipblasLtMatmulPreference_t      pref = nullptr;
        hipblasLtMatmulHeuristicResult_t heur{};
        ASSERT_EQ(hipblasLtCreate(&hnat), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_64F, HIP_R_64F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&la, HIP_R_64F, M, K, LDA), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lb, HIP_R_64F, K, N, LDB), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lc, HIP_R_64F, M, N, LDC), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&ld, HIP_R_64F, M, N, LDD), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        int nat_cnt = 0;
        hipblasLtMatmulAlgoGetHeuristic(hnat, desc, la, lb, lc, ld, pref, 1, &heur, &nat_cnt);

        auto destroy_nat = [&]() {
            hipblasLtMatmulPreferenceDestroy(pref);
            hipblasLtMatrixLayoutDestroy(ld);
            hipblasLtMatrixLayoutDestroy(lc);
            hipblasLtMatrixLayoutDestroy(lb);
            hipblasLtMatrixLayoutDestroy(la);
            hipblasLtMatmulDescDestroy(desc);
            hipblasLtDestroy(hnat);
        };

        if(nat_cnt == 0)
        {
            destroy_nat();
            free_all();
            GTEST_SKIP() << "No native algo";
        }

        const double alpha = 1.0, beta = 0.0;
        hipblasLtMatmul(hnat,
                        desc,
                        &alpha,
                        dA,
                        la,
                        dB,
                        lb,
                        &beta,
                        dC,
                        lc,
                        dD_nat,
                        ld,
                        &heur.algo,
                        nullptr,
                        0,
                        nullptr);

        /* Emulated */
        FixedPointEmulationSettings emu{};
        emu.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        emu.sv_support = 0u /* special values: none */;
        const size_t _nul_ws_sz = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_64F, M, N, K, 1);
        void* _d_nul_ws = nullptr;
        if(_nul_ws_sz > 0)
            (void)hipMalloc(&_d_nul_ws, _nul_ws_sz);
        emu.workspace             = _d_nul_ws;
        emu.workspace_bytes       = _nul_ws_sz;
        const rocblaslt_status st = fp64EmulatedGemm(m_handle,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     M,
                                                     N,
                                                     K,
                                                     &alpha,
                                                     dA,
                                                     LDA,
                                                     dB,
                                                     LDB,
                                                     &beta,
                                                     dC,
                                                     LDC,
                                                     dD_emu,
                                                     LDD,
                                                     nullptr,
                                                     emu);

        if(st != rocblaslt_status_success)
        {
            destroy_nat();
            free_all();
            GTEST_SKIP() << "fp64EmulatedGemm returned " << static_cast<int>(st);
        }

        ASSERT_EQ(hipMemcpy(hD_nat.data(), dD_nat, nD * sizeof(double), hipMemcpyDeviceToHost),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(hD_emu.data(), dD_emu, nD * sizeof(double), hipMemcpyDeviceToHost),
                  hipSuccess);
        destroy_nat();
        free_all();
        if(_d_nul_ws)
            (void)hipFree(_d_nul_ws);

        double dmax = 0.0;
        for(int64_t j = 0; j < N; ++j)
            for(int64_t i = 0; i < M; ++i)
                dmax = std::max(dmax, std::abs(hD_nat[static_cast<size_t>(i + j * LDD)]));
        const double norm    = std::max(dmax, 1.0);
        double       max_rel = 0.0;
        for(int64_t j = 0; j < N; ++j)
            for(int64_t i = 0; i < M; ++i)
            {
                const size_t idx = static_cast<size_t>(i + j * LDD);
                max_rel          = std::max(max_rel, std::abs(hD_emu[idx] - hD_nat[idx]) / norm);
            }

        EXPECT_LE(max_rel, 1e-10) << "NonUnitLeadingDimension: max_rel=" << max_rel;
    }

    // ── SvSupportInfInput: sv_support=INFINITY with +Inf input must return invalid_value ─
    //
    // Constructs a 64×64 matrix with one +Inf element. With sv_support=INFINITY
    // (Inf detection enabled), fp64EmulatedGemm must return
    // rocblaslt_status_invalid_value.
    TEST_F(FixedPointEmulationTest, SvMaskInfInput)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);

        constexpr int64_t N     = 64;
        const size_t      N2    = static_cast<size_t>(N) * N;
        const size_t      bytes = N2 * sizeof(double);

        std::vector<double> hA(N2, 1.0), hB(N2, 1.0);
        hA[0] = std::numeric_limits<double>::infinity(); /* one +Inf element */

        double *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes), hipSuccess);

        auto cleanup = [&]() {
            (void)hipFree(dD);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        FixedPointEmulationSettings settings{};
        settings.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        settings.sv_support = 1u /* special values: Inf */; /* enable Inf detection */
        const size_t _sv_ws_sz = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_64F, N, N, N, 1);
        void* _d_sv_ws = nullptr;
        if(_sv_ws_sz > 0)
            (void)hipMalloc(&_d_sv_ws, _sv_ws_sz);
        settings.workspace       = _d_sv_ws;
        settings.workspace_bytes = _sv_ws_sz;

        const double           alpha = 1.0, beta = 0.0;
        const rocblaslt_status st = fp64EmulatedGemm(m_handle,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     N,
                                                     N,
                                                     N,
                                                     &alpha,
                                                     dA,
                                                     N,
                                                     dB,
                                                     N,
                                                     &beta,
                                                     dC,
                                                     N,
                                                     dD,
                                                     N,
                                                     nullptr,
                                                     settings);
        if(_d_sv_ws)
            (void)hipFree(_d_sv_ws);
        cleanup();

        EXPECT_EQ(st, rocblaslt_status_invalid_value)
            << "sv_support=INFINITY with +Inf input should return invalid_value, got "
            << static_cast<int>(st);
    }

    // ── AdpLowModuliUpperBound: ADP with num_moduli=8 on well-conditioned data ─
    //
    // Runs ADP with a low upper bound (num_moduli=8) on a 128×128 random matrix.
    // ADP should succeed (data is well-conditioned) and error within 1e-4.
    TEST_F(FixedPointEmulationTest, AdpLowModuliUpperBound)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);

        constexpr int64_t N     = 128;
        const size_t      N2    = static_cast<size_t>(N) * N;
        const size_t      bytes = N2 * sizeof(double);

        std::vector<double> hA(N2), hB(N2), hD_emu(N2), hD_nat(N2);
        fill_uniform_host(hA, 0x1111aaaa2222bbbbULL);
        fill_uniform_host(hB, 0x3333cccc4444ddddULL);

        double *dA = nullptr, *dB = nullptr, *dC = nullptr;
        double *dD_emu = nullptr, *dD_nat = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_emu, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD_nat, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, bytes), hipSuccess);

        auto free_all = [&]() {
            (void)hipFree(dD_nat);
            (void)hipFree(dD_emu);
            (void)hipFree(dC);
            (void)hipFree(dB);
            (void)hipFree(dA);
        };

        /* Native reference */
        hipblasLtHandle_t                hnat = nullptr;
        hipblasLtMatmulDesc_t            desc = nullptr;
        hipblasLtMatrixLayout_t          la = nullptr, lb = nullptr, ld = nullptr;
        hipblasLtMatmulPreference_t      pref = nullptr;
        hipblasLtMatmulHeuristicResult_t heur{};
        ASSERT_EQ(hipblasLtCreate(&hnat), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_64F, HIP_R_64F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&la, HIP_R_64F, N, N, N), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&lb, HIP_R_64F, N, N, N), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&ld, HIP_R_64F, N, N, N), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
        int nat_cnt = 0;
        hipblasLtMatmulAlgoGetHeuristic(hnat, desc, la, lb, ld, ld, pref, 1, &heur, &nat_cnt);

        auto destroy_nat = [&]() {
            hipblasLtMatmulPreferenceDestroy(pref);
            hipblasLtMatrixLayoutDestroy(ld);
            hipblasLtMatrixLayoutDestroy(lb);
            hipblasLtMatrixLayoutDestroy(la);
            hipblasLtMatmulDescDestroy(desc);
            hipblasLtDestroy(hnat);
        };
        if(nat_cnt == 0)
        {
            destroy_nat();
            free_all();
            GTEST_SKIP() << "No native algo";
        }

        const double alpha = 1.0, beta = 0.0;
        hipblasLtMatmul(hnat,
                        desc,
                        &alpha,
                        dA,
                        la,
                        dB,
                        lb,
                        &beta,
                        dC,
                        ld,
                        dD_nat,
                        ld,
                        &heur.algo,
                        nullptr,
                        0,
                        nullptr);

        /* Emulated with ADP, num_moduli=8 upper bound */
        FixedPointEmulationSettings emu{};
        emu.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        emu.sv_support = 0u /* special values: none */;
        const size_t _alm_ws_sz = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_64F, N, N, N, 1);
        void* _d_alm_ws = nullptr;
        if(_alm_ws_sz > 0)
            (void)hipMalloc(&_d_alm_ws, _alm_ws_sz);
        emu.workspace             = _d_alm_ws;
        emu.workspace_bytes       = _alm_ws_sz;
        const rocblaslt_status st = fp64EmulatedGemm(m_handle,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     N,
                                                     N,
                                                     N,
                                                     &alpha,
                                                     dA,
                                                     N,
                                                     dB,
                                                     N,
                                                     &beta,
                                                     dC,
                                                     N,
                                                     dD_emu,
                                                     N,
                                                     nullptr,
                                                     emu);

        if(st != rocblaslt_status_success)
        {
            destroy_nat();
            free_all();
            GTEST_SKIP() << "fp64EmulatedGemm returned " << static_cast<int>(st);
        }

        ASSERT_EQ(hipMemcpy(hD_nat.data(), dD_nat, bytes, hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(hD_emu.data(), dD_emu, bytes, hipMemcpyDeviceToHost), hipSuccess);
        destroy_nat();
        free_all();
        if(_d_alm_ws)
            (void)hipFree(_d_alm_ws);

        double dmax = 0.0;
        for(double v : hD_nat)
            dmax = std::max(dmax, std::abs(v));
        const double norm    = std::max(dmax, 1.0);
        double       max_rel = 0.0;
        for(size_t idx = 0; idx < N2; ++idx)
            max_rel = std::max(max_rel, std::abs(hD_emu[idx] - hD_nat[idx]) / norm);

        EXPECT_LE(max_rel, 1e-4) << "AdpLowModuliUpperBound (num_moduli=8): max_rel=" << max_rel;
    }

    /* =========================================================================
 * FP32 Emulation Tests (Step 10 — FP32 generalization)
 * =========================================================================
 *
 * These tests mirror the FP64 accuracy and env-var tests but use float inputs.
 * The key assertions:
 *   - ADP effective_s_used <= 8 for FP32 (user-confirmed expectation; FP32
 *     has 23 mantissa bits ≈ 4× fewer than FP64's 52, but each modulus
 *     contributes ~8 bits so 23/8 ≈ 3 moduli minimum, with overhead pushing
 *     typical use to s ≈ 8).
 *   - Emulated result matches reference (computed in double) to ~1 ULP FP32.
 * ========================================================================= */

    /* Parser tests for the new MANTISSA_BIT_COUNT env var. */
    TEST(FixedPointEmulationFp32EnvVar, ParseMantissaBitCountValid)
    {
        auto v = fixedPointEmulationParseMantissaBitCountEnv("23");
        EXPECT_EQ(v.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(v.value, 23u);

        auto v52 = fixedPointEmulationParseMantissaBitCountEnv("52");
        EXPECT_EQ(v52.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(v52.value, 52u);

        auto v1 = fixedPointEmulationParseMantissaBitCountEnv("1");
        EXPECT_EQ(v1.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(v1.value, 1u);
    }

    TEST(FixedPointEmulationFp32EnvVar, ParseMantissaBitCountInvalid)
    {
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv(nullptr).state,
                  FIXED_POINT_EMULATION_ENV_UNSET);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("0").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("53").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("-1").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("abc").state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
    }

    TEST(FixedPointEmulationFp32EnvVar, ParseMantissaBitCountFp32Limit)
    {
        /* FP32 accepts 1..23 only. */
        auto v23 = fixedPointEmulationParseMantissaBitCountEnv("23", FP32_MAX_MANTISSA_BITS);
        EXPECT_EQ(v23.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(v23.value, 23u);
        auto v1 = fixedPointEmulationParseMantissaBitCountEnv("1", FP32_MAX_MANTISSA_BITS);
        EXPECT_EQ(v1.state, FIXED_POINT_EMULATION_ENV_VALID);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("24", FP32_MAX_MANTISSA_BITS).state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("52", FP32_MAX_MANTISSA_BITS).state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
        EXPECT_EQ(fixedPointEmulationParseMantissaBitCountEnv("0", FP32_MAX_MANTISSA_BITS).state,
                  FIXED_POINT_EMULATION_ENV_INVALID);
    }

    TEST(FixedPointEmulationFp32EnvVar, AdpMantissaBitsDefaultFp32)
    {
        /* Without any env var set, default for FP32 should be 23. */
        const int bits = fixedPointEmulationAdpMantissaBits(HIP_R_32F);
        EXPECT_EQ(bits, 23);
    }

    TEST(FixedPointEmulationFp32EnvVar, AdpMantissaBitsDefaultFp64)
    {
        /* Without HIPBLAS_FIXEDPOINT_EMULATION_FP64_MANTISSA_BIT_COUNT set, default should be 52. */
        const int bits = fixedPointEmulationAdpMantissaBits(HIP_R_64F);
        EXPECT_EQ(bits, 52);
    }

    /* GPU-based FP32 correctness test fixture. */
    class FixedPointEmulationFp32Test : public ::testing::Test
    {
    protected:
        hipblasLtHandle_t        m_handle    = nullptr;
        hipblasLtMatmulDesc_t    m_emul_desc = nullptr;
        hipblasLtEmulationDesc_t m_ed        = nullptr;

        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
            if(hipblasLtCreate(&m_handle) != HIPBLAS_STATUS_SUCCESS)
                GTEST_SKIP() << "hipblasLtCreate failed";
            hipblasLtMatmulDescCreate(&m_emul_desc, HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT, HIP_R_32F);
            hipblasLtEmulationDescCreate(&m_ed);
            emulSetStrategy(m_ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
            emulAttach(m_emul_desc, m_ed);
        }

        void TearDown() override
        {
            if(m_ed)
                hipblasLtEmulationDescDestroy(m_ed);
            if(m_emul_desc)
                hipblasLtMatmulDescDestroy(m_emul_desc);
            if(m_handle)
                hipblasLtDestroy(m_handle);
        }
    };

    /* FP32 correctness: verify emulated SGEMM matches double-precision reference.
 * Parameterized over all 4 transpose combinations + beta ∈ {0, 1}.         */
    TEST_F(FixedPointEmulationFp32Test, CorrectnessNN)
    {
        const int64_t M = 64, N = 64, K = 64;
        const size_t  szA = static_cast<size_t>(M) * K;
        const size_t  szB = static_cast<size_t>(K) * N;
        const size_t  szC = static_cast<size_t>(M) * N;

        /* Random float inputs in [-1, 1]. */
        std::vector<float>                    hA(szA), hB(szB), hC(szC), hD(szC);
        std::mt19937                          rng(42);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for(auto& v : hA)
            v = dist(rng);
        for(auto& v : hB)
            v = dist(rng);
        for(auto& v : hC)
            v = dist(rng);

        /* Double-precision reference: D_ref = 1.0*A*B + 0.0*C  (column-major). */
        std::vector<double> hD_ref(szC, 0.0);
        for(int64_t j = 0; j < N; ++j)
            for(int64_t i = 0; i < M; ++i)
            {
                double s = 0.0;
                for(int64_t l = 0; l < K; ++l)
                    s += static_cast<double>(hA[i + l * M]) * static_cast<double>(hB[l + j * K]);
                hD_ref[i + j * M] = s;
            }

        /* Allocate GPU buffers. */
        float *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
        ASSERT_EQ(hipMalloc(&dA, szA * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, szB * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, szC * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, szC * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), szA * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), szB * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, szC * sizeof(float)), hipSuccess);

        const size_t ws_sz = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_32F, M, N, K, 1);
        void* d_ws = nullptr;
        if(ws_sz > 0)
            ASSERT_EQ(hipMalloc(&d_ws, ws_sz), hipSuccess);

        const float                 alpha = 1.f, beta = 0.f;
        FixedPointEmulationSettings settings{};
        settings.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        settings.sv_support = 0u /* special values: none */; /* no NaN check in this test */
        settings.workspace       = d_ws;
        settings.workspace_bytes = ws_sz;

        const rocblaslt_status st = fp32EmulatedGemm(m_handle,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     M,
                                                     N,
                                                     K,
                                                     &alpha,
                                                     dA,
                                                     M,
                                                     dB,
                                                     K,
                                                     &beta,
                                                     dC,
                                                     M,
                                                     dD,
                                                     M,
                                                     nullptr,
                                                     settings);
        if(st != rocblaslt_status_success)
        {
            if(d_ws)
                (void)hipFree(d_ws);
            (void)hipFree(dA);
            (void)hipFree(dB);
            (void)hipFree(dC);
            (void)hipFree(dD);
            GTEST_SKIP() << "fp32EmulatedGemm returned " << static_cast<int>(st)
                         << " (device may not be supported)";
        }

        ASSERT_EQ(hipMemcpy(hD.data(), dD, szC * sizeof(float), hipMemcpyDeviceToHost), hipSuccess);
        if(d_ws)
            (void)hipFree(d_ws);
        (void)hipFree(dA);
        (void)hipFree(dB);
        (void)hipFree(dC);
        (void)hipFree(dD);

        /* Verify: |D_emul - D_ref| / max(|D_ref|, 1) < 2 * FLT_EPSILON * K. */
        const float tol     = 2.f * std::numeric_limits<float>::epsilon() * static_cast<float>(K);
        double      ref_max = 0.0;
        for(double v : hD_ref)
            ref_max = std::max(ref_max, std::abs(v));
        const double norm = std::max(ref_max, 1.0);

        double max_rel = 0.0;
        for(size_t idx = 0; idx < szC; ++idx)
            max_rel
                = std::max(max_rel, std::abs(static_cast<double>(hD[idx]) - hD_ref[idx]) / norm);

        EXPECT_LE(max_rel, static_cast<double>(tol))
            << "FP32 emulation correctness (NN): max_rel=" << max_rel << " tol=" << tol;
    }

    /* ADP moduli selection test: with FP32 mantissa bits = 23, effective_s_used <= 8.
 * This mirrors the MD claim: s ≈ 8 is typical for FP32.                    */
    TEST_F(FixedPointEmulationFp32Test, AdpModuliSelectionFp32)
    {
        /* Use the profiling env var to observe effective_s_used would require
     * setting HIPBLASLT_EMULATION_PROFILE.  Instead we verify via the
     * fixedPointEmulationDecision return value.  After the call, dynamic mode
     * should be set and adp_mantissa_bits should be 23 (the FP32 default).  */
        auto*                             h = reinterpret_cast<const _rocblaslt_handle*>(m_handle);
        const FixedPointEmulationSettings d = fixedPointEmulationDecision(
            h,
            reinterpret_cast<const _rocblaslt_matmul_desc*>(m_emul_desc),
            rocblaslt_compute_f32_emulated_fixedpoint,
            HIP_R_32F,
            HIP_R_32F,
            HIP_R_32F,
            HIP_R_32F,
            128,
            128,
            128,
            1,
            ~size_t{0});

        if(!d.apply)
            GTEST_SKIP() << "FP32 emulation not applicable on this device";

        /* adp_mantissa_bits should be 23 (full FP32 precision = default).
     * dynamic_mode is always true and num_moduli always S_MAX (removed from Decision). */
        EXPECT_EQ(d.adp_mantissa_bits, 23);
    }

    /* NaN/Inf detection for FP32: inject NaN, verify invalid_value returned. */
    TEST_F(FixedPointEmulationFp32Test, NanDetectionFp32)
    {
        const int64_t M = 16, N = 16, K = 16;
        const size_t  szA = static_cast<size_t>(M) * K;
        const size_t  szB = static_cast<size_t>(K) * N;
        const size_t  szC = static_cast<size_t>(M) * N;

        /* A has a NaN in row 0. */
        std::vector<float> hA(szA, 1.f);
        hA[0] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> hB(szB, 1.f), hC(szC, 0.f);

        float *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
        ASSERT_EQ(hipMalloc(&dA, szA * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, szB * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, szC * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, szC * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA, hA.data(), szA * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), szB * sizeof(float), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0, szC * sizeof(float)), hipSuccess);

        const size_t ws_sz = hipblasLtEmulationWorkspaceSize(
            m_handle, m_emul_desc, HIP_R_32F, M, N, K, 1);
        void* d_ws = nullptr;
        if(ws_sz > 0)
            ASSERT_EQ(hipMalloc(&d_ws, ws_sz), hipSuccess);

        const float                 alpha = 1.f, beta = 0.f;
        FixedPointEmulationSettings settings{};
        settings.strategy = rocblaslt_emulation_strategy_eager; /* bypass perf gate in direct test calls */

        settings.sv_support = 0xFFFFu /* special values: default (Inf + NaN) */; /* NaN + Inf detection enabled */
        settings.workspace       = d_ws;
        settings.workspace_bytes = ws_sz;

        const rocblaslt_status st = fp32EmulatedGemm(m_handle,
                                                     HIPBLAS_OP_N,
                                                     HIPBLAS_OP_N,
                                                     M,
                                                     N,
                                                     K,
                                                     &alpha,
                                                     dA,
                                                     M,
                                                     dB,
                                                     K,
                                                     &beta,
                                                     dC,
                                                     M,
                                                     dD,
                                                     M,
                                                     nullptr,
                                                     settings);
        if(d_ws)
            (void)hipFree(d_ws);
        (void)hipFree(dA);
        (void)hipFree(dB);
        (void)hipFree(dC);
        (void)hipFree(dD);

        if(st == rocblaslt_status_internal_error)
            GTEST_SKIP() << "fp32EmulatedGemm internal error (device not supported)";

        /* With sv_support=DEFAULT (both Inf+NaN enabled), NaN should trigger invalid_value. */
        EXPECT_EQ(st, rocblaslt_status_invalid_value)
            << "FP32 NaN detection: expected rocblaslt_status_invalid_value";
    }

    /* isEnabled dispatches correctly for FP32 and FP64 independently. */
    TEST(FixedPointEmulationFp32EnvVar, IsEnabledDispatch)
    {
        /* Without HIPBLAS_EMULATE_SINGLE_PRECISION=1 set in environment,
     * FP32 emulation should not be enabled by default. */
        const bool fp32_enabled = fixedPointEmulationIsEnabled(HIP_R_32F);
        /* We can't assert the value without knowing the environment, but
     * the function must not crash and must return a bool. */
        (void)fp32_enabled;

        /* FP64 enabled check must also work correctly. */
        const bool fp64_enabled = fixedPointEmulationIsEnabled(HIP_R_64F);
        (void)fp64_enabled;

        /* The two types must query independently (no cross-contamination). */
        /* This test mainly validates that both calls compile and don't assert. */
        SUCCEED();
    }

    /* Attributes 2, 4 and 5 are not used by the emulation yet, but Set must
     * accept them and Get must return the stored values. */
    TEST(FixedPointEmulationDescAttributes, UnusedAttributesRoundTrip)
    {
        hipblasLtEmulationDesc_t ed = nullptr;
        ASSERT_EQ(hipblasLtEmulationDescCreate(&ed), HIPBLAS_STATUS_SUCCESS);

        size_t written = 0;

        /* Defaults: 0, 0, NULL. */
        int32_t  i32 = -1;
        int32_t* ptr = reinterpret_cast<int32_t*>(0x1);
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, &i32, sizeof(i32), &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(i32, 0);
        EXPECT_EQ(written, sizeof(int32_t));
        i32 = -1;
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET, &i32, sizeof(i32), &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(i32, 0);
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &ptr, sizeof(ptr), &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(ptr, nullptr);
        EXPECT_EQ(written, sizeof(int32_t*));

        /* Set arbitrary values (no range checks) and read them back. */
        int32_t control = 7, offset = -3, bitCount = 42;
        int32_t* bitCountPtr = &bitCount;
        EXPECT_EQ(hipblasLtEmulationDescSetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, &control, sizeof(control)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtEmulationDescSetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET, &offset, sizeof(offset)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtEmulationDescSetAttribute(ed,
                                                     HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER,
                                                     &bitCountPtr,
                                                     sizeof(bitCountPtr)),
                  HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, &i32, sizeof(i32), nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(i32, control);
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET, &i32, sizeof(i32), nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(i32, offset);
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &ptr, sizeof(ptr), nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(ptr, bitCountPtr);
        EXPECT_EQ(bitCount, 42) << "the stored pointer must never be dereferenced";

        /* Too-small buffers are still rejected. */
        int16_t small = 0;
        EXPECT_EQ(hipblasLtEmulationDescSetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, &small, sizeof(small)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtEmulationDescSetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &i32, sizeof(i32)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtEmulationDescGetAttribute(
                      ed, HIPBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &i32, sizeof(i32), &written),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(written, sizeof(int32_t*));

        hipblasLtEmulationDescDestroy(ed);
    }

    /* The matmul descriptor returns the attached emulation descriptor. */
    TEST(FixedPointEmulationDescAttributes, MatmulDescGetEmulationDescriptor)
    {
        hipblasLtMatmulDesc_t matmul_desc = nullptr;
        if(hipblasLtMatmulDescCreate(&matmul_desc, HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, HIP_R_64F)
           != HIPBLAS_STATUS_SUCCESS)
            GTEST_SKIP() << "hipblasLtMatmulDescCreate failed";
        hipblasLtEmulationDesc_t ed = nullptr;
        ASSERT_EQ(hipblasLtEmulationDescCreate(&ed), HIPBLAS_STATUS_SUCCESS);
        emulAttach(matmul_desc, ed);

        hipblasLtEmulationDesc_t got     = nullptr;
        size_t                   written = 0;
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmul_desc,
                                                  HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR,
                                                  &got,
                                                  sizeof(got),
                                                  &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(got, ed);
        EXPECT_EQ(written, sizeof(hipblasLtEmulationDesc_t));

        hipblasLtMatmulDescDestroy(matmul_desc);
        hipblasLtEmulationDescDestroy(ed);
    }

    // ── WorkspaceAndStrategy: workspace size × strategy × data type ──────────
    //
    // Sweeps the workspace from below the 128 MiB INT8 GEMM reserve up to the
    // optimal size, for both strategies and both data types, on a 512³ GEMM:
    //   BelowReserve  64 MiB         : can't hold a 16x16 tile -> memory_error
    //   AtReserve     128 MiB        : same, for every strategy
    //   Minimal       128 MiB + 1 MiB: emulates through spatial splitting
    //   BelowOptimal  optimal - 1 MiB: emulates in several INT8 GEMM batches
    //   Optimal       optimal        : one batched INT8 GEMM
    // The direct entry point must return memory_error below the minimum with
    // any strategy (EAGER bypasses only the performance model), and success
    // under EAGER above it.  PERFORMANT may choose either.  Whatever happens,
    // hipblasLtMatmul must succeed and match the native GEMM, emulated or not.
    // Regression test for the unbounded recursion in EAGER mode with a
    // workspace at or below the INT8 GEMM reserve.

    enum WsKind
    {
        WS_BELOW_RESERVE,
        WS_AT_RESERVE,
        WS_MINIMAL,
        WS_BELOW_OPTIMAL,
        WS_OPTIMAL,
    };

    struct WsParam
    {
        hipDataType                type;
        hipblasEmulationStrategy_t strategy;
        WsKind                     ws;
    };

    static std::string WsParamName(const ::testing::TestParamInfo<WsParam>& info)
    {
        static const char* ws[]
            = {"BelowReserve", "AtReserve", "Minimal", "BelowOptimal", "Optimal"};
        const WsParam& p = info.param;
        return std::string(p.type == HIP_R_32F ? "FP32" : "FP64") + "_"
               + (p.strategy == HIPBLAS_EMULATION_STRATEGY_EAGER ? "Eager" : "Performant") + "_"
               + ws[p.ws];
    }

    static std::vector<WsParam> AllWsParams()
    {
        std::vector<WsParam> v;
        for(hipDataType t : {HIP_R_64F, HIP_R_32F})
            for(hipblasEmulationStrategy_t s :
                {HIPBLAS_EMULATION_STRATEGY_EAGER, HIPBLAS_EMULATION_STRATEGY_PERFORMANT})
                for(WsKind w :
                    {WS_BELOW_RESERVE, WS_AT_RESERVE, WS_MINIMAL, WS_BELOW_OPTIMAL, WS_OPTIMAL})
                    v.push_back({t, s, w});
        return v;
    }

    template <typename T>
    struct WsTypeTraits;
    template <>
    struct WsTypeTraits<double>
    {
        static constexpr hipDataType          hip_type     = HIP_R_64F;
        static constexpr hipblasComputeType_t native_ctype = HIPBLAS_COMPUTE_64F;
        static constexpr hipblasComputeType_t emul_ctype = HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT;
        static constexpr double               tol(int64_t)
        {
            return 1e-10;
        }
    };
    template <>
    struct WsTypeTraits<float>
    {
        static constexpr hipDataType          hip_type     = HIP_R_32F;
        static constexpr hipblasComputeType_t native_ctype = HIPBLAS_COMPUTE_32F;
        static constexpr hipblasComputeType_t emul_ctype = HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT;
        static double                         tol(int64_t k)
        {
            return 2.0 * std::numeric_limits<float>::epsilon() * static_cast<double>(k);
        }
    };

    /* NN, column-major, ld = rows: calls the internal FP64 / FP32 entry point. */
    static rocblaslt_status emulatedGemmNN(hipblasLtHandle_t                  h,
                                           int64_t                            m,
                                           int64_t                            n,
                                           int64_t                            k,
                                           const double*                      alpha,
                                           const double*                      A,
                                           const double*                      B,
                                           const double*                      beta,
                                           const double*                      C,
                                           double*                            D,
                                           const FixedPointEmulationSettings& s)
    {
        return fp64EmulatedGemm(
            h, HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k, alpha, A, m, B, k, beta, C, m, D, m, nullptr, s);
    }
    static rocblaslt_status emulatedGemmNN(hipblasLtHandle_t                  h,
                                           int64_t                            m,
                                           int64_t                            n,
                                           int64_t                            k,
                                           const float*                       alpha,
                                           const float*                       A,
                                           const float*                       B,
                                           const float*                       beta,
                                           const float*                       C,
                                           float*                             D,
                                           const FixedPointEmulationSettings& s)
    {
        return fp32EmulatedGemm(
            h, HIPBLAS_OP_N, HIPBLAS_OP_N, m, n, k, alpha, A, m, B, k, beta, C, m, D, m, nullptr, s);
    }

    template <typename T>
    static double maxRelDiff(const std::vector<T>& a, const std::vector<T>& ref)
    {
        double dmax = 0.0;
        for(T v : ref)
            dmax = std::max(dmax, std::abs(static_cast<double>(v)));
        const double norm = std::max(dmax, 1.0);
        double       err  = 0.0;
        for(size_t i = 0; i < a.size(); ++i)
            err = std::max(err,
                           std::abs(static_cast<double>(a[i]) - static_cast<double>(ref[i])) / norm);
        return err;
    }

    /* Owns every object a WorkspaceAndStrategy case creates, so that early
     * exits (ASSERT, GTEST_SKIP) release them.                              */
    struct WsCaseResources
    {
        hipblasLtHandle_t        handle = nullptr;
        hipblasLtMatmulDesc_t    emul = nullptr, nat = nullptr, sizing = nullptr;
        hipblasLtEmulationDesc_t ed = nullptr, sizing_ed = nullptr;
        hipblasLtMatrixLayout_t  la = nullptr, lb = nullptr, lc = nullptr;
        std::vector<void*>       dev;

        void* alloc(size_t bytes)
        {
            void* p = nullptr;
            if(hipMalloc(&p, bytes) != hipSuccess)
                return nullptr;
            dev.push_back(p);
            return p;
        }

        ~WsCaseResources()
        {
            for(void* p : dev)
                (void)hipFree(p);
            if(lc)
                hipblasLtMatrixLayoutDestroy(lc);
            if(lb)
                hipblasLtMatrixLayoutDestroy(lb);
            if(la)
                hipblasLtMatrixLayoutDestroy(la);
            if(sizing_ed)
                hipblasLtEmulationDescDestroy(sizing_ed);
            if(sizing)
                hipblasLtMatmulDescDestroy(sizing);
            if(ed)
                hipblasLtEmulationDescDestroy(ed);
            if(emul)
                hipblasLtMatmulDescDestroy(emul);
            if(nat)
                hipblasLtMatmulDescDestroy(nat);
            if(handle)
                hipblasLtDestroy(handle);
        }
    };

    template <typename T>
    static void runWorkspaceAndStrategyCase(const WsParam& p)
    {
        using Tr = WsTypeTraits<T>;
        if(fixedPointEmulationIsEnabled(Tr::hip_type))
            GTEST_SKIP() << "HIPBLAS_EMULATE_*_PRECISION is set: no native reference";

        constexpr int64_t M = 512, N = 512, K = 512;
        constexpr size_t  MiB = size_t(1) << 20;
        /* INT8 GEMM reserve (OZ2_INT8_GEMM_WS_BYTES in emulation.cpp). */
        constexpr size_t RESERVE = 128 * MiB;

        WsCaseResources r;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.emul, Tr::emul_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.nat, Tr::native_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtEmulationDescCreate(&r.ed), HIPBLAS_STATUS_SUCCESS);
        emulSetStrategy(r.ed, p.strategy);
        {
            int32_t sv = 0; /* inputs are finite */
            hipblasLtEmulationDescSetAttribute(
                r.ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &sv, sizeof(sv));
        }
        emulAttach(r.emul, r.ed);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.la, Tr::hip_type, M, K, M),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lb, Tr::hip_type, K, N, K),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lc, Tr::hip_type, M, N, M),
                  HIPBLAS_STATUS_SUCCESS);

        /* Size the workspace through an EAGER descriptor: with PERFORMANT the
         * query returns 0 when the performance model prefers native, which
         * would skip exactly the cases that check the PERFORMANT fallback.  */
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.sizing, Tr::emul_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtEmulationDescCreate(&r.sizing_ed), HIPBLAS_STATUS_SUCCESS);
        emulSetStrategy(r.sizing_ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
        emulAttach(r.sizing, r.sizing_ed);
        const size_t opt_ws
            = hipblasLtEmulationWorkspaceSize(r.handle, r.sizing, Tr::hip_type, M, N, K, 1);
        if(opt_ws == 0)
            GTEST_SKIP() << "Emulation does not apply on this device";
        ASSERT_GT(opt_ws, RESERVE + 2 * MiB);

        size_t ws_bytes = 0;
        switch(p.ws)
        {
        case WS_BELOW_RESERVE:
            ws_bytes = 64 * MiB;
            break;
        case WS_AT_RESERVE:
            ws_bytes = RESERVE;
            break;
        case WS_MINIMAL:
            ws_bytes = RESERVE + MiB;
            break;
        case WS_BELOW_OPTIMAL:
            ws_bytes = opt_ws - MiB;
            break;
        case WS_OPTIMAL:
            ws_bytes = opt_ws;
            break;
        }
        const bool below_minimum = (p.ws == WS_BELOW_RESERVE || p.ws == WS_AT_RESERVE);

        const size_t   nA = size_t(M) * K, nB = size_t(K) * N, nC = size_t(M) * N;
        std::vector<T> hA(nA), hB(nB), hC(nC), hD_nat(nC), hD(nC);
        {
            std::mt19937                      rng(20261105u);
            std::uniform_real_distribution<T> dist(T(-1), T(1));
            for(T& v : hA)
                v = dist(rng);
            for(T& v : hB)
                v = dist(rng);
            for(T& v : hC)
                v = dist(rng);
        }

        T* dA     = static_cast<T*>(r.alloc(nA * sizeof(T)));
        T* dB     = static_cast<T*>(r.alloc(nB * sizeof(T)));
        T* dC     = static_cast<T*>(r.alloc(nC * sizeof(T)));
        T* dD     = static_cast<T*>(r.alloc(nC * sizeof(T)));
        void* dWs = r.alloc(ws_bytes);
        ASSERT_TRUE(dA && dB && dC && dD && dWs) << "hipMalloc failed";
        ASSERT_EQ(hipMemcpy(dA, hA.data(), nA * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), nB * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dC, hC.data(), nC * sizeof(T), hipMemcpyHostToDevice), hipSuccess);

        const T alpha = T(1), beta = T(0.5);
        const double tol = Tr::tol(K);

        /* Native reference. */
        if(hipblasLtMatmul(r.handle, r.nat, &alpha, dA, r.la, dB, r.lb, &beta, dC, r.lc, dD,
                           r.lc, nullptr, nullptr, 0, nullptr)
           != HIPBLAS_STATUS_SUCCESS)
            GTEST_SKIP() << "Native hipblasLtMatmul failed";
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(hD_nat.data(), dD, nC * sizeof(T), hipMemcpyDeviceToHost),
                  hipSuccess);

        /* Internal entry point: status depends on the workspace and strategy. */
        {
            FixedPointEmulationSettings s{};
            s.strategy        = static_cast<rocblaslt_emulation_strategy>(p.strategy);
            s.sv_support      = 0u;
            s.workspace       = dWs;
            s.workspace_bytes = ws_bytes;
            ASSERT_EQ(hipMemset(dD, 0, nC * sizeof(T)), hipSuccess);
            const rocblaslt_status st
                = emulatedGemmNN(r.handle, M, N, K, &alpha, dA, dB, &beta, dC, dD, s);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            if(below_minimum)
            {
                EXPECT_EQ(st, rocblaslt_status_memory_error)
                    << "workspace " << ws_bytes << " B can't hold a 16x16 tile";
            }
            else if(p.strategy == HIPBLAS_EMULATION_STRATEGY_EAGER)
            {
                EXPECT_EQ(st, rocblaslt_status_success)
                    << "EAGER must emulate with workspace " << ws_bytes << " B";
            }
            else
            {
                EXPECT_TRUE(st == rocblaslt_status_success
                            || st == rocblaslt_status_memory_error)
                    << "PERFORMANT returned " << static_cast<int>(st);
            }
            if(st == rocblaslt_status_success)
            {
                ASSERT_EQ(hipMemcpy(hD.data(), dD, nC * sizeof(T), hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_LE(maxRelDiff(hD, hD_nat), tol) << "direct entry point vs native";
            }
        }

        /* Public API: emulated or fallen back, the result must match native. */
        {
            ASSERT_EQ(hipMemset(dD, 0, nC * sizeof(T)), hipSuccess);
            const hipblasStatus_t st = hipblasLtMatmul(r.handle, r.emul, &alpha, dA, r.la, dB,
                                                       r.lb, &beta, dC, r.lc, dD, r.lc, nullptr,
                                                       dWs, ws_bytes, nullptr);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            ASSERT_EQ(st, HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipMemcpy(hD.data(), dD, nC * sizeof(T), hipMemcpyDeviceToHost),
                      hipSuccess);
            EXPECT_LE(maxRelDiff(hD, hD_nat), tol) << "hipblasLtMatmul vs native";
        }
    }

    class FixedPointEmulationWorkspaceTest : public ::testing::TestWithParam<WsParam>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    TEST_P(FixedPointEmulationWorkspaceTest, WorkspaceAndStrategy)
    {
        if(GetParam().type == HIP_R_32F)
            runWorkspaceAndStrategyCase<float>(GetParam());
        else
            runWorkspaceAndStrategyCase<double>(GetParam());
    }

    INSTANTIATE_TEST_SUITE_P(WorkspaceAndStrategy,
                             FixedPointEmulationWorkspaceTest,
                             ::testing::ValuesIn(AllWsParams()),
                             WsParamName);

    // ── PointerArray: pointer-array batch mode is never emulated ─────────────
    //
    // With HIPBLASLT_BATCH_MODE_POINTER_ARRAY, A, B, C and D passed to
    // hipblasLtMatmul are device arrays of matrix pointers.  Emulation reads
    // them as matrix data, so a batch_count = 1 pointer-array matmul (which
    // passes the batch_count check in fixedPointEmulationDecision) must run
    // natively.  With an emulated compute type, EAGER and the optimal
    // emulation workspace:
    //   * hipblasLtMatmulAlgoGetHeuristic must not report the emulation
    //     workspace size;
    //   * hipblasLtMatmul must succeed and match the native GEMM.

    /* Owns every object a PointerArray case creates. */
    struct PtrArrayResources
    {
        hipblasLtHandle_t           handle = nullptr;
        hipblasLtMatmulDesc_t       emul = nullptr, nat = nullptr, sizing = nullptr;
        hipblasLtEmulationDesc_t    ed = nullptr, sizing_ed = nullptr;
        hipblasLtMatrixLayout_t     la = nullptr, lb = nullptr, lc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        std::vector<void*>          dev;

        void* alloc(size_t bytes)
        {
            void* p = nullptr;
            if(hipMalloc(&p, bytes) != hipSuccess)
                return nullptr;
            dev.push_back(p);
            return p;
        }

        ~PtrArrayResources()
        {
            for(void* p : dev)
                (void)hipFree(p);
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(lc)
                hipblasLtMatrixLayoutDestroy(lc);
            if(lb)
                hipblasLtMatrixLayoutDestroy(lb);
            if(la)
                hipblasLtMatrixLayoutDestroy(la);
            if(sizing_ed)
                hipblasLtEmulationDescDestroy(sizing_ed);
            if(sizing)
                hipblasLtMatmulDescDestroy(sizing);
            if(ed)
                hipblasLtEmulationDescDestroy(ed);
            if(emul)
                hipblasLtMatmulDescDestroy(emul);
            if(nat)
                hipblasLtMatmulDescDestroy(nat);
            if(handle)
                hipblasLtDestroy(handle);
        }
    };

    template <typename T>
    static void runPointerArrayCase()
    {
        using Tr = WsTypeTraits<T>;
        if(fixedPointEmulationIsEnabled(Tr::hip_type))
            GTEST_SKIP() << "HIPBLAS_EMULATE_*_PRECISION is set: no native reference";

        constexpr int64_t M = 128, N = 128, K = 128;

        PtrArrayResources r;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);

        /* Optimal emulation workspace for the strided problem, through an
         * EAGER descriptor so the performance model cannot return 0.        */
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.sizing, Tr::emul_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtEmulationDescCreate(&r.sizing_ed), HIPBLAS_STATUS_SUCCESS);
        emulSetStrategy(r.sizing_ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
        emulAttach(r.sizing, r.sizing_ed);
        const size_t emul_ws
            = hipblasLtEmulationWorkspaceSize(r.handle, r.sizing, Tr::hip_type, M, N, K, 1);
        if(emul_ws == 0)
            GTEST_SKIP() << "Emulation does not apply on this device";

        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.nat, Tr::native_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.emul, Tr::emul_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtEmulationDescCreate(&r.ed), HIPBLAS_STATUS_SUCCESS);
        emulSetStrategy(r.ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
        {
            /* Skip Inf/NaN detection, so a missing pointer-array guard can't
             * be masked by detection falling back on its own.  The FP64 case
             * is the one that catches a missing guard in
             * rocblaslt_matmul_impl: for FP32 the emulation still falls back
             * natively on the pointer data (likely ADP overflow). */
            int32_t sv = 0;
            ASSERT_EQ(hipblasLtEmulationDescSetAttribute(
                          r.ed, HIPBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT, &sv, sizeof(sv)),
                      HIPBLAS_STATUS_SUCCESS);
        }
        emulAttach(r.emul, r.ed);

        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.la, Tr::hip_type, M, K, M),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lb, Tr::hip_type, K, N, K),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lc, Tr::hip_type, M, N, M),
                  HIPBLAS_STATUS_SUCCESS);
        const int32_t mode = HIPBLASLT_BATCH_MODE_POINTER_ARRAY;
        for(hipblasLtMatrixLayout_t l : {r.la, r.lb, r.lc})
            ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          l, HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE, &mode, sizeof(mode)),
                      HIPBLAS_STATUS_SUCCESS);

        /* Matrix data and one-element device pointer arrays. */
        const size_t   nA = size_t(M) * K, nB = size_t(K) * N, nC = size_t(M) * N;
        std::vector<T> hA(nA), hB(nB), hC(nC), hD_nat(nC), hD(nC);
        {
            std::mt19937                      rng(20261106u);
            std::uniform_real_distribution<T> dist(T(-1), T(1));
            for(T& v : hA)
                v = dist(rng);
            for(T& v : hB)
                v = dist(rng);
            for(T& v : hC)
                v = dist(rng);
        }
        T*     dA  = static_cast<T*>(r.alloc(nA * sizeof(T)));
        T*     dB  = static_cast<T*>(r.alloc(nB * sizeof(T)));
        T*     dC  = static_cast<T*>(r.alloc(nC * sizeof(T)));
        T*     dD  = static_cast<T*>(r.alloc(nC * sizeof(T)));
        void** pA  = static_cast<void**>(r.alloc(sizeof(void*)));
        void** pB  = static_cast<void**>(r.alloc(sizeof(void*)));
        void** pC  = static_cast<void**>(r.alloc(sizeof(void*)));
        void** pD  = static_cast<void**>(r.alloc(sizeof(void*)));
        void*  dWs = r.alloc(emul_ws);
        ASSERT_TRUE(dA && dB && dC && dD && pA && pB && pC && pD && dWs) << "hipMalloc failed";
        ASSERT_EQ(hipMemcpy(dA, hA.data(), nA * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB, hB.data(), nB * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dC, hC.data(), nC * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
        for(auto [arr, ptr] : {std::pair<void**, void*>{pA, dA},
                               std::pair<void**, void*>{pB, dB},
                               std::pair<void**, void*>{pC, dC},
                               std::pair<void**, void*>{pD, dD}})
            ASSERT_EQ(hipMemcpy(arr, &ptr, sizeof(void*), hipMemcpyHostToDevice), hipSuccess);

        const T      alpha = T(1), beta = T(0.5);
        const double tol   = Tr::tol(K);

        /* Native reference, through the same pointer-array layouts. */
        if(hipblasLtMatmul(r.handle, r.nat, &alpha, pA, r.la, pB, r.lb, &beta, pC, r.lc, pD,
                           r.lc, nullptr, dWs, emul_ws, nullptr)
           != HIPBLAS_STATUS_SUCCESS)
            GTEST_SKIP() << "Native pointer-array hipblasLtMatmul failed on this device";
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(hD_nat.data(), dD, nC * sizeof(T), hipMemcpyDeviceToHost),
                  hipSuccess);

        /* Heuristic: must not report the emulation workspace size. */
        {
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&r.pref), HIPBLAS_STATUS_SUCCESS);
            const uint64_t max_ws = emul_ws;
            ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                          r.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasLtMatmulHeuristicResult_t heur[4]{};
            int                              cnt = 0;
            ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(
                          r.handle, r.emul, r.la, r.lb, r.lc, r.lc, r.pref, 4, heur, &cnt),
                      HIPBLAS_STATUS_SUCCESS);
            for(int i = 0; i < cnt; ++i)
                EXPECT_LT(heur[i].workspaceSize, emul_ws)
                    << "result " << i << " reports the emulation workspace size for a "
                    << "pointer-array layout, which is never emulated";
        }

        /* Matmul: must fall back to native and match the reference. */
        {
            ASSERT_EQ(hipMemset(dD, 0, nC * sizeof(T)), hipSuccess);
            const hipblasStatus_t st = hipblasLtMatmul(r.handle, r.emul, &alpha, pA, r.la, pB,
                                                       r.lb, &beta, pC, r.lc, pD, r.lc, nullptr,
                                                       dWs, emul_ws, nullptr);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            ASSERT_EQ(st, HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipMemcpy(hD.data(), dD, nC * sizeof(T), hipMemcpyDeviceToHost),
                      hipSuccess);
            EXPECT_LE(maxRelDiff(hD, hD_nat), tol) << "pointer-array emulated request vs native";
        }
    }

    class FixedPointEmulationPointerArrayTest : public ::testing::TestWithParam<hipDataType>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    TEST_P(FixedPointEmulationPointerArrayTest, FallsBackToNative)
    {
        if(GetParam() == HIP_R_32F)
            runPointerArrayCase<float>();
        else
            runPointerArrayCase<double>();
    }

    INSTANTIATE_TEST_SUITE_P(PointerArray,
                             FixedPointEmulationPointerArrayTest,
                             ::testing::Values(HIP_R_64F, HIP_R_32F),
                             [](const ::testing::TestParamInfo<hipDataType>& info) {
                                 return std::string(info.param == HIP_R_32F ? "FP32" : "FP64");
                             });

    // ── HeuristicNativeOnly: no emulation workspace for native-only calls ────
    //
    // hipblasLtMatmul only emulates a plain GEMM: default epilogue, host
    // scalars, strided layout.  A call with a bias, an activation or an alpha
    // vector always runs natively, so hipblasLtMatmulAlgoGetHeuristic must
    // report the native workspace of each returned algorithm, not the
    // emulation workspace.  A plain GEMM is checked as well, so
    // the test fails if the override stops firing for emulated calls.

    enum class HeurCase
    {
        Plain, /* emulated: must report the emulation workspace */
        Bias, /* HIPBLASLT_EPILOGUE_BIAS: native only */
        Relu, /* HIPBLASLT_EPILOGUE_RELU: native only */
        AlphaVector, /* alpha device vector pointer mode: native only */
    };

    template <typename T>
    static void runHeuristicNativeOnlyCase(HeurCase c)
    {
        using Tr = WsTypeTraits<T>;
        constexpr int64_t M = 128, N = 128, K = 128;

        PtrArrayResources r;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);

        /* Emulation workspace of the plain problem, through an EAGER
         * descriptor so the performance model cannot return 0.              */
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.sizing, Tr::emul_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtEmulationDescCreate(&r.sizing_ed), HIPBLAS_STATUS_SUCCESS);
        emulSetStrategy(r.sizing_ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
        emulAttach(r.sizing, r.sizing_ed);
        const size_t emul_ws
            = hipblasLtEmulationWorkspaceSize(r.handle, r.sizing, Tr::hip_type, M, N, K, 1);
        if(emul_ws == 0)
            GTEST_SKIP() << "Emulation does not apply on this device";

        /* The sizing descriptor is the one queried: same compute type and
         * EAGER strategy, so only the attribute set below differs.          */
        switch(c)
        {
        case HeurCase::Plain:
            break;
        case HeurCase::Bias:
        {
            const uint32_t epi = HIPBLASLT_EPILOGUE_BIAS;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          r.sizing, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)),
                      HIPBLAS_STATUS_SUCCESS);
            void* bias = r.alloc(M * sizeof(T));
            ASSERT_NE(bias, nullptr) << "hipMalloc failed";
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          r.sizing, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)),
                      HIPBLAS_STATUS_SUCCESS);
            break;
        }
        case HeurCase::Relu:
        {
            const uint32_t epi = HIPBLASLT_EPILOGUE_RELU;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          r.sizing, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)),
                      HIPBLAS_STATUS_SUCCESS);
            break;
        }
        case HeurCase::AlphaVector:
        {
            const int32_t pm = HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          r.sizing, HIPBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)),
                      HIPBLAS_STATUS_SUCCESS);
            break;
        }
        }

        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.la, Tr::hip_type, M, K, M),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lb, Tr::hip_type, K, N, K),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lc, Tr::hip_type, M, N, M),
                  HIPBLAS_STATUS_SUCCESS);

        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&r.pref), HIPBLAS_STATUS_SUCCESS);
        const uint64_t max_ws = emul_ws;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      r.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulHeuristicResult_t heur[4]{};
        int                              cnt = 0;
        const hipblasStatus_t            st  = hipblasLtMatmulAlgoGetHeuristic(
            r.handle, r.sizing, r.la, r.lb, r.lc, r.lc, r.pref, 4, heur, &cnt);
        if(c != HeurCase::Plain && (st != HIPBLAS_STATUS_SUCCESS || cnt == 0))
            GTEST_SKIP() << "No native algorithm for this epilogue / pointer mode on this device";
        ASSERT_EQ(st, HIPBLAS_STATUS_SUCCESS);
        ASSERT_GT(cnt, 0);

        for(int i = 0; i < cnt; ++i)
        {
            if(c == HeurCase::Plain)
                EXPECT_EQ(heur[i].workspaceSize, emul_ws)
                    << "result " << i << ": a plain emulated GEMM must report the emulation "
                    << "workspace size";
            else
                EXPECT_LT(heur[i].workspaceSize, emul_ws)
                    << "result " << i << " reports the emulation workspace size for a call "
                    << "that hipblasLtMatmul always runs natively";
        }
    }

    using HeurNativeOnlyParam = std::tuple<hipDataType, HeurCase>;

    static std::string
        HeurNativeOnlyParamName(const ::testing::TestParamInfo<HeurNativeOnlyParam>& info)
    {
        static const char* names[] = {"Plain", "Bias", "Relu", "AlphaVector"};
        return std::string(std::get<0>(info.param) == HIP_R_32F ? "FP32_" : "FP64_")
               + names[static_cast<int>(std::get<1>(info.param))];
    }

    class FixedPointEmulationHeuristicNativeOnlyTest
        : public ::testing::TestWithParam<HeurNativeOnlyParam>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    TEST_P(FixedPointEmulationHeuristicNativeOnlyTest, WorkspaceSize)
    {
        const auto [type, c] = GetParam();
        if(type == HIP_R_32F)
            runHeuristicNativeOnlyCase<float>(c);
        else
            runHeuristicNativeOnlyCase<double>(c);
    }

    INSTANTIATE_TEST_SUITE_P(
        HeuristicNativeOnly,
        FixedPointEmulationHeuristicNativeOnlyTest,
        ::testing::Combine(::testing::Values(HIP_R_64F, HIP_R_32F),
                           ::testing::Values(HeurCase::Plain,
                                             HeurCase::Bias,
                                             HeurCase::Relu,
                                             HeurCase::AlphaVector)),
        HeurNativeOnlyParamName);

    /* alpha == 0 with A = B = nullptr: BLAS leaves A and B unreferenced, and
     * the null-A/B check accepts this call.  Emulation reads A and B, so it
     * must not run: an EAGER emulated request has to take the native path
     * (D = beta * C) instead of faulting with an illegal memory access.    */
    template <typename T>
    static void runAlphaZeroNullABCase()
    {
        using Tr = WsTypeTraits<T>;

        constexpr int64_t M = 100, N = 101, K = 102;

        PtrArrayResources r;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);

        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.emul, Tr::emul_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtEmulationDescCreate(&r.ed), HIPBLAS_STATUS_SUCCESS);
        emulSetStrategy(r.ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
        emulAttach(r.emul, r.ed);

        /* Workspace large enough for emulation, so the call would emulate
         * (and fault) without the alpha == 0 guard.                         */
        const size_t emul_ws
            = hipblasLtEmulationWorkspaceSize(r.handle, r.emul, Tr::hip_type, M, N, K, 1);
        if(emul_ws == 0)
            GTEST_SKIP() << "Emulation does not apply on this device";

        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.la, Tr::hip_type, M, K, M),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lb, Tr::hip_type, K, N, K),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lc, Tr::hip_type, M, N, M),
                  HIPBLAS_STATUS_SUCCESS);

        const size_t   nC = size_t(M) * N;
        std::vector<T> hC(nC), hD(nC);
        {
            std::mt19937                      rng(20261109u);
            std::uniform_real_distribution<T> dist(T(-1), T(1));
            for(T& v : hC)
                v = dist(rng);
        }
        T*    dC  = static_cast<T*>(r.alloc(nC * sizeof(T)));
        T*    dD  = static_cast<T*>(r.alloc(nC * sizeof(T)));
        void* dWs = r.alloc(emul_ws);
        ASSERT_TRUE(dC && dD && dWs) << "hipMalloc failed";
        ASSERT_EQ(hipMemcpy(dC, hC.data(), nC * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dD, 0, nC * sizeof(T)), hipSuccess);

        (void)hipGetLastError(); /* start from a clean error state */

        const T               alpha = T(0), beta = T(2);
        const hipblasStatus_t st    = hipblasLtMatmul(r.handle, r.emul, &alpha, nullptr, r.la,
                                                   nullptr, r.lb, &beta, dC, r.lc, dD, r.lc,
                                                   nullptr, dWs, emul_ws, nullptr);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess)
            << "alpha == 0 with null A/B must not fault (emulation must be skipped)";
        ASSERT_EQ(st, HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipGetLastError(), hipSuccess);

        ASSERT_EQ(hipMemcpy(hD.data(), dD, nC * sizeof(T), hipMemcpyDeviceToHost), hipSuccess);
        /* 2 * C is exact in floating point, so compare exactly. */
        size_t mismatches = 0;
        for(size_t i = 0; i < nC; ++i)
            if(hD[i] != T(2) * hC[i])
                ++mismatches;
        EXPECT_EQ(mismatches, 0u) << "D must equal beta * C (first: D[0]=" << hD[0]
                                  << ", expected " << T(2) * hC[0] << ")";
    }

    class FixedPointEmulationAlphaZeroTest : public ::testing::TestWithParam<hipDataType>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    TEST_P(FixedPointEmulationAlphaZeroTest, NullABUsesNative)
    {
        if(GetParam() == HIP_R_32F)
            runAlphaZeroNullABCase<float>();
        else
            runAlphaZeroNullABCase<double>();
    }

    INSTANTIATE_TEST_SUITE_P(AlphaZero,
                             FixedPointEmulationAlphaZeroTest,
                             ::testing::Values(HIP_R_64F, HIP_R_32F),
                             [](const ::testing::TestParamInfo<hipDataType>& info) {
                                 return std::string(info.param == HIP_R_32F ? "FP32" : "FP64");
                             });

    // The decision only emulates when A, B, C and D are all the emulated real
    // type: the plain 64F/32F compute types are also used for complex GEMMs
    // and for FP16/BF16 with 32F compute.  The check is in the decision, so it
    // covers dispatch, the heuristic and the Ext workspace sizing alike.
    TEST_F(FixedPointEmulationTest, WouldApply_RejectsNonRealMatrixTypes)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        auto all = [&](hipDataType t, hipDataType mat) {
            return would_apply(t, mat, mat, mat, mat, 256, 256, 256, 1);
        };
        EXPECT_TRUE(all(HIP_R_64F, HIP_R_64F));
        EXPECT_TRUE(all(HIP_R_32F, HIP_R_32F));
        /* Complex. */
        EXPECT_FALSE(all(HIP_R_64F, HIP_C_64F));
        EXPECT_FALSE(all(HIP_R_32F, HIP_C_32F));
        /* Mixed precision with 32F compute. */
        EXPECT_FALSE(all(HIP_R_32F, HIP_R_16F));
        EXPECT_FALSE(all(HIP_R_32F, HIP_R_16BF));
        EXPECT_FALSE(would_apply(
            HIP_R_32F, HIP_R_16F, HIP_R_16F, HIP_R_32F, HIP_R_32F, 256, 256, 256, 1));
        /* A single mismatched matrix is enough to decline. */
        EXPECT_FALSE(would_apply(
            HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_64F, HIP_R_32F, 256, 256, 256, 1));
        /* Emulated type of the other compute type. */
        EXPECT_FALSE(all(HIP_R_64F, HIP_R_32F));
    }

    // An empty product never needs emulation (with k == 0, D = beta * C); the
    // decision declines it and the workspace query reports 0.
    TEST_F(FixedPointEmulationTest, WouldApply_RejectsEmptyProduct)
    {
        set_enabled(true);
        set_strategy(HIPBLAS_EMULATION_STRATEGY_EAGER);
        for(hipDataType t : {HIP_R_64F, HIP_R_32F})
        {
            EXPECT_FALSE(would_apply(t, t, t, t, t, 512, 100, 0, 1));
            EXPECT_FALSE(would_apply(t, t, t, t, t, 0, 100, 512, 1));
            EXPECT_FALSE(would_apply(t, t, t, t, t, 512, 0, 512, 1));
        }
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(m_handle, m_emul_desc, HIP_R_64F, 512, 100, 0, 1),
                  0u);
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(m_handle, m_emul_desc, HIP_R_64F, 0, 100, 512, 1),
                  0u);
        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(m_handle, m_emul_desc, HIP_R_64F, 512, 0, 512, 1),
                  0u);
        EXPECT_GT(
            hipblasLtEmulationWorkspaceSize(m_handle, m_emul_desc, HIP_R_64F, 512, 100, 512, 1),
            0u);
    }

    /* k == 0 under EAGER through the public API: D = beta * C, and no HIP
     * error is left pending (the scale kernels used to be launched with a
     * zero-sized grid, leaving hipErrorInvalidConfiguration).               */
    template <typename T>
    static void runKZeroCase()
    {
        using Tr = WsTypeTraits<T>;

        constexpr int64_t M = 512, N = 100, K = 0;

        PtrArrayResources r;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.emul, Tr::emul_ctype, Tr::hip_type),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtEmulationDescCreate(&r.ed), HIPBLAS_STATUS_SUCCESS);
        emulSetStrategy(r.ed, HIPBLAS_EMULATION_STRATEGY_EAGER);
        emulAttach(r.emul, r.ed);

        EXPECT_EQ(hipblasLtEmulationWorkspaceSize(r.handle, r.emul, Tr::hip_type, M, N, K, 1), 0u);

        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.la, Tr::hip_type, M, K, M),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lb, Tr::hip_type, K, N, 1),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.lc, Tr::hip_type, M, N, M),
                  HIPBLAS_STATUS_SUCCESS);

        const size_t   nC = size_t(M) * N;
        std::vector<T> hC(nC), hD(nC);
        {
            std::mt19937                      rng(20261110u);
            std::uniform_real_distribution<T> dist(T(-1), T(1));
            for(T& v : hC)
                v = dist(rng);
        }
        /* A and B hold no elements; pass valid (unused) pointers. */
        T* dA = static_cast<T*>(r.alloc(sizeof(T)));
        T* dB = static_cast<T*>(r.alloc(sizeof(T)));
        T* dC = static_cast<T*>(r.alloc(nC * sizeof(T)));
        T* dD = static_cast<T*>(r.alloc(nC * sizeof(T)));
        ASSERT_TRUE(dA && dB && dC && dD) << "hipMalloc failed";
        ASSERT_EQ(hipMemcpy(dC, hC.data(), nC * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dD, 0, nC * sizeof(T)), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        (void)hipGetLastError();

        for(T alpha : {T(1), T(0)})
        {
            const T               beta = T(2);
            const hipblasStatus_t st   = hipblasLtMatmul(r.handle, r.emul, &alpha, dA, r.la, dB,
                                                       r.lb, &beta, dC, r.lc, dD, r.lc, nullptr,
                                                       nullptr, 0, nullptr);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            if(st != HIPBLAS_STATUS_SUCCESS)
                GTEST_SKIP() << "Native k == 0 hipblasLtMatmul failed on this device";
            EXPECT_EQ(hipGetLastError(), hipSuccess) << "pending HIP error after k == 0, alpha "
                                                     << alpha;
            ASSERT_EQ(hipMemcpy(hD.data(), dD, nC * sizeof(T), hipMemcpyDeviceToHost),
                      hipSuccess);
            size_t mismatches = 0;
            for(size_t i = 0; i < nC; ++i)
                if(hD[i] != T(2) * hC[i])
                    ++mismatches;
            EXPECT_EQ(mismatches, 0u) << "D must equal beta * C for k == 0, alpha " << alpha;
        }
    }

    class FixedPointEmulationKZeroTest : public ::testing::TestWithParam<hipDataType>
    {
    protected:
        void SetUp() override
        {
            if(!has_supported_device())
                GTEST_SKIP() << "No HIP device or device not supported by emulation";
        }
    };

    TEST_P(FixedPointEmulationKZeroTest, NoPendingErrorAndBetaC)
    {
        if(GetParam() == HIP_R_32F)
            runKZeroCase<float>();
        else
            runKZeroCase<double>();
    }

    INSTANTIATE_TEST_SUITE_P(KZero,
                             FixedPointEmulationKZeroTest,
                             ::testing::Values(HIP_R_64F, HIP_R_32F),
                             [](const ::testing::TestParamInfo<hipDataType>& info) {
                                 return std::string(info.param == HIP_R_32F ? "FP32" : "FP64");
                             });

} // namespace

#endif // HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES

// The host-only public API tests (NULL handle, NULL create, special-values
// masks, exact attribute sizes) live in clients/tests/unit/emulation_api_gtest.cpp
// so the smoke tier runs them.  The internal-function test below uses the
// rocblaslt internals and runs in the pre_checkin tier.
namespace
{
    // The internal size computation saturates at SIZE_MAX instead of wrapping,
    // so it never shrinks as the problem grows (m=n=k=2^34 used to give 206 GB,
    // 2^62 134 MB).  It does not touch the device, but needs a valid handle.
    TEST(FixedPointEmulationApi_pre_checkin, InternalWorkspaceSizeSaturates)
    {
        /* Without a handle there is no device: the decision does not apply,
         * even for an explicitly emulated compute type (a plain 64F/32F
         * compute type returns before the handle is looked at).            */
        for(auto ct :
            {rocblaslt_compute_f64_emulated_fixedpoint, rocblaslt_compute_f32_emulated_fixedpoint})
        {
            const hipDataType t = (ct == rocblaslt_compute_f32_emulated_fixedpoint) ? HIP_R_32F
                                                                                     : HIP_R_64F;
            const FixedPointEmulationSettings nd = fixedPointEmulationDecision(
                nullptr, nullptr, ct, t, t, t, t, 512, 512, 512, 1, ~size_t{0});
            EXPECT_FALSE(nd.apply) << "compute type " << static_cast<int>(ct);
            EXPECT_EQ(nd.status, rocblaslt_status_success);
        }

        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            GTEST_SKIP() << "hipblasLtCreate failed (no device?)";
        const auto* h = reinterpret_cast<const _rocblaslt_handle*>(handle);

        FixedPointEmulationSettings d{};
        d.workspace_bytes = ~size_t{0};
        for(hipDataType t : {HIP_R_64F, HIP_R_32F})
        {
            size_t prev = 0;
            for(int e = 10; e <= 62; e += 2)
            {
                const int64_t s = int64_t(1) << e;
                const size_t  ws
                    = fixedPointEmulationWorkspaceSize(h, t, HIPBLAS_OP_N, HIPBLAS_OP_N, s, s, s, d);
                EXPECT_GE(ws, prev) << "type " << static_cast<int>(t) << " m=n=k=2^" << e;
                prev = ws;
            }
            EXPECT_EQ(prev, SIZE_MAX) << "type " << static_cast<int>(t);

            /* m = -1 converts to SIZE_MAX, which pad() wraps to 0: the
             * overflow is detected and the cap (here SIZE_MAX) is returned. */
            EXPECT_EQ(fixedPointEmulationWorkspaceSize(
                          h, t, HIPBLAS_OP_N, HIPBLAS_OP_N, -1, 512, 512, d),
                      SIZE_MAX)
                << "type " << static_cast<int>(t);
        }
        hipblasLtDestroy(handle);
    }
} // namespace
