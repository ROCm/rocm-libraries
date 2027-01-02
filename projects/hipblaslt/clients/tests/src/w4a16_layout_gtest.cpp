// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/// W4A16: int4 encoding validation, the 8-row zero-point packing of the test
/// data, kernel selection by scale mode, B scale and lda, and the K the kernels serve.

#include "hipblaslt/hostnumerics/Types.hpp"
#include "w4a16_datagen.hpp"

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <stdexcept>
#include <string>
#include <vector>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <utility>

namespace
{
    namespace hn = hipblaslt::hostnumerics;

    hn::Tensor dequantizeWeights(std::span<const std::byte> packed,
                                 std::span<const std::byte> scalesAndZeros,
                                 hipDataType                dtype,
                                 int32_t                    encoding,
                                 size_t                     m,
                                 size_t                     k,
                                 size_t                     lda,
                                 size_t                     groupSize,
                                 bool                       zeroPoint)
    {
        const size_t groups  = (k + groupSize - 1) / groupSize;
        const auto   weights = hn::Tensor::copyEncodedBackingStorage(
            w4a16::weightType(encoding),
            hn::Layout({k, m}, {1, static_cast<ptrdiff_t>(lda)}, 0),
            packed);
        const auto scales = hn::Tensor::copyEncodedBackingStorage(
            hn::scalarType(dtype),
            hn::Layout::contiguousFirstDimensionFastest({groups, m}),
            scalesAndZeros);
        return w4a16::dequantize(weights, scales, groupSize, zeroPoint);
    }
}

TEST(w4a16_encoding, cpp_api_accepts_only_supported_encodings)
{
    hipblaslt_ext::GemmProblemType problem;
    for(auto encoding : {HIPBLASLT_INT4_ENCODING_SIGNED_EXT,
                         HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT})
    {
        problem.setInt4EncodingA(encoding);
        EXPECT_EQ(problem.getInt4EncodingA(), encoding);
    }
    for(int value : {-1, 2, 3, 99})
    {
        EXPECT_THROW(problem.setInt4EncodingA(static_cast<hipblasLtInt4Encoding_t>(value)),
                     std::invalid_argument);
        EXPECT_EQ(problem.getInt4EncodingA(), HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT);
    }
}

TEST(w4a16_layout, eight_row_words_match_dequantized_reference)
{
    const auto check = [](size_t      m,
                          size_t      k,
                          size_t      lda,
                          int         groupSize,
                          hipDataType dtype,
                          int32_t     encoding,
                          bool        zeroPoint) {
        SCOPED_TRACE(::testing::Message()
                     << "m=" << m << " k=" << k << " lda=" << lda << " group=" << groupSize
                     << " dtype=" << dtype << " encoding=" << encoding
                     << " zeroPoint=" << zeroPoint);
        const size_t          groups     = (k + groupSize - 1) / groupSize;
        const size_t          scaleBytes = m * groups * 2;
        const size_t          offset     = (scaleBytes + 255) & ~size_t(255);
        const size_t          bytes = zeroPoint ? offset + ((m + 7) / 8) * groups * 4 : scaleBytes;
        std::vector<uint8_t>  packed((m * lda + 1) / 2, 0);
        std::vector<uint32_t> allocation((bytes + 3) / 4 + 1, 0);
        allocation.back() = 0xdeadbeef;
        generateW4A16Input(
            packed.data(), allocation.data(), dtype, m, k, lda, groupSize, zeroPoint);
        EXPECT_EQ(allocation.back(), 0xdeadbeef);

        const auto combined  = std::as_bytes(std::span(allocation)).first(bytes);
        const auto reference = dequantizeWeights(std::as_bytes(std::span(packed)),
                                                 combined,
                                                 dtype,
                                                 encoding,
                                                 m,
                                                 k,
                                                 lda,
                                                 groupSize,
                                                 zeroPoint);
        ASSERT_EQ(reference.type(), hn::scalarType(dtype));
        ASSERT_EQ(reference.layout(), hn::Layout::contiguousFirstDimensionFastest({k, m}));

        const bool signedWeights = encoding == HIPBLASLT_INT4_ENCODING_SIGNED_EXT;
        const auto decode
            = [signedWeights](int raw) { return signedWeights ? (raw ^ 8) - 8 : raw; };
        for(size_t row = 0; row < m; ++row)
            for(size_t col = 0; col < k; ++col)
            {
                const size_t group   = col / groupSize;
                const size_t element = row * lda + col;
                const int    q       = decode((packed[element / 2] >> (4 * (element % 2))) & 15);
                int          z       = signedWeights ? 0 : 8;
                if(zeroPoint)
                {
                    uint32_t word;
                    std::memcpy(&word,
                                combined.data() + offset + 4 * ((row / 8) * groups + group),
                                sizeof(word));
                    z = decode((word >> (4 * (row % 8))) & 15);
                }
                const float scale = w4a16::loadAs(combined.data(), row * groups + group, dtype);
                const float value = (q - z) * scale;
                const float expected
                    = dtype == HIP_R_16F ? float(hipblasLtHalf(value)) : float(hip_bfloat16(value));
                ASSERT_EQ(reference.loadAs<float>({col, row}, hn::castConversion), expected)
                    << "row=" << row << " col=" << col;
            }
    };

    // The padded layout starts alternate rows on the high nibble and leaves one value
    // in the last scale group. The nine-row case crosses the eight-row zero-point word.
    for(size_t m : {7, 8, 9})
        for(auto [k, lda] : {std::pair{384, 384}, std::pair{513, 521}})
            for(int groupSize : {32, 64, 128})
                for(auto dtype : {HIP_R_16F, HIP_R_16BF})
                    for(auto encoding : {HIPBLASLT_INT4_ENCODING_SIGNED_EXT,
                                         HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT})
                        for(bool zeroPoint : {false, true})
                            check(m, k, lda, groupSize, dtype, encoding, zeroPoint);
}

namespace
{
    // group: 0, 1, 2 for G32, G64, G128. The modes run [zero-point][group].
    hipblasLtMatmulMatrixScale_t w4a16Mode(hipDataType dtype, int group, bool zp)
    {
        const int base = dtype == HIP_R_16BF ? HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT
                                             : HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16F_EXT;
        return static_cast<hipblasLtMatmulMatrixScale_t>(base + group + (zp ? 3 : 0));
    }

    class w4a16_b_scale : public ::testing::Test
    {
    protected:
        static constexpr int64_t m = 128, k = 256, n = 16;
        static constexpr float alpha = 1, beta = 0;
        hipblasLtHandle_t handle = nullptr;
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
        void* storage = nullptr;

        void SetUp() override
        {
            int device;
            hipDeviceProp_t properties;
            ASSERT_EQ(hipGetDevice(&device), hipSuccess);
            ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);
            const std::string arch(properties.gcnArchName);
            if(arch.find("gfx1150") != 0 && arch.find("gfx1151") != 0)
                GTEST_SKIP() << "W4A16 custom kernels require gfx1150 or gfx1151";
            ASSERT_EQ(hipMalloc(&storage, m * k * sizeof(float)), hipSuccess);
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            const size_t workspace = 32 * 1024 * 1024;
            ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace)),
                HIPBLAS_STATUS_SUCCESS);
        }

        void release()
        {
            if(desc) hipblasLtMatmulDescDestroy(desc);
            for(auto* layout : {&a, &b, &c, &d})
                if(*layout) hipblasLtMatrixLayoutDestroy(*layout);
            desc = nullptr;
            a = b = c = d = nullptr;
        }

        void TearDown() override
        {
            release();
            if(pref) hipblasLtMatmulPreferenceDestroy(pref);
            if(handle) hipblasLtDestroy(handle);
            if(storage) EXPECT_EQ(hipFree(storage), hipSuccess);
        }

        // C API problem with a scalar B scale mode.
        void configure(hipDataType dtype, hipblasLtInt4Encoding_t encoding,
                       hipblasLtMatmulMatrixScale_t mode, int64_t cols, int64_t lda = k)
        {
            release();
            ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&a, HIP_R_4I, k, m, lda), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&b, dtype, k, cols, k), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&c, dtype, m, cols, m), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&d, dtype, m, cols, m), HIPBLAS_STATUS_SUCCESS);
            const hipblasOperation_t trans = HIPBLAS_OP_T;
            const auto scalar = HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT, &encoding, sizeof(encoding)),
                HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &scalar, sizeof(scalar)), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &storage, sizeof(storage)), HIPBLAS_STATUS_SUCCESS);
        }

        int heuristicCount(void* scaleB = nullptr)
        {
            EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scaleB, sizeof(scaleB)), HIPBLAS_STATUS_SUCCESS);
            hipblasLtMatmulHeuristicResult_t result;
            int count = -1;
            EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, d, pref, 1, &result, &count),
                      HIPBLAS_STATUS_SUCCESS);
            return count;
        }

        // The same problem through the ext API.
        struct Ext
        {
            hipblaslt_ext::Gemm gemm;
            hipblaslt_ext::GemmProblemType problem;
            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs inputs;
            hipblaslt_ext::GemmPreference preference;

            Ext(hipblasLtHandle_t handle, hipDataType dtype, hipblasLtInt4Encoding_t encoding,
                hipblasLtMatmulMatrixScale_t mode, void* storage)
                : gemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                       HIP_R_4I, dtype, dtype, dtype, HIPBLAS_COMPUTE_32F)
            {
                problem.setOpA(HIPBLAS_OP_T);
                problem.setOpB(HIPBLAS_OP_N);
                problem.setTypeA(HIP_R_4I);
                problem.setTypeB(dtype);
                problem.setTypeC(dtype);
                problem.setTypeD(dtype);
                problem.setTypeCompute(HIPBLAS_COMPUTE_32F);
                problem.setInt4EncodingA(encoding);
                epilogue.setScalingAType(mode);
                epilogue.setScalingBType(HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
                inputs.setA(storage);
                inputs.setB(storage);
                inputs.setC(storage);
                inputs.setD(storage);
                inputs.setAlpha(&alpha);
                inputs.setBeta(&beta);
                inputs.setScaleA(storage);
                preference.setMaxWorkspaceBytes(32 * 1024 * 1024);
            }

            hipblasStatus_t setProblem(int64_t lda = k)
            {
                return gemm.setProblem(m, n, k, 1, lda, k, m, m, 0, 0, 0, 0, epilogue, inputs, problem);
            }

            size_t count()
            {
                std::vector<hipblasLtMatmulHeuristicResult_t> results;
                EXPECT_EQ(gemm.algoGetHeuristic(1, preference, results), HIPBLAS_STATUS_SUCCESS);
                return results.size();
            }
        };
    };
}

TEST_F(w4a16_b_scale, every_mode_has_a_kernel_without_b_scale)
{
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
        for(auto encoding : {HIPBLASLT_INT4_ENCODING_SIGNED_EXT,
                             HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT})
            for(bool zp : {false, true})
                for(int group = 0; group < 3; ++group)
                    for(int64_t cols : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(5), n})
                    {
                        SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " encoding="
                                     << encoding << " zp=" << zp << " group=" << group
                                     << " n=" << cols);
                        ASSERT_NO_FATAL_FAILURE(
                            configure(dtype, encoding, w4a16Mode(dtype, group, zp), cols));
                        EXPECT_EQ(heuristicCount(), 1);
                    }
}

TEST_F(w4a16_b_scale, scalar_b_has_no_matching_kernel)
{
    // No launch: selection must depend on pointer presence, not the scale value.
    const auto dtype = HIP_R_16F;
    const auto encoding = HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT;
    const auto mode = w4a16Mode(dtype, 2, true);
    ASSERT_NO_FATAL_FAILURE(configure(dtype, encoding, mode, n));
    EXPECT_EQ(heuristicCount(storage), 0);
    EXPECT_EQ(heuristicCount(), 1);

    Ext ext(handle, dtype, encoding, mode, storage);
    for(void* scaleB : {storage, static_cast<void*>(nullptr)})
    {
        ext.inputs.setScaleB(scaleB);
        ASSERT_EQ(ext.setProblem(), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(ext.count(), scaleB ? 0u : 1u);
    }

    // The same Gemm still serves a plain fp16 problem afterwards.
    ext.problem.setTypeA(dtype);
    ext.epilogue.setScalingAType(HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
    ext.inputs.setScaleA(nullptr);
    ASSERT_EQ(ext.setProblem(), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(ext.count(), 1u);
}

TEST_F(w4a16_b_scale, lda_must_cover_k_in_whole_dwords)
{
    // Kernels step A rows by lda >> 3 dwords.
    const auto encoding = HIPBLASLT_INT4_ENCODING_SIGNED_EXT;
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
    {
        const auto mode = w4a16Mode(dtype, 0, false);
        Ext ext(handle, dtype, encoding, mode, storage);
        for(int64_t lda : {k, k + 8, k - 8, k + 4})
        {
            const bool valid = lda >= k && lda % 8 == 0;
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " lda=" << lda);
            ASSERT_NO_FATAL_FAILURE(configure(dtype, encoding, mode, n, lda));
            if(valid)
                EXPECT_EQ(heuristicCount(), 1);
            else // Rejected during argument validation, before any algo or launch.
                EXPECT_EQ(hipblasLtMatmul(handle, desc, &alpha, storage, a, storage, b, &beta,
                                          storage, c, storage, d, nullptr, nullptr, 0, nullptr),
                          HIPBLAS_STATUS_INVALID_VALUE);

            ASSERT_EQ(ext.setProblem(lda),
                      valid ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE);
            if(valid)
                EXPECT_EQ(ext.count(), 1u);
        }
    }
}

namespace
{
    // One W4A16 problem through the C API, with its own data: how many kernels the heuristic
    // returns, what hipblasLtMatmul returns and, when it ran, the error of D against a CPU
    // reference (relative, 2-norm).
    struct W4A16Run
    {
        int             kernels = -1;
        hipblasStatus_t status  = HIPBLAS_STATUS_UNKNOWN;
        double          error   = -1;
    };

    W4A16Run runW4A16(hipblasLtHandle_t handle, hipblasLtMatmulPreference_t pref,
                      hipDataType dtype, int group, bool zp, int64_t rows, int64_t cols,
                      int64_t depth, int batch = 1)
    {
        const int     groupSize = 32 << group;
        const int64_t groups    = (depth + groupSize - 1) / groupSize;
        const auto    encoding  = HIPBLASLT_INT4_ENCODING_SIGNED_EXT;
        const auto    mode      = w4a16Mode(dtype, group, zp);
        const float   alpha = 1, beta = 0;
        const size_t  workspaceBytes = 32 * 1024 * 1024;

        // The weights and the scales are those of one problem; a batch reuses them.
        const size_t         weightBytes = (static_cast<size_t>(depth) * rows + 1) / 2;
        const size_t         scaleBytes  = w4a16::scaleBytes(rows, groups, zp);
        std::vector<uint8_t> hostA(weightBytes * batch + 64, 0);
        std::vector<uint8_t> hostScale(scaleBytes + 64, 0);
        generateW4A16Input(
            hostA.data(), hostScale.data(), dtype, rows, depth, depth, groupSize, zp);
        std::vector<uint8_t> hostB(static_cast<size_t>(2) * depth * cols * batch);
        std::vector<uint8_t> hostD(static_cast<size_t>(2) * rows * cols * batch, 0);
        std::vector<float>   b(static_cast<size_t>(depth) * cols);
        std::mt19937                          rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for(size_t i = 0; i < b.size(); ++i)
        {
            w4a16::storeAs(hostB.data(), i, dist(rng), dtype);
            b[i] = w4a16::loadAs(hostB.data(), i, dtype);
        }

        W4A16Run run;
        void *devA = nullptr, *devB = nullptr, *devD = nullptr, *devScale = nullptr,
             *workspace = nullptr;
        hipblasLtMatmulDesc_t   desc = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, bLayout = nullptr, c = nullptr, d = nullptr;
        const auto upload = [](void** device, const std::vector<uint8_t>& host) {
            return hipMalloc(device, host.size()) == hipSuccess
                   && hipMemcpy(*device, host.data(), host.size(), hipMemcpyHostToDevice)
                          == hipSuccess;
        };
        bool ok = upload(&devA, hostA) && upload(&devB, hostB) && upload(&devD, hostD)
                  && upload(&devScale, hostScale)
                  && hipMalloc(&workspace, workspaceBytes) == hipSuccess;
        ok = ok && hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)
                       == HIPBLAS_STATUS_SUCCESS;
        ok = ok && hipblasLtMatrixLayoutCreate(&a, HIP_R_4I, depth, rows, depth)
                       == HIPBLAS_STATUS_SUCCESS;
        ok = ok && hipblasLtMatrixLayoutCreate(&bLayout, dtype, depth, cols, depth)
                       == HIPBLAS_STATUS_SUCCESS;
        ok = ok && hipblasLtMatrixLayoutCreate(&c, dtype, rows, cols, rows) == HIPBLAS_STATUS_SUCCESS;
        ok = ok && hipblasLtMatrixLayoutCreate(&d, dtype, rows, cols, rows) == HIPBLAS_STATUS_SUCCESS;
        if(ok && batch > 1)
        {
            const int32_t count = batch;
            const int64_t strideA = depth * rows, strideB = depth * cols, strideC = rows * cols;
            for(auto [layout, stride] : {std::pair{a, strideA}, std::pair{bLayout, strideB},
                                         std::pair{c, strideC}, std::pair{d, strideC}})
            {
                ok = ok && hipblasLtMatrixLayoutSetAttribute(
                               layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count))
                               == HIPBLAS_STATUS_SUCCESS;
                ok = ok && hipblasLtMatrixLayoutSetAttribute(
                               layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                               sizeof(stride))
                               == HIPBLAS_STATUS_SUCCESS;
            }
        }
        if(ok)
        {
            const hipblasOperation_t trans = HIPBLAS_OP_T;
            ok = hipblasLtMatmulDescSetAttribute(
                     desc, HIPBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans))
                     == HIPBLAS_STATUS_SUCCESS
                 && hipblasLtMatmulDescSetAttribute(
                        desc, HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT, &encoding, sizeof(encoding))
                        == HIPBLAS_STATUS_SUCCESS
                 && hipblasLtMatmulDescSetAttribute(
                        desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode))
                        == HIPBLAS_STATUS_SUCCESS
                 && hipblasLtMatmulDescSetAttribute(
                        desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &devScale, sizeof(devScale))
                        == HIPBLAS_STATUS_SUCCESS;
        }
        if(ok)
        {
            hipblasLtMatmulHeuristicResult_t result;
            hipblasLtMatmulAlgoGetHeuristic(
                handle, desc, a, bLayout, c, d, pref, 1, &result, &run.kernels);
            run.status = hipblasLtMatmul(handle, desc, &alpha, devA, a, devB, bLayout, &beta, devD,
                                         c, devD, d, nullptr, workspace, workspaceBytes, nullptr);
            if(run.status == HIPBLAS_STATUS_SUCCESS && batch == 1
               && hipDeviceSynchronize() == hipSuccess
               && hipMemcpy(hostD.data(), devD, hostD.size(), hipMemcpyDeviceToHost) == hipSuccess)
            {
                const auto weights
                    = dequantizeWeights(std::as_bytes(std::span(hostA)).first(weightBytes),
                                        std::as_bytes(std::span(hostScale)).first(scaleBytes),
                                        dtype,
                                        encoding,
                                        rows,
                                        depth,
                                        depth,
                                        groupSize,
                                        zp);
                const auto         storage = weights.rawEncodedBackingStorage();
                std::vector<float> reference(weights.elementCount());
                for(size_t i = 0; i < reference.size(); ++i)
                    reference[i] = roc::hostnumerics::decodeScalar<float>(
                        weights.type(), storage, i, hn::castConversion);
                double difference = 0, norm = 0;
                for(int64_t col = 0; col < cols; ++col)
                    for(int64_t row = 0; row < rows; ++row)
                    {
                        double expected = 0;
                        for(int64_t l = 0; l < depth; ++l)
                            expected += static_cast<double>(reference[row * depth + l])
                                        * b[col * depth + l];
                        const double got = w4a16::loadAs(hostD.data(), col * rows + row, dtype);
                        difference += (got - expected) * (got - expected);
                        norm += expected * expected;
                    }
                run.error = std::sqrt(difference / norm);
            }
        }
        if(desc)
            hipblasLtMatmulDescDestroy(desc);
        for(auto layout : {a, bLayout, c, d})
            if(layout)
                hipblasLtMatrixLayoutDestroy(layout);
        for(void* buffer : {devA, devB, devD, devScale, workspace})
            if(buffer)
                (void)hipFree(buffer);
        return run;
    }

    // Largest error of a correct result: fp16 and bf16 round the f32 sum to their own type.
    double w4a16Tolerance(hipDataType dtype)
    {
        return dtype == HIP_R_16F ? 2e-3 : 2e-2;
    }
}

// The prefill tiles (more than 5 tokens) have no K tail: K is a multiple of the tile's DepthU,
// 64 at least. They do take an incomplete last scale group (K = 320 is 2.5 groups of 128).
TEST_F(w4a16_b_scale, prefill_tiles_take_k_a_multiple_of_64)
{
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
        for(bool zp : {false, true})
            for(int group = 0; group < 3; ++group)
                for(int64_t depth : {int64_t(320), int64_t(1088)})
                {
                    SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " zp=" << zp
                                 << " group=" << (32 << group) << " k=" << depth);
                    const auto run = runW4A16(handle, pref, dtype, group, zp, m, n, depth);
                    EXPECT_EQ(run.kernels, 1);
                    ASSERT_EQ(run.status, HIPBLAS_STATUS_SUCCESS);
                    EXPECT_GT(run.error, -0.5);
                    EXPECT_LT(run.error, w4a16Tolerance(dtype));
                }
}

// What the prefill tiles do not serve: no kernel is returned and hipblasLtMatmul fails, it
// does not compute a wrong result. These follow the kernels the library has; a tile with a K
// tail would move them to the test above.
TEST_F(w4a16_b_scale, k_without_a_kernel_is_not_served)
{
    struct Unserved
    {
        int64_t     cols, depth;
        const char* why;
    };
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
        for(bool zp : {false, true})
            for(int group = 0; group < 3; ++group)
                for(const auto& unserved : {
                        Unserved{n, 240, "prefill, K not a multiple of 64"},
                        Unserved{n, 288, "prefill, K a multiple of 32 only"},
                        Unserved{n, 1056, "prefill, K a multiple of 32 only"},
                        Unserved{n, 248, "prefill, K a multiple of 8 only"},
                    })
                {
                    SCOPED_TRACE(::testing::Message() << unserved.why << ": dtype=" << dtype
                                 << " zp=" << zp << " group=" << (32 << group)
                                 << " k=" << unserved.depth << " n=" << unserved.cols);
                    const auto run = runW4A16(
                        handle, pref, dtype, group, zp, m, unserved.cols, unserved.depth);
                    EXPECT_EQ(run.kernels, 0);
                    EXPECT_NE(run.status, HIPBLAS_STATUS_SUCCESS);
                }

}

// The scale tensor has no batch dimension: a batch is rejected, whatever its K.
TEST_F(w4a16_b_scale, batch_count_above_one_is_rejected)
{
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
        for(int64_t cols : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(5), n})
        {
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " n=" << cols);
            EXPECT_EQ(runW4A16(handle, pref, dtype, 0, false, m, cols, k, 1).status,
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_NE(runW4A16(handle, pref, dtype, 0, false, m, cols, k, 2).status,
                      HIPBLAS_STATUS_SUCCESS);
        }
}

// K the W4A16 kernels support beyond whole DepthU iterations. The decode kernels (1 to 5
// tokens) run a masked last iteration, so K only has to be a multiple of a lane's K block: 16
// for the kernels with DepthU 512, which every type has from 2 tokens on. The last scale group
// may be incomplete: the scale tensor has ceil(K / group) entries per row.
TEST_F(w4a16_b_scale, decode_kernels_take_a_k_remainder_and_an_incomplete_last_group)
{
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
        for(bool zp : {false, true})
            for(int group = 0; group < 3; ++group)
                for(int64_t depth : {int64_t(240), int64_t(272), int64_t(1056)})
                    for(int64_t cols : {int64_t(2), int64_t(3), int64_t(4), int64_t(5)})
                    {
                        SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " zp=" << zp
                                     << " group=" << (32 << group) << " k=" << depth
                                     << " n=" << cols);
                        const auto run = runW4A16(handle, pref, dtype, group, zp, m, cols, depth);
                        EXPECT_EQ(run.kernels, 1);
                        ASSERT_EQ(run.status, HIPBLAS_STATUS_SUCCESS);
                        EXPECT_GT(run.error, -0.5);
                        EXPECT_LT(run.error, w4a16Tolerance(dtype));
                    }
}

// One token: every type has a kernel for K a multiple of 32, with whole groups or not.
TEST_F(w4a16_b_scale, one_token_takes_k_a_multiple_of_32)
{
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
        for(bool zp : {false, true})
            for(int group = 0; group < 3; ++group)
                for(int64_t depth : {int64_t(288), int64_t(1056)})
                {
                    SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " zp=" << zp
                                 << " group=" << (32 << group) << " k=" << depth);
                    const auto run = runW4A16(handle, pref, dtype, group, zp, m, 1, depth);
                    EXPECT_EQ(run.kernels, 1);
                    ASSERT_EQ(run.status, HIPBLAS_STATUS_SUCCESS);
                    EXPECT_GT(run.error, -0.5);
                    EXPECT_LT(run.error, w4a16Tolerance(dtype));
                }
}

// What the decode kernels do not serve: K has to be a multiple of 16. As above, no kernel is
// returned and hipblasLtMatmul fails.
TEST_F(w4a16_b_scale, decode_k_without_a_kernel_is_not_served)
{
    for(auto dtype : {HIP_R_16F, HIP_R_16BF})
        for(bool zp : {false, true})
            for(int group = 0; group < 3; ++group)
                for(int64_t cols : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(5)})
                {
                    SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " zp=" << zp
                                 << " group=" << (32 << group) << " n=" << cols);
                    const auto run = runW4A16(handle, pref, dtype, group, zp, m, cols, 248);
                    EXPECT_EQ(run.kernels, 0);
                    EXPECT_NE(run.status, HIPBLAS_STATUS_SUCCESS);
                }

    // fp16 symmetric has no one-token kernel with DepthU 512, so its K is a multiple of 32.
    for(int group = 0; group < 3; ++group)
        for(int64_t depth : {int64_t(240), int64_t(272)})
        {
            SCOPED_TRACE(::testing::Message() << "fp16 symmetric, one token: group="
                         << (32 << group) << " k=" << depth);
            const auto run = runW4A16(handle, pref, HIP_R_16F, group, false, m, 1, depth);
            EXPECT_EQ(run.kernels, 0);
            EXPECT_NE(run.status, HIPBLAS_STATUS_SUCCESS);
        }
}
