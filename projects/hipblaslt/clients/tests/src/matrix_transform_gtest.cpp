/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2024 Advanced Micro Devices, Inc.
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
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
    struct MatrixTransformIO
    {
        MatrixTransformIO()                 = default;
        virtual ~MatrixTransformIO()        = default;
        virtual void*  getBuf(size_t i)     = 0;
        virtual size_t elemNumBytes() const = 0;

    private:
        MatrixTransformIO(const MatrixTransformIO&)            = delete;
        MatrixTransformIO(MatrixTransformIO&&)                 = delete;
        MatrixTransformIO& operator=(const MatrixTransformIO&) = delete;
        MatrixTransformIO& operator=(MatrixTransformIO&&)      = delete;
    };

    template <typename DType>
    struct TypedMatrixTransformIO : public MatrixTransformIO
    {
        TypedMatrixTransformIO(int64_t m, int64_t n, int64_t b)
        {
            constexpr std::size_t alignment = 2 * 1024 * 1024;
            const auto            bufSize   = m * n * b * sizeof(DType);
            const auto            res       = bufSize % alignment;
            const auto            allocSize = bufSize + (res ? (alignment - res) : 0);
            // ASSERT_* cannot be used in constructors (generates illegal
            // return-void). Use hard abort on allocation failure instead.
            auto err = hipMalloc(&this->aBase, allocSize);
            if(err != hipSuccess)
            {
                fprintf(stderr, "hipMalloc failed: %s at %s:%d\n",
                        hipGetErrorString(err), __FILE__, __LINE__);
                abort();
            }
            err = hipMalloc(&this->bBase, allocSize);
            if(err != hipSuccess)
            {
                fprintf(stderr, "hipMalloc failed: %s at %s:%d\n",
                        hipGetErrorString(err), __FILE__, __LINE__);
                abort();
            }
            err = hipMalloc(&this->cBase, allocSize);
            if(err != hipSuccess)
            {
                fprintf(stderr, "hipMalloc failed: %s at %s:%d\n",
                        hipGetErrorString(err), __FILE__, __LINE__);
                abort();
            }
            this->a = reinterpret_cast<DType*>(aBase + (allocSize - bufSize));
            this->b = reinterpret_cast<DType*>(bBase + (allocSize - bufSize));
            this->c = reinterpret_cast<DType*>(cBase + (allocSize - bufSize));
            init(this->a, m * n * b);
            init(this->b, m * n * b);
        }

        ~TypedMatrixTransformIO() override
        {
            auto err = hipFree(aBase);
            err      = hipFree(bBase);
            err      = hipFree(cBase);
            aBase    = nullptr;
            bBase    = nullptr;
            cBase    = nullptr;
            if(err != hipSuccess)
            {
                fprintf(stderr, "hipFree failed: %s at %s:%d\n",
                        hipGetErrorString(err), __FILE__, __LINE__);
                abort();
            }
        }

        void* getBuf(size_t i) override
        {
            void* buf[] = {a, b, c};
            return buf[i];
        }

        size_t elemNumBytes() const override
        {
            return sizeof(DType);
        }

    private:
        void init(DType* buf, size_t len)
        {
            srand(time(nullptr));
            std::vector<DType> ref(len);

            for(auto& i : ref)
            {
                i = DType(rand() % 7 - 3);
            }

            auto err = hipMemcpy(buf, ref.data(), len * sizeof(DType), hipMemcpyHostToDevice);
            ASSERT_EQ(err, hipSuccess);
        }

    private:
        DType* a{};
        DType* b{};
        DType* c{};
        char*  aBase{};
        char*  bBase{};
        char*  cBase{};
    };

    using MatrixTransformIOPtr = std::unique_ptr<MatrixTransformIO>;
    MatrixTransformIOPtr
        makeMatrixTransformIOPtr(hipDataType datatype, int64_t m, int64_t n, int64_t b)
    {
        if(datatype == HIP_R_32F)
        {
            return std::make_unique<TypedMatrixTransformIO<hipblasLtFloat>>(m, n, b);
        }
        else if(datatype == HIP_R_16F)
        {
            return std::make_unique<TypedMatrixTransformIO<hipblasLtHalf>>(m, n, b);
        }
        else if(datatype == HIP_R_16BF)
        {
            return std::make_unique<TypedMatrixTransformIO<hipblasLtBfloat16>>(m, n, b);
        }
        else if(datatype == HIP_R_8I)
        {
            return std::make_unique<TypedMatrixTransformIO<int8_t>>(m, n, b);
        }
        else if(datatype == HIP_R_32I)
        {
            return std::make_unique<TypedMatrixTransformIO<int32_t>>(m, n, b);
        }
        return nullptr;
    }

    template <bool RowMaj>
    int64_t getLeadingDimSize(int64_t numRows, int64_t numCols)
    {
        return RowMaj ? numCols : numRows;
    }

    template <bool RowMaj>
    uint32_t getOffset(uint32_t row, uint32_t col, uint32_t ld)
    {
        if constexpr(RowMaj)
        {
            return ld * row + col;
        }
        else
        {
            return ld * col + row;
        }
    }

    template <typename DType, typename ScaleType, bool RowMajA, bool RowMajB, bool RowMajC>
    void cpuTransform(DType*       c,
                      const DType* a,
                      const DType* b,
                      ScaleType    alpha,
                      ScaleType    beta,
                      bool         transA,
                      bool         transB,
                      uint32_t     m,
                      uint32_t     n,
                      uint32_t     ldA,
                      uint32_t     ldB,
                      uint32_t     ldC,
                      uint32_t     batchSize,
                      uint32_t     batchStride)
    {
        for(uint32_t k = 0; k < batchSize; ++k)
        {
            const int64_t batchOffset = k * int64_t(batchStride);

            for(uint32_t i = 0; i < m; ++i)
            {
                for(uint32_t j = 0; j < n; ++j)
                {
                    const auto offsetA
                        = transA ? getOffset<RowMajA>(j, i, ldA) : getOffset<RowMajA>(i, j, ldA);
                    const auto offsetB
                        = transB ? getOffset<RowMajB>(j, i, ldB) : getOffset<RowMajB>(i, j, ldB);
                    const auto offsetC = getOffset<RowMajC>(i, j, ldC);
                    c[batchOffset + offsetC]
                        = a[batchOffset + offsetA] * alpha + b[batchOffset + offsetB] * beta;
                }
            }
        }
    }

    template <typename DType>
    void validation(void*    c,
                    void*    a,
                    void*    b,
                    float    alpha,
                    float    beta,
                    uint32_t m,
                    uint32_t n,
                    uint32_t ldA,
                    uint32_t ldB,
                    uint32_t ldC,
                    uint32_t batchSize,
                    uint32_t batchStride,
                    bool     rowMajA,
                    bool     rowMajB,
                    bool     rowMajC,
                    bool     transA,
                    bool     transB)
    {
        using std::begin;
        using std::end;
        std::vector<float> hC(m * n * batchSize, 0);
        std::vector<float> hA(m * n * batchSize, 0);
        std::vector<float> hB(m * n * batchSize, 0);
        std::vector<float> cpuRef(m * n * batchSize, 0);
        std::vector<DType> dA(m * n * batchSize);
        std::vector<DType> dB(m * n * batchSize);
        std::vector<DType> dC(m * n * batchSize);
        auto               err = hipSuccess;

        if(a)
        {
            err = hipMemcpyDtoH(dA.data(), a, m * n * batchSize * sizeof(DType));
        }

        if(b)
        {
            err = hipMemcpyDtoH(dB.data(), b, m * n * batchSize * sizeof(DType));
        }

        err = hipMemcpyDtoH(dC.data(), c, m * n * batchSize * sizeof(DType));

        ASSERT_EQ(err, hipSuccess);

        std::transform(begin(dC), end(dC), begin(hC), [](auto i) { return float(i); });

        if(a)
        {
            std::transform(begin(dA), end(dA), begin(hA), [](auto i) { return float(i); });
        }

        if(b)
        {
            std::transform(begin(dB), end(dB), begin(hB), [](auto i) { return float(i); });
        }

        if(rowMajA && rowMajB && rowMajC)
        {
            cpuTransform<float, float, true, true, true>(cpuRef.data(),
                                                         hA.data(),
                                                         hB.data(),
                                                         alpha,
                                                         beta,
                                                         transA,
                                                         transB,
                                                         m,
                                                         n,
                                                         ldA,
                                                         ldB,
                                                         ldC,
                                                         batchSize,
                                                         batchStride);
        }
        else if(!rowMajA && rowMajB && rowMajC)
        {
            cpuTransform<float, float, false, true, true>(cpuRef.data(),
                                                          hA.data(),
                                                          hB.data(),
                                                          alpha,
                                                          beta,
                                                          transA,
                                                          transB,
                                                          m,
                                                          n,
                                                          ldA,
                                                          ldB,
                                                          ldC,
                                                          batchSize,
                                                          batchStride);
        }
        else if(rowMajA && !rowMajB && rowMajC)
        {
            cpuTransform<float, float, true, false, true>(cpuRef.data(),
                                                          hA.data(),
                                                          hB.data(),
                                                          alpha,
                                                          beta,
                                                          transA,
                                                          transB,
                                                          m,
                                                          n,
                                                          ldA,
                                                          ldB,
                                                          ldC,
                                                          batchSize,
                                                          batchStride);
        }
        else if(rowMajA && rowMajB && !rowMajC)
        {
            cpuTransform<float, float, true, true, false>(cpuRef.data(),
                                                          hA.data(),
                                                          hB.data(),
                                                          alpha,
                                                          beta,
                                                          transA,
                                                          transB,
                                                          m,
                                                          n,
                                                          ldA,
                                                          ldB,
                                                          ldC,
                                                          batchSize,
                                                          batchStride);
        }
        else if(!rowMajA && !rowMajB && rowMajC)
        {
            cpuTransform<float, float, false, false, true>(cpuRef.data(),
                                                           hA.data(),
                                                           hB.data(),
                                                           alpha,
                                                           beta,
                                                           transA,
                                                           transB,
                                                           m,
                                                           n,
                                                           ldA,
                                                           ldB,
                                                           ldC,
                                                           batchSize,
                                                           batchStride);
        }
        else if(!rowMajA && rowMajB && !rowMajC)
        {
            cpuTransform<float, float, false, true, false>(cpuRef.data(),
                                                           hA.data(),
                                                           hB.data(),
                                                           alpha,
                                                           beta,
                                                           transA,
                                                           transB,
                                                           m,
                                                           n,
                                                           ldA,
                                                           ldB,
                                                           ldC,
                                                           batchSize,
                                                           batchStride);
        }
        else if(rowMajA && !rowMajB && !rowMajC)
        {
            cpuTransform<float, float, true, false, false>(cpuRef.data(),
                                                           hA.data(),
                                                           hB.data(),
                                                           alpha,
                                                           beta,
                                                           transA,
                                                           transB,
                                                           m,
                                                           n,
                                                           ldA,
                                                           ldB,
                                                           ldC,
                                                           batchSize,
                                                           batchStride);
        }
        else if(!rowMajA && !rowMajB && !rowMajC)
        {
            cpuTransform<float, float, false, false, false>(cpuRef.data(),
                                                            hA.data(),
                                                            hB.data(),
                                                            alpha,
                                                            beta,
                                                            transA,
                                                            transB,
                                                            m,
                                                            n,
                                                            ldA,
                                                            ldB,
                                                            ldC,
                                                            batchSize,
                                                            batchStride);
        }

        ASSERT_THAT(hC, ::testing::Pointwise(::testing::FloatNear(1e-5), cpuRef));
    }
}

class MatrixTransformTest : public ::testing::TestWithParam<std::tuple<int64_t,
                                                                       int64_t,
                                                                       hipDataType,
                                                                       hipDataType,
                                                                       hipblasOperation_t,
                                                                       hipblasOperation_t,
                                                                       hipblasLtOrder_t,
                                                                       hipblasLtOrder_t,
                                                                       hipblasLtOrder_t>>
{
};

TEST_P(MatrixTransformTest, Basic)
{
    int64_t                     m             = std::get<0>(GetParam());
    int64_t                     n             = std::get<1>(GetParam());
    int32_t                     batchSize     = 1;
    auto                        datatype      = std::get<2>(GetParam());
    auto                        scaleDatatype = std::get<3>(GetParam());
    auto                        opA           = std::get<4>(GetParam());
    auto                        opB           = std::get<5>(GetParam());
    auto                        orderA        = std::get<6>(GetParam());
    auto                        orderB        = std::get<7>(GetParam());
    auto                        orderC        = std::get<8>(GetParam());
    float                       alpha         = 1;
    float                       beta          = 1;
    int64_t                     batchStride   = m * n;
    std::pair<int64_t, int64_t> shapeA;
    std::pair<int64_t, int64_t> shapeB;
    shapeA.first  = opA == HIPBLAS_OP_N ? m : n;
    shapeA.second = opA == HIPBLAS_OP_N ? n : m;
    shapeB.first  = opB == HIPBLAS_OP_N ? m : n;
    shapeB.second = opB == HIPBLAS_OP_N ? n : m;
    uint32_t ldA  = (orderA == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeA.first, shapeA.second)
                        : getLeadingDimSize<false>(shapeA.first, shapeA.second);
    uint32_t ldB  = (orderB == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeB.first, shapeB.second)
                        : getLeadingDimSize<false>(shapeB.first, shapeB.second);
    uint32_t ldC  = (orderC == HIPBLASLT_ORDER_ROW) ? getLeadingDimSize<true>(m, n)
                                                    : getLeadingDimSize<false>(m, n);

    auto  inputs = makeMatrixTransformIOPtr(datatype, m, n, batchSize);
    void* dA     = inputs->getBuf(0);
    void* dB     = inputs->getBuf(1);
    void* dC     = inputs->getBuf(2);

    hipblasLtMatrixTransformDesc_t desc;
    auto                   hipblasLtErr = hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype);
    hipblasLtPointerMode_t pMode        = HIPBLASLT_POINTER_MODE_HOST;
    hipblasLtErr                        = hipblasLtMatrixTransformDescSetAttribute(
        desc,
        hipblasLtMatrixTransformDescAttributes_t::HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
        &pMode,
        sizeof(pMode));

    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);

    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opA, sizeof(opA));
    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opB, sizeof(opB));
    hipblasLtMatrixLayout_t layoutA, layoutB, layoutC;
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutA, datatype, shapeA.first, shapeA.second, ldA);
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutB, datatype, shapeB.first, shapeB.second, ldB);
    hipblasLtErr = hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC);
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderA,
        sizeof(orderA));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderB,
        sizeof(orderB));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderC,
        sizeof(orderC));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtHandle_t handle{};
    hipblasLtErr = hipblasLtCreate(&handle);
    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, layoutA, &beta, dB, layoutB, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    auto rowMajA = (orderA == HIPBLASLT_ORDER_ROW);
    auto rowMajB = (orderB == HIPBLASLT_ORDER_ROW);
    auto rowMajC = (orderC == HIPBLASLT_ORDER_ROW);
    auto transA  = (opA != HIPBLAS_OP_N);
    auto transB  = (opB != HIPBLAS_OP_N);

    if(datatype == HIP_R_32F)
    {
        validation<float>(dC,
                          dA,
                          dB,
                          alpha,
                          beta,
                          m,
                          n,
                          ldA,
                          ldB,
                          ldC,
                          batchSize,
                          batchStride,
                          rowMajA,
                          rowMajB,
                          rowMajC,
                          transA,
                          transB);
    }
    else if(datatype == HIP_R_16F)
    {
        validation<hipblasLtHalf>(dC,
                                  dA,
                                  dB,
                                  alpha,
                                  beta,
                                  m,
                                  n,
                                  ldA,
                                  ldB,
                                  ldC,
                                  batchSize,
                                  batchStride,
                                  rowMajA,
                                  rowMajB,
                                  rowMajC,
                                  transA,
                                  transB);
    }
    else if(datatype == HIP_R_16BF)
    {
        validation<hipblasLtBfloat16>(dC,
                                      dA,
                                      dB,
                                      alpha,
                                      beta,
                                      m,
                                      n,
                                      ldA,
                                      ldB,
                                      ldC,
                                      batchSize,
                                      batchStride,
                                      rowMajA,
                                      rowMajB,
                                      rowMajC,
                                      transA,
                                      transB);
    }
    else if(datatype == HIP_R_8I)
    {
        validation<int8_t>(dC,
                           dA,
                           dB,
                           alpha,
                           beta,
                           m,
                           n,
                           ldA,
                           ldB,
                           ldC,
                           batchSize,
                           batchStride,
                           rowMajA,
                           rowMajB,
                           rowMajC,
                           transA,
                           transB);
    }
    else if(datatype == HIP_R_32I)
    {
        validation<int32_t>(dC,
                            dA,
                            dB,
                            alpha,
                            beta,
                            m,
                            n,
                            ldA,
                            ldB,
                            ldC,
                            batchSize,
                            batchStride,
                            rowMajA,
                            rowMajB,
                            rowMajC,
                            transA,
                            transB);
    }

    hipblasLtErr = hipblasLtMatrixTransformDescDestroy(desc);
    hipblasLtErr = hipblasLtDestroy(handle);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutA);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutB);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutC);
}

TEST(MatrixTransformTest, InvalidConfigurations)
{
    int64_t                     m             = 1024;
    int64_t                     n             = 1024;
    int32_t                     batchSize     = 1;
    auto                        datatype      = HIP_R_32F;
    auto                        scaleDatatype = HIP_R_32F;
    auto                        opA           = HIPBLAS_OP_N;
    auto                        opB           = HIPBLAS_OP_N;
    auto                        orderA        = HIPBLASLT_ORDER_ROW;
    auto                        orderB        = HIPBLASLT_ORDER_ROW;
    auto                        orderC        = HIPBLASLT_ORDER_COL;
    float                       alpha         = 1;
    float                       beta          = 1;
    int64_t                     batchStride   = m * n;
    std::pair<int64_t, int64_t> shapeA;
    std::pair<int64_t, int64_t> shapeB;
    shapeA.first  = opA == HIPBLAS_OP_N ? m : n;
    shapeA.second = opA == HIPBLAS_OP_N ? n : m;
    shapeB.first  = opB == HIPBLAS_OP_N ? m : n;
    shapeB.second = opB == HIPBLAS_OP_N ? n : m;
    uint32_t ldA  = (orderA == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeA.first, shapeA.second)
                        : getLeadingDimSize<false>(shapeA.first, shapeA.second);
    uint32_t ldB  = (orderB == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeB.first, shapeB.second)
                        : getLeadingDimSize<false>(shapeB.first, shapeB.second);
    uint32_t ldC  = (orderC == HIPBLASLT_ORDER_ROW) ? getLeadingDimSize<true>(m, n)
                                                    : getLeadingDimSize<false>(m, n);

    auto  inputs = makeMatrixTransformIOPtr(datatype, m, n, batchSize);
    void* dA     = inputs->getBuf(0);
    void* dB     = inputs->getBuf(1);
    void* dC     = inputs->getBuf(2);

    hipblasLtMatrixTransformDesc_t desc;
    auto                   hipblasLtErr = hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype);
    hipblasLtPointerMode_t pMode        = HIPBLASLT_POINTER_MODE_HOST;
    hipblasLtErr                        = hipblasLtMatrixTransformDescSetAttribute(
        desc,
        hipblasLtMatrixTransformDescAttributes_t::HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
        &pMode,
        sizeof(pMode));

    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);

    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opA, sizeof(opA));
    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opB, sizeof(opB));
    hipblasLtMatrixLayout_t layoutA, layoutB, layoutC;
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutA, datatype, shapeA.first, shapeA.second, ldA);
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutB, datatype, shapeB.first, shapeB.second, ldB);
    hipblasLtErr = hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC);
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderA,
        sizeof(orderA));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderB,
        sizeof(orderB));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderC,
        sizeof(orderC));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtHandle_t handle{};

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, layoutA, &beta, dB, layoutB, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_NOT_INITIALIZED);

    hipblasLtErr = hipblasLtCreate(&handle);

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, layoutA, &beta, dB, layoutB, dC, nullptr, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_INVALID_VALUE);

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, layoutA, &beta, dB, nullptr, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_INVALID_VALUE);

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, nullptr, &beta, dB, layoutB, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_INVALID_VALUE);

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, layoutA, &beta, dB, nullptr, dC, nullptr, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_INVALID_VALUE);

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, nullptr, &beta, dB, nullptr, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_INVALID_VALUE);

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, nullptr, &beta, dB, layoutB, dC, nullptr, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_INVALID_VALUE);

    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, layoutA, &beta, dB, layoutB, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    hipblasLtErr = hipblasLtMatrixTransformDescDestroy(desc);
    hipblasLtErr = hipblasLtDestroy(handle);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutA);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutB);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutC);
}

TEST(MatrixTransformTest, NullA)
{
    int64_t                     m             = 1024;
    int64_t                     n             = 1024;
    int32_t                     batchSize     = 1;
    auto                        datatype      = HIP_R_32F;
    auto                        scaleDatatype = HIP_R_32F;
    auto                        opA           = HIPBLAS_OP_N;
    auto                        opB           = HIPBLAS_OP_N;
    auto                        orderA        = HIPBLASLT_ORDER_ROW;
    auto                        orderB        = HIPBLASLT_ORDER_ROW;
    auto                        orderC        = HIPBLASLT_ORDER_COL;
    float                       alpha         = 0;
    float                       beta          = 1;
    int64_t                     batchStride   = m * n;
    std::pair<int64_t, int64_t> shapeA;
    std::pair<int64_t, int64_t> shapeB;
    shapeA.first  = opA == HIPBLAS_OP_N ? m : n;
    shapeA.second = opA == HIPBLAS_OP_N ? n : m;
    shapeB.first  = opB == HIPBLAS_OP_N ? m : n;
    shapeB.second = opB == HIPBLAS_OP_N ? n : m;
    uint32_t ldB  = (orderB == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeB.first, shapeB.second)
                        : getLeadingDimSize<false>(shapeB.first, shapeB.second);
    uint32_t ldC  = (orderC == HIPBLASLT_ORDER_ROW) ? getLeadingDimSize<true>(m, n)
                                                    : getLeadingDimSize<false>(m, n);

    auto  inputs = makeMatrixTransformIOPtr(datatype, m, n, batchSize);
    void* dB     = inputs->getBuf(1);
    void* dC     = inputs->getBuf(2);

    hipblasLtMatrixTransformDesc_t desc;
    auto                   hipblasLtErr = hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype);
    hipblasLtPointerMode_t pMode        = HIPBLASLT_POINTER_MODE_HOST;
    hipblasLtErr                        = hipblasLtMatrixTransformDescSetAttribute(
        desc,
        hipblasLtMatrixTransformDescAttributes_t::HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
        &pMode,
        sizeof(pMode));

    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);

    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opA, sizeof(opA));
    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opB, sizeof(opB));
    hipblasLtMatrixLayout_t layoutB, layoutC;
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutB, datatype, shapeB.first, shapeB.second, ldB);
    hipblasLtErr = hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC);
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderB,
        sizeof(orderB));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderC,
        sizeof(orderC));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtHandle_t handle{};
    hipblasLtErr = hipblasLtCreate(&handle);
    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, nullptr, nullptr, nullptr, &beta, dB, layoutB, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    hipblasLtErr = hipblasLtMatrixTransformDescDestroy(desc);
    hipblasLtErr = hipblasLtDestroy(handle);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutB);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutC);
    auto rowMajA = (orderA == HIPBLASLT_ORDER_ROW);
    auto rowMajB = (orderB == HIPBLASLT_ORDER_ROW);
    auto rowMajC = (orderC == HIPBLASLT_ORDER_ROW);
    auto transA  = (opA != HIPBLAS_OP_N);
    auto transB  = (opB != HIPBLAS_OP_N);
    validation<float>(dC,
                      nullptr,
                      dB,
                      alpha,
                      beta,
                      m,
                      n,
                      0,
                      ldB,
                      ldC,
                      batchSize,
                      batchStride,
                      rowMajA,
                      rowMajB,
                      rowMajC,
                      transA,
                      transB);
}

TEST(MatrixTransformTest, NullB)
{
    int64_t                     m             = 1024;
    int64_t                     n             = 1024;
    int32_t                     batchSize     = 1;
    auto                        datatype      = HIP_R_32F;
    auto                        scaleDatatype = HIP_R_32F;
    auto                        opA           = HIPBLAS_OP_N;
    auto                        opB           = HIPBLAS_OP_N;
    auto                        orderA        = HIPBLASLT_ORDER_ROW;
    auto                        orderB        = HIPBLASLT_ORDER_ROW;
    auto                        orderC        = HIPBLASLT_ORDER_COL;
    float                       alpha         = 1;
    float                       beta          = 0;
    int64_t                     batchStride   = m * n;
    std::pair<int64_t, int64_t> shapeA;
    std::pair<int64_t, int64_t> shapeB;
    shapeA.first  = opA == HIPBLAS_OP_N ? m : n;
    shapeA.second = opA == HIPBLAS_OP_N ? n : m;
    shapeB.first  = opB == HIPBLAS_OP_N ? m : n;
    shapeB.second = opB == HIPBLAS_OP_N ? n : m;
    uint32_t ldA  = (orderA == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeA.first, shapeA.second)
                        : getLeadingDimSize<false>(shapeA.first, shapeA.second);
    uint32_t ldC  = (orderC == HIPBLASLT_ORDER_ROW) ? getLeadingDimSize<true>(m, n)
                                                    : getLeadingDimSize<false>(m, n);

    auto  inputs = makeMatrixTransformIOPtr(datatype, m, n, batchSize);
    void* dA     = inputs->getBuf(0);
    void* dC     = inputs->getBuf(2);

    hipblasLtMatrixTransformDesc_t desc;
    auto                   hipblasLtErr = hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype);
    hipblasLtPointerMode_t pMode        = HIPBLASLT_POINTER_MODE_HOST;
    hipblasLtErr                        = hipblasLtMatrixTransformDescSetAttribute(
        desc,
        hipblasLtMatrixTransformDescAttributes_t::HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
        &pMode,
        sizeof(pMode));

    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);

    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opA, sizeof(opA));
    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opB, sizeof(opB));
    hipblasLtMatrixLayout_t layoutA, layoutC;
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutA, datatype, shapeA.first, shapeA.second, ldA);
    hipblasLtErr = hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC);
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderA,
        sizeof(orderA));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderC,
        sizeof(orderC));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtHandle_t handle{};
    hipblasLtErr = hipblasLtCreate(&handle);
    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, &alpha, dA, layoutA, nullptr, nullptr, nullptr, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    hipblasLtErr = hipblasLtMatrixTransformDescDestroy(desc);
    hipblasLtErr = hipblasLtDestroy(handle);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutA);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutC);
    auto rowMajA = (orderA == HIPBLASLT_ORDER_ROW);
    auto rowMajB = (orderB == HIPBLASLT_ORDER_ROW);
    auto rowMajC = (orderC == HIPBLASLT_ORDER_ROW);
    auto transA  = (opA != HIPBLAS_OP_N);
    auto transB  = (opB != HIPBLAS_OP_N);
    validation<float>(dC,
                      dA,
                      nullptr,
                      alpha,
                      beta,
                      m,
                      n,
                      ldA,
                      0,
                      ldC,
                      batchSize,
                      batchStride,
                      rowMajA,
                      rowMajB,
                      rowMajC,
                      transA,
                      transB);
}

TEST(MatrixTransformTest, ScalarsOnDevice)
{
    int64_t m             = 1024;
    int64_t n             = 1024;
    int32_t batchSize     = 1;
    auto    datatype      = HIP_R_32F;
    auto    scaleDatatype = HIP_R_32F;
    auto    opA           = HIPBLAS_OP_N;
    auto    opB           = HIPBLAS_OP_N;
    auto    orderA        = HIPBLASLT_ORDER_ROW;
    auto    orderB        = HIPBLASLT_ORDER_ROW;
    auto    orderC        = HIPBLASLT_ORDER_COL;
    float   alpha         = 1;
    float   beta          = 1;
    float*  deviceAlpha{};
    float*  deviceBeta{};
    auto    hipErr                          = hipMalloc(&deviceAlpha, sizeof(deviceAlpha));
    hipErr                                  = hipMalloc(&deviceBeta, sizeof(deviceBeta));
    hipErr                                  = hipMemcpyHtoD(deviceAlpha, &alpha, sizeof(alpha));
    hipErr                                  = hipMemcpyHtoD(deviceBeta, &beta, sizeof(beta));
    int64_t                     batchStride = m * n;
    std::pair<int64_t, int64_t> shapeA;
    std::pair<int64_t, int64_t> shapeB;
    shapeA.first  = opA == HIPBLAS_OP_N ? m : n;
    shapeA.second = opA == HIPBLAS_OP_N ? n : m;
    shapeB.first  = opB == HIPBLAS_OP_N ? m : n;
    shapeB.second = opB == HIPBLAS_OP_N ? n : m;
    uint32_t ldA  = (orderA == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeA.first, shapeA.second)
                        : getLeadingDimSize<false>(shapeA.first, shapeA.second);
    uint32_t ldB  = (orderB == HIPBLASLT_ORDER_ROW)
                        ? getLeadingDimSize<true>(shapeB.first, shapeB.second)
                        : getLeadingDimSize<false>(shapeB.first, shapeB.second);
    uint32_t ldC  = (orderC == HIPBLASLT_ORDER_ROW) ? getLeadingDimSize<true>(m, n)
                                                    : getLeadingDimSize<false>(m, n);

    auto  inputs = makeMatrixTransformIOPtr(datatype, m, n, batchSize);
    void* dA     = inputs->getBuf(0);
    void* dB     = inputs->getBuf(1);
    void* dC     = inputs->getBuf(2);

    hipblasLtMatrixTransformDesc_t desc;
    auto                   hipblasLtErr = hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype);
    hipblasLtPointerMode_t pMode        = HIPBLASLT_POINTER_MODE_DEVICE;
    hipblasLtErr                        = hipblasLtMatrixTransformDescSetAttribute(
        desc,
        hipblasLtMatrixTransformDescAttributes_t::HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
        &pMode,
        sizeof(pMode));

    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);

    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opA, sizeof(opA));
    hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
        desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opB, sizeof(opB));
    hipblasLtMatrixLayout_t layoutA, layoutB, layoutC;
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutA, datatype, shapeA.first, shapeA.second, ldA);
    hipblasLtErr
        = hipblasLtMatrixLayoutCreate(&layoutB, datatype, shapeB.first, shapeB.second, ldB);
    hipblasLtErr = hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC);
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderA,
        sizeof(orderA));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderB,
        sizeof(orderB));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
        &orderC,
        sizeof(orderC));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batchSize,
        sizeof(batchSize));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutA,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutB,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
        layoutC,
        hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batchStride,
        sizeof(batchStride));
    hipblasLtHandle_t handle{};
    hipblasLtErr = hipblasLtCreate(&handle);
    hipblasLtErr = hipblasLtMatrixTransform(
        handle, desc, deviceAlpha, dA, layoutA, deviceBeta, dB, layoutB, dC, layoutC, nullptr);
    ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    hipblasLtErr = hipblasLtMatrixTransformDescDestroy(desc);
    hipblasLtErr = hipblasLtDestroy(handle);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutA);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutB);
    hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutC);
    hipErr       = hipFree(deviceAlpha);
    hipErr       = hipFree(deviceBeta);
    auto rowMajA = (orderA == HIPBLASLT_ORDER_ROW);
    auto rowMajB = (orderB == HIPBLASLT_ORDER_ROW);
    auto rowMajC = (orderC == HIPBLASLT_ORDER_ROW);
    auto transA  = (opA != HIPBLAS_OP_N);
    auto transB  = (opB != HIPBLAS_OP_N);
    validation<float>(dC,
                      dA,
                      dB,
                      alpha,
                      beta,
                      m,
                      n,
                      ldA,
                      ldB,
                      ldC,
                      batchSize,
                      batchStride,
                      rowMajA,
                      rowMajB,
                      rowMajC,
                      transA,
                      transB);
}

TEST(MatrixTransformTest, MultipleDevices)
{
    int numDevices{};
    int curDevice{};
    auto hipErr = hipGetDeviceCount(&numDevices);
    EXPECT_EQ(hipErr, hipSuccess);
    hipErr = hipGetDevice(&curDevice);
    EXPECT_EQ(hipErr, hipSuccess);
    // acquire at most 2 devices
    numDevices = std::min<int>(numDevices, 2);

    for (int deviceId = 0; deviceId < numDevices; ++deviceId)
    {
        hipErr = hipSetDevice(deviceId);
        EXPECT_EQ(hipErr, hipSuccess);
        int64_t                     m             = 1024;
        int64_t                     n             = 1024;
        int32_t                     batchSize     = 1;
        auto                        datatype      = HIP_R_32F;
        auto                        scaleDatatype = HIP_R_32F;
        auto                        opA           = HIPBLAS_OP_N;
        auto                        opB           = HIPBLAS_OP_N;
        auto                        orderA        = HIPBLASLT_ORDER_ROW;
        auto                        orderB        = HIPBLASLT_ORDER_ROW;
        auto                        orderC        = HIPBLASLT_ORDER_COL;
        float                       alpha         = 1;
        float                       beta          = 1;
        int64_t                     batchStride   = m * n;
        std::pair<int64_t, int64_t> shapeA;
        std::pair<int64_t, int64_t> shapeB;
        shapeA.first  = opA == HIPBLAS_OP_T ? n : m;
        shapeA.second = opA == HIPBLAS_OP_T ? m : n;
        shapeB.first  = opB == HIPBLAS_OP_T ? n : m;
        shapeB.second = opB == HIPBLAS_OP_T ? m : n;
        uint32_t ldA  = (orderA == HIPBLASLT_ORDER_ROW)
                            ? getLeadingDimSize<true>(shapeA.first, shapeA.second)
                            : getLeadingDimSize<false>(shapeA.first, shapeA.second);
        uint32_t ldB  = (orderB == HIPBLASLT_ORDER_ROW)
                            ? getLeadingDimSize<true>(shapeB.first, shapeB.second)
                            : getLeadingDimSize<false>(shapeB.first, shapeB.second);
        uint32_t ldC  = (orderC == HIPBLASLT_ORDER_ROW) ? getLeadingDimSize<true>(m, n)
                                                        : getLeadingDimSize<false>(m, n);

        auto  inputs = makeMatrixTransformIOPtr(datatype, m, n, batchSize);
        void* dA     = inputs->getBuf(0);
        void* dB     = inputs->getBuf(1);
        void* dC     = inputs->getBuf(2);

        hipblasLtMatrixTransformDesc_t desc;
        auto                   hipblasLtErr = hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype);
        hipblasLtPointerMode_t pMode        = HIPBLASLT_POINTER_MODE_HOST;
        hipblasLtErr                        = hipblasLtMatrixTransformDescSetAttribute(
            desc,
            hipblasLtMatrixTransformDescAttributes_t::HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
            &pMode,
            sizeof(pMode));

        ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);

        hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
            desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &opA, sizeof(opA));
        hipblasLtErr = hipblasLtMatrixTransformDescSetAttribute(
            desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &opB, sizeof(opB));
        hipblasLtMatrixLayout_t layoutA, layoutB, layoutC;
        hipblasLtErr
            = hipblasLtMatrixLayoutCreate(&layoutA, datatype, shapeA.first, shapeA.second, ldA);
        hipblasLtErr
            = hipblasLtMatrixLayoutCreate(&layoutB, datatype, shapeB.first, shapeB.second, ldB);
        hipblasLtErr = hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC);
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutA,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
            &orderA,
            sizeof(orderA));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutB,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
            &orderB,
            sizeof(orderB));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutC,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_ORDER,
            &orderC,
            sizeof(orderC));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutA,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
            &batchSize,
            sizeof(batchSize));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutB,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
            &batchSize,
            sizeof(batchSize));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutC,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
            &batchSize,
            sizeof(batchSize));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutA,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            &batchStride,
            sizeof(batchStride));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutB,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            &batchStride,
            sizeof(batchStride));
        hipblasLtErr = hipblasLtMatrixLayoutSetAttribute(
            layoutC,
            hipblasLtMatrixLayoutAttribute_t::HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            &batchStride,
            sizeof(batchStride));
        hipblasLtHandle_t handle{};
        hipblasLtErr = hipblasLtCreate(&handle);
        hipblasLtErr = hipblasLtMatrixTransform(
            handle, desc, &alpha, dA, layoutA, &beta, dB, layoutB, dC, layoutC, nullptr);
        ASSERT_EQ(hipblasLtErr, HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        auto rowMajA = (orderA == HIPBLASLT_ORDER_ROW);
        auto rowMajB = (orderB == HIPBLASLT_ORDER_ROW);
        auto rowMajC = (orderC == HIPBLASLT_ORDER_ROW);
        auto transA  = (opA == HIPBLAS_OP_T);
        auto transB  = (opB == HIPBLAS_OP_T);

        if(datatype == HIP_R_32F)
        {
            validation<float>(dC,
                            dA,
                            dB,
                            alpha,
                            beta,
                            m,
                            n,
                            ldA,
                            ldB,
                            ldC,
                            batchSize,
                            batchStride,
                            rowMajA,
                            rowMajB,
                            rowMajC,
                            transA,
                            transB);
        }
        else if(datatype == HIP_R_16F)
        {
            validation<hipblasLtHalf>(dC,
                                    dA,
                                    dB,
                                    alpha,
                                    beta,
                                    m,
                                    n,
                                    ldA,
                                    ldB,
                                    ldC,
                                    batchSize,
                                    batchStride,
                                    rowMajA,
                                    rowMajB,
                                    rowMajC,
                                    transA,
                                    transB);
        }
        else if(datatype == HIP_R_16BF)
        {
            validation<hipblasLtBfloat16>(dC,
                                        dA,
                                        dB,
                                        alpha,
                                        beta,
                                        m,
                                        n,
                                        ldA,
                                        ldB,
                                        ldC,
                                        batchSize,
                                        batchStride,
                                        rowMajA,
                                        rowMajB,
                                        rowMajC,
                                        transA,
                                        transB);
        }
        else if(datatype == HIP_R_8I)
        {
            validation<int8_t>(dC,
                            dA,
                            dB,
                            alpha,
                            beta,
                            m,
                            n,
                            ldA,
                            ldB,
                            ldC,
                            batchSize,
                            batchStride,
                            rowMajA,
                            rowMajB,
                            rowMajC,
                            transA,
                            transB);
        }
        else if(datatype == HIP_R_32I)
        {
            validation<int32_t>(dC,
                                dA,
                                dB,
                                alpha,
                                beta,
                                m,
                                n,
                                ldA,
                                ldB,
                                ldC,
                                batchSize,
                                batchStride,
                                rowMajA,
                                rowMajB,
                                rowMajC,
                                transA,
                                transB);
        }

        hipblasLtErr = hipblasLtMatrixTransformDescDestroy(desc);
        hipblasLtErr = hipblasLtDestroy(handle);
        hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutA);
        hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutB);
        hipblasLtErr = hipblasLtMatrixLayoutDestroy(layoutC);
    }

    hipErr = hipSetDevice(curDevice);
    EXPECT_EQ(hipErr, hipSuccess);
}

INSTANTIATE_TEST_SUITE_P(
    AllCombinations,
    MatrixTransformTest,
    ::testing::Combine(::testing::ValuesIn({int64_t(1), int64_t(127), int64_t(1024)}),
                       ::testing::ValuesIn({int64_t(1), int64_t(127), int64_t(1024)}),
                       ::testing::ValuesIn({HIP_R_32F, HIP_R_16F, HIP_R_16BF, HIP_R_8I, HIP_R_32I}),
                       ::testing::ValuesIn({HIP_R_32F}),
                       ::testing::ValuesIn({HIPBLAS_OP_N, HIPBLAS_OP_T}),
                       ::testing::ValuesIn({HIPBLAS_OP_N, HIPBLAS_OP_T}),
                       ::testing::ValuesIn({HIPBLASLT_ORDER_ROW, HIPBLASLT_ORDER_COL}),
                       ::testing::ValuesIn({HIPBLASLT_ORDER_ROW, HIPBLASLT_ORDER_COL}),
                       ::testing::ValuesIn({HIPBLASLT_ORDER_ROW, HIPBLASLT_ORDER_COL})));

namespace
{
    template <typename DType, typename ScaleType>
    void runNullOperandTransform(bool        nullA,
                                 hipDataType datatype,
                                 hipDataType scaleDatatype,
                                 int32_t     batchSize)
    {
        constexpr int64_t m           = 64;
        constexpr int64_t n           = 64;
        constexpr auto    op          = HIPBLAS_OP_N;
        constexpr auto    orderX      = HIPBLASLT_ORDER_ROW;
        constexpr auto    orderC      = HIPBLASLT_ORDER_COL;
        const int64_t     batchStride = m * n;
        const uint32_t    ldX         = getLeadingDimSize<true>(m, n);
        const uint32_t    ldC         = getLeadingDimSize<false>(m, n);
        ScaleType         scale       = ScaleType(1.0f);

        auto inputs = makeMatrixTransformIOPtr(datatype, m, n, batchSize);
        ASSERT_NE(inputs, nullptr);
        void* dX = inputs->getBuf(nullA ? 1 : 0);
        void* dC = inputs->getBuf(2);
        ASSERT_EQ(hipMemset(dC, 0x7F, m * n * batchSize * inputs->elemNumBytes()), hipSuccess);

        hipblasLtMatrixTransformDesc_t desc;
        ASSERT_EQ(hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype),
                  HIPBLAS_STATUS_SUCCESS);
        hipblasLtPointerMode_t pMode = HIPBLASLT_POINTER_MODE_HOST;
        ASSERT_EQ(hipblasLtMatrixTransformDescSetAttribute(
                      desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE, &pMode, sizeof(pMode)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixTransformDescSetAttribute(
                      desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &op, sizeof(op)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixTransformDescSetAttribute(
                      desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &op, sizeof(op)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatrixLayout_t layoutX, layoutC;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutX, datatype, m, n, ldX),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC),
                  HIPBLAS_STATUS_SUCCESS);
        for(auto [layout, order] : {std::make_pair(layoutX, orderX), std::make_pair(layoutC, orderC)})
        {
            ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          layout, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(layout,
                                                        HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                        &batchSize,
                                                        sizeof(batchSize)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(layout,
                                                        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                        &batchStride,
                                                        sizeof(batchStride)),
                      HIPBLAS_STATUS_SUCCESS);
        }

        hipblasLtHandle_t handle{};
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        hipblasStatus_t status;
        if(nullA)
        {
            status = hipblasLtMatrixTransform(
                handle, desc, nullptr, nullptr, nullptr, &scale, dX, layoutX, dC, layoutC, nullptr);
        }
        else
        {
            status = hipblasLtMatrixTransform(
                handle, desc, &scale, dX, layoutX, nullptr, nullptr, nullptr, dC, layoutC, nullptr);
        }
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        EXPECT_EQ(hipblasLtMatrixTransformDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layoutX), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layoutC), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);

        if(nullA)
        {
            validation<DType>(dC, nullptr, dX, 0, 1, m, n, 0, ldX, ldC, batchSize, batchStride,
                              true, true, false, false, false);
        }
        else
        {
            validation<DType>(dC, dX, nullptr, 1, 0, m, n, ldX, 0, ldC, batchSize, batchStride,
                              true, true, false, false, false);
        }
    }
}

TEST(MatrixTransformTest, NullA_Half_FloatScale)
{
    runNullOperandTransform<hipblasLtHalf, hipblasLtFloat>(true, HIP_R_16F, HIP_R_32F, 1);
}

TEST(MatrixTransformTest, NullA_Half_HalfScale)
{
    runNullOperandTransform<hipblasLtHalf, hipblasLtHalf>(true, HIP_R_16F, HIP_R_16F, 1);
}

TEST(MatrixTransformTest, NullA_BFloat16_FloatScale)
{
    runNullOperandTransform<hipblasLtBfloat16, hipblasLtFloat>(true, HIP_R_16BF, HIP_R_32F, 1);
}

TEST(MatrixTransformTest, NullA_Float_Batched)
{
    runNullOperandTransform<hipblasLtFloat, hipblasLtFloat>(true, HIP_R_32F, HIP_R_32F, 4);
}

TEST(MatrixTransformTest, NullA_Half_Batched)
{
    runNullOperandTransform<hipblasLtHalf, hipblasLtFloat>(true, HIP_R_16F, HIP_R_32F, 4);
}

TEST(MatrixTransformTest, NullB_Half_HalfScale)
{
    runNullOperandTransform<hipblasLtHalf, hipblasLtHalf>(false, HIP_R_16F, HIP_R_16F, 1);
}

TEST(MatrixTransformTest, NullB_Float_Batched)
{
    runNullOperandTransform<hipblasLtFloat, hipblasLtFloat>(false, HIP_R_32F, HIP_R_32F, 4);
}

TEST(MatrixTransformTest, NullB_Half_Batched)
{
    runNullOperandTransform<hipblasLtHalf, hipblasLtFloat>(false, HIP_R_16F, HIP_R_32F, 4);
}

namespace
{
    struct DeviceBuffer
    {
        void* ptr{};
        ~DeviceBuffer()
        {
            if(ptr)
            {
                (void)hipFree(ptr);
            }
        }
    };

    template <typename DType, typename ScaleType>
    void runStridedBatchTransform(hipDataType datatype,
                                  hipDataType scaleDatatype,
                                  bool        useA,
                                  bool        useB,
                                  int32_t     batchCount)
    {
        constexpr int64_t m       = 64;
        constexpr int64_t n       = 64;
        constexpr int64_t ldA     = 80;
        constexpr int64_t ldB     = 96;
        constexpr int64_t ldC     = 64;
        constexpr int64_t strideA = ldA * n;
        constexpr int64_t strideB = ldB * n;
        constexpr int64_t strideC = ldC * n;
        constexpr auto    op      = HIPBLAS_OP_N;
        const ScaleType   alpha   = ScaleType(1.0f);
        const ScaleType   beta    = ScaleType(2.0f);

        std::vector<DType> hA(strideA * batchCount);
        std::vector<DType> hB(strideB * batchCount);
        for(auto& v : hA)
        {
            v = DType(rand() % 7 - 3);
        }
        for(auto& v : hB)
        {
            v = DType(rand() % 7 - 3);
        }

        DeviceBuffer dA, dB, dC;
        ASSERT_EQ(hipMalloc(&dA.ptr, hA.size() * sizeof(DType)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB.ptr, hB.size() * sizeof(DType)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC.ptr, strideC * batchCount * sizeof(DType)), hipSuccess);
        ASSERT_EQ(hipMemcpy(dA.ptr, hA.data(), hA.size() * sizeof(DType), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(dB.ptr, hB.data(), hB.size() * sizeof(DType), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemset(dC.ptr, 0x7F, strideC * batchCount * sizeof(DType)), hipSuccess);

        hipblasLtMatrixTransformDesc_t desc;
        ASSERT_EQ(hipblasLtMatrixTransformDescCreate(&desc, scaleDatatype),
                  HIPBLAS_STATUS_SUCCESS);
        hipblasLtPointerMode_t pMode = HIPBLASLT_POINTER_MODE_HOST;
        ASSERT_EQ(hipblasLtMatrixTransformDescSetAttribute(
                      desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE, &pMode, sizeof(pMode)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixTransformDescSetAttribute(
                      desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSA, &op, sizeof(op)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixTransformDescSetAttribute(
                      desc, HIPBLASLT_MATRIX_TRANSFORM_DESC_TRANSB, &op, sizeof(op)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatrixLayout_t layoutA{}, layoutB{}, layoutC;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutC, datatype, m, n, ldC),
                  HIPBLAS_STATUS_SUCCESS);
        if(useA)
        {
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutA, datatype, m, n, ldA),
                      HIPBLAS_STATUS_SUCCESS);
        }
        if(useB)
        {
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutB, datatype, m, n, ldB),
                      HIPBLAS_STATUS_SUCCESS);
        }

        auto setBatch = [&](hipblasLtMatrixLayout_t layout, int64_t stride) {
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(layout,
                                                        HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                        &batchCount,
                                                        sizeof(batchCount)),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(layout,
                                                        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                        &stride,
                                                        sizeof(stride)),
                      HIPBLAS_STATUS_SUCCESS);
        };
        setBatch(layoutC, strideC);
        if(useA)
        {
            setBatch(layoutA, strideA);
        }
        if(useB)
        {
            setBatch(layoutB, strideB);
        }

        hipblasLtHandle_t handle{};
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
        const auto status
            = hipblasLtMatrixTransform(handle,
                                       desc,
                                       useA ? &alpha : nullptr,
                                       useA ? dA.ptr : nullptr,
                                       useA ? layoutA : nullptr,
                                       useB ? &beta : nullptr,
                                       useB ? dB.ptr : nullptr,
                                       useB ? layoutB : nullptr,
                                       dC.ptr,
                                       layoutC,
                                       nullptr);
        EXPECT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        EXPECT_EQ(hipblasLtMatrixTransformDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layoutC), HIPBLAS_STATUS_SUCCESS);
        if(useA)
        {
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layoutA), HIPBLAS_STATUS_SUCCESS);
        }
        if(useB)
        {
            EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layoutB), HIPBLAS_STATUS_SUCCESS);
        }
        ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);

        std::vector<DType> hC(strideC * batchCount);
        ASSERT_EQ(hipMemcpy(hC.data(), dC.ptr, hC.size() * sizeof(DType), hipMemcpyDeviceToHost),
                  hipSuccess);

        for(int32_t i = 0; i < batchCount; ++i)
        {
            for(int64_t col = 0; col < n; ++col)
            {
                for(int64_t row = 0; row < m; ++row)
                {
                    float expected = 0.0f;
                    if(useA)
                    {
                        expected += float(alpha) * float(hA[i * strideA + col * ldA + row]);
                    }
                    if(useB)
                    {
                        expected += float(beta) * float(hB[i * strideB + col * ldB + row]);
                    }
                    const float actual = float(hC[i * strideC + col * ldC + row]);
                    if(actual != expected)
                    {
                        FAIL() << "batch " << i << " (row " << row << ", col " << col
                               << "): expected " << expected << ", got " << actual;
                    }
                }
            }
        }
    }
}

TEST(MatrixTransformTest, StridedBatch_NullB_Float)
{
    runStridedBatchTransform<hipblasLtFloat, hipblasLtFloat>(HIP_R_32F, HIP_R_32F, true, false, 4);
}

TEST(MatrixTransformTest, StridedBatch_AllPresent_Float)
{
    runStridedBatchTransform<hipblasLtFloat, hipblasLtFloat>(HIP_R_32F, HIP_R_32F, true, true, 4);
}

TEST(MatrixTransformTest, StridedBatch_AllPresent_Half)
{
    runStridedBatchTransform<hipblasLtHalf, hipblasLtFloat>(HIP_R_16F, HIP_R_32F, true, true, 4);
}

TEST(MatrixTransformTest, StridedBatch_NullA_Float)
{
    runStridedBatchTransform<hipblasLtFloat, hipblasLtFloat>(HIP_R_32F, HIP_R_32F, false, true, 4);
}

TEST(MatrixTransformTest, StridedBatch_NullA_Half)
{
    runStridedBatchTransform<hipblasLtHalf, hipblasLtFloat>(HIP_R_16F, HIP_R_32F, false, true, 4);
}
namespace
{
    size_t transformTypeSize(hipDataType type)
    {
        return type == HIP_R_16F || type == HIP_R_16BF ? 2 : 4;
    }

    void runMismatchedTypeTransform(hipDataType typeA,
                                    hipDataType typeB,
                                    hipDataType typeC,
                                    bool        nullA,
                                    hipblasStatus_t expected)
    {
        constexpr int64_t n         = 16;
        constexpr size_t  guardSize = 4096;
        const size_t      bytesA    = n * n * transformTypeSize(typeA);
        const size_t      bytesB    = n * n * transformTypeSize(typeB);
        const size_t      bytesC    = n * n * transformTypeSize(typeC);

        void* dA = nullptr;
        void* dB = nullptr;
        void* dC = nullptr;
        ASSERT_EQ(hipMalloc(&dA, bytesA), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB, bytesB), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC, bytesC + guardSize), hipSuccess);
        ASSERT_EQ(hipMemset(dA, 0, bytesA), hipSuccess);
        ASSERT_EQ(hipMemset(dB, 0, bytesB), hipSuccess);
        ASSERT_EQ(hipMemset(dC, 0xA5, bytesC + guardSize), hipSuccess);

        hipblasLtHandle_t handle{};
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatrixTransformDesc_t desc{};
        ASSERT_EQ(hipblasLtMatrixTransformDescCreate(&desc, HIP_R_32F), HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatrixLayout_t layoutA{}, layoutB{}, layoutC{};
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutA, typeA, n, n, n), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutB, typeB, n, n, n), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&layoutC, typeC, n, n, n), HIPBLAS_STATUS_SUCCESS);
        const hipblasLtOrder_t order = HIPBLASLT_ORDER_COL;
        for(auto layout : {layoutA, layoutB, layoutC})
        {
            ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                          layout, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
                      HIPBLAS_STATUS_SUCCESS);
        }

        float alpha = 1;
        float beta  = 1;
        auto  status = hipblasLtMatrixTransform(handle,
                                               desc,
                                               &alpha,
                                               nullA ? nullptr : dA,
                                               nullA ? nullptr : layoutA,
                                               &beta,
                                               dB,
                                               layoutB,
                                               dC,
                                               layoutC,
                                               nullptr);
        EXPECT_EQ(status, expected);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<unsigned char> hostC(bytesC + guardSize);
        ASSERT_EQ(hipMemcpy(hostC.data(), dC, hostC.size(), hipMemcpyDeviceToHost), hipSuccess);
        const size_t damaged = std::count_if(hostC.begin() + bytesC, hostC.end(), [](unsigned char c) {
            return c != 0xA5;
        });
        EXPECT_EQ(damaged, 0u);
        if(expected != HIPBLAS_STATUS_SUCCESS)
        {
            const size_t changed = std::count_if(
                hostC.begin(), hostC.begin() + bytesC, [](unsigned char c) { return c != 0xA5; });
            EXPECT_EQ(changed, 0u);
        }

        hipblasLtMatrixLayoutDestroy(layoutA);
        hipblasLtMatrixLayoutDestroy(layoutB);
        hipblasLtMatrixLayoutDestroy(layoutC);
        hipblasLtMatrixTransformDescDestroy(desc);
        hipblasLtDestroy(handle);
        hipFree(dA);
        hipFree(dB);
        hipFree(dC);
    }
}

TEST(MatrixTransformTest, MismatchedTypes_FloatInputs_HalfOutput)
{
    runMismatchedTypeTransform(
        HIP_R_32F, HIP_R_32F, HIP_R_16F, false, HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(MatrixTransformTest, MismatchedTypes_FloatB)
{
    runMismatchedTypeTransform(
        HIP_R_16F, HIP_R_32F, HIP_R_16F, false, HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(MatrixTransformTest, MismatchedTypes_FloatC)
{
    runMismatchedTypeTransform(
        HIP_R_16F, HIP_R_16F, HIP_R_32F, false, HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(MatrixTransformTest, MismatchedTypes_NullA_BAndCDiffer)
{
    runMismatchedTypeTransform(
        HIP_R_16F, HIP_R_16F, HIP_R_32F, true, HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(MatrixTransformTest, MatchingTypes_GuardIntact_Float)
{
    runMismatchedTypeTransform(HIP_R_32F, HIP_R_32F, HIP_R_32F, false, HIPBLAS_STATUS_SUCCESS);
}

TEST(MatrixTransformTest, MatchingTypes_GuardIntact_Half)
{
    runMismatchedTypeTransform(HIP_R_16F, HIP_R_16F, HIP_R_16F, false, HIPBLAS_STATUS_SUCCESS);
}

namespace
{
    struct LargeStrideLayouts
    {
        hipblasLtMatrixTransformDesc_t desc{};
        hipblasLtHandle_t              handle{};
        hipblasLtMatrixLayout_t        a{}, b{}, c{};

        ~LargeStrideLayouts()
        {
            if(a)
            {
                (void)hipblasLtMatrixLayoutDestroy(a);
            }
            if(b)
            {
                (void)hipblasLtMatrixLayoutDestroy(b);
            }
            if(c)
            {
                (void)hipblasLtMatrixLayoutDestroy(c);
            }
            if(desc)
            {
                (void)hipblasLtMatrixTransformDescDestroy(desc);
            }
            if(handle)
            {
                (void)hipblasLtDestroy(handle);
            }
        }
    };

    void setLayoutBatch(hipblasLtMatrixLayout_t layout, int32_t count, int64_t stride)
    {
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)),
                  HIPBLAS_STATUS_SUCCESS);
    }

    void runInt8LargeBatchStride(int64_t strideBC)
    {
        constexpr int64_t n        = 16;
        constexpr int64_t elems    = n * n;
        constexpr int64_t strideA  = elems;
        const size_t      spanBC   = static_cast<size_t>(strideBC) + elems;
        const size_t      required = 2 * spanBC + (size_t(1) << 28);

        size_t freeBytes  = 0;
        size_t totalBytes = 0;
        ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);
        if(freeBytes < required)
        {
            GTEST_SKIP() << "needs " << required << " free device bytes, have " << freeBytes;
        }

        DeviceBuffer dA, dB, dC;
        ASSERT_EQ(hipMalloc(&dA.ptr, 2 * strideA), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB.ptr, spanBC), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC.ptr, spanBC), hipSuccess);

        auto* pB = static_cast<int8_t*>(dB.ptr);
        auto* pC = static_cast<int8_t*>(dC.ptr);
        ASSERT_EQ(hipMemset(dA.ptr, 1, strideA), hipSuccess);
        ASSERT_EQ(hipMemset(static_cast<int8_t*>(dA.ptr) + strideA, 2, strideA), hipSuccess);
        ASSERT_EQ(hipMemset(pB, 3, elems), hipSuccess);
        ASSERT_EQ(hipMemset(pB + strideBC, 4, elems), hipSuccess);
        ASSERT_EQ(hipMemset(pC, 0x7F, elems), hipSuccess);
        ASSERT_EQ(hipMemset(pC + strideBC, 0x7F, elems), hipSuccess);

        LargeStrideLayouts l;
        ASSERT_EQ(hipblasLtMatrixTransformDescCreate(&l.desc, HIP_R_32F), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.a, HIP_R_8I, n, n, n), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.b, HIP_R_8I, n, n, n), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.c, HIP_R_8I, n, n, n), HIPBLAS_STATUS_SUCCESS);
        setLayoutBatch(l.a, 2, strideA);
        setLayoutBatch(l.b, 2, strideBC);
        setLayoutBatch(l.c, 2, strideBC);
        ASSERT_EQ(hipblasLtCreate(&l.handle), HIPBLAS_STATUS_SUCCESS);

        float      alpha  = 1;
        float      beta   = 1;
        const auto status = hipblasLtMatrixTransform(
            l.handle, l.desc, &alpha, dA.ptr, l.a, &beta, dB.ptr, l.b, dC.ptr, l.c, nullptr);
        ASSERT_EQ(status, HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<int8_t> c0(elems), c1(elems);
        ASSERT_EQ(hipMemcpy(c0.data(), pC, elems, hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(c1.data(), pC + strideBC, elems, hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_TRUE(std::all_of(c0.begin(), c0.end(), [](int8_t v) { return v == 4; }));
        EXPECT_TRUE(std::all_of(c1.begin(), c1.end(), [](int8_t v) { return v == 6; }));
    }

    void runBatchMismatch(bool    nullAPointer,
                          int32_t batchA,
                          int32_t batchB,
                          int32_t batchC)
    {
        constexpr int64_t n     = 16;
        constexpr int64_t elems = n * n;
        const int32_t     maxBatch = std::max({batchA, batchB, batchC});
        const size_t      bytes    = elems * maxBatch * sizeof(float);

        DeviceBuffer dA, dB, dC;
        ASSERT_EQ(hipMalloc(&dA.ptr, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB.ptr, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC.ptr, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(dA.ptr, 0, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(dB.ptr, 0, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(dC.ptr, 0x7F, bytes), hipSuccess);

        LargeStrideLayouts l;
        ASSERT_EQ(hipblasLtMatrixTransformDescCreate(&l.desc, HIP_R_32F), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.a, HIP_R_32F, n, n, n), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.b, HIP_R_32F, n, n, n), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.c, HIP_R_32F, n, n, n), HIPBLAS_STATUS_SUCCESS);
        setLayoutBatch(l.a, batchA, elems);
        setLayoutBatch(l.b, batchB, elems);
        setLayoutBatch(l.c, batchC, elems);
        ASSERT_EQ(hipblasLtCreate(&l.handle), HIPBLAS_STATUS_SUCCESS);

        float      alpha  = 1;
        float      beta   = 1;
        const auto status = hipblasLtMatrixTransform(l.handle,
                                                     l.desc,
                                                     &alpha,
                                                     nullAPointer ? nullptr : dA.ptr,
                                                     l.a,
                                                     &beta,
                                                     dB.ptr,
                                                     l.b,
                                                     dC.ptr,
                                                     l.c,
                                                     nullptr);
        EXPECT_EQ(status, HIPBLAS_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<unsigned char> hC(bytes);
        ASSERT_EQ(hipMemcpy(hC.data(), dC.ptr, bytes, hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_TRUE(std::all_of(hC.begin(), hC.end(), [](unsigned char v) { return v == 0x7F; }));
    }

    void runLdOutOfRange(bool bigLdB, bool bigLdC)
    {
        constexpr int64_t n     = 16;
        constexpr int64_t elems = n * n;
        constexpr int64_t big   = int64_t(1) << 32;
        const size_t      bytes = elems * sizeof(float);

        DeviceBuffer dA, dB, dC;
        ASSERT_EQ(hipMalloc(&dA.ptr, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dB.ptr, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC.ptr, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(dA.ptr, 0, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(dB.ptr, 0, bytes), hipSuccess);
        ASSERT_EQ(hipMemset(dC.ptr, 0x7F, bytes), hipSuccess);

        LargeStrideLayouts l;
        ASSERT_EQ(hipblasLtMatrixTransformDescCreate(&l.desc, HIP_R_32F), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.a, HIP_R_32F, n, n, n), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.b, HIP_R_32F, n, n, bigLdB ? big : n),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&l.c, HIP_R_32F, n, n, bigLdC ? big : n),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtCreate(&l.handle), HIPBLAS_STATUS_SUCCESS);

        float      alpha  = 1;
        float      beta   = 1;
        const auto status = hipblasLtMatrixTransform(
            l.handle, l.desc, &alpha, dA.ptr, l.a, &beta, dB.ptr, l.b, dC.ptr, l.c, nullptr);
        EXPECT_EQ(status, HIPBLAS_STATUS_INVALID_VALUE);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<unsigned char> hC(bytes);
        ASSERT_EQ(hipMemcpy(hC.data(), dC.ptr, bytes, hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_TRUE(std::all_of(hC.begin(), hC.end(), [](unsigned char v) { return v == 0x7F; }));
    }
}

TEST(MatrixTransformTest, LargeBatchStride_Int8_Exactly4G)
{
    runInt8LargeBatchStride(int64_t(1) << 32);
}

TEST(MatrixTransformTest, LargeBatchStride_Int8_Over4G)
{
    runInt8LargeBatchStride((int64_t(1) << 32) + 256);
}

TEST(MatrixTransformTest, BatchMismatch_NullAWithOneBatchAdesc)
{
    runBatchMismatch(true, 1, 2, 2);
}

TEST(MatrixTransformTest, BatchMismatch_PresentAOneBatch)
{
    runBatchMismatch(false, 1, 2, 2);
}

TEST(MatrixTransformTest, BatchMismatch_BroadcastB)
{
    runBatchMismatch(false, 2, 1, 2);
}

TEST(MatrixTransformTest, BatchMismatch_BroadcastC)
{
    runBatchMismatch(false, 2, 2, 1);
}

TEST(MatrixTransformTest, LeadingDimension_OutOfUint32Range_B)
{
    runLdOutOfRange(true, false);
}

TEST(MatrixTransformTest, LeadingDimension_OutOfUint32Range_C)
{
    runLdOutOfRange(false, true);
}
