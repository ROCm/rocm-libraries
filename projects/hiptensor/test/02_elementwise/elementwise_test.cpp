/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2021-2025 Advanced Micro Devices, Inc. All rights reserved.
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
#include <hiptensor/hiptensor.h>

#include <memory>

#include "ck_tensor_limits.hpp"
#include "common.hpp"
#include "data_types.hpp"
#include "elementwise/elementwise_cpu_reference.hpp"
#include "elementwise_test.hpp"
#include "elementwise_type_dispatch.hpp"
#include "hiptensor_options.hpp"
#include "util.hpp"
#include "utils.hpp"

namespace hiptensor
{
    /*static*/ bool              PermutationTest::mHeaderPrinted = false;
    /*static*/ std::stringstream PermutationTest::sAPILogBuff    = std::stringstream();

    static void logMessage(int32_t logLevel, const char* funcName /*=""*/, const char* msg /*=""*/)
    {
        PermutationTest::sAPILogBuff << msg;
    }

    PermutationTest::PermutationTest()
        : Base()
    {
        reset();

        // Handle our own outputs
        hiptensor::test::silenceLogger();
        hiptensorLoggerSetCallback(logMessage);
    }

    // Kernel run checks. Virtual as different Permutation kernels have different requirements
    // True = run test
    // False = skip test
    bool PermutationTest::checkDevice(hiptensorDataType_t datatype) const
    {
        return isElementwiseTypeSupportedOnDevice(datatype);
    }

    bool PermutationTest::checkSizes() const
    {
        return true;
    }

    void PermutationTest::reset()
    {
        mRepeats          = 1u;
        mRunFlag          = true;
        mValidationResult = false;
        mMaxRelativeError = 0.0;

        mElapsedTimeMs = mTotalGFlops = mMeasuredTFlopsPerSec = mTotalGBytes = mGBytesPerSec = 0.0;
        mBenchReport = test::BenchReport{};
    }

    std::ostream& PermutationTest::printHeader(std::ostream& stream /* = std::cout */) const
    {
        // clang-format off
        stream << "TypeIn, "     // 1
            << "TypeCompute, "          // 2
            << "Operators, "            // 3
            << "LogLevel, "             // 4
            << "Lengths, "              // 5
            << "MemoryLayout, "         // 6
            << "PermutedOrder, "        // 7
            << "Alpha, "                // 8
            << "ElapsedMs, "            // 9
            << "Problem Size(GFlops), " // 10
            << "TFlops/s, "             // 11
            << "TotalGBytes, "          // 12
            << "GBytes/s, "             // 13
            << "Result";                 // 14
        // clang-format on
        return test::printBenchHeader(stream) << std::endl;
    }

    std::ostream& PermutationTest::printKernel(std::ostream& stream) const
    {
        auto param        = Base::GetParam();
        auto testType     = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto alpha        = std::get<4>(param);
        auto operators    = std::get<5>(param);
        auto memoryLayout = std::get<6>(param);

        // clang-format off
        stream << hipTypeToString(testType[0]) << ", "                                              // 1
            << computeTypeToString(convertToComputeType(testType[1])) << ", "                       // 2
            << "[ " << opTypeToString(operators[0]) << "], "                                        // 3
            << logLevelToString(logLevel) << ", ";                                                  // 4
        printContainerInCsv(lengths, stream) << ", ";                                               // 5
        stream << hipMemoryLayoutToString(memoryLayout) << ", ";                                    // 6
        printContainerInCsv(permutedDims, stream) << ", ";                                          // 7
        stream << alpha << ", ";                                                                    // 8
        // clang-format on

        if(!mRunFlag)
        {
            // clang-format off
            stream << "n/a" << ", " // 9
                << "n/a" << ", "    // 10
                << "n/a" << ", "    // 11
                << "n/a" << ", "    // 12
                << "n/a" << ", "    // 13
                << "SKIPPED";        // 14
            test::printBenchColumnsSkipped(stream) << std::endl;
            // clang-format on
        }
        else
        {
            auto isPerformValidation = HiptensorOptions::instance()->performValidation();
            auto result = isPerformValidation ? (mValidationResult ? "PASSED" : "FAILED") : "BENCH";

            // clang-format off
            stream << mElapsedTimeMs << ", "     // 9
                << mTotalGFlops << ", "          // 10
                << mMeasuredTFlopsPerSec << ", " // 11
                << mTotalGBytes << ", "          // 12
                << mGBytesPerSec << ", "         // 13
                << result;                        // 14
            test::printBenchColumns(stream, mBenchReport) << std::endl;
            // clang-format on
        }

        return stream;
    }

    ElementwiseResource* PermutationTest::getResource() const
    {
        return DataStorage::instance().get();
    }

    void PermutationTest::createOperation()
    {
        auto param        = Base::GetParam();
        auto dataTypes    = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto operators    = std::get<5>(param);
        auto memoryLayout = std::get<6>(param);

        auto abDataType      = dataTypes[0];
        auto computeDataType = dataTypes[1];

        auto Aop = operators[0];

        int nDim     = lengths.size();
        int arrDim[] = {'n', 'c', 'w', 'h', 'd', 'm'};

        auto& modeA = mModeA;
        auto& modeB = mModeB;
        modeA.assign(arrDim, arrDim + nDim);
        modeB.clear();
        for(auto dim : permutedDims)
        {
            modeB.push_back(modeA[dim]);
        }

        int                              nmodeA = modeA.size();
        int                              nmodeB = modeB.size();
        std::unordered_map<int, int64_t> extent;
        for(auto [modeIt, i] = std::tuple{modeA.begin(), 0}; modeIt != modeA.end(); ++modeIt, ++i)
        {
            extent[*modeIt] = lengths[i];
        }

        auto& extentA = mExtentA;
        auto& extentB = mExtentB;
        extentA.clear();
        for(auto mode : modeA)
            extentA.push_back(extent[mode]);
        extentB.clear();
        for(auto mode : modeB)
            extentB.push_back(extent[mode]);

        std::vector<int64_t> stridesA
            = memoryLayout == HIPTENSOR_MEMORY_LAYOUT_DEFAULT
                  ? std::vector<int64_t>{}
                  : hiptensor::stridesFromLengths(
                        extentA, memoryLayout == HIPTENSOR_MEMORY_LAYOUT_COLUMN_MAJOR);
        std::vector<int64_t> stridesB
            = memoryLayout == HIPTENSOR_MEMORY_LAYOUT_DEFAULT
                  ? std::vector<int64_t>{}
                  : hiptensor::stridesFromLengths(
                        extentB, memoryLayout == HIPTENSOR_MEMORY_LAYOUT_COLUMN_MAJOR);

        CHECK_HIPTENSOR_ERROR(hiptensorCreate(&mHandle));

        // Keep ERROR/API_TRACE diagnostics but strip PERF_TRACE so the CK backend does not run
        // its internal cold/hot timed loop
        CHECK_HIPTENSOR_ERROR(hiptensorLoggerSetMask(logLevel & ~HIPTENSOR_LOG_LEVEL_PERF_TRACE));

        CHECK_HIPTENSOR_ERROR(
            hiptensorCreateTensorDescriptor(mHandle,
                                            &mDescA,
                                            nmodeA,
                                            extentA.data(),
                                            stridesA.empty() ? nullptr : stridesA.data(),
                                            abDataType,
                                            0));

        CHECK_HIPTENSOR_ERROR(
            hiptensorCreateTensorDescriptor(mHandle,
                                            &mDescB,
                                            nmodeB,
                                            extentB.data(),
                                            stridesB.empty() ? nullptr : stridesB.data(),
                                            abDataType,
                                            0));

        hiptensorComputeDescriptor_t const descCompute = convertToComputeType(computeDataType);
        CHECK_HIPTENSOR_ERROR(hiptensorCreatePermutation(
            mHandle, &mDesc, mDescA, modeA.data(), Aop, mDescB, modeB.data(), descCompute));
    }

    void PermutationTest::destroyOperation()
    {
        if(mDesc)
        {
            CHECK_HIPTENSOR_ERROR(hiptensorDestroyOperationDescriptor(mDesc));
            mDesc = nullptr;
        }
        for(auto* tensor : {&mDescA, &mDescB})
        {
            if(*tensor)
            {
                CHECK_HIPTENSOR_ERROR(hiptensorDestroyTensorDescriptor(*tensor));
                *tensor = nullptr;
            }
        }
        if(mHandle)
        {
            CHECK_HIPTENSOR_ERROR(hiptensorDestroy(mHandle));
            mHandle = nullptr;
        }
    }

    void PermutationTest::SetUp()
    {
        // reset API log buffer
        sAPILogBuff.str(std::string());

        auto param        = Base::GetParam();
        auto dataTypes    = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto alpha        = std::get<4>(param);
        auto operators    = std::get<5>(param);
        auto memoryLayout = std::get<6>(param);

        EXPECT_TRUE((lengths.size() > 1) && (lengths.size() <= 6));
        EXPECT_TRUE((permutedDims.size() > 1) && (permutedDims.size() <= 6));

        EXPECT_EQ(operators.size(), 1); // HIPTENSOR_OP_IDENTITY or HIPTENSOR_OP_NEG
        auto op = operators[0];
        EXPECT_TRUE((op == HIPTENSOR_OP_IDENTITY) || (op == HIPTENSOR_OP_NEG));

        EXPECT_EQ(dataTypes.size(), 2); // {data type, compute type}
        auto abDataType = dataTypes[0];
        EXPECT_TRUE((abDataType == HIPTENSOR_R_16F) || (abDataType == HIPTENSOR_R_16BF)
                    || (abDataType == HIPTENSOR_R_32F) || (abDataType == HIPTENSOR_R_64F));

        mRunFlag &= checkDevice(abDataType);

        if(!mRunFlag)
        {
            GTEST_SKIP();
        }
        else
        {
            createOperation();

            // With the CK backend selected, no plan is created for tensors its kernels cannot
            // address, which the bench configurations include, so such problems are skipped
            // before their storage is allocated. TearDown releases the descriptors.
            if(test::isCkBackendSelected() && exceedsCkTensorLimits(*mDesc))
            {
                GTEST_SKIP() << "Tensor size not supported by the kernels";
            }

            getResource()->setupStorage(
                lengths, abDataType, ElementwiseResource::ElementwiseOp::PERMUTATION);

            // set mPrintElements to true to print element
            mPrintElements = false;
        }
    }

    void PermutationTest::reportResults(std::ostream&       stream,
                                        hiptensorDataType_t dataType,
                                        bool                omitHeader,
                                        bool                omitSkipped,
                                        bool                omitFailed,
                                        bool                omitPassed) const
    {
        if(!omitHeader)
        {
            printHeader(stream);
        }

        // Conditionally print outputs
        if((mRunFlag || !omitSkipped) && (mValidationResult || !omitFailed)
           && (!mValidationResult || !omitPassed))
        {
            printKernel(stream);

            if(mPrintElements)
            {
                auto resource = getResource();
                printElementwiseTensors(stream,
                                        dataType,
                                        resource->getCurrentMatrixElement(),
                                        {{"A", resource->hostInput1().get()},
                                         {"B", resource->hostOutput().get()},
                                         {"ref", resource->hostReference().get()}});
            }
        }
    }

    void PermutationTest::RunKernel()
    {
        auto param        = Base::GetParam();
        auto dataTypes    = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto alpha        = std::get<4>(param);
        auto operators    = std::get<5>(param);
        auto memoryLayout = std::get<6>(param);

        auto abDataType      = dataTypes[0];
        auto computeDataType = dataTypes[1];

        auto Aop = operators[0];

        if(!mRunFlag)
        {
            GTEST_SKIP();
        }
        auto resource = getResource();

        if(mRunFlag)
        {
            /**********************
              B_{w, h, c, n} = 1.0 *  \textsl{IDENTITY}(A_{c, n, h, w})
             **********************/

            double alphaValue{};
            if(!writeElementwiseScalar(alphaValue, computeDataType, alpha))
            {
                FAIL() << "Unexpected compute data type: " << computeDataType;
            }

            auto const  handle  = mHandle;
            auto const& modeA   = mModeA;
            auto const& modeB   = mModeB;
            auto const& extentA = mExtentA;
            auto const& extentB = mExtentB;
            auto const  descA   = mDescA;
            auto const  descB   = mDescB;
            auto const  desc    = mDesc;

            const hiptensorAlgo_t     algo = HIPTENSOR_ALGO_DEFAULT;
            hiptensorPlanPreference_t planPref;
            CHECK_HIPTENSOR_ERROR(
                hiptensorCreatePlanPreference(handle, &planPref, algo, HIPTENSOR_JIT_MODE_NONE));

            /**************************
            * Disable Plan Cache for tests
            ***************************/
            const hiptensorCacheMode_t cacheMode = HIPTENSOR_CACHE_MODE_NONE;
            CHECK_HIPTENSOR_ERROR(
                hiptensorPlanPreferenceSetAttribute(handle,
                                                    planPref,
                                                    HIPTENSOR_PLAN_PREFERENCE_CACHE_MODE,
                                                    &cacheMode,
                                                    sizeof(hiptensorCacheMode_t)));

            hiptensorPlan_t plan = nullptr;
            auto            planStatus = test::createPlanTimed(
                handle, &plan, desc, planPref, 0 /* workspaceSizeLimit */, mBenchReport.planMs);
            // No plan is created for tensors the CK kernels cannot address. SetUp skips them when
            // CK is selected; with another backend selected, they reach CK here if that backend
            // declines them. TearDown releases the descriptors.
            if(planStatus == HIPTENSOR_STATUS_NOT_SUPPORTED && exceedsCkTensorLimits(*desc))
            {
                CHECK_HIPTENSOR_ERROR(hiptensorDestroyPlanPreference(planPref));
                GTEST_SKIP() << "Tensor size not supported by the kernels";
            }
            CHECK_HIPTENSOR_ERROR(planStatus);

            // Operand copies the timing loop cycles through when flushing caches. Copy 0 is
            // the resource's tensors, which the first call uses and validation reads.
            std::vector<std::pair<void*, size_t>> operands
                = {{resource->deviceInput1().get(), test::packedBytes(extentA, abDataType)},
                   {resource->deviceOutput().get(), test::packedBytes(extentB, abDataType)}};
            std::vector<size_t> operandBytes;
            for(auto const& operand : operands)
            {
                operandBytes.push_back(operand.second);
            }
            auto rotating = std::make_unique<test::RotatingBuffers>(
                operands, test::flushCopyCount(operandBytes));
            mBenchReport.operandCopies = rotating->copies();

            auto& opts = HiptensorOptions::instance();
            // Untimed cold calls (clock ramp-up, first-call JIT), then timed calls, each
            // between two events.
            mBenchReport.timing = test::timeLaunches(
                [&](int32_t call) {
                    CHECK_HIPTENSOR_ERROR(hiptensorPermute(handle,
                                                           plan,
                                                           &alphaValue,
                                                           rotating->get(0, call),
                                                           rotating->get(1, call),
                                                           nullptr /* stream */));
                },
                opts->coldRuns(),
                opts->hotRuns(),
                test::minBenchMs());
            // Free the copies before validation, which allocates a reference output.
            rotating.reset();
            // Read after the calls: a backend may select the kernel at the first execution.
            mBenchReport.kernel = test::planKernelInfo(plan);

            size_t sizeA = std::accumulate(extentA.begin(),
                                           extentA.end(),
                                           size_t(hiptensorDataTypeSize(abDataType)),
                                           std::multiplies<size_t>());

            size_t sizeB = std::accumulate(extentB.begin(),
                                           extentB.end(),
                                           size_t(hiptensorDataTypeSize(abDataType)),
                                           std::multiplies<size_t>());

            mElapsedTimeMs        = mBenchReport.timing.meanMs;
            mTotalGFlops          = 2.0 * (resource->getCurrentMatrixElement()) * 1e-9;
            mMeasuredTFlopsPerSec = mTotalGFlops / mElapsedTimeMs;

            mTotalGBytes = sizeA + sizeB;
            mTotalGBytes /= 1e9;
            mGBytesPerSec = mTotalGBytes / (mElapsedTimeMs * 1e-3);

            mBenchReport.footprintBytes = sizeA + sizeB;
            mBenchReport.problemClass
                = test::permutationClass(modeA, modeB, test::isRowMajor(memoryLayout));

            auto& testOptions = HiptensorOptions::instance();

            // The host output only feeds the CPU comparison and the element dump.
            if(mPrintElements && !testOptions->performValidation())
            {
                resource->copyOutputToHost();
            }

            if(testOptions->performValidation())
            {
                resource->copyOutputToHost();

                CHECK_HIPTENSOR_ERROR(
                    hiptensorElementwisePermuteReference(&alphaValue,
                                                         resource->hostInput1().get(),
                                                         descA,
                                                         modeA.data(),
                                                         Aop,
                                                         resource->hostReference().get(),
                                                         descB,
                                                         modeB.data(),
                                                         computeDataType,
                                                         0 /* stream */));

                resource->copyReferenceToDevice();
                std::tie(mValidationResult, mMaxRelativeError)
                    = compareElementwiseOutputWithReference(resource, abDataType, computeDataType);
                EXPECT_TRUE(mValidationResult) << "Max relative error: " << mMaxRelativeError;
            } // if (testOptions->performValidation())

            CHECK_HIPTENSOR_ERROR(hiptensorDestroyPlanPreference(planPref));
            CHECK_HIPTENSOR_ERROR(hiptensorDestroyPlan(plan));
        }

        using Options        = hiptensor::HiptensorOptions;
        auto& loggingOptions = Options::instance();

        if(!loggingOptions->omitCout())
        {
            std::cout << PermutationTest::sAPILogBuff.str();
            reportResults(std::cout,
                          abDataType,
                          mHeaderPrinted,
                          loggingOptions->omitSkipped(),
                          loggingOptions->omitFailed(),
                          loggingOptions->omitPassed());
        }

        if(loggingOptions->logOstream().isOpen())
        {
            loggingOptions->logOstream().fstream() << PermutationTest::sAPILogBuff.str();
        }

        if(loggingOptions->ostream().isOpen())
        {
            reportResults(loggingOptions->ostream().fstream(),
                          abDataType,
                          mHeaderPrinted,
                          loggingOptions->omitSkipped(),
                          loggingOptions->omitFailed(),
                          loggingOptions->omitPassed());
        }

        // Print the header only once
        if(!mHeaderPrinted)
        {
            mHeaderPrinted = true;
        }
    }

    void PermutationTest::TearDown()
    {
        destroyOperation();
    }

} // namespace hiptensor
