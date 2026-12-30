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

#include <algorithm>
#include <memory>

#include "ck_tensor_limits.hpp"
#include "common.hpp"
#include "data_types.hpp"
#include "elementwise/elementwise_cpu_reference.hpp"
#include "elementwise_trinary_op_test.hpp"
#include "elementwise_type_dispatch.hpp"
#include "hiptensor_options.hpp"
#include "util.hpp"
#include "utils.hpp"

namespace hiptensor
{
    /*static*/ bool              ElementwiseTrinaryOpTest::mHeaderPrinted = false;
    /*static*/ std::stringstream ElementwiseTrinaryOpTest::sAPILogBuff    = std::stringstream();

    static void logMessage(int32_t logLevel, const char* funcName /*=""*/, const char* msg /*=""*/)
    {
        ElementwiseTrinaryOpTest::sAPILogBuff << msg;
    }

    ElementwiseTrinaryOpTest::ElementwiseTrinaryOpTest()
        : Base()
    {
        reset();

        // Handle our own outputs
        hiptensor::test::silenceLogger();
        hiptensorLoggerSetCallback(logMessage);
    }

    // Kernel run checks. Virtual as different ElementwiseTrinaryOp kernels have different requirements
    // True = run test
    // False = skip test
    bool ElementwiseTrinaryOpTest::checkDevice(hiptensorDataType_t datatype) const
    {
        return isElementwiseTypeSupportedOnDevice(datatype);
    }

    bool ElementwiseTrinaryOpTest::checkSizes() const
    {
        return true;
    }

    void ElementwiseTrinaryOpTest::reset()
    {
        mRepeats          = 1u;
        mRunFlag          = true;
        mValidationResult = false;
        mMaxRelativeError = 0.0;

        mElapsedTimeMs        = 0.0;
        mTotalGFlops          = 0.0;
        mMeasuredTFlopsPerSec = 0.0;
        mTotalGBytes          = 0.0;
        mGBytesPerSec         = 0.0;
        mBenchReport          = test::BenchReport{};
    }

    std::ostream&
        ElementwiseTrinaryOpTest::printHeader(std::ostream& stream /* = std::cout */) const
    {
        // clang-format off
        stream << "TypeIn, "     // 1
            << "TypeCompute, "          // 2
            << "Operators, "            // 3
            << "LogLevel, "             // 4
            << "Lengths, "              // 5
            << "memoryLayout, "         // 6
            << "PermutedOrder, "        // 7
            << "Alpha, "                // 8
            << "Beta, "                 // 9
            << "Gamma, "                // 10
            << "ElapsedMs, "            // 11
            << "Problem Size(GFlops), " // 12
            << "TFlops/s, "             // 13
            << "TotalGBytes, "          // 14
            << "GBytes/s, "             // 15
            << "Result";                 // 16
        // clang-format on
        return test::printBenchHeader(stream) << std::endl;
    }

    std::ostream& ElementwiseTrinaryOpTest::printKernel(std::ostream& stream) const
    {
        auto param        = Base::GetParam();
        auto testType     = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto alpha        = std::get<4>(param);
        auto beta         = std::get<5>(param);
        auto gamma        = std::get<6>(param);
        auto operators    = std::get<7>(param);
        auto memoryLayout = std::get<8>(param);

        // clang-format off
        stream << hipTypeToString(testType[0]) << ", "                                              // 1
            << computeTypeToString(convertToComputeType(testType[1])) << ", "                       // 2
            << "[ " << opTypeToString(operators[0]) << " " << opTypeToString(operators[1]) << " " << opTypeToString(operators[2]) << " " << opTypeToString(operators[3]) << " " << opTypeToString(operators[4]) << "], " // 3
            << logLevelToString(logLevel) << ", ";                                                  // 4
        printContainerInCsv(lengths, stream) << ", ";                                               // 5
        stream << hipMemoryLayoutToString(memoryLayout) << ", ";                                    // 6
        printContainerInCsv(permutedDims, stream) << ", ";                                          // 7
        stream << alpha << ", ";                                                                    // 8
        stream << beta << ", ";                                                                     // 9
        stream << gamma << ", ";                                                                    // 10
        // clang-format on

        if(!mRunFlag)
        {
            // clang-format off
            stream << "n/a" << ", " // 11
                << "n/a" << ", "    // 12
                << "n/a" << ", "    // 13
                << "n/a" << ", "    // 14
                << "n/a" << ", "    // 15
                << "SKIPPED";        // 16
            test::printBenchColumnsSkipped(stream) << std::endl;
            // clang-format on
        }
        else
        {
            auto isPerformValidation = HiptensorOptions::instance()->performValidation();
            auto result = isPerformValidation ? (mValidationResult ? "PASSED" : "FAILED") : "BENCH";

            // clang-format off
            stream << mElapsedTimeMs << ", "     // 11
                << mTotalGFlops << ", "          // 12
                << mMeasuredTFlopsPerSec << ", " // 13
                << mTotalGBytes << ", "          // 14
                << mGBytesPerSec << ", "         // 15
                << result;                        // 16
            test::printBenchColumns(stream, mBenchReport) << std::endl;
            // clang-format on
        }

        return stream;
    }

    ElementwiseResource* ElementwiseTrinaryOpTest::getResource() const
    {
        return DataStorage::instance().get();
    }

    void ElementwiseTrinaryOpTest::createOperation()
    {
        auto param        = Base::GetParam();
        auto dataTypes    = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto operators    = std::get<7>(param);
        auto memoryLayout = std::get<8>(param);

        auto dataType        = dataTypes[0];
        auto computeDataType = dataTypes[1];

        auto Aop   = operators[0];
        auto Bop   = operators[1];
        auto Cop   = operators[2];
        auto ABop  = operators[3];
        auto ABCop = operators[4];

        int nDim     = lengths.size();
        int arrDim[] = {'n', 'c', 'w', 'h', 'd', 'm'};

        auto& modeA = mModeA;
        auto& modeB = mModeB;
        auto& modeC = mModeC;
        auto& modeD = mModeD;
        modeA.assign(arrDim, arrDim + nDim);
        modeB.assign(arrDim, arrDim + nDim);
        modeC.assign(arrDim, arrDim + nDim);
        modeD.clear();
        for(auto dim : permutedDims)
        {
            modeD.push_back(modeA[dim]);
        }

        int                              nmodeA = modeA.size();
        int                              nmodeB = modeB.size();
        int                              nmodeC = modeC.size();
        int                              nmodeD = modeD.size();
        std::unordered_map<int, int64_t> extent;
        for(int i = 0; i < modeA.size(); i++)
        {
            extent[modeA[i]] = lengths[i];
        }

        auto& extentA = mExtentA;
        auto& extentB = mExtentB;
        auto& extentC = mExtentC;
        auto& extentD = mExtentD;
        extentA.clear();
        for(auto mode : modeA)
            extentA.push_back(extent[mode]);
        extentB = extentA;
        extentC = extentA;
        extentD.clear();
        for(auto mode : modeD)
            extentD.push_back(extent[mode]);

        std::vector<int64_t> stridesIn
            = memoryLayout == HIPTENSOR_MEMORY_LAYOUT_DEFAULT
                  ? std::vector<int64_t>{}
                  : hiptensor::stridesFromLengths(
                        extentA, memoryLayout == HIPTENSOR_MEMORY_LAYOUT_COLUMN_MAJOR);
        std::vector<int64_t> stridesD
            = memoryLayout == HIPTENSOR_MEMORY_LAYOUT_DEFAULT
                  ? std::vector<int64_t>{}
                  : hiptensor::stridesFromLengths(
                        extentD, memoryLayout == HIPTENSOR_MEMORY_LAYOUT_COLUMN_MAJOR);

        CHECK_HIPTENSOR_ERROR(hiptensorCreate(&mHandle));

        // Keep ERROR/API_TRACE diagnostics but strip PERF_TRACE so the CK backend does not run
        // its internal cold/hot timed loop
        CHECK_HIPTENSOR_ERROR(hiptensorLoggerSetMask(logLevel & ~HIPTENSOR_LOG_LEVEL_PERF_TRACE));

        CHECK_HIPTENSOR_ERROR(
            hiptensorCreateTensorDescriptor(mHandle,
                                            &mDescA,
                                            nmodeA,
                                            extentA.data(),
                                            stridesIn.empty() ? nullptr : stridesIn.data(),
                                            dataType,
                                            Aop));

        CHECK_HIPTENSOR_ERROR(
            hiptensorCreateTensorDescriptor(mHandle,
                                            &mDescB,
                                            nmodeB,
                                            extentB.data(),
                                            stridesIn.empty() ? nullptr : stridesIn.data(),
                                            dataType,
                                            Bop));

        CHECK_HIPTENSOR_ERROR(
            hiptensorCreateTensorDescriptor(mHandle,
                                            &mDescC,
                                            nmodeC,
                                            extentC.data(),
                                            stridesIn.empty() ? nullptr : stridesIn.data(),
                                            dataType,
                                            Cop));

        CHECK_HIPTENSOR_ERROR(
            hiptensorCreateTensorDescriptor(mHandle,
                                            &mDescD,
                                            nmodeD,
                                            extentD.data(),
                                            stridesD.empty() ? nullptr : stridesD.data(),
                                            dataType,
                                            HIPTENSOR_OP_IDENTITY));

        const hiptensorComputeDescriptor_t descCompute = convertToComputeType(computeDataType);
        CHECK_HIPTENSOR_ERROR(hiptensorCreateElementwiseTrinary(mHandle,
                                                                &mDesc,
                                                                mDescA,
                                                                modeA.data(),
                                                                Aop,
                                                                mDescB,
                                                                modeB.data(),
                                                                Bop,
                                                                mDescC,
                                                                modeC.data(),
                                                                Cop,
                                                                mDescD,
                                                                modeD.data(),
                                                                ABop,
                                                                ABCop,
                                                                descCompute));
    }

    void ElementwiseTrinaryOpTest::destroyOperation()
    {
        if(mDesc)
        {
            CHECK_HIPTENSOR_ERROR(hiptensorDestroyOperationDescriptor(mDesc));
            mDesc = nullptr;
        }
        for(auto* tensor : {&mDescA, &mDescB, &mDescC, &mDescD})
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

    void ElementwiseTrinaryOpTest::SetUp()
    {
        // reset API log buffer
        sAPILogBuff.str(std::string());

        auto param        = Base::GetParam();
        auto dataTypes    = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto alpha        = std::get<4>(param);
        auto beta         = std::get<5>(param);
        auto gamma        = std::get<6>(param);
        auto operators    = std::get<7>(param);
        auto memoryLayout = std::get<8>(param);

        EXPECT_TRUE((lengths.size() > 1) && (lengths.size() <= 6));
        EXPECT_TRUE((permutedDims.size() > 1) && (permutedDims.size() <= 6));

        EXPECT_EQ(operators.size(), 5);
        EXPECT_TRUE((operators[0] == HIPTENSOR_OP_IDENTITY) || (operators[0] == HIPTENSOR_OP_NEG));
        EXPECT_TRUE((operators[1] == HIPTENSOR_OP_IDENTITY) || (operators[1] == HIPTENSOR_OP_NEG));
        EXPECT_TRUE((operators[2] == HIPTENSOR_OP_IDENTITY) || (operators[2] == HIPTENSOR_OP_NEG));
        EXPECT_TRUE(operators[3] == HIPTENSOR_OP_ADD);
        EXPECT_TRUE(operators[4] == HIPTENSOR_OP_ADD);

        EXPECT_EQ(dataTypes.size(), 2);
        auto dataType = dataTypes[0];

        mRunFlag = mRunFlag && checkDevice(dataType);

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
                lengths, dataType, ElementwiseResource::ElementwiseOp::TRINARY_OP);

            // set mPrintElements to true to print element
            mPrintElements = false;
        }
    }

    void ElementwiseTrinaryOpTest::reportResults(std::ostream&       stream,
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
                                         {"B", resource->hostInput2().get()},
                                         {"C", resource->hostInput3().get()},
                                         {"D", resource->hostOutput().get()},
                                         {"ref", resource->hostReference().get()}});
            }
        }
    }

    void ElementwiseTrinaryOpTest::RunKernel()
    {
        auto param        = Base::GetParam();
        auto dataTypes    = std::get<0>(param);
        auto logLevel     = std::get<1>(param);
        auto lengths      = std::get<2>(param);
        auto permutedDims = std::get<3>(param);
        auto alpha        = std::get<4>(param);
        auto beta         = std::get<5>(param);
        auto gamma        = std::get<6>(param);
        auto operators    = std::get<7>(param);
        auto memoryLayout = std::get<8>(param);

        auto dataType        = dataTypes[0];
        auto computeDataType = dataTypes[1];

        auto Aop   = operators[0];
        auto Bop   = operators[1];
        auto Cop   = operators[2];
        auto ABop  = operators[3];
        auto ABCop = operators[4];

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
            double betaValue{};
            double gammaValue{};
            if(!writeElementwiseScalar(alphaValue, computeDataType, alpha)
               || !writeElementwiseScalar(betaValue, computeDataType, beta)
               || !writeElementwiseScalar(gammaValue, computeDataType, gamma))
            {
                FAIL() << "Unexpected compute data type: " << computeDataType;
            }

            auto const  handle  = mHandle;
            auto const& modeA   = mModeA;
            auto const& modeB   = mModeB;
            auto const& modeC   = mModeC;
            auto const& modeD   = mModeD;
            auto const& extentA = mExtentA;
            auto const& extentB = mExtentB;
            auto const& extentC = mExtentC;
            auto const& extentD = mExtentD;
            auto const  descA   = mDescA;
            auto const  descB   = mDescB;
            auto const  descC   = mDescC;
            auto const  descD   = mDescD;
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
                handle, &plan, desc, planPref, 0 /*workspaceSizeEstimate*/, mBenchReport.planMs);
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
                = {{resource->deviceInput1().get(), test::packedBytes(extentA, dataType)},
                   {resource->deviceInput2().get(), test::packedBytes(extentB, dataType)},
                   {resource->deviceInput3().get(), test::packedBytes(extentC, dataType)},
                   {resource->deviceOutput().get(), test::packedBytes(extentD, dataType)}};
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
                    CHECK_HIPTENSOR_ERROR(hiptensorElementwiseTrinaryExecute(handle,
                                                                             plan,
                                                                             (void*)&alphaValue,
                                                                             rotating->get(0, call),
                                                                             (void*)&betaValue,
                                                                             rotating->get(1, call),
                                                                             (void*)&gammaValue,
                                                                             rotating->get(2, call),
                                                                             rotating->get(3, call),
                                                                             0));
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
                                           size_t(hiptensorDataTypeSize(dataType)),
                                           std::multiplies<size_t>());

            size_t sizeB = std::accumulate(extentB.begin(),
                                           extentB.end(),
                                           size_t(hiptensorDataTypeSize(dataType)),
                                           std::multiplies<size_t>());

            size_t sizeC = std::accumulate(extentC.begin(),
                                           extentC.end(),
                                           size_t(hiptensorDataTypeSize(dataType)),
                                           std::multiplies<size_t>());

            size_t sizeD = std::accumulate(extentD.begin(),
                                           extentD.end(),
                                           size_t(hiptensorDataTypeSize(dataType)),
                                           std::multiplies<size_t>());

            mElapsedTimeMs        = mBenchReport.timing.meanMs;
            mTotalGFlops          = 8.0 * (resource->getCurrentMatrixElement()) * 1e-9;
            mMeasuredTFlopsPerSec = mTotalGFlops / mElapsedTimeMs;

            mTotalGBytes = sizeA + sizeB + sizeC + sizeD;
            mTotalGBytes /= 1e9;
            mGBytesPerSec = mTotalGBytes / (mElapsedTimeMs * 1e-3);

            mBenchReport.footprintBytes = sizeA + sizeB + sizeC + sizeD;
            mBenchReport.problemClass
                = test::permutationClass(modeA, modeD, test::isRowMajor(memoryLayout));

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
                    hiptensorElementwiseTrinaryOpReference(&alphaValue,
                                                           resource->hostInput1().get(),
                                                           descA,
                                                           modeA.data(),
                                                           Aop,
                                                           &betaValue,
                                                           resource->hostInput2().get(),
                                                           descB,
                                                           modeB.data(),
                                                           Bop,
                                                           &gammaValue,
                                                           resource->hostInput3().get(),
                                                           descC,
                                                           modeC.data(),
                                                           Cop,
                                                           resource->hostReference().get(),
                                                           descD,
                                                           modeD.data(),
                                                           ABop,
                                                           ABCop,
                                                           computeDataType,
                                                           0 /* stream */));

                resource->copyReferenceToDevice();
                std::tie(mValidationResult, mMaxRelativeError)
                    = compareElementwiseOutputWithReference(resource, dataType, computeDataType);
                EXPECT_TRUE(mValidationResult) << "Max relative error: " << mMaxRelativeError;
            } // if (testOptions->performValidation())

            CHECK_HIPTENSOR_ERROR(hiptensorDestroyPlanPreference(planPref));
            CHECK_HIPTENSOR_ERROR(hiptensorDestroyPlan(plan));
        }

        using Options        = hiptensor::HiptensorOptions;
        auto& loggingOptions = Options::instance();

        if(!loggingOptions->omitCout())
        {
            std::cout << ElementwiseTrinaryOpTest::sAPILogBuff.str();
            reportResults(std::cout,
                          dataType,
                          mHeaderPrinted,
                          loggingOptions->omitSkipped(),
                          loggingOptions->omitFailed(),
                          loggingOptions->omitPassed());
        }

        if(loggingOptions->logOstream().isOpen())
        {
            loggingOptions->logOstream().fstream() << ElementwiseTrinaryOpTest::sAPILogBuff.str();
        }

        if(loggingOptions->ostream().isOpen())
        {
            reportResults(loggingOptions->ostream().fstream(),
                          dataType,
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

    void ElementwiseTrinaryOpTest::TearDown()
    {
        destroyOperation();
    }

} // namespace hiptensor
