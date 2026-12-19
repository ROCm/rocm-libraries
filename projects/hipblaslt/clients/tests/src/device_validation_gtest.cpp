// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Small tests of HIP observation and memory guards. GEMM coverage lives in YAML;
// numerical counterexamples belong to HostNumerics' verifier tests.
#include "device_validation.hpp"
#include "hipBuffer.hpp"
#include "hip_placement.hpp"
#include "hipblaslt_arguments.hpp"
#include "hipblaslt_test.hpp"
#include <gtest/gtest.h>
#include <hipblaslt/client/FreivaldsCheck.hpp>
#include <hipblaslt/client/FreivaldsDevice.hpp>
#include <hipblaslt/hostnumerics/Types.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    // Element conversions in these tests truncate and wrap, as a C++ cast does.
    constexpr roc::hostnumerics::ScalarConversionOptions truncateAndWrap{
        roc::hostnumerics::IntegerRounding::TowardZero,
        roc::hostnumerics::IntegerOverflow::ModuloWrap};

    namespace hn = roc::hostnumerics;
    constexpr std::array types{HIP_R_32F,
                               HIP_R_64F,
                               HIP_R_16F,
                               HIP_R_16BF,
                               HIP_R_32I,
                               HIP_R_8I,
                               HIP_R_8F_E4M3,
                               HIP_R_8F_E5M2,
                               HIP_R_8F_E4M3_FNUZ,
                               HIP_R_8F_E5M2_FNUZ};

    struct Stream
    {
        hipStream_t value{};
        Stream()
        {
            if(hipStreamCreateWithFlags(&value, hipStreamNonBlocking) != hipSuccess)
                throw std::runtime_error("could not create test stream");
        }
        ~Stream()
        {
            (void)hipStreamDestroy(value);
        }
        Stream(const Stream&) = delete;
        Stream& operator=(const Stream&) = delete;
    };

    TEST(FreivaldsDevice_pre_checkin, TypedBatchesLocateFiniteCorruption)
    {
        const Stream     stream;
        constexpr size_t m = 7, n = 11, k = 3, ld = 10, stride = 120, batches = 2;
        for(auto apiType : types)
        {
            SCOPED_TRACE(int(apiType));
            const auto type = hipblaslt::hostnumerics::scalarType(apiType);
            hn::Tensor stored(type, hn::Layout(hn::Shape{batches, m, n}, {stride, 1, ld}, 0));
            std::vector<hn::FreivaldsPlan>    plans;
            const hn::ScalarConversionOptions conversion{hn::IntegerRounding::TowardZero,
                                                         hn::IntegerOverflow::Saturate,
                                                         hn::FloatingRounding::NearestEven,
                                                         hn::FloatingSourcePrecision::Float32,
                                                         hn::FloatingOverflow::FormatDefault,
                                                         hn::E8M0Underflow::Nearest};
            for(size_t batch = 0; batch < batches; ++batch)
            {
                hn::Tensor a(hn::ScalarType::Float32, hn::Shape{m, k});
                hn::Tensor b(hn::ScalarType::Float32, hn::Shape{k, n});
                for(size_t i = 0; i < m; ++i)
                    for(size_t z = 0; z < k; ++z)
                        a.storeFrom({i, z}, int(i + z + batch) - 3, truncateAndWrap);
                for(size_t z = 0; z < k; ++z)
                    for(size_t j = 0; j < n; ++j)
                        b.storeFrom({z, j}, int((z + j) % 3) - 1, truncateAndWrap);
                // Independent scalar oracle; the observer never launches a GEMM.
                for(size_t i = 0; i < m; ++i)
                    for(size_t j = 0; j < n; ++j)
                    {
                        int sum = 0;
                        for(size_t z = 0; z < k; ++z)
                            sum += (int(i + z + batch) - 3) * (int((z + j) % 3) - 1);
                        stored.storeFrom({batch, i, j}, sum, conversion);
                    }
                auto prepared = hn::prepareFreivalds(
                    a,
                    b,
                    hn::MatmulOptions{roc::hostnumerics::ScalarType::Float32},
                    hn::EpilogueOptions{roc::hostnumerics::ScalarType::Float32},
                    type,
                    0,
                    {});
                ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(prepared));
                plans.push_back(std::get<hn::FreivaldsPlan>(std::move(prepared)));
            }
            const auto      bytes = stored.rawEncodedBackingStorage();
            HipDeviceBuffer device(apiType, bytes.size() / device_element_size(apiType));
            ASSERT_EQ(
                hipMemcpyAsync(
                    device.buf(), bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream.value),
                hipSuccess);
            const DeviceMatrix matrix{device.buf(), apiType, m, n, ld, stride};
            auto               report = verify_freivalds_device(matrix, plans, stream.value);
            ASSERT_TRUE(report.passed) << report.message;
            EXPECT_EQ(report.statistics.checked_elements, batches * m * n);
            ASSERT_EQ(corrupt_element_device(matrix, 1, 3, 7, stream.value), hipSuccess);
            report = verify_freivalds_device(matrix, plans, stream.value);
            EXPECT_FALSE(report.passed);
            EXPECT_NE(report.message.find("batch 1, row 3, col 7"), std::string::npos)
                << report.message;
            ASSERT_EQ(fill_sentinel_device(
                          device.as<char>() + (stride + 3 + 7 * ld) * device_element_size(apiType),
                          apiType,
                          1,
                          stream.value),
                      hipSuccess);
            EXPECT_FALSE(verify_freivalds_device(matrix, plans, stream.value).passed);
        }
    }

    TEST(FreivaldsDevice_pre_checkin, BFloat16RoundingMatchesHostAtTies)
    {
        const Stream stream;
        // BF16 spacing is four here: retain both a tie and rounding away from truncation.
        for(const auto& values :
            {std::array{603, 604, 600}, std::array{602, 600, 604}, std::array{-603, -604, -600}})
        {
            hn::Tensor a(hn::ScalarType::Float32, hn::Shape{1, 1});
            hn::Tensor b(hn::ScalarType::Float32, hn::Shape{1, 1});
            a.storeFrom({0, 0}, values[0], truncateAndWrap);
            b.storeFrom({0, 0}, 1, truncateAndWrap);
            const auto prepared = hn::prepareFreivalds(a,
                                                       b,
                                                       hn::MatmulOptions{hn::ScalarType::Float32},
                                                       hn::EpilogueOptions{hn::ScalarType::Float32},
                                                       hn::ScalarType::BFloat16,
                                                       0,
                                                       {});
            ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(prepared));
            const std::array plans{std::get<hn::FreivaldsPlan>(prepared)};
            hn::Tensor       stored(hn::ScalarType::BFloat16, hn::Shape{1, 1});
            HipDeviceBuffer  device(HIP_R_16BF, size_t(1));
            for(bool correct : {true, false})
            {
                stored.storeFrom({0, 0}, values[correct ? 1 : 2], truncateAndWrap);
                const auto bytes = stored.rawEncodedBackingStorage();
                ASSERT_EQ(hipMemcpyAsync(device.buf(),
                                         bytes.data(),
                                         bytes.size(),
                                         hipMemcpyHostToDevice,
                                         stream.value),
                          hipSuccess);
                const auto host = plans[0].check(stored, std::numeric_limits<size_t>::max(), {});
                const auto observed = verify_freivalds_device(
                    {device.buf(), HIP_R_16BF, 1, 1, 1, 1}, plans, stream.value);
                EXPECT_EQ(host.status,
                          correct ? hn::VerificationStatus::Passed
                                  : hn::VerificationStatus::Mismatch);
                EXPECT_EQ(observed.passed, correct) << observed.message;
                if(!correct)
                    EXPECT_NE(observed.message.find("row 0, col 0"), std::string::npos);
            }
        }
    }

    TEST(FreivaldsDevice_pre_checkin, IntegerSaturationAndSentinelMatchHost)
    {
        const Stream                stream;
        hn::Tensor                  a(hn::ScalarType::Int8, hn::Layout(hn::Shape{4, 2}, {1, 4}, 0));
        hn::Tensor                  b(hn::ScalarType::Int8, hn::Shape{2, 1});
        const std::array<int8_t, 8> inputs{100, -100, -1, 2, 100, -100, 0, 3};
        std::memcpy(a.rawEncodedBackingStorage().data(), inputs.data(), inputs.size());
        b.storeFrom({0, 0}, 1, truncateAndWrap);
        b.storeFrom({1, 0}, 1, truncateAndWrap);
        const auto prepared = hn::prepareFreivalds(a,
                                                   b,
                                                   hn::MatmulOptions{hn::ScalarType::Int32},
                                                   hn::EpilogueOptions{hn::ScalarType::Int32},
                                                   hn::ScalarType::Int8,
                                                   0,
                                                   {});
        ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(prepared));
        const std::array plans{std::get<hn::FreivaldsPlan>(prepared)};
        hn::Tensor       stored(hn::ScalarType::Int8, hn::Shape{4, 1});
        HipDeviceBuffer  device(HIP_R_8I, size_t(4));
        for(const auto& output : {std::array<int8_t, 4>{127, -128, -1, 5},
                                  std::array<int8_t, 4>{126, -128, -1, 5},
                                  std::array<int8_t, 4>{127, -128, -128, 5}})
        {
            const bool correct = output[0] == 127 && output[2] == -1;
            std::memcpy(stored.rawEncodedBackingStorage().data(), output.data(), output.size());
            ASSERT_EQ(hipMemcpyAsync(device.buf(),
                                     output.data(),
                                     output.size(),
                                     hipMemcpyHostToDevice,
                                     stream.value),
                      hipSuccess);
            EXPECT_EQ(plans[0].check(stored, std::numeric_limits<size_t>::max(), {}).status,
                      correct ? hn::VerificationStatus::Passed : hn::VerificationStatus::Mismatch);
            const auto observed = verify_freivalds_device(
                {device.buf(), HIP_R_8I, 4, 1, 4, 4}, plans, stream.value);
            EXPECT_EQ(observed.passed, correct) << observed.message;
            if(!correct)
                EXPECT_NE(observed.message.find(output[0] == 126 ? "row 0, col 0" : "row 2, col 0"),
                          std::string::npos);
        }
    }

    TEST(FreivaldsDevice_pre_checkin, Gfx11AccumulationBound_smoke)
    {
        const Stream stream;
        for(auto inputType : {hn::ScalarType::Float16, hn::ScalarType::BFloat16})
            for(auto apiType : {HIP_R_32F, HIP_R_16F, HIP_R_16BF})
            {
                SCOPED_TRACE(int(inputType));
                SCOPED_TRACE(int(apiType));
                hn::Tensor a(inputType, hn::Shape{1, 4}), b(inputType, hn::Shape{4, 1});
                a.storeFrom({0, 0}, -2, truncateAndWrap);
                a.storeFrom({0, 2}, 1, truncateAndWrap);
                a.storeFrom({0, 3}, 1, truncateAndWrap);
                for(size_t k = 0; k < 4; ++k)
                    b.storeFrom({k, 0}, 1, truncateAndWrap);
                auto prepared = hn::prepareFreivalds(
                    a,
                    b,
                    hn::MatmulOptions{roc::hostnumerics::ScalarType::Float32},
                    hn::EpilogueOptions{roc::hostnumerics::ScalarType::Float32},
                    hipblaslt::hostnumerics::scalarType(apiType),
                    0,
                    {});
                ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(prepared));
                const std::vector plans{std::get<hn::FreivaldsPlan>(std::move(prepared))};
                auto              policy = [&](int            architecture,
                                  hn::ScalarType input,
                                  hn::ScalarType compute,
                                  size_t         k = 4) {
                    return hipblaslt::client::freivaldsCheckOptions(
                        architecture, plans.front(), k, input, input, compute);
                };
                // Force the gfx11 policy so this regression also executes on other GPUs.
                const auto options = policy(11, inputType, hn::ScalarType::Float32);
                EXPECT_GT(options.maximumAbsoluteComputationError, 0x1p-23);
                EXPECT_LT(options.maximumAbsoluteComputationError, 0.5);
                EXPECT_EQ(
                    policy(12, inputType, hn::ScalarType::Float32).maximumAbsoluteComputationError,
                    0);
                EXPECT_EQ(policy(11, hn::ScalarType::Float32, hn::ScalarType::Float32)
                              .maximumAbsoluteComputationError,
                          0);
                EXPECT_EQ(
                    policy(11, inputType, hn::ScalarType::Float64).maximumAbsoluteComputationError,
                    0);
                EXPECT_EQ(policy(11, inputType, hn::ScalarType::Float32, 0)
                              .maximumAbsoluteComputationError,
                          0);
                hn::Tensor stored(hipblaslt::hostnumerics::scalarType(apiType), hn::Shape{1, 1});
                // This encoded residual is produced by -2 + 1*1 + 1*1 on gfx11 DOT2.
                stored.storeFrom({0, 0}, 0x1p-23, truncateAndWrap);
                const auto      bytes = stored.rawEncodedBackingStorage();
                HipDeviceBuffer device(apiType, 1);
                ASSERT_EQ(hipMemcpyAsync(device.buf(),
                                         bytes.data(),
                                         bytes.size(),
                                         hipMemcpyHostToDevice,
                                         stream.value),
                          hipSuccess);
                const DeviceMatrix matrix{device.buf(), apiType, 1, 1, 1, 1};
                EXPECT_FALSE(verify_freivalds_device(matrix, plans, stream.value).passed);
                const auto checked
                    = verify_freivalds_device(matrix, plans, stream.value, 1, options);
                EXPECT_TRUE(checked.passed) << checked.message;
                EXPECT_EQ(checked.statistics.recomputed_elements, 1);
                EXPECT_FALSE(checked.statistics.used_host_fallback);
                EXPECT_FALSE(
                    verify_freivalds_device(matrix, plans, stream.value, 0, options).passed);
                ASSERT_EQ(corrupt_element_device(matrix, 0, 0, 0, stream.value), hipSuccess);
                // The helper replaces a nonzero residual with zero, then zero with one.
                ASSERT_EQ(corrupt_element_device(matrix, 0, 0, 0, stream.value), hipSuccess);
                EXPECT_FALSE(
                    verify_freivalds_device(matrix, plans, stream.value, 1, options).passed);
                const auto unsafe = policy(11, inputType, hn::ScalarType::Float32, 1u << 24);
                EXPECT_GE(unsafe.maximumAbsoluteComputationError, 0.5);
                EXPECT_FALSE(
                    verify_freivalds_device(matrix, plans, stream.value, 1, unsafe).passed);
            }
    }

    TEST(FreivaldsDevice_pre_checkin, Encoded16BitValues_smoke)
    {
        const Stream     stream;
        constexpr size_t count = size_t{1} << 16;
        for(auto apiType : {HIP_R_16F, HIP_R_16BF})
        {
            SCOPED_TRACE(int(apiType));
            hn::Tensor stored(hipblaslt::hostnumerics::scalarType(apiType), hn::Shape{count, 1});
            const auto bytes = stored.rawEncodedBackingStorage();
            for(size_t i = 0; i < count; ++i)
            {
                const auto bits = uint16_t(i);
                std::memcpy(bytes.data() + i * sizeof(bits), &bits, sizeof(bits));
            }
            HipDeviceBuffer device(apiType, count);
            ASSERT_EQ(
                hipMemcpyAsync(
                    device.buf(), bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream.value),
                hipSuccess);
            hn::FreivaldsRequest request;
            request.shape              = stored.shape();
            request.outputType         = stored.type();
            request.fastMagnitudeLimit = 2048;
            request.maximumExceptions  = count;
            request.rightProbe = hn::Tensor(uint64_t{1}).reshapeSharingStorage(hn::Shape{1});
            request.leftProbe  = hn::Tensor(hn::ScalarType::UInt64, hn::Shape{count});
            for(size_t i = 0; i < count; ++i)
                request.leftProbe.storeFrom({i}, uint64_t{1}, truncateAndWrap);
            const auto result = hipblaslt::client::observeFreivalds(
                request, device.buf(), stored.layout(), stream.value);
            const auto* observed = std::get_if<hn::FreivaldsObservation>(&result.output);
            ASSERT_NE(observed, nullptr);
            ASSERT_TRUE(observed->complete);
            EXPECT_EQ(observed->checkedElements, count);
            std::vector<bool> exceptional(count);
            for(const auto& element : observed->exceptions)
            {
                ASSERT_LT(element.row, count);
                EXPECT_EQ(element.column, 0u);
                EXPECT_FALSE(exceptional[element.row]);
                exceptional[element.row] = true;
                const double expected    = stored.loadAs<double>({element.row, 0}, truncateAndWrap);
                if(std::isnan(expected))
                    EXPECT_TRUE(std::isnan(element.storedValue));
                else
                    EXPECT_EQ(element.storedValue, expected) << "encoded bits " << element.row;
            }
            for(size_t i = 0; i < count; ++i)
            {
                const double value = stored.loadAs<double>({i, 0}, truncateAndWrap);
                const bool   exact
                    = std::fabs(value) < request.fastMagnitudeLimit && std::trunc(value) == value;
                EXPECT_EQ(exceptional[i], !exact) << "encoded bits " << i;
                EXPECT_EQ(observed->rowSums.loadAs<uint64_t>({i}, truncateAndWrap),
                          exact ? hn::freivaldsResidue(int64_t(value)) : 0u)
                    << "encoded bits " << i;
            }
        }
    }

    TEST(FreivaldsDevice_pre_checkin, LayoutsFallbackAndExceptionBudget)
    {
        const Stream     stream;
        const hn::Shape  shape{7, 11};
        const hn::Tensor a(hn::ScalarType::Float32, hn::Shape{7, 0});
        const hn::Tensor b(hn::ScalarType::Float32, hn::Shape{0, 11});
        hn::Tensor       expected(hn::ScalarType::Float32, shape);
        for(size_t i = 0; i < 7; ++i)
            for(size_t j = 0; j < 11; ++j)
                expected.storeFrom({i, j}, int((i + j) % 5) - 2, truncateAndWrap);
        hn::EpilogueOptions epilogue(hn::ScalarType::Float32);
        epilogue.addend = expected;
        for(auto type : {hn::ScalarType::Float32, hn::ScalarType::Float8E4M3})
            for(const auto& layout : {hn::Layout(shape, {1, 10}, 3),
                                      hn::Layout(shape, {13, 1}, 3),
                                      hn::Layout(shape, {-1, 10}, 9),
                                      hn::Layout(shape, {3, 25}, 3)})
            {
                const auto prepared = hn::prepareFreivalds(
                    a,
                    b,
                    hn::MatmulOptions{roc::hostnumerics::ScalarType::Float32},
                    epilogue,
                    type,
                    0,
                    {});
                ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(prepared));
                const auto&     plan   = std::get<hn::FreivaldsPlan>(prepared);
                auto            stored = expected.copyConvertedTo(type, layout, truncateAndWrap);
                const auto      bytes  = stored.rawEncodedBackingStorage();
                HipDeviceBuffer device(HIP_R_8I, bytes.size());
                for(bool corrupt : {false, true})
                {
                    if(corrupt)
                        stored.storeFrom({3, 7},
                                         expected.loadAs<float>({3, 7}, truncateAndWrap) + 1,
                                         truncateAndWrap);
                    ASSERT_EQ(hipMemcpyAsync(device.buf(),
                                             bytes.data(),
                                             bytes.size(),
                                             hipMemcpyHostToDevice,
                                             stream.value),
                              hipSuccess);
                    const auto observation = hipblaslt::client::observeFreivalds(
                        plan.copyRequest(), device.buf(), layout, stream.value);
                    const auto check = std::visit(
                        [&](const auto& output) {
                            return plan.check(output, std::numeric_limits<size_t>::max(), {});
                        },
                        observation.output);
                    EXPECT_EQ(check.status,
                              corrupt ? hn::VerificationStatus::Mismatch
                                      : hn::VerificationStatus::Passed);
                    EXPECT_EQ(check.checkedElements, size_t(77));
                    EXPECT_EQ(std::holds_alternative<hn::Tensor>(observation.output),
                              type == hn::ScalarType::Float8E4M3);
                }
            }
        // A saturated integer output requires exact recomputation. Exhausting the
        // exception budget must fail, even if the stored value is correct.
        hn::Tensor largeA(256.0f), one(1.0f);
        const auto prepared
            = hn::prepareFreivalds(largeA.reshapeSharingStorage(hn::Shape{1, 1}),
                                   one.reshapeSharingStorage(hn::Shape{1, 1}),
                                   hn::MatmulOptions{roc::hostnumerics::ScalarType::Float32},
                                   hn::EpilogueOptions{roc::hostnumerics::ScalarType::Float32},
                                   hn::ScalarType::Int8,
                                   0,
                                   {});
        ASSERT_TRUE(std::holds_alternative<hn::FreivaldsPlan>(prepared));
        const std::array plans{std::get<hn::FreivaldsPlan>(prepared)};
        HipDeviceBuffer  device(HIP_R_8I, size_t(1));
        ASSERT_EQ(hipMemsetAsync(device.buf(), 127, 1, stream.value), hipSuccess);
        const DeviceMatrix matrix{device.buf(), HIP_R_8I, 1, 1, 1, 1};
        EXPECT_TRUE(verify_freivalds_device(matrix, plans, stream.value).passed);
        EXPECT_FALSE(verify_freivalds_device(matrix, plans, stream.value, 0).passed);
    }

    TEST(FreivaldsDevice_pre_checkin, AuxiliaryCopiesAndFailures)
    {
        const Stream               stream;
        const std::array<float, 4> e{-2, 0, 3, 7}, d{0, 0, 3, 7};
        HipDeviceBuffer            de(HIP_R_32F, e.size()), dd(HIP_R_32F, d.size());
        ASSERT_EQ(
            hipMemcpyAsync(de.buf(), e.data(), sizeof(e), hipMemcpyHostToDevice, stream.value),
            hipSuccess);
        ASSERT_EQ(
            hipMemcpyAsync(dd.buf(), d.data(), sizeof(d), hipMemcpyHostToDevice, stream.value),
            hipSuccess);
        const DeviceMatrix em{de.buf(), HIP_R_32F, 2, 2, 2, 4};
        const DeviceMatrix dm{dd.buf(), HIP_R_32F, 2, 2, 2, 4};
        double             maximum = 0;
        EXPECT_TRUE(
            verify_activation_device(dm, em, 1, 1, 1, hn::ReluActivation{}, stream.value, &maximum)
                .passed);
        EXPECT_EQ(maximum, 7);
        EXPECT_EQ(recover_amax_device(dm, 1, 1, stream.value), 7);
        ASSERT_EQ(corrupt_element_device(dm, 0, 1, 1, stream.value), hipSuccess);
        EXPECT_FALSE(
            verify_activation_device(dm, em, 1, 1, 1, hn::ReluActivation{}, stream.value, nullptr)
                .passed);
        auto unsupported = em;
        unsupported.type = HIP_C_32F;
        EXPECT_FALSE(verify_activation_device(
                         dm, unsupported, 1, 1, 1, hn::ReluActivation{}, stream.value, &maximum)
                         .passed);
        EXPECT_TRUE(std::isnan(maximum));
    }

    TEST(DeviceBounds_pre_checkin, TypedPaddingStoresCopiesAndFiniteInjection)
    {
        const Stream     stream;
        constexpr size_t rows = 5, cols = 3, ld = 8, stride = 30, batches = 2, total = 67;
        const auto       logical = [](size_t index) {
            return index / stride < batches && index % stride / ld < cols
                   && index % stride % ld < rows;
        };
        for(auto apiType : types)
        {
            SCOPED_TRACE(int(apiType));
            const auto   type  = hipblaslt::hostnumerics::scalarType(apiType);
            const size_t width = device_element_size(apiType);
            hn::Tensor   host(type, hn::Shape{total});
            for(size_t i = 0; i < total; ++i)
                host.storeFrom({i}, 1, truncateAndWrap);
            const auto         bytes = host.rawEncodedBackingStorage();
            HipDeviceBuffer    device(apiType, total);
            const DeviceMatrix matrix{device.buf(), apiType, rows, cols, ld, stride};
            ASSERT_EQ(
                hipMemcpyAsync(
                    device.buf(), bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream.value),
                hipSuccess);
            ASSERT_EQ(poison_padding_device(matrix, batches, total, stream.value), hipSuccess);
            EXPECT_TRUE(scan_padding_device(matrix, batches, total, true, stream.value).passed);
            ASSERT_EQ(hipMemcpy(bytes.data(), device.buf(), bytes.size(), hipMemcpyDeviceToHost),
                      hipSuccess);
            for(size_t i = 0; i < total; ++i)
                EXPECT_EQ(host.loadAs<double>({i}, truncateAndWrap),
                          logical(i) ? 1 : kPaddingPoisonValue);

            ASSERT_EQ(hipMemsetAsync(device.as<char>() + 36 * width, 0, width, stream.value),
                      hipSuccess);
            const auto badPadding = scan_padding_device(matrix, batches, total, true, stream.value);
            EXPECT_FALSE(badPadding.passed);
            EXPECT_NE(badPadding.message.find("batch 1, row 6, col 0"), std::string::npos);

            ASSERT_EQ(fill_sentinel_device(device.buf(), apiType, total, stream.value), hipSuccess);
            const auto unwritten = scan_padding_device(matrix, batches, total, false, stream.value);
            EXPECT_EQ(unwritten.passed, apiType == HIP_R_8I || apiType == HIP_R_32I);

            ASSERT_EQ(
                poison_padding_device({device.buf(), apiType, 0, 0, 1, 0}, 1, total, stream.value),
                hipSuccess);
            const auto unchanged = count_changed_device(device.buf(), apiType, total, stream.value);
            ASSERT_TRUE(unchanged.ok);
            EXPECT_EQ(unchanged.count, size_t(0));
            ASSERT_EQ(corrupt_element_device(matrix, 1, 3, 2, stream.value), hipSuccess);
            const auto changed = count_changed_device(device.buf(), apiType, total, stream.value);
            EXPECT_TRUE(changed.ok);
            EXPECT_EQ(changed.count, size_t(1));
            EXPECT_EQ(changed.first, size_t(49));
            hn::Tensor compact(type, hn::Shape{batches * rows * cols});
            ASSERT_EQ(copy_matrix_to_host(
                          compact.rawEncodedBackingStorage().data(), matrix, batches, stream.value),
                      hipSuccess);
            for(size_t i = 0; i < batches * rows * cols; ++i)
                EXPECT_EQ(compact.loadAs<double>({i}, truncateAndWrap),
                          i == 28 ? 0 : kPaddingPoisonValue);
        }
    }

    TEST(DeviceBounds_pre_checkin, SentinelModeLocatesUnwrittenAndTailStores)
    {
        const Stream     stream;
        constexpr size_t rows = 5, cols = 3, ld = 8, stride = 30, batches = 2, total = 67;
        for(auto type : types)
        {
            SCOPED_TRACE(int(type));
            hn::Tensor         host(hipblaslt::hostnumerics::scalarType(type), hn::Shape{total});
            const auto         bytes = host.rawEncodedBackingStorage();
            HipDeviceBuffer    device(type, total);
            const DeviceMatrix matrix{device.buf(), type, rows, cols, ld, stride};
            ASSERT_EQ(fill_sentinel_device(device.buf(), type, total, stream.value), hipSuccess);
            ASSERT_EQ(
                hipMemcpyAsync(
                    bytes.data(), device.buf(), bytes.size(), hipMemcpyDeviceToHost, stream.value),
                hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream.value), hipSuccess);
            for(size_t index = 0; index < total; ++index)
                if(index / stride < batches && index % stride / ld < cols
                   && index % stride % ld < rows && index != 33)
                    host.storeFrom({index}, 3, truncateAndWrap);
            ASSERT_EQ(
                hipMemcpyAsync(
                    device.buf(), bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream.value),
                hipSuccess);
            const auto unwritten = scan_padding_device(matrix, batches, total, false, stream.value);
            const bool integer   = type == HIP_R_8I || type == HIP_R_32I;
            EXPECT_EQ(unwritten.passed, integer);
            if(!integer)
                EXPECT_NE(unwritten.message.find("element offset 33"), std::string::npos);
            host.storeFrom({33}, 3, truncateAndWrap);
            ASSERT_EQ(
                hipMemcpyAsync(
                    device.buf(), bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream.value),
                hipSuccess);
            EXPECT_TRUE(scan_padding_device(matrix, batches, total, false, stream.value).passed);
            host.storeFrom({66}, 3, truncateAndWrap);
            ASSERT_EQ(
                hipMemcpyAsync(
                    device.buf(), bytes.data(), bytes.size(), hipMemcpyHostToDevice, stream.value),
                hipSuccess);
            const auto tail = scan_padding_device(matrix, batches, total, false, stream.value);
            EXPECT_FALSE(tail.passed);
            EXPECT_NE(tail.message.find("element offset 66"), std::string::npos);
        }
    }

    TEST(DeviceBounds_pre_checkin, EmptyAndUnsupportedBuffers)
    {
        const Stream stream;
        for(auto type : types)
        {
            const DeviceMatrix empty{nullptr, type, 0, 0, 1, 0};
            EXPECT_EQ(fill_sentinel_device(nullptr, type, 0, stream.value), hipSuccess);
            EXPECT_EQ(poison_padding_device(empty, 1, 0, stream.value), hipSuccess);
            EXPECT_TRUE(scan_padding_device(empty, 1, 0, false, stream.value).passed);
            EXPECT_TRUE(verify_freivalds_device(empty, {}, stream.value).passed);
        }
        const DeviceMatrix unsupported{nullptr, HIP_C_32F, 0, 0, 1, 0};
        EXPECT_EQ(fill_sentinel_device(nullptr, HIP_C_32F, 0, stream.value), hipErrorInvalidValue);
        EXPECT_EQ(poison_padding_device(unsupported, 1, 0, stream.value), hipErrorInvalidValue);
        EXPECT_FALSE(scan_padding_device(unsupported, 1, 0, false, stream.value).passed);
        EXPECT_FALSE(count_changed_device(nullptr, HIP_C_32F, 0, stream.value).ok);
    }

    TEST(DeviceBounds_pre_checkin, PlacementWindowsAndWorkspaceRanges)
    {
        // Leave a mapped tail even when the device uses 4 KiB allocation granules.
        const size_t bytes = (size_t(16) << 20) - 1;
        std::string  why;
        bool         unsupported = false;
        auto         region      = PlacedRegion::create(bytes, 0, HIP_R_8I, &why, &unsupported);
        if(!region && unsupported)
            GTEST_SKIP() << why;
        ASSERT_TRUE(region) << why;
        ASSERT_GT(region->span(), bytes);
        const auto   base = reinterpret_cast<uintptr_t>(region->ptr());
        const size_t room = bytes / 2;
        for(size_t size : {size_t(300), size_t(4096), size_t(1) << 20, size_t(5) << 20, room})
        {
            void* ptr = region->straddle(size, room);
            EXPECT_TRUE(region->crosses(ptr, size));
            const auto address = reinterpret_cast<uintptr_t>(ptr);
            EXPECT_EQ(address % 256, size_t(0));
            EXPECT_GE(address, base);
            EXPECT_LE(address + room, base + bytes);
        }
        EXPECT_TRUE(region->verify_poison("workspace", nullptr).passed);
        // Model an address with its carry dropped. The poison window is mapped
        // exactly 4 GiB below the intended access just past the boundary.
        const auto wrong = region->boundary() + 100 - PlacedRegion::k4GiB;
        int8_t     value = 0;
        ASSERT_EQ(hipMemcpy(&value, reinterpret_cast<void*>(wrong), 1, hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(value, kPaddingPoisonValue);
        ASSERT_EQ(hipMemset(reinterpret_cast<void*>(wrong), 0, 1), hipSuccess);
        EXPECT_FALSE(region->verify_poison("workspace", nullptr).passed);
        ASSERT_EQ(region->fill_poison(nullptr), hipSuccess);
        ASSERT_EQ(hipMemset(reinterpret_cast<void*>(base + bytes), 0, 1), hipSuccess);
        EXPECT_NE(region->verify_poison("workspace", nullptr).message.find("past the end"),
                  std::string::npos);
        EXPECT_FALSE(PlacedRegion::create(4096, 8192, HIP_R_32F, &why, &unsupported));
        EXPECT_FALSE(unsupported);
        EXPECT_NE(why.find("cannot cross"), std::string::npos);
        EXPECT_FALSE(PlacedRegion::create(1 << 20, 100, HIP_R_32F, &why, &unsupported));
        EXPECT_NE(why.find("multiple of the mapping granularity"), std::string::npos);
    }

    TEST(DeviceBounds_pre_checkin, MemoryPreflightNamesTheShortMemory)
    {
        EXPECT_EQ(validation_memory_shortfall(0, 0), "");
        EXPECT_NE(validation_memory_shortfall(size_t(1) << 60, 0).find("of device memory"),
                  std::string::npos);
        EXPECT_NE(validation_memory_shortfall(0, size_t(1) << 60).find("of host memory"),
                  std::string::npos);
    }

    TEST(DeviceBounds_pre_checkin, MemoryPreflightReclaimsOnlyIdleBuffers)
    {
#if HIPBLASLT_TEST_ASAN_BUILD
        GTEST_SKIP() << "ASAN quarantine delays freeing GPU memory.";
#endif
        // Hold one live allocation while returning another to the client pool. The latter
        // is reusable capacity, so it must not make an otherwise fitting case skip.
        auto live = memory_pool<d_memory>::Get(4096);
        ASSERT_NE(live.get(), nullptr);
        ASSERT_EQ(hipMemset(live.get(), 42, live.bytes()), hipSuccess);
        auto cached = memory_pool<d_memory>::Get(size_t(16) << 20);
        ASSERT_NE(cached.get(), nullptr);
        const size_t          capacity = cached.capacity();
        const void*           idle     = cached.get();
        hipPointerAttribute_t attr{};
        ASSERT_EQ(hipPointerGetAttributes(&attr, idle), hipSuccess);
        ASSERT_EQ(attr.type, hipMemoryTypeDevice);
        memory_pool<d_memory>::Restore(cached);
        const size_t cached_bytes = memory_pool<d_memory>::CachedBytes();
        ASSERT_GE(cached_bytes, capacity);
        // Free device memory as only the pool changes it: nothing until it releases its idle
        // buffers. hipMemGetInfo would also count other processes on the GPU (e.g. parallel test
        // shards) allocating between two reads, which made this test flaky.
        auto released = [&](size_t& free) {
            free = cached_bytes - memory_pool<d_memory>::CachedBytes();
            return true;
        };
        EXPECT_EQ(validation_memory_shortfall(capacity / 2, 0, released), "");
        EXPECT_EQ(memory_pool<d_memory>::CachedBytes(), 0u);
        // Released means returned to the device, not just dropped from the pool's list.
        attr = {};
        EXPECT_TRUE(hipPointerGetAttributes(&attr, idle) != hipSuccess
                    || attr.type != hipMemoryTypeDevice);
        unsigned char value = 0;
        ASSERT_EQ(hipMemcpy(&value, live.get(), 1, hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(value, 42);
        memory_pool<d_memory>::Restore(live);
    }

    // The stress and sdc_hunt freivalds cases skip in a run whose filter selects nothing in
    // particular. A stress case runs under any other filter, such as QA's *matmul*. An sdc_hunt
    // case runs only when a positive pattern names sdc_hunt, so *matmul* must skip it.
    TEST(DeviceBounds_pre_checkin, OnDemandFreivaldsCasesRunOnlyOnRequest)
    {
        struct Row
        {
            const char* filter;
            const char* category;
            int8_t      freivalds;
            bool        skipped;
        };
        const std::string saved = ::testing::GTEST_FLAG(filter);
        for(const Row& row :
            std::vector<Row>{{"*matmul*", "sdc_hunt", 1, true},
                             {"*freivalds*", "sdc_hunt", 1, true},
                             {"*stress*", "sdc_hunt", 1, true},
                             {"*", "sdc_hunt", 1, true},
                             {"", "sdc_hunt", 1, true},
                             {"*-*known_bug*", "sdc_hunt", 1, true},
                             {"*-*sdc_hunt*", "sdc_hunt", 1, true},
                             {"*sdc*", "sdc_hunt", 1, true},
                             {"*sdc_hunt*", "sdc_hunt", 1, false},
                             {"*matmul*:*sdc_hunt*", "sdc_hunt", 1, false},
                             {"*matmul*sdc_hunt*-*known_bug*", "sdc_hunt", 1, false},
                             {"*", "stress", 1, true},
                             {"", "stress", 1, true},
                             {"*-*known_bug*", "stress", 1, true},
                             {"*matmul*", "stress", 1, false},
                             {"*threshold*", "stress", 1, false},
                             {"*stress*-*known_bug*", "stress", 1, false},
                             {"*smoke*:*stress*-*known_bug*", "stress", 1, false},
                             {"*", "stress", 0, false},
                             {"*", "sdc_hunt", 0, false},
                             {"*", "nightly", 1, false}})
        {
            ::testing::GTEST_FLAG(filter) = row.filter;
            Arguments arg{};
            std::snprintf(arg.category, sizeof(arg.category), "%s", row.category);
            arg.freivalds = row.freivalds;
            EXPECT_EQ(hipblaslt_skip_on_demand_case(arg), row.skipped)
                << "filter " << row.filter << ", category " << row.category << ", freivalds "
                << int(row.freivalds);
        }
        ::testing::GTEST_FLAG(filter) = saved;
    }

    TEST(DeviceBounds_pre_checkin, PlacedBufferSurvivesVectorGrowth)
    {
        std::string                  why;
        bool                         unsupported = false;
        std::vector<HipDeviceBuffer> buffers;
        buffers.emplace_back(HIP_R_32F, size_t(1 << 20), size_t(0), &why, &unsupported);
        if(!buffers.back().buf() && unsupported)
            GTEST_SKIP() << why;
        ASSERT_TRUE(buffers.back().buf()) << why;
        void* placed = buffers[0].buf();
        for(int n = 0; n < 16; ++n)
            buffers.emplace_back(HIP_R_32F, size_t(1024));
        EXPECT_EQ(buffers[0].buf(), placed);
        ASSERT_TRUE(buffers[0].placement());
        EXPECT_EQ(buffers[0].placement()->ptr(), placed);
        EXPECT_EQ(hipMemset(placed, 0, 4 << 20), hipSuccess);
    }
} // namespace
