// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "ClientProblemFactory.hpp"
#include "DataInitialization.hpp"
#include "DeviceContext.hpp"
#include "ProgramOptions.hpp"
#include "ReferenceValidator.hpp"
#include "ResultReporter.hpp"
#include "TimingEvents.hpp"

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/FusedA2AKernArg.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    template <typename T>
    void setOption(po::variables_map& args, std::string const& name, T value)
    {
        args[name].value() = std::move(value);
    }

    po::variables_map makeValidatorArgs()
    {
        po::variables_map args;
        setOption(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
        setOption(args, "problem-size", std::vector<std::vector<size_t>>{{64, 64, 1, 64}});
        setOption(args, "strided-batched", true);
        setOption(args, "batch-mode", 0);
        setOption(args, "grouped-gemm", false);
        setOption(args, "sparse", 0);
        setOption(args, "high-precision-accumulate", false);
        setOption(args, "kernel-language", KernelLanguage::Any);
        setOption(args, "performance-metric", PerformanceMetric::DeviceEfficiency);
        setOption(args, "deterministic-mode", false);
        setOption(args, "c-equal-d", false);
        setOption(args, "type", rocisa::DataType::Float);
        setOption(args, "a-type", rocisa::DataType::Float);
        setOption(args, "b-type", rocisa::DataType::Float);
        setOption(args, "c-type", rocisa::DataType::Float);
        setOption(args, "d-type", rocisa::DataType::Float);
        setOption(args, "alpha-type", rocisa::DataType::Float);
        setOption(args, "beta-type", rocisa::DataType::Float);
        setOption(args, "compute-input-type-A", rocisa::DataType::Float);
        setOption(args, "compute-input-type-B", rocisa::DataType::Float);
        setOption(args, "f32-xdl-math-op", rocisa::DataType::Float);
        setOption(args, "activation-compute-type", rocisa::DataType::Float);
        setOption(args, "mx-a-block", 0);
        setOption(args, "mx-b-block", 0);
        setOption(args, "mx-a-type", rocisa::DataType::E8);
        setOption(args, "mx-b-type", rocisa::DataType::E8);
        setOption(args, "mx-scale-format", 0);
        setOption(args, "fused-a2a", FusedA2A::Disabled);
        setOption(args, "metadata-layout", 0);
        setOption(args, "a-ops", TensorOps{});
        setOption(args, "b-ops", TensorOps{});
        setOption(args, "c-ops", TensorOps{});
        setOption(args, "d-ops", TensorOps{});
        setOption(args, "use-e", false);
        setOption(args, "use-gradient", false);
        setOption(args, "output-amaxD", false);
        setOption(args, "use-scaleAB", std::string());
        setOption(args, "use-scaleCD", false);
        setOption(args, "use-bias", 0);
        setOption(args, "bias-source", static_cast<int>(ContractionProblemGemm::TENSOR::D));
        setOption(args, "use-scaleAlphaVec", 0);
        setOption(args, "device-idx", 0);
        setOption(args, "pristine-on-gpu", true);
        setOption(args, "prune-mode", PruneSparseMode::PruneRandom);
        setOption(args, "rotating-buffer-size", 0);
        setOption(args, "rotating-buffer-mode", 0);
        setOption(args, "bounds-check", BoundsCheckMode::Disable);
        setOption(args, "init-a", InitMode::Random);
        setOption(args, "init-b", InitMode::Random);
        setOption(args, "init-c", InitMode::Zero);
        setOption(args, "init-d", InitMode::Zero);
        setOption(args, "init-alpha", InitMode::One);
        setOption(args, "init-beta", InitMode::Zero);
        setOption(args, "num-elements-to-validate", -1);
        setOption(args, "print-valids", false);
        setOption(args, "print-max", 4);
        setOption(args, "print-tensor-a", false);
        setOption(args, "print-tensor-b", false);
        setOption(args, "print-tensor-c", false);
        setOption(args, "print-tensor-d", false);
        setOption(args, "print-tensor-ref", false);
        setOption(args, "print-tensor-bias", false);
        setOption(args, "print-tensor-gate", false);
        setOption(args, "print-tensor-scale-alpha-vec", false);
        setOption(args, "print-tensor-amaxd", false);
        return args;
    }

    // The two logical outputs occupy offsets 5 and 11, leaving five guards in each
    // of the before, inside and after regions. The reference only covers the tensor.
    template <typename T>
    std::pair<bool, std::string> checkGuardedOutput(ReferenceValidator&      validator,
                                                    rocisa::DataType         type,
                                                    const std::array<T, 17>& storage)
    {
        const TensorDescriptor descriptor("D", type, {2}, {6});
        const std::array<T, 7> reference{};
        ::testing::internal::CaptureStdout();
        const bool failed = validator.checkResults(descriptor,
                                                   reference.data(),
                                                   storage.data() + 5,
                                                   storage.size(),
                                                   false,
                                                   roc::hostnumerics::IndexRange::all(2),
                                                   0.0,
                                                   BoundsCheckMode::NaN);
        return {failed, ::testing::internal::GetCapturedStdout()};
    }

    class CapturingReporter : public ResultReporter
    {
    public:
        void reportValue_string(std::string const& key, std::string const& value) override
        {
            strings[key] = value;
        }
        void reportValue_uint(std::string const& key, uint64_t value) override {}
        void reportValue_int(std::string const& key, int64_t value) override {}
        void reportValue_double(std::string const& key, double value) override {}
        void reportValue_sizes(std::string const& key, std::vector<size_t> const& value) override {}
        void reportValue_vecOfSizes(std::string const&                      key,
                                    std::vector<std::vector<size_t>> const& value) override
        {
        }
        void finalizeReport() override {}

        std::map<std::string, std::string> strings;
    };

    class ReferenceInputWriter : public DataInitialization
    {
    public:
        using DataInitialization::DataInitialization;

        void initializeUnitInputs()
        {
            for(int tensor : {ContractionProblemGemm::TENSOR::A, ContractionProblemGemm::TENSOR::B})
            {
                auto& pristine = m_vdata[tensor].pristine.at(rocisa::DataType::Float);
                std::fill_n(
                    static_cast<float*>(pristine.cpuInput.valid.get()), pristine.maxElements, 1.0f);
            }
        }

        void rewriteFirstA(float value, bool publishEpoch)
        {
            // A real host write lets the tests distinguish stale reuse from recomputation.
            static_cast<float*>(m_cpuPtrs[ContractionProblemGemm::TENSOR::A])[0] = value;
            if(publishEpoch)
                ++m_inputEpoch;
        }
    };

    class ReferenceValidatorTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int n = 0;
            if(hipGetDeviceCount(&n) != hipSuccess || n < 1)
                GTEST_SKIP() << "needs a device";
            factory          = std::make_unique<ClientProblemFactory>(args);
            dataInit         = std::make_shared<ReferenceInputWriter>(args, *factory);
            problem          = factory->problems()[0].get();
            device           = std::make_shared<DeviceContext>(0, true);
            device->dataInit = dataInit;
        }

        std::unique_ptr<ReferenceValidator> start()
        {
            devices        = {device};
            auto validator = std::make_unique<ReferenceValidator>(args);
            validator->setDevices(&devices);
            validator->setReporter(reporter);
            // DataInitialization is registered before the validator, as in main: the
            // validator reads the input epoch of a solution DataInitialization has seen.
            dataInit->preProblem(problem);
            dataInit->preSolution(&solution);
            validator->preProblem(problem);
            validator->preSolution(&solution);
            gpu = std::dynamic_pointer_cast<ContractionInputs>(dataInit->prepareGPUInputs(problem));
            device->inputArr = {gpu};
            ref = std::dynamic_pointer_cast<ContractionInputs>(validator->referenceInputs(0));
            auto const& d = dynamic_cast<ContractionProblemGemm*>(problem)->d();
            HIP_CHECK_EXC(
                hipMemcpy(gpu->d, ref->d, d.totalAllocatedBytes(), hipMemcpyHostToDevice));
            return validator;
        }

        void corruptFirstElement()
        {
            float bad = static_cast<float const*>(ref->d)[0] + 100.0f;
            HIP_CHECK_EXC(hipMemcpy(gpu->d, &bad, sizeof(float), hipMemcpyHostToDevice));
        }

        std::string validation()
        {
            return reporter->strings.at(ResultKey::Validation);
        }

        po::variables_map                     args = makeValidatorArgs();
        std::unique_ptr<ClientProblemFactory> factory;
        std::shared_ptr<ReferenceInputWriter>       dataInit;
        std::shared_ptr<DeviceContext>        device;
        std::vector<std::shared_ptr<DeviceContext>> devices;
        ContractionProblem*                         problem = nullptr;
        ContractionSolution                         solution;
        std::shared_ptr<CapturingReporter> reporter = std::make_shared<CapturingReporter>();
        std::shared_ptr<ContractionInputs> gpu;
        std::shared_ptr<ContractionInputs> ref;
    };
}

TEST_F(ReferenceValidatorTest, VerificationRejectsHostWriteWithoutEpochAdvance)
{
    dataInit->initializeUnitInputs();
    setOption(args, "verify-reference-reuse", true);
    auto       validator = start();
    auto const epoch     = dataInit->inputEpoch(&solution);
    dataInit->rewriteFirstA(static_cast<float const*>(ref->a)[0] + 16.0f, false);
    dataInit->preSolution(&solution);
    EXPECT_EQ(dataInit->inputEpoch(&solution), epoch);
    try
    {
        validator->preSolution(&solution);
        FAIL() << "verification accepted a stale reference";
    }
    catch(std::runtime_error const& error)
    {
        EXPECT_NE(std::string(error.what()).find("Stale CPU reference"), std::string::npos);
    }
}

TEST_F(ReferenceValidatorTest, HostWriteWithEpochAdvanceRecomputesBeforeReuse)
{
    dataInit->initializeUnitInputs();
    setOption(args, "verify-reference-reuse", true);
    auto       validator = start();
    auto const before    = static_cast<float const*>(ref->d)[0];
    auto const epoch     = dataInit->inputEpoch(&solution);
    dataInit->rewriteFirstA(static_cast<float const*>(ref->a)[0] + 16.0f, true);
    dataInit->preSolution(&solution);
    EXPECT_GT(dataInit->inputEpoch(&solution), epoch);
    ASSERT_NO_THROW(validator->preSolution(&solution));
    EXPECT_NE(static_cast<float const*>(ref->d)[0], before);
    dataInit->preSolution(&solution);
    EXPECT_NO_THROW(validator->preSolution(&solution));
    ::testing::internal::CaptureStdout();
    validator->finalizeReport();
    EXPECT_NE(::testing::internal::GetCapturedStdout().find("REFERENCE_REUSE_VERIFIED:2"),
              std::string::npos);
}

TEST(ReferenceValidatorSplit, RecomputeAndVerificationUseEachDevicesProblem)
{
    auto args = makeValidatorArgs();
    setOption(args, "split-devices", 2);
    setOption(args, "split-dim", std::string("N"));
    setOption(args, "verify-reference-reuse", true);
    ClientProblemFactory                               factory(args);
    auto*                                              problem = factory.problems()[0].get();
    std::vector<std::shared_ptr<DeviceContext>>        devices;
    std::vector<std::shared_ptr<ReferenceInputWriter>> writers;
    // Both contexts can use one HIP device: only host references and allocation are tested.
    for(size_t d = 0; d < 2; d++)
    {
        auto writer = std::make_shared<ReferenceInputWriter>(args, factory.sliceFactory(d));
        writer->initializeUnitInputs();
        writer->preProblem(factory.sliceProblem(problem, d));
        auto device      = std::make_shared<DeviceContext>(0, true);
        device->dataInit = writer;
        writers.push_back(writer);
        devices.push_back(device);
    }
    ReferenceValidator validator(args);
    validator.setSplit(&factory);
    validator.setDevices(&devices);
    validator.preProblem(problem);
    ContractionSolution solution;
    for(auto& writer : writers)
        writer->preSolution(&solution);
    ASSERT_NO_THROW(validator.preSolution(&solution));
    auto       first  = std::dynamic_pointer_cast<ContractionInputs>(validator.referenceInputs(0));
    auto       second = std::dynamic_pointer_cast<ContractionInputs>(validator.referenceInputs(1));
    auto const beforeFirst  = static_cast<float const*>(first->d)[0];
    auto const beforeSecond = static_cast<float const*>(second->d)[0];
    writers[1]->rewriteFirstA(17.0f, true);
    for(auto& writer : writers)
        writer->preSolution(&solution);
    ASSERT_NO_THROW(validator.preSolution(&solution));
    EXPECT_EQ(static_cast<float const*>(first->d)[0], beforeFirst);
    EXPECT_NE(static_cast<float const*>(second->d)[0], beforeSecond);
    for(auto& writer : writers)
        writer->preSolution(&solution);
    EXPECT_NO_THROW(validator.preSolution(&solution));
}

TEST_F(ReferenceValidatorTest, OneShotValidatesOnlyTheFirstRun)
{
    auto validator = start();
    EXPECT_TRUE(validator->needMoreRunsInSolution());
    EXPECT_EQ(validator->numWarmupRuns(), 1u);
    TimingEvents events({}, 1, 1);
    validator->validateWarmups({0}, events, events);
    validator->postWarmup(events, events);
    EXPECT_FALSE(validator->needMoreRunsInSolution());
    corruptFirstElement();
    validator->validateEnqueues({0}, events, events);
    validator->postSolution();
    EXPECT_EQ(validation(), "PASSED");
    EXPECT_EQ(validator->error(), 0);
}

TEST_F(ReferenceValidatorTest, FailureDoesNotDependOnPrintMax)
{
    setOption(args, "print-max", 0);
    auto validator = start();
    corruptFirstElement();
    TimingEvents events({}, 1, 1);
    validator->validateWarmups({0}, events, events);
    validator->postWarmup(events, events);
    validator->postSolution();
    EXPECT_EQ(validation(), "FAILED");
    EXPECT_EQ(validator->error(), 1);
}

TEST_F(ReferenceValidatorTest, FiniteFp8GuardsRequireTheirExactBadOutputEncoding)
{
    setOption(args, "print-max", 0);
    ReferenceValidator validator(args);

    for(auto type :
        {rocisa::DataType::Float8, rocisa::DataType::Float8_fnuz, rocisa::DataType::BFloat8_fnuz})
    {
        SCOPED_TRACE(static_cast<int>(type));
        const uint8_t           guard = type == rocisa::DataType::Float8 ? 0x7f : 0x80;
        std::array<uint8_t, 17> storage;
        storage.fill(guard);
        storage[5] = storage[11] = 0;
        EXPECT_FALSE(checkGuardedOutput(validator, type, storage).first);

        // 0xff is also a NaN in OCP E4M3, but the kernel overwrote the guard.
        for(size_t index : {0u, 6u, 12u})
        {
            SCOPED_TRACE(index);
            storage[index] = 0xff;
            EXPECT_TRUE(checkGuardedOutput(validator, type, storage).first);
            storage[index] = guard;
        }
    }
}

TEST_F(ReferenceValidatorTest, GuardReportsCountEveryOverwriteAndLimitExamplesPerRegion)
{
    const std::array<float, 17> storage{}; // Correct logical zeros, overwritten guards.
    for(int printMax : {2, 0})
    {
        SCOPED_TRACE(printMax);
        setOption(args, "print-max", printMax);
        ReferenceValidator validator(args);
        const auto [failed, output]
            = checkGuardedOutput(validator, rocisa::DataType::Float, storage);
        EXPECT_TRUE(failed);
        for(const std::string region : {"before", "inside", "after"})
        {
            const std::string marker = "Value written " + region + " output buffer";
            size_t            count  = 0;
            for(size_t pos = output.find(marker); pos != std::string::npos;
                pos        = output.find(marker, pos + marker.size()))
                ++count;
            EXPECT_EQ(count, static_cast<size_t>(printMax)) << region;
        }
        for(const std::string region : {"Before", "Inside", "After"})
        {
            const std::string summary = region + " buffer: found 5 errors in 5 values checked.";
            EXPECT_EQ(output.find(summary) != std::string::npos, printMax != 0) << region;
        }
        EXPECT_EQ(output.find("Performed bounds check") != std::string::npos, printMax != 0);
    }
}

TEST_F(ReferenceValidatorTest, EachDeviceUsesItsOwnReferenceAndBoundsMode)
{
    int count = 0;
    ASSERT_EQ(hipGetDeviceCount(&count), hipSuccess);
    if(count < 2)
        GTEST_SKIP() << "needs two devices";
    setOption(args, "init-a", InitMode::One);
    setOption(args, "init-b", InitMode::One);
    setOption(args, "print-max", 0);
    for(bool freivalds : {false, true})
    {
        SCOPED_TRACE(freivalds);
        setOption(args, "freivalds", freivalds);
        auto otherArgs = args;
        setOption(otherArgs, "init-a", InitMode::Two);
        setOption(otherArgs, "bounds-check", BoundsCheckMode::NaN);
        {
            ScopedDevice card(0);
            device->dataInit = std::make_shared<DataInitialization>(args, *factory);
        }
        auto other = std::make_shared<DeviceContext>(1, true);
        {
            ScopedDevice card(1);
            other->dataInit = std::make_shared<DataInitialization>(otherArgs, *factory);
        }
        std::vector<std::shared_ptr<DeviceContext>> devices{device, other};
        ReferenceValidator                          validator(args);
        validator.setDevices(&devices);
        validator.setReporter(reporter);
        forEachDevice(devices,
                      [&](DeviceContext& context) { context.dataInit->preProblem(problem); });
        validator.preProblem(problem);
        forEachDevice(devices,
                      [&](DeviceContext& context) { context.dataInit->preSolution(&solution); });
        validator.preSolution(&solution);
        size_t index = 0;
        forEachDevice(devices, [&](DeviceContext& context) {
            context.inputArr = {context.dataInit->prepareGPUInputs(problem)};
            auto output      = std::dynamic_pointer_cast<ContractionInputs>(context.inputArr[0]);
            std::vector<float> values(64 * 64, index++ == 0 ? 64.0f : 128.0f);
            HIP_CHECK_EXC(hipMemcpy(
                output->d, values.data(), values.size() * sizeof(float), hipMemcpyHostToDevice));
        });
        TimingEvents events({}, 1, 1);
        validator.validateWarmups({0}, events, events);
        validator.postWarmup(events, events);
        validator.postSolution();
        EXPECT_EQ(validation(), "PASSED");
        {
            ScopedDevice card(1);
            auto         output = std::dynamic_pointer_cast<ContractionInputs>(other->inputArr[0]);
            float        bad    = 0.0f;
            HIP_CHECK_EXC(hipMemcpy(
                static_cast<float*>(output->d) - 1, &bad, sizeof(bad), hipMemcpyHostToDevice));
        }
        validator.validateEnqueues({0}, events, events);
        validator.postSolution();
        EXPECT_EQ(validation(), "FAILED");
        EXPECT_EQ(validator.error(), 1);
    }
}

TEST(ReferenceValidatorFusedA2A, RotatedReceiveBufferIsAligned)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount < 1)
        GTEST_SKIP() << "needs a device";

    auto args = makeValidatorArgs();
    setOption(args, "problem-size", std::vector<std::vector<size_t>>{{64, 63, 1, 65}});
    setOption(args, "fused-a2a", FusedA2A::GemmA2A);
    setOption(args, "world", std::vector<int>{1});
    setOption(args, "fused-a2a-extent", std::vector<int>{64});
    setOption(args, "rotating-buffer-size", 1);
    ClientProblemFactory factory(args);
    auto                 dataInit = std::make_shared<DataInitialization>(args, factory);
    auto* problem = dynamic_cast<ContractionProblemGemm*>(factory.problems()[0].get());
    ASSERT_NE(problem->b().totalAllocatedBytes() % 16, 0u);

    auto inputs  = dataInit->prepareGPUInputs(problem);
    auto rotated = dataInit->prepareRotatingGPUOutput(2, problem, inputs, nullptr);
    ASSERT_EQ(rotated.size(), 2u);
    auto const& copy = dynamic_cast<ContractionInputs const&>(*rotated[1]);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(copy.a2aBuf) % 16, 0u);
}

TEST(ReferenceValidatorFusedA2A, RotatedReceiveBufferUsesItsOwnAllocationSize)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount < 1)
        GTEST_SKIP() << "needs a device";

    auto args = makeValidatorArgs();
    setOption(args, "fused-a2a", FusedA2A::GemmA2A);
    setOption(args, "world", std::vector<int>{1});
    setOption(args, "fused-a2a-extent", std::vector<int>{64});
    setOption(args, "bounds-check", BoundsCheckMode::NaN);
    setOption(args, "rotating-buffer-size", 1);
    ClientProblemFactory factory(args);
    auto                 dataInit = std::make_shared<DataInitialization>(args, factory);
    auto* problem    = dynamic_cast<ContractionProblemGemm*>(factory.problems()[0].get());
    auto  device     = std::make_shared<DeviceContext>(0, true);
    device->dataInit = dataInit;
    std::vector<std::shared_ptr<DeviceContext>> devices{device};
    auto                                        reporter = std::make_shared<CapturingReporter>();
    ReferenceValidator                          validator(args);
    validator.setDevices(&devices);
    validator.setReporter(reporter);
    ContractionSolution solution;
    solution.problemType.fusedA2A = FusedA2A::GemmA2A;
    // DataInitialization is registered before the validator, as in main: the validator reads the
    // input epoch of a solution DataInitialization has seen.
    dataInit->preProblem(problem);
    dataInit->preSolution(&solution);
    validator.preProblem(problem);
    validator.preSolution(&solution);

    auto inputs      = dataInit->prepareGPUInputs(problem);
    device->inputArr = dataInit->prepareRotatingGPUOutput(2, problem, inputs, nullptr);
    ASSERT_EQ(device->inputArr.size(), 2u);
    auto const& reference = dynamic_cast<ContractionInputs const&>(*validator.referenceInputs(0));
    auto&       rotated   = dynamic_cast<ContractionInputs&>(*device->inputArr[1]);
    auto const& recv      = problem->tensors()[ContractionProblemGemm::TENSOR::A2A_BUF];
    HIP_CHECK_EXC(hipMemcpy(
        rotated.d, reference.d, problem->d().totalAllocatedBytes(), hipMemcpyHostToDevice));
    HIP_CHECK_EXC(
        hipMemcpy(rotated.a2aBuf, reference.d, recv.totalAllocatedBytes(), hipMemcpyHostToDevice));
    EXPECT_EQ(rotated.maxElements[ContractionProblemGemm::TENSOR::A2A_BUF],
              recv.totalAllocatedElements());
    TimingEvents events({}, 1, 1);
    validator.validateWarmups({1}, events, events);
    validator.postWarmup(events, events);
    validator.postSolution();
    EXPECT_EQ(reporter->strings.at(ResultKey::Validation), "PASSED");
    EXPECT_EQ(validator.error(), 0);

    dataInit->preSolution(&solution);
    validator.preSolution(&solution);
    float bad = static_cast<float const*>(reference.d)[recv.totalLogicalElements() - 1] + 100.0f;
    HIP_CHECK_EXC(hipMemcpy(static_cast<float*>(rotated.a2aBuf) + recv.totalLogicalElements() - 1,
                            &bad,
                            sizeof(bad),
                            hipMemcpyHostToDevice));
    validator.validateWarmups({1}, events, events);
    validator.postWarmup(events, events);
    validator.postSolution();
    EXPECT_EQ(reporter->strings.at(ResultKey::Validation), "FAILED");
    EXPECT_EQ(validator.error(), 1);
}
