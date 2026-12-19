// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Device-backed tests for ReferenceValidator: result comparison for every supported output
// data type, rejection of unsupported types and missing data, NaN bounds checking of padded
// buffers, the TF32 tolerances, validate() over every kind of output tensor, shared split
// inputs, and what postSolution reports.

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
#include <Tensile/DataTypes.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <hip/hip_runtime.h>

#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;
using roc::hostnumerics::IndexRange;

namespace
{
    template <typename T>
    void setOpt(po::variables_map& args, std::string const& name, T value)
    {
        args[name].value() = std::move(value);
    }

    po::variables_map validatorArgs()
    {
        po::variables_map args;
        setOpt(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
        setOpt(args, "problem-size", std::vector<std::vector<size_t>>{{32, 32, 1, 32}});
        setOpt(args, "strided-batched", true);
        setOpt(args, "batch-mode", 0);
        setOpt(args, "grouped-gemm", false);
        setOpt(args, "sparse", 0);
        setOpt(args, "high-precision-accumulate", false);
        setOpt(args, "kernel-language", KernelLanguage::Any);
        setOpt(args, "performance-metric", PerformanceMetric::DeviceEfficiency);
        setOpt(args, "deterministic-mode", false);
        setOpt(args, "c-equal-d", false);
        setOpt(args, "type", rocisa::DataType::Float);
        setOpt(args, "a-type", rocisa::DataType::Float);
        setOpt(args, "b-type", rocisa::DataType::Float);
        setOpt(args, "c-type", rocisa::DataType::Float);
        setOpt(args, "d-type", rocisa::DataType::Float);
        setOpt(args, "alpha-type", rocisa::DataType::Float);
        setOpt(args, "beta-type", rocisa::DataType::Float);
        setOpt(args, "compute-input-type-A", rocisa::DataType::Float);
        setOpt(args, "compute-input-type-B", rocisa::DataType::Float);
        setOpt(args, "f32-xdl-math-op", rocisa::DataType::Float);
        setOpt(args, "activation-compute-type", rocisa::DataType::Float);
        setOpt(args, "mx-a-block", 0);
        setOpt(args, "mx-b-block", 0);
        setOpt(args, "mx-a-type", rocisa::DataType::E8);
        setOpt(args, "mx-b-type", rocisa::DataType::E8);
        setOpt(args, "mx-scale-format", 0);
        setOpt(args, "fused-a2a", FusedA2A::Disabled);
        setOpt(args, "metadata-layout", 0);
        setOpt(args, "a-ops", TensorOps{});
        setOpt(args, "b-ops", TensorOps{});
        setOpt(args, "c-ops", TensorOps{});
        setOpt(args, "d-ops", TensorOps{});
        setOpt(args, "use-e", false);
        setOpt(args, "use-gradient", false);
        setOpt(args, "output-amaxD", false);
        setOpt(args, "use-scaleAB", std::string());
        setOpt(args, "use-scaleCD", false);
        setOpt(args, "use-bias", 0);
        setOpt(args, "bias-source", static_cast<int>(ContractionProblemGemm::TENSOR::D));
        setOpt(args, "use-scaleAlphaVec", 0);
        setOpt(args, "device-idx", 0);
        setOpt(args, "pristine-on-gpu", true);
        setOpt(args, "prune-mode", PruneSparseMode::PruneRandom);
        setOpt(args, "rotating-buffer-size", 0);
        setOpt(args, "rotating-buffer-mode", 0);
        setOpt(args, "bounds-check", BoundsCheckMode::Disable);
        setOpt(args, "init-a", InitMode::Random);
        setOpt(args, "init-b", InitMode::Random);
        setOpt(args, "init-c", InitMode::Zero);
        setOpt(args, "init-d", InitMode::Zero);
        setOpt(args, "init-alpha", InitMode::One);
        setOpt(args, "init-beta", InitMode::Zero);
        setOpt(args, "num-elements-to-validate", -1);
        setOpt(args, "print-valids", false);
        setOpt(args, "print-max", 0);
        for(auto name : {"print-tensor-a",
                         "print-tensor-b",
                         "print-tensor-c",
                         "print-tensor-d",
                         "print-tensor-ref",
                         "print-tensor-bias",
                         "print-tensor-gate",
                         "print-tensor-scale-alpha-vec",
                         "print-tensor-amaxd"})
            setOpt(args, name, false);
        return args;
    }

    class ValidatorReporter : public ResultReporter
    {
    public:
        std::map<std::string, std::string> strings;
        std::vector<std::string>           tensors;

        void reportValue_string(std::string const& key, std::string const& value) override
        {
            strings[key] = value;
        }
        void reportValue_uint(std::string const&, uint64_t) override {}
        void reportValue_int(std::string const&, int64_t) override {}
        void reportValue_double(std::string const&, double) override {}
        void reportValue_sizes(std::string const&, std::vector<size_t> const&) override {}
        void reportValue_vecOfSizes(std::string const&,
                                    std::vector<std::vector<size_t>> const&) override
        {
        }
        void finalizeReport() override {}
        void logTensor(LogLevel,
                       std::string const& name,
                       void const*,
                       TensorDescriptor const&,
                       void const*) override
        {
            tensors.push_back(name);
        }
    };

    bool haveDevice()
    {
        int n = 0;
        return hipGetDeviceCount(&n) == hipSuccess && n > 0;
    }

    // Captures what f prints to stdout, restoring stdout if f throws.
    template <typename F>
    std::string captureOut(F&& f)
    {
        ::testing::internal::CaptureStdout();
        try
        {
            f();
        }
        catch(...)
        {
            std::cout << ::testing::internal::GetCapturedStdout();
            throw;
        }
        return ::testing::internal::GetCapturedStdout();
    }

    size_t countOccurrences(std::string const& text, std::string const& what)
    {
        size_t count = 0;
        for(size_t pos = text.find(what); pos != std::string::npos;
            pos        = text.find(what, pos + what.size()))
            count++;
        return count;
    }

    // f must throw a std::runtime_error whose message contains `expected`.
    template <typename F>
    void expectRuntimeError(F&& f, std::string const& expected)
    {
        try
        {
            f();
            ADD_FAILURE() << "expected a std::runtime_error containing '" << expected << "'";
        }
        catch(std::runtime_error const& error)
        {
            EXPECT_NE(std::string(error.what()).find(expected), std::string::npos)
                << error.what();
        }
    }

    // Exposes a device's own host inputs, as the validator receives them from
    // prepareCPUInputs() before any redirection to a shared operand.
    class OwnInputsInitialization : public DataInitialization
    {
    public:
        using DataInitialization::DataInitialization;

        std::shared_ptr<ContractionInputs> ownInputs(ContractionProblem const* problem)
        {
            return std::dynamic_pointer_cast<ContractionInputs>(ConvertToProblemInputs(
                dynamic_cast<ContractionProblemGemm const&>(*problem), false));
        }
    };

    // One validator wired to one device context, as main() builds it.
    struct ValidatorHarness
    {
        po::variables_map                           args;
        std::unique_ptr<ClientProblemFactory>       factory;
        std::shared_ptr<DataInitialization>         dataInit;
        std::shared_ptr<DeviceContext>              device;
        std::vector<std::shared_ptr<DeviceContext>> devices;
        std::shared_ptr<ValidatorReporter>  reporter = std::make_shared<ValidatorReporter>();
        std::unique_ptr<ReferenceValidator> validator;
        ContractionProblem*                 problem = nullptr;
        ContractionSolution                 solution;
        std::shared_ptr<ProblemInputs>      gpu;

        explicit ValidatorHarness(po::variables_map a)
            : args(std::move(a))
        {
            factory          = std::make_unique<ClientProblemFactory>(args);
            dataInit         = std::make_shared<DataInitialization>(args, *factory);
            problem          = factory->problems()[0].get();
            device           = std::make_shared<DeviceContext>(0, true);
            device->dataInit = dataInit;
            devices          = {device};
            validator        = std::make_unique<ReferenceValidator>(args);
            validator->setDevices(&devices);
            validator->setReporter(reporter);
        }

        // Runs preProblem/preSolution, prepares GPU inputs and copies the reference D into
        // the GPU result so the solution validates.
        void start()
        {
            dataInit->preProblem(problem);
            dataInit->preSolution(&solution);
            validator->preProblem(problem);
            validator->preSolution(&solution);
            gpu              = dataInit->prepareGPUInputs(problem);
            device->inputArr = {gpu};
            auto ref         = validator->referenceInputs(0);
            if(auto* g = dynamic_cast<ContractionProblemGemm*>(problem))
                copyD(*g,
                      dynamic_cast<ContractionInputs&>(*ref),
                      dynamic_cast<ContractionInputs&>(*gpu));
            else if(auto* gg = dynamic_cast<ContractionProblemGroupedGemm*>(problem))
            {
                auto& r = dynamic_cast<ContractionGroupedInputs&>(*ref);
                auto& o = dynamic_cast<ContractionGroupedInputs&>(*gpu);
                for(size_t j = 0; j < gg->gemms.size(); j++)
                    copyD(gg->gemms[j], r.grouped[j], o.grouped[j]);
            }
        }

        static void
            copyD(ContractionProblemGemm const& p, ContractionInputs& ref, ContractionInputs& out)
        {
            HIP_CHECK_EXC(
                hipMemcpy(out.d, ref.d, p.d().totalAllocatedBytes(), hipMemcpyHostToDevice));
        }

        std::string runWarmup()
        {
            TimingEvents events({}, 1, 1);
            validator->validateWarmups({0}, events, events);
            validator->postWarmup(events, events);
            validator->postSolution();
            return reporter->strings.at(ResultKey::Validation);
        }
    };

    template <typename T>
    T typedValue(int i)
    {
        return static_cast<T>(static_cast<float>(i % 3 + 1));
    }

    // Equal buffers pass, a single mismatch fails, for the C++ type T of `type`.
    template <typename T>
    void checkType(ReferenceValidator& v, rocisa::DataType type)
    {
        SCOPED_TRACE(ToString(type));
        TensorDescriptor tensor("D", type, {4, 3});
        size_t const     n = tensor.totalAllocatedElements();
        std::vector<T>   ref(n), res(n);
        for(size_t i = 0; i < n; i++)
            ref[i] = res[i] = typedValue<T>(int(i));

        // Printed once per failing tensor when print-max > 0.
        std::string const oneWrong = "Found 1 incorrect values in "
                                     + std::to_string(tensor.totalLogicalElements())
                                     + " total values compared.";

        bool failed = true;
        auto out    = captureOut([&] {
            failed = v.checkResults(tensor,
                                    ref.data(),
                                    res.data(),
                                    n,
                                    false,
                                    IndexRange::all(n),
                                    -1.0,
                                    BoundsCheckMode::Disable);
        });
        EXPECT_FALSE(failed);
        EXPECT_EQ(out.find("incorrect values"), std::string::npos) << out;
        EXPECT_EQ(out.find("Check failed in output tensor"), std::string::npos) << out;

        res[5] = static_cast<T>(static_cast<float>(7));
        out    = captureOut([&] {
            failed = v.checkResults(tensor,
                                    ref.data(),
                                    res.data(),
                                    n,
                                    false,
                                    IndexRange::all(n),
                                    -1.0,
                                    BoundsCheckMode::Disable);
        });
        EXPECT_TRUE(failed);
        EXPECT_NE(out.find("Check failed in output tensor"), std::string::npos) << out;
        EXPECT_EQ(countOccurrences(out, oneWrong), 1u) << out;
    }

    // A complex element whose real part matches and whose imaginary part does not is a mismatch.
    template <typename T>
    void checkImaginaryOnly(ReferenceValidator& v, rocisa::DataType type)
    {
        SCOPED_TRACE(ToString(type) + " imaginary part");
        TensorDescriptor tensor("D", type, {4, 3});
        size_t const     n = tensor.totalAllocatedElements();
        std::vector<T>   ref(n), res(n);
        for(size_t i = 0; i < n; i++)
            ref[i] = res[i] = typedValue<T>(int(i));
        res[5] = static_cast<T>(
            std::complex<float>(static_cast<std::complex<float>>(ref[5]).real(), 7.0f));

        std::string const oneWrong = "Found 1 incorrect values in "
                                     + std::to_string(tensor.totalLogicalElements())
                                     + " total values compared.";
        bool failed = false;
        auto out    = captureOut([&] {
            failed = v.checkResults(tensor,
                                    ref.data(),
                                    res.data(),
                                    n,
                                    false,
                                    IndexRange::all(n),
                                    -1.0,
                                    BoundsCheckMode::Disable);
        });
        EXPECT_TRUE(failed);
        EXPECT_NE(out.find("Check failed in output tensor"), std::string::npos) << out;
        EXPECT_EQ(countOccurrences(out, oneWrong), 1u) << out;
    }

    // A ComplexHalf or ComplexBFloat16 result one unit in the last place from the reference
    // is within the component's tolerance, which is wider than the ComplexFloat tolerance.
    template <typename T>
    void checkComponentTolerance(ReferenceValidator& v, rocisa::DataType type, float spacingAtThree)
    {
        SCOPED_TRACE(ToString(type) + " component tolerance");
        TensorDescriptor tensor("D", type, {4, 3});
        size_t const     n = tensor.totalAllocatedElements();
        std::vector<T>   ref(n), res(n);
        for(size_t i = 0; i < n; i++)
            ref[i] = res[i] = typedValue<T>(int(i));
        ASSERT_EQ(static_cast<std::complex<float>>(ref[5]), std::complex<float>(3.0f, 0.0f));
        res[5] = T(3.0f + spacingAtThree, 0.0f);
        ASSERT_NE(res[5], ref[5]);

        bool failed = true;
        auto out    = captureOut([&] {
            failed = v.checkResults(tensor,
                                    ref.data(),
                                    res.data(),
                                    n,
                                    false,
                                    IndexRange::all(n),
                                    -1.0,
                                    BoundsCheckMode::Disable);
        });
        EXPECT_FALSE(failed) << out;
    }

    struct ValidationOutcome
    {
        std::string validation;
        int         errors;
    };

    // Validates a run whose reference D[0] is 1 and whose device D[0] is 1 + delta; every other
    // element of D is the reference value.
    ValidationOutcome validatePerturbed(po::variables_map args, float delta)
    {
        ValidatorHarness h(std::move(args));
        h.start();
        auto& ref = dynamic_cast<ContractionInputs&>(*h.validator->referenceInputs(0));
        auto& gpu = dynamic_cast<ContractionInputs&>(*h.gpu);
        static_cast<float*>(ref.d)[0] = 1.0f;
        float const value             = 1.0f + delta;
        HIP_CHECK_EXC(hipMemcpy(gpu.d, &value, sizeof(value), hipMemcpyHostToDevice));
        ValidationOutcome outcome;
        captureOut([&] { outcome.validation = h.runWarmup(); });
        outcome.errors = h.validator->error();
        return outcome;
    }

    class ReferenceValidatorChecksTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if(!haveDevice())
                GTEST_SKIP() << "needs a device";
        }
    };
}

TEST_F(ReferenceValidatorChecksTest, CheckResultsEveryOutputType)
{
    auto args = validatorArgs();
    setOpt(args, "print-max", 4);
    ValidatorHarness h(args);

    checkType<float>(*h.validator, rocisa::DataType::Float);
    checkType<double>(*h.validator, rocisa::DataType::Double);
    checkType<std::complex<float>>(*h.validator, rocisa::DataType::ComplexFloat);
    checkType<std::complex<double>>(*h.validator, rocisa::DataType::ComplexDouble);
    checkType<Half>(*h.validator, rocisa::DataType::Half);
    checkType<Float8>(*h.validator, rocisa::DataType::Float8);
    checkType<BFloat8>(*h.validator, rocisa::DataType::BFloat8);
    checkType<Float8_fnuz>(*h.validator, rocisa::DataType::Float8_fnuz);
    checkType<BFloat8_fnuz>(*h.validator, rocisa::DataType::BFloat8_fnuz);
    checkType<int32_t>(*h.validator, rocisa::DataType::Int32);
    checkType<int64_t>(*h.validator, rocisa::DataType::Int64);
    checkType<BFloat16>(*h.validator, rocisa::DataType::BFloat16);
    checkType<int8_t>(*h.validator, rocisa::DataType::Int8);
    checkType<ComplexHalf>(*h.validator, rocisa::DataType::ComplexHalf);
    checkType<ComplexBFloat16>(*h.validator, rocisa::DataType::ComplexBFloat16);

    checkImaginaryOnly<std::complex<float>>(*h.validator, rocisa::DataType::ComplexFloat);
    checkImaginaryOnly<std::complex<double>>(*h.validator, rocisa::DataType::ComplexDouble);
    checkImaginaryOnly<ComplexHalf>(*h.validator, rocisa::DataType::ComplexHalf);
    checkImaginaryOnly<ComplexBFloat16>(*h.validator, rocisa::DataType::ComplexBFloat16);

    checkComponentTolerance<ComplexHalf>(
        *h.validator, rocisa::DataType::ComplexHalf, std::ldexp(1.0f, -9));
    checkComponentTolerance<ComplexBFloat16>(
        *h.validator, rocisa::DataType::ComplexBFloat16, std::ldexp(1.0f, -6));
}

TEST_F(ReferenceValidatorChecksTest, CheckResultsRejectsUnsupportedAndMissingData)
{
    ValidatorHarness       h(validatorArgs());
    std::vector<int8_t> buf(64, 0);

    auto& v = *h.validator;

    TensorDescriptor packed("D", rocisa::DataType::Int8x4, {4, 4});
    auto             check = [&](TensorDescriptor const& tensor,
                     void const*             reference,
                     void const*             result,
                     size_t                  maxElements) {
        return v.checkResults(tensor,
                              reference,
                              result,
                              maxElements,
                              false,
                              IndexRange::all(tensor.totalLogicalElements()),
                              -1.0,
                              BoundsCheckMode::Disable);
    };
    expectRuntimeError([&] { check(packed, buf.data(), buf.data(), 16); },
                       "no scalar HostNumerics mapping");
    TensorDescriptor subByte("D", rocisa::DataType::Float4, {4, 2});
    expectRuntimeError([&] { check(subByte, buf.data(), buf.data(), 8); },
                       "Sub-byte output validation requires a packed readback adapter.");

    TensorDescriptor  f("D", rocisa::DataType::Float, {4, 4});
    std::string const missing = "Unexpected null pointer or no data for tensor D";
    expectRuntimeError([&] { check(f, nullptr, buf.data(), 16); }, missing);
    expectRuntimeError([&] { check(f, buf.data(), nullptr, 16); }, missing);
    expectRuntimeError([&] { check(f, buf.data(), buf.data(), 0); }, missing);
    expectRuntimeError([&] { check(f, buf.data(), buf.data(), 0); }, "maxElements=0");
}

TEST_F(ReferenceValidatorChecksTest, NaNBoundsCheckInspectsPaddingAndGaps)
{
    auto args = validatorArgs();
    setOpt(args, "bounds-check", BoundsCheckMode::NaN);
    setOpt(args, "print-max", 4);
    ValidatorHarness h(args);
    ASSERT_EQ(h.dataInit->getCurBoundsCheck(), BoundsCheckMode::NaN);

    // 4x3 with a leading dimension of 6: elements 4, 5, 10 and 11 are gaps.
    TensorDescriptor tensor("D", rocisa::DataType::Float, {4, 3}, {1, 6});
    ASSERT_EQ(tensor.totalAllocatedElements(), 16u);
    size_t const maxElements = 24; // 4 padding elements before and after
    float const  bad         = std::numeric_limits<float>::infinity();

    std::vector<float> ref(16, 0.0f);
    std::vector<float> buffer(maxElements, bad);
    for(size_t col = 0; col < 3; col++)
        for(size_t row = 0; row < 4; row++)
        {
            ref[row + 6 * col]        = float(row + 10 * col);
            buffer[4 + row + 6 * col] = float(row + 10 * col);
        }

    auto check = [&](std::string* out) {
        bool failed = false;
        auto text   = captureOut([&] {
            failed = h.validator->checkResults(tensor,
                                               ref.data(),
                                               buffer.data() + 4,
                                               maxElements,
                                               false,
                                               IndexRange::all(tensor.totalLogicalElements()),
                                               -1.0,
                                               BoundsCheckMode::NaN);
        });
        if(out)
            *out = text;
        return failed;
    };

    // Four guard elements before the data, four in the two gaps, and four after it.
    auto expectGuards = [&](std::string const& text, int before, int inside, int after) {
        auto line = [](char const* where, int errors) {
            return std::string(where) + " buffer: found " + std::to_string(errors)
                   + " errors in 4 values checked.";
        };
        EXPECT_NE(text.find(line("Before", before)), std::string::npos) << text;
        EXPECT_NE(text.find(line("Inside", inside)), std::string::npos) << text;
        EXPECT_NE(text.find(line("After", after)), std::string::npos) << text;
    };

    std::string out;
    EXPECT_FALSE(check(&out));
    EXPECT_NE(out.find("Performed bounds check on 12 elements."), std::string::npos) << out;
    expectGuards(out, 0, 0, 0);

    buffer[4 + 5] = 1.0f; // gap after the first column
    EXPECT_TRUE(check(&out));
    expectGuards(out, 0, 1, 0);
    buffer[4 + 5] = bad;

    buffer[1] = 1.0f; // before the tensor
    EXPECT_TRUE(check(&out));
    expectGuards(out, 1, 0, 0);
    buffer[1] = bad;

    buffer[maxElements - 1] = 1.0f; // after the tensor
    EXPECT_TRUE(check(&out));
    expectGuards(out, 0, 0, 1);
    buffer[maxElements - 1] = bad;
    EXPECT_FALSE(check(&out));
    expectGuards(out, 0, 0, 0);
}

TEST_F(ReferenceValidatorChecksTest, PostSolutionSkipsUnexecutedOrUnvalidatedSolutions)
{
    ValidatorHarness h(validatorArgs());
    h.start();
    // Not executed: nothing is reported.
    h.validator->postSolution();
    EXPECT_EQ(h.reporter->strings.count(ResultKey::Validation), 0u);

    // Executed but not yet validated: still nothing.
    TimingEvents events({}, 1, 1);
    h.validator->postWarmup(events, events);
    h.validator->postSolution();
    EXPECT_EQ(h.reporter->strings.count(ResultKey::Validation), 0u);

    // Validated but not executed: only the executed-solution guard holds the report back.
    ValidatorHarness validated(validatorArgs());
    validated.start();
    validated.validator->validateWarmups({0}, events, events);
    EXPECT_FALSE(validated.validator->needMoreRunsInSolution());
    validated.validator->postSolution();
    EXPECT_EQ(validated.reporter->strings.count(ResultKey::Validation), 0u);

    // Executed and validated: the same harness now reports.
    validated.validator->postWarmup(events, events);
    validated.validator->postSolution();
    ASSERT_EQ(validated.reporter->strings.count(ResultKey::Validation), 1u);
    EXPECT_EQ(validated.reporter->strings.at(ResultKey::Validation), "PASSED");
    EXPECT_EQ(validated.validator->error(), 0);
}

// With no element to validate the run only reports NO_CHECK. (This does not cover tensor
// printing.)
TEST_F(ReferenceValidatorChecksTest, PrintOnlyRunReportsNoCheck)
{
    auto args = validatorArgs();
    setOpt(args, "num-elements-to-validate", 0);
    setOpt(args, "print-tensor-d", true);
    ValidatorHarness h(args);
    EXPECT_TRUE(h.validator->needMoreBenchmarkRuns());
    h.start();
    EXPECT_EQ(h.runWarmup(), "NO_CHECK");
    EXPECT_EQ(h.validator->error(), 0);
}

TEST_F(ReferenceValidatorChecksTest, TF32ProblemsValidateWithTolerance)
{
    // Floats compare equal when |ref - res| < tol * (|ref| + |res| + 1) (AlmostEqual in
    // Reference.hpp); tol is 0.0002 unless validate() passes a threshold: 0.01 * sqrt(K) for
    // TF32, 0.3 * sqrt(K) for BFloat16 compute inputs. validatePerturbed() compares ref = 1
    // with res = 1 + delta, so a delta passes when delta < tol * (3 + delta).
    auto expectPassed = [](ValidationOutcome const& outcome) {
        EXPECT_EQ(outcome.validation, "PASSED");
        EXPECT_EQ(outcome.errors, 0);
    };
    auto expectFailed = [](ValidationOutcome const& outcome) {
        EXPECT_EQ(outcome.validation, "FAILED");
        EXPECT_EQ(outcome.errors, 1);
    };

    {
        // K = 32: tol = 0.01 * sqrt(32) = 0.0566.
        //   delta 0.03: default 0.0002 * 3.03 = 0.0006 < 0.03 fails; TF32 0.0566 * 3.03 = 0.171
        //               > 0.03 passes.
        //   delta 0.5:  TF32 0.0566 * 3.5 = 0.198 < 0.5 fails.
        SCOPED_TRACE("TF32");
        expectFailed(validatePerturbed(validatorArgs(), 0.03f));

        auto args = validatorArgs();
        setOpt(args, "f32-xdl-math-op", rocisa::DataType::XFloat32);
        expectPassed(validatePerturbed(args, 0.0f));
        expectPassed(validatePerturbed(args, 0.03f));
        expectFailed(validatePerturbed(args, 0.5f));
    }
    {
        // M = K = 4 (A is 4x4, so K is 4 whichever way A is read): tol = 0.3 * sqrt(4) = 0.6.
        //   delta 0.3: default 0.0002 * 3.3 = 0.00066 < 0.3 fails; 0.6 * 3.3 = 1.98 > 0.3 passes.
        //   delta 5:   0.6 * 8 = 4.8 < 5 fails.
        SCOPED_TRACE("BFloat16 compute inputs");
        auto plain = validatorArgs();
        setOpt(plain, "problem-size", std::vector<std::vector<size_t>>{{4, 32, 1, 4}});
        expectFailed(validatePerturbed(plain, 0.3f));

        auto args = plain;
        setOpt(args, "compute-input-type-A", rocisa::DataType::BFloat16);
        setOpt(args, "compute-input-type-B", rocisa::DataType::BFloat16);
        expectPassed(validatePerturbed(args, 0.0f));
        expectPassed(validatePerturbed(args, 0.3f));
        expectFailed(validatePerturbed(args, 5.0f));
    }
    {
        // The existing 32x32x32 BFloat16 problem still validates an exact result.
        auto args = validatorArgs();
        setOpt(args, "compute-input-type-A", rocisa::DataType::BFloat16);
        setOpt(args, "compute-input-type-B", rocisa::DataType::BFloat16);
        ValidatorHarness h(args);
        h.start();
        EXPECT_EQ(h.runWarmup(), "PASSED");
    }
}

TEST_F(ReferenceValidatorChecksTest, SharedSplitOperandUsesTheOwnersInputs)
{
    // sharedA: N is split and A is shared. Otherwise M is split and B is shared.
    auto run = [](bool sharedA) {
        SCOPED_TRACE(sharedA ? "shared A" : "shared B");
        auto args = validatorArgs();
        setOpt(args, "split-devices", 2);
        setOpt(args, "split-dim", std::string(sharedA ? "N" : "M"));
        setOpt(args, "split-placement", std::string(sharedA ? "SLLL" : "LSLL"));
        ClientProblemFactory                                  factory(args);
        auto*                                                 problem = factory.problems()[0].get();
        std::vector<std::shared_ptr<DeviceContext>>           devices;
        std::vector<std::shared_ptr<OwnInputsInitialization>> inits;
        for(size_t d = 0; d < 2; d++)
        {
            auto init
                = std::make_shared<OwnInputsInitialization>(args, factory.sliceFactory(d));
            init->preProblem(factory.sliceProblem(problem, d));
            auto device      = std::make_shared<DeviceContext>(0, true);
            device->dataInit = init;
            inits.push_back(init);
            devices.push_back(device);
        }
        ReferenceValidator validator(args);
        validator.setSplit(&factory);
        validator.setDevices(&devices);
        validator.preProblem(problem);
        auto first  = std::dynamic_pointer_cast<ContractionInputs>(validator.referenceInputs(0));
        auto second = std::dynamic_pointer_cast<ContractionInputs>(validator.referenceInputs(1));
        ASSERT_TRUE(first != nullptr);
        ASSERT_TRUE(second != nullptr);

        // Each device's own host buffers, without the redirection.
        auto own0 = inits[0]->ownInputs(factory.sliceProblem(problem, 0));
        auto own1 = inits[1]->ownInputs(factory.sliceProblem(problem, 1));
        ASSERT_TRUE(own0 != nullptr);
        ASSERT_TRUE(own1 != nullptr);
        ASSERT_NE(own0->a, own1->a);
        ASSERT_NE(own0->b, own1->b);

        if(sharedA)
        {
            // Device 0 reads the owner's (the last device's) A; the owner keeps its own. B is
            // split, so every device keeps its own B.
            EXPECT_EQ(first->a, second->a);
            EXPECT_NE(first->b, second->b);
            EXPECT_EQ(first->a, own1->a);
            EXPECT_EQ(second->a, own1->a);
            EXPECT_EQ(first->b, own0->b);
            EXPECT_EQ(second->b, own1->b);
        }
        else
        {
            EXPECT_EQ(first->b, second->b);
            EXPECT_NE(first->a, second->a);
            EXPECT_EQ(first->b, own1->b);
            EXPECT_EQ(second->b, own1->b);
            EXPECT_EQ(first->a, own0->a);
            EXPECT_EQ(second->a, own1->a);
        }
    };
    run(true);
    run(false);
}

// validate() on a hand-built problem whose auxiliary tensors are outputs.
namespace
{
    class OutputsProblem : public ContractionProblemGemm
    {
    public:
        explicit OutputsProblem(ContractionProblemGemm const& p)
            : ContractionProblemGemm(p)
        {
        }

        void makeOutput(int idx, char const* name, rocisa::DataType type = rocisa::DataType::Float)
        {
            m_tensors[idx] = TensorDescriptor(name, type, {4, 4});
            m_tensors[idx].setAsOutput(true);
        }
        void clearTensors()
        {
            m_tensors.clear();
        }
    };

    ContractionProblemGemm baseProblem()
    {
        return ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 0.0, false, 1);
    }

    using T = ContractionProblemGemm::TENSOR;

    std::vector<std::pair<int, char const*>> const auxiliaryOutputs = {{T::A, "a"},
                                                                    {T::B, "b"},
                                                                    {T::C, "c"},
                                                                    {T::D, "d"},
                                                                    {T::E, "e"},
                                                                    {T::BIAS, "bias"},
                                                                    {T::GATE_RESIDUAL, "gate"},
                                                                    {T::SCALEA, "scaleA"},
                                                                    {T::SCALEB, "scaleB"},
                                                                    {T::SCALEC, "scaleC"},
                                                                    {T::SCALED, "scaleD"},
                                                                    {T::SCALEALPHAVEC, "sav"},
                                                                    {T::Synchronizer, "sync"},
                                                                    {T::AMAXD, "amaxD"}};

    // Points the tensor `idx` of the inputs at `ptr`.
    void setTensorPointer(ContractionInputs& in, int idx, void* ptr)
    {
        switch(idx)
        {
        case T::A: in.a = ptr; break;
        case T::B: in.b = ptr; break;
        case T::C: in.c = ptr; break;
        case T::D: in.d = ptr; break;
        case T::E: in.e = ptr; break;
        case T::BIAS: in.bias = ptr; break;
        case T::GATE_RESIDUAL: in.gateResidual = ptr; break;
        case T::SCALEA: in.scaleA = ptr; break;
        case T::SCALEB: in.scaleB = ptr; break;
        case T::SCALEC: in.scaleC = ptr; break;
        case T::SCALED: in.scaleD = ptr; break;
        case T::SCALEALPHAVEC: in.scaleAlphaVec = ptr; break;
        case T::Synchronizer: in.Synchronizer = ptr; break;
        case T::AMAXD: in.amaxD = ptr; break;
        default: break;
        }
    }
}

TEST_F(ReferenceValidatorChecksTest, ValidateChecksEveryKindOfOutputTensor)
{
    ValidatorHarness        h(validatorArgs());
    OutputsProblem problem(baseProblem());
    for(auto [idx, name] : auxiliaryOutputs)
        problem.makeOutput(idx, name);

    std::vector<std::vector<float>> refBufs(T::TENSOR_COUNT, std::vector<float>(16, 2.0f));
    std::vector<std::vector<float>> resBufs(T::TENSOR_COUNT, std::vector<float>(16, 2.0f));
    ContractionInputs               ref, res;
    ref.maxElements.assign(T::TENSOR_COUNT, 16);
    res.maxElements.assign(T::TENSOR_COUNT, 16);
    for(auto [idx, name] : auxiliaryOutputs)
    {
        setTensorPointer(ref, idx, refBufs[idx].data());
        setTensorPointer(res, idx, resBufs[idx].data());
    }

    auto validate = [&](ContractionProblemGemm const& gemm) {
        return h.validator->validate(gemm,
                                     ref,
                                     res,
                                     IndexRange::all(problem.d().totalLogicalElements()),
                                     BoundsCheckMode::Disable);
    };

    bool mismatch = true;
    auto out      = captureOut([&] { mismatch = validate(problem); });
    EXPECT_EQ(out.find("Check failed in output tensor"), std::string::npos) << out;
    EXPECT_FALSE(mismatch);

    // A wrong value in any one kind of output is reported against that tensor, and only that
    // one. One mismatching output among several is enough for validate() to report a mismatch.
    for(auto [idx, name] : auxiliaryOutputs)
    {
        SCOPED_TRACE(name);
        resBufs[idx][3] = -1.0f;
        mismatch        = false;
        out             = captureOut([&] { mismatch = validate(problem); });
        EXPECT_TRUE(mismatch);
        EXPECT_EQ(countOccurrences(out, "Check failed in output tensor"), 1u) << out;
        EXPECT_NE(out.find(std::string("Check failed in output tensor: [") + name + "]"),
                  std::string::npos)
            << out;
        resBufs[idx][3] = 2.0f;

        mismatch = true;
        out      = captureOut([&] { mismatch = validate(problem); });
        EXPECT_FALSE(mismatch);
        EXPECT_EQ(out.find("Check failed in output tensor"), std::string::npos) << out;
    }

    // An output without a buffer is an error.
    res.e = nullptr;
    expectRuntimeError([&] { validate(problem); },
                       "Unexpected null pointer or zero elements for tensor e");
    res.e = resBufs[T::E].data();
    ref.b = nullptr;
    expectRuntimeError([&] { validate(problem); },
                       "Unexpected null pointer or zero elements for tensor b");
    ref.b                     = refBufs[T::B].data();
    res.maxElements[T::AMAXD] = 0;
    expectRuntimeError([&] { validate(problem); },
                       "Unexpected null pointer or zero elements for tensor amaxD");
    res.maxElements[T::AMAXD] = 16;

    // A tensor kind that is never an output is rejected.
    problem.makeOutput(T::METADATA, "metadata");
    expectRuntimeError([&] { captureOut([&] { validate(problem); }); },
                       "Unrecognized output tensor.");

    // A problem without tensors has nothing to validate.
    OutputsProblem empty(baseProblem());
    empty.clearTensors();
    EXPECT_FALSE(validate(empty));
}
