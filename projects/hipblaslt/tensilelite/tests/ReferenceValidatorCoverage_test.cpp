// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Device-backed tests for ReferenceValidator: result comparison for every supported output
// data type, sampled validation, NaN bounds checking of padded buffers, tensor printing, the
// TF32 tolerance paths, grouped GEMM, shared split inputs, and the listener lifecycle.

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

        bool failed = true;
        captureOut(
            [&] { failed = v.checkResults(tensor, ref.data(), res.data(), n, false, 1, -1.0); });
        EXPECT_FALSE(failed);

        res[5]   = static_cast<T>(static_cast<float>(7));
        auto out = captureOut(
            [&] { failed = v.checkResults(tensor, ref.data(), res.data(), n, false, 1, -1.0); });
        EXPECT_TRUE(failed);
        EXPECT_NE(out.find("Check failed in output tensor"), std::string::npos) << out;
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
    checkType<BFloat16>(*h.validator, rocisa::DataType::BFloat16);
    checkType<int8_t>(*h.validator, rocisa::DataType::Int8);
}

TEST_F(ReferenceValidatorChecksTest, CheckResultsRejectsUnsupportedAndMissingData)
{
    ValidatorHarness       h(validatorArgs());
    std::vector<int8_t> buf(64, 0);

    TensorDescriptor packed("D", rocisa::DataType::Int8x4, {4, 4});
    EXPECT_THROW(h.validator->checkResults(packed, buf.data(), buf.data(), 16, false, 1, -1.0),
                 std::runtime_error);
    TensorDescriptor wide("D", rocisa::DataType::Int64, {4, 2});
    EXPECT_THROW(h.validator->checkResults(wide, buf.data(), buf.data(), 8, false, 1, -1.0),
                 std::runtime_error);

    TensorDescriptor f("D", rocisa::DataType::Float, {4, 4});
    EXPECT_THROW(h.validator->checkResults(f, nullptr, buf.data(), 16, false, 1, -1.0),
                 std::runtime_error);
    EXPECT_THROW(h.validator->checkResults(f, buf.data(), buf.data(), 0, false, 1, -1.0),
                 std::runtime_error);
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
            failed = h.validator->checkResults(
                tensor, ref.data(), buffer.data() + 4, maxElements, false, 1, -1.0);
        });
        if(out)
            *out = text;
        return failed;
    };

    std::string out;
    EXPECT_FALSE(check(&out));
    EXPECT_NE(out.find("Performed bounds check on 4 elements (4 before data)"), std::string::npos)
        << out;

    buffer[4 + 5] = 1.0f; // gap after the first column
    EXPECT_TRUE(check(nullptr));
    buffer[4 + 5] = bad;

    buffer[1] = 1.0f; // before the tensor
    EXPECT_TRUE(check(nullptr));
    buffer[1] = bad;

    buffer[maxElements - 1] = 1.0f; // after the tensor
    EXPECT_TRUE(check(nullptr));
    buffer[maxElements - 1] = bad;
    EXPECT_FALSE(check(nullptr));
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
}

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
    {
        auto args = validatorArgs();
        setOpt(args, "f32-xdl-math-op", rocisa::DataType::XFloat32);
        ValidatorHarness h(args);
        h.start();
        EXPECT_EQ(h.runWarmup(), "PASSED");
    }
    {
        auto args = validatorArgs();
        setOpt(args, "compute-input-type-A", rocisa::DataType::BFloat16);
        setOpt(args, "compute-input-type-B", rocisa::DataType::BFloat16);
        ValidatorHarness h(args);
        h.start();
        EXPECT_EQ(h.runWarmup(), "PASSED");
    }
}

TEST_F(ReferenceValidatorChecksTest, EnvironmentEnablesReferenceReuseVerification)
{
    ASSERT_EQ(setenv("TENSILELITE_VERIFY_REFERENCE_REUSE", "1", 1), 0);
    std::unique_ptr<ValidatorHarness> h;
    try
    {
        h = std::make_unique<ValidatorHarness>(validatorArgs());
    }
    catch(...)
    {
        unsetenv("TENSILELITE_VERIFY_REFERENCE_REUSE");
        throw;
    }
    unsetenv("TENSILELITE_VERIFY_REFERENCE_REUSE");
    h->start();
    // Inputs unchanged since preProblem: each preSolution (one in start()) recomputes the
    // reference and compares it.
    h->dataInit->preSolution(&h->solution);
    EXPECT_NO_THROW(h->validator->preSolution(&h->solution));
    auto out = captureOut([&] { h->validator->finalizeReport(); });
    EXPECT_NE(out.find("REFERENCE_REUSE_VERIFIED:2"), std::string::npos) << out;
}

TEST_F(ReferenceValidatorChecksTest, SharedSplitOperandUsesTheOwnersInputs)
{
    auto args = validatorArgs();
    setOpt(args, "split-devices", 2);
    setOpt(args, "split-dim", std::string("N"));
    setOpt(args, "split-placement", std::string("SLLL"));
    ClientProblemFactory                             factory(args);
    auto*                                            problem = factory.problems()[0].get();
    std::vector<std::shared_ptr<DeviceContext>>      devices;
    std::vector<std::shared_ptr<DataInitialization>> inits;
    for(size_t d = 0; d < 2; d++)
    {
        auto init = std::make_shared<DataInitialization>(args, factory.sliceFactory(d));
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
    // N is split, so A is shared: device 0 reads the owner's (the last device's) A.
    EXPECT_EQ(first->a, second->a);
    EXPECT_NE(first->b, second->b);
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

    bool mismatch = true;
    auto out      = captureOut([&] { mismatch = h.validator->validate(problem, ref, res); });
    EXPECT_EQ(out.find("Check failed in output tensor"), std::string::npos) << out;
    EXPECT_FALSE(mismatch);

    // A wrong bias is reported against the bias tensor. One mismatching output among several
    // is enough for validate() to report a mismatch.
    resBufs[T::BIAS][3] = -1.0f;
    mismatch            = false;
    out = captureOut([&] { mismatch = h.validator->validate(problem, ref, res); });
    EXPECT_TRUE(mismatch);
    EXPECT_NE(out.find("Check failed in output tensor"), std::string::npos) << out;
    EXPECT_NE(out.find("bias"), std::string::npos) << out;
    resBufs[T::BIAS][3] = 2.0f;

    // An output without a buffer is an error.
    res.e = nullptr;
    EXPECT_THROW(h.validator->validate(problem, ref, res), std::runtime_error);
    res.e = resBufs[T::E].data();
    res.maxElements[T::AMAXD] = 0;
    EXPECT_THROW(h.validator->validate(problem, ref, res), std::runtime_error);
    res.maxElements[T::AMAXD] = 16;

    // A tensor kind that is never an output is rejected.
    problem.makeOutput(T::METADATA, "metadata");
    EXPECT_THROW(captureOut([&] { h.validator->validate(problem, ref, res); }),
                 std::runtime_error);

    // A problem without tensors has nothing to validate.
    OutputsProblem empty(baseProblem());
    empty.clearTensors();
    EXPECT_FALSE(h.validator->validate(empty, ref, res));
}
