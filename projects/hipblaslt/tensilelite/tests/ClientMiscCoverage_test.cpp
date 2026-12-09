// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Tests for smaller client pieces: LogLevel text conversion, TimingEvents on a device, the
// SynchronizerValidator's device readback/clear path, and ClientProblemFactory options that
// shape the auxiliary tensors.

#include <gtest/gtest.h>

#include "ClientProblemFactory.hpp"
#include "DeviceContext.hpp"
#include "ProgramOptions.hpp"
#include "ResultReporter.hpp"
#include "Rotating.hpp"
#include "SynchronizerValidator.hpp"
#include "TimingEvents.hpp"

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <hip/hip_runtime.h>

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace TensileLite;
using namespace TensileLite::Client;

namespace
{
    bool haveDevice()
    {
        int n = 0;
        return hipGetDeviceCount(&n) == hipSuccess && n > 0;
    }

    template <typename T>
    void setArg(po::variables_map& args, std::string const& name, T value)
    {
        args[name].value() = std::move(value);
    }

    po::variables_map factoryArgs(bool withIdentifier = true)
    {
        po::variables_map args;
        if(withIdentifier)
            setArg(args, "problem-identifier", std::string("Contraction_l_Ailk_Bljk_Cijk_Dijk"));
        setArg(args, "problem-size", std::vector<std::vector<size_t>>{{32, 16, 1, 8}});
        setArg(args, "strided-batched", true);
        setArg(args, "batch-mode", 0);
        setArg(args, "grouped-gemm", false);
        setArg(args, "sparse", 0);
        setArg(args, "high-precision-accumulate", false);
        setArg(args, "kernel-language", KernelLanguage::Any);
        setArg(args, "performance-metric", PerformanceMetric::DeviceEfficiency);
        setArg(args, "deterministic-mode", false);
        setArg(args, "c-equal-d", false);
        setArg(args, "type", rocisa::DataType::Float);
        setArg(args, "alpha-type", rocisa::DataType::Float);
        setArg(args, "beta-type", rocisa::DataType::Float);
        setArg(args, "compute-input-type-A", rocisa::DataType::Float);
        setArg(args, "compute-input-type-B", rocisa::DataType::Float);
        setArg(args, "f32-xdl-math-op", rocisa::DataType::Float);
        setArg(args, "activation-compute-type", rocisa::DataType::Float);
        setArg(args, "mx-a-block", 0);
        setArg(args, "mx-b-block", 0);
        setArg(args, "mx-a-type", rocisa::DataType::E8);
        setArg(args, "mx-b-type", rocisa::DataType::E8);
        setArg(args, "mx-scale-format", 0);
        setArg(args, "fused-a2a", FusedA2A::Disabled);
        setArg(args, "metadata-layout", 0);
        setArg(args, "a-ops", TensorOps{});
        setArg(args, "b-ops", TensorOps{});
        setArg(args, "c-ops", TensorOps{});
        setArg(args, "d-ops", TensorOps{});
        setArg(args, "use-e", false);
        setArg(args, "use-gradient", false);
        setArg(args, "output-amaxD", false);
        setArg(args, "use-scaleAB", std::string());
        setArg(args, "use-scaleCD", false);
        setArg(args, "use-bias", 0);
        setArg(args, "bias-source", static_cast<int>(ContractionProblemGemm::TENSOR::D));
        setArg(args, "use-scaleAlphaVec", 0);
        setArg(args, "device-scalar-alpha", false);
        setArg(args, "device-idx", 0);
        return args;
    }

    ContractionProblemGemm const& gemmAt(ClientProblemFactory const& f, size_t i = 0)
    {
        return dynamic_cast<ContractionProblemGemm const&>(*f.problems().at(i));
    }

    class MiscReporter : public ResultReporter
    {
    public:
        std::vector<std::string> validations;
        std::string              logged;

        void reportValue_string(std::string const& key, std::string const& value) override
        {
            if(key == ResultKey::Validation)
                validations.push_back(value);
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
        bool logAtLevel(LogLevel) override
        {
            return true;
        }
        void logMessage(LogLevel, std::string const& message) override
        {
            logged += message;
        }
    };

    class UnknownKindProblem : public ContractionProblem
    {
    public:
        UnknownKindProblem()
            : ContractionProblem(0)
        {
        }
        std::vector<ConstantDescriptor> const constants() const override
        {
            return {};
        }
        std::string description() const override
        {
            return "UnknownKind";
        }
    };

    // A zeroed device buffer of `n` 32-bit words, freed on destruction.
    struct DeviceInts
    {
        uint32_t* ptr = nullptr;
        size_t    ints;
        explicit DeviceInts(size_t n)
            : ints(n)
        {
            HIP_CHECK_EXC(hipMalloc(&ptr, n * sizeof(uint32_t)));
            HIP_CHECK_EXC(hipMemset(ptr, 0, n * sizeof(uint32_t)));
        }
        ~DeviceInts()
        {
            static_cast<void>(hipFree(ptr));
        }
        void set(size_t i, uint32_t v)
        {
            HIP_CHECK_EXC(hipMemcpy(ptr + i, &v, sizeof(v), hipMemcpyHostToDevice));
        }
        size_t nonzero() const
        {
            std::vector<uint32_t> host(ints);
            HIP_CHECK_EXC(
                hipMemcpy(host.data(), ptr, ints * sizeof(uint32_t), hipMemcpyDeviceToHost));
            size_t n = 0;
            for(auto v : host)
                n += v != 0;
            return n;
        }
    };

    po::variables_map syncArgs()
    {
        po::variables_map vm;
        vm["check-synchronizer"].value() = true;
        return vm;
    }
}

TEST(LogLevelNames, TextRoundTrip)
{
    std::vector<std::pair<LogLevel, std::string>> const names = {{LogLevel::Error, "Error"},
                                                                 {LogLevel::Terse, "Terse"},
                                                                 {LogLevel::Normal, "Normal"},
                                                                 {LogLevel::Verbose, "Verbose"},
                                                                 {LogLevel::Debug, "Debug"}};
    for(auto const& [level, name] : names)
    {
        EXPECT_EQ(ToString(level), name);
        std::ostringstream out;
        out << level;
        EXPECT_EQ(out.str(), name);

        std::istringstream in(name);
        LogLevel           parsed = LogLevel::Count;
        in >> parsed;
        EXPECT_EQ(parsed, level);
    }
    EXPECT_EQ(ToString(LogLevel::Count), "Invalid");

    // An unknown name leaves the level unchanged.
    std::istringstream in("Loud");
    LogLevel           parsed = LogLevel::Terse;
    in >> parsed;
    EXPECT_EQ(parsed, LogLevel::Terse);
}

struct SynchronizerValidatorDeviceTest : public ::testing::Test
{
    std::shared_ptr<DeviceContext>              device;
    std::vector<std::shared_ptr<DeviceContext>> devices;
    std::shared_ptr<MiscReporter>         reporter = std::make_shared<MiscReporter>();
    ContractionProblemGemm                      problem
        = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 0.0, false, 1);

    void SetUp() override
    {
        if(!haveDevice())
            GTEST_SKIP() << "needs a device";
        device  = std::make_shared<DeviceContext>(0, true);
        devices = {device};
        problem.setSynchronizer(rocisa::DataType::Float, 64);
    }

    std::unique_ptr<SynchronizerValidator> makeValidator()
    {
        auto v = std::make_unique<SynchronizerValidator>(syncArgs());
        v->setDevices(&devices);
        v->setReporter(reporter);
        return v;
    }

    static std::shared_ptr<ContractionInputs> inputsWith(void* sync)
    {
        auto in          = std::make_shared<ContractionInputs>();
        in->Synchronizer = sync;
        return in;
    }

    void runIteration(SynchronizerValidator& v)
    {
        v.beginRunIteration();
        v.preEnqueues();
        v.checkRunIteration();
    }
};

TEST_F(SynchronizerValidatorDeviceTest, DirtyBufferIsReportedOnceAndCleared)
{
    DeviceInts dirty(64), clean(64);
    dirty.set(5, 7);
    dirty.set(9, 1);

    auto v = makeValidator();
    v->preProblem(&problem);
    v->preSolution(nullptr);
    // The same buffer twice is read once; a missing buffer or input is skipped.
    device->inputArr = {inputsWith(dirty.ptr),
                        inputsWith(dirty.ptr),
                        inputsWith(clean.ptr),
                        inputsWith(nullptr),
                        nullptr};
    runIteration(*v);
    v->postSolution();

    EXPECT_EQ(reporter->validations, (std::vector<std::string>{"FAILED"}));
    EXPECT_EQ(v->error(), 1);
    auto const residue = std::string("2/64 ints nonzero, first at int offset 5");
    auto const at      = reporter->logged.find(residue);
    EXPECT_NE(at, std::string::npos) << reporter->logged;
    EXPECT_EQ(reporter->logged.find(residue, at + 1), std::string::npos) << reporter->logged;
    EXPECT_EQ(dirty.nonzero(), 0u);

    // A later solution that leaves the buffers clean passes.
    v->preSolution(nullptr);
    runIteration(*v);
    v->postSolution();
    EXPECT_EQ(v->error(), 1);
}

TEST_F(SynchronizerValidatorDeviceTest, NarrowOrEmptySynchronizerIsSkipped)
{
    DeviceInts dirty(64);
    dirty.set(0, 1);

    // Half alpha: the declared buffer is narrower than the ints the kernel uses.
    auto narrow = problem;
    narrow.setSynchronizer(rocisa::DataType::Half, 64);
    auto v = makeValidator();
    v->preProblem(&narrow);
    v->preSolution(nullptr);
    device->inputArr = {inputsWith(dirty.ptr)};
    runIteration(*v);
    runIteration(*v);
    v->postSolution();
    EXPECT_EQ(v->error(), 0);
    auto const warning = std::string("cannot cover the range the kernel uses");
    auto const at      = reporter->logged.find(warning);
    EXPECT_NE(at, std::string::npos) << reporter->logged;
    EXPECT_EQ(reporter->logged.find(warning, at + 1), std::string::npos) << "warned twice";

    // No Synchronizer tensor: nothing to read.
    auto none = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 0.0, false, 1);
    v->preProblem(&none);
    v->preSolution(nullptr);
    runIteration(*v);
    v->postSolution();
    EXPECT_EQ(v->error(), 0);
    EXPECT_EQ(dirty.nonzero(), 1u);
}

TEST_F(SynchronizerValidatorDeviceTest, UnknownProblemKindFailsTheSolution)
{
    DeviceInts buffer(64);
    UnknownKindProblem odd;
    auto             v = makeValidator();
    v->preProblem(&odd);
    v->preSolution(nullptr);
    device->inputArr = {inputsWith(buffer.ptr)};
    // The check rethrows to the caller and remembers the failure for postSolution.
    EXPECT_THROW(runIteration(*v), std::runtime_error);
    v->postSolution();
    EXPECT_EQ(v->error(), 1);
    EXPECT_EQ(reporter->validations, (std::vector<std::string>{"FAILED"}));
}

TEST(ClientProblemFactoryOptions, AuxiliaryTensorOptions)
{
    auto args = factoryArgs();
    setArg(args, "use-gate-residual", true);
    setArg(args, "gate-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});
    setArg(args, "use-e", true);
    setArg(args, "output-amaxD", true);
    setArg(args, "use-scaleAB", std::string("Vector"));
    setArg(args, "use-scaleCD", true);
    setArg(args, "activation-type", ActivationType::Relu);
    setArg(args, "activation-no-guard", true);
    setArg(args, "max-workspace-size", size_t(1) << 20);
    ClientProblemFactory factory(args);
    auto const&          p = gemmAt(factory);

    EXPECT_EQ(p.gateResidual().dataType(), rocisa::DataType::Float);
    EXPECT_EQ(p.gateResidual().sizes(), p.d().sizes());
    EXPECT_TRUE(p.e().isOutput());
    EXPECT_EQ(p.e().sizes(), p.d().sizes());
    EXPECT_TRUE(p.amaxd().isOutput());
    auto const& sync = p.tensors()[ContractionProblemGemm::TENSOR::Synchronizer];
    EXPECT_EQ(sync.dataType(), rocisa::DataType::Int32);
    EXPECT_EQ(sync.totalLogicalElements(), 1u);
    EXPECT_EQ(p.tensors()[ContractionProblemGemm::TENSOR::SCALEA].totalLogicalElements(), 32u);
    EXPECT_EQ(p.tensors()[ContractionProblemGemm::TENSOR::SCALEB].totalLogicalElements(), 16u);
    EXPECT_TRUE(p.useScaleCD());
    EXPECT_EQ(p.activationType(), ActivationType::Relu);
    EXPECT_TRUE(p.activationNoGuard());
    EXPECT_EQ(factory.workspaceSize(), size_t(1) << 20);

    // Scalar scaleAB: one element each. With gradient E is an input.
    setArg(args, "use-scaleAB", std::string("Scalar"));
    setArg(args, "use-gradient", true);
    ClientProblemFactory scalar(args);
    auto const&          q = gemmAt(scalar);
    EXPECT_EQ(q.tensors()[ContractionProblemGemm::TENSOR::SCALEA].totalLogicalElements(), 1u);
    EXPECT_EQ(q.tensors()[ContractionProblemGemm::TENSOR::SCALEB].totalLogicalElements(), 1u);
    EXPECT_FALSE(q.e().isOutput());
}

TEST(ClientProblemFactoryOptions, ExplicitStrides)
{
    // One stride set applies to every problem.
    auto args = factoryArgs();
    setArg(args, "use-e", true);
    setArg(args, "use-bias", 1);
    setArg(args, "bias-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});
    setArg(args, "use-gate-residual", true);
    setArg(args, "gate-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});
    setArg(args, "a-strides", std::vector<std::vector<size_t>>{{1, 40, 40 * 8}});
    setArg(args, "e-strides", std::vector<std::vector<size_t>>{{1, 48, 48 * 16}});
    setArg(args, "gate-strides", std::vector<std::vector<size_t>>{{1, 36, 36 * 16}});
    setArg(args, "bias-strides", std::vector<std::vector<size_t>>{{1, 32, 32}});
    {
        ClientProblemFactory factory(args);
        auto const&          p = gemmAt(factory);
        EXPECT_EQ(p.a().strides()[1], 40u);
        EXPECT_EQ(p.e().strides()[1], 48u);
        EXPECT_EQ(p.gateResidual().strides()[1], 36u);
    }

    // One stride set per problem.
    setArg(args, "problem-size", std::vector<std::vector<size_t>>{{32, 16, 1, 8}, {16, 16, 1, 8}});
    setArg(args, "a-strides", std::vector<std::vector<size_t>>{{1, 40, 320}, {1, 24, 192}});
    setArg(args, "e-strides", std::vector<std::vector<size_t>>{{1, 48, 768}, {1, 20, 320}});
    setArg(args, "gate-strides", std::vector<std::vector<size_t>>{{1, 36, 576}, {1, 18, 288}});
    setArg(args, "bias-strides", std::vector<std::vector<size_t>>{{1, 32, 32}, {1, 16, 16}});
    ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 2u);
    EXPECT_EQ(gemmAt(factory, 0).a().strides()[1], 40u);
    EXPECT_EQ(gemmAt(factory, 1).a().strides()[1], 24u);
    EXPECT_EQ(gemmAt(factory, 1).e().strides()[1], 20u);
    EXPECT_EQ(gemmAt(factory, 1).gateResidual().strides()[1], 18u);
}

TEST(ClientProblemFactoryOptions, MismatchedBiasAndScaleAlphaVecModesAreSkipped)
{
    auto args = factoryArgs();
    setArg(args, "use-bias", 1);
    setArg(args, "bias-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});
    setArg(args, "use-scaleAlphaVec", 1);
    setArg(args,
           "activation-enum-args",
           std::vector<ActivationType>{ActivationType::None, ActivationType::Relu});
    ClientProblemFactory same(args);
    ASSERT_EQ(same.problems().size(), 2u); // one per activation
    EXPECT_EQ(gemmAt(same, 1).getParams().activationEnum(), ActivationType::Relu);

    // Bias along M (1) and scaleAlphaVec along N (2) do not combine: no problems.
    setArg(args, "use-scaleAlphaVec", 2);
    ClientProblemFactory mixed(args);
    EXPECT_TRUE(mixed.problems().empty());
}

TEST(ClientProblemFactoryOptions, InvalidOptionCombinationsAreRejected)
{
    {
        // The problem layout comes only from the identifier, and the factory says so
        // itself rather than failing later on the layout it could not build.
        auto args = factoryArgs(/*withIdentifier=*/false);
        try
        {
            ClientProblemFactory factory{args};
            ADD_FAILURE() << "a factory without a problem identifier was accepted";
        }
        catch(std::runtime_error const& e)
        {
            EXPECT_NE(std::string(e.what()).find("only accepts identifier"), std::string::npos)
                << e.what();
        }
    }
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", 7);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
    }
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", 1);
        setArg(args, "strided-batched", false);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
    }
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", 1);
        setArg(args, "grouped-gemm", true);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
    }
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", 1);
        setArg(args, "sparse", 1);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
    }
    {
        auto args = factoryArgs();
        setArg(args, "device-scalar-alpha", true);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
    }
    {
        auto args = factoryArgs();
        setArg(args, "split-devices", 2);
        setArg(args, "split-dim", std::string("M"));
        setArg(args, "split-align", std::string("sometimes"));
        EXPECT_THROW(ClientProblemFactory{args}, std::runtime_error);
    }
}

TEST(RotatingMemoryChecks, MismatchedBufferCountsAndModesAreRejected)
{
    RotatingMemory memory(2);
    EXPECT_THROW(memory.addRotatingSize({16}), std::runtime_error);
    EXPECT_THROW(memory.raiseOriginalSizes({16, 16, 16}), std::runtime_error);
    memory.addRotatingSize({16, 32});
    // Only modes 0 and 1 exist; the mode is checked before anything is allocated.
    EXPECT_THROW(memory.createRotatingMemory(2, 64), std::runtime_error);
    EXPECT_EQ(memory.getData(), nullptr);
}
