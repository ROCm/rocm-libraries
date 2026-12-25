// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Tests for smaller client pieces: LogLevel text conversion, the SynchronizerValidator's device
// readback/clear path and the checks it skips, ClientProblemFactory options that shape the
// auxiliary tensors, and the argument checks of RotatingMemory.

#include <gtest/gtest.h>

#include "ClientProblemFactory.hpp"
#include "DeviceContext.hpp"
#include "ProgramOptions.hpp"
#include "ResultReporter.hpp"
#include "Rotating.hpp"
#include "SynchronizerValidator.hpp"

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/KernelLanguageTypes.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>
#include <Tensile/ScaleAlphaVec.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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

    // Runs `run` and expects it to throw an E whose message contains `text`, so that the
    // expectation is tied to one throw site and not to any exception of that type.
    template <typename E, typename F>
    void expectThrowWith(F&& run, std::string const& text)
    {
        try
        {
            run();
            ADD_FAILURE() << "nothing was thrown; expected: " << text;
        }
        catch(E const& e)
        {
            EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
        }
        catch(std::exception const& e)
        {
            ADD_FAILURE() << "wrong exception type (" << e.what() << "); expected: " << text;
        }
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
            // The destructor does not run if the constructor throws: free the buffer here.
            hipError_t const zeroed = hipMemset(ptr, 0, n * sizeof(uint32_t));
            if(zeroed != hipSuccess)
            {
                static_cast<void>(hipFree(ptr));
                ptr = nullptr;
            }
            HIP_CHECK_EXC(zeroed);
        }
        DeviceInts(DeviceInts const&)            = delete;
        DeviceInts& operator=(DeviceInts const&) = delete;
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

    // Records the buffers the validator reduces on the device and the ones it reads back.
    class CountingValidator : public SynchronizerValidator
    {
    public:
        using SynchronizerValidator::SynchronizerValidator;

        std::vector<void const*> reduced;
        std::vector<void const*> read;

        size_t reductionsOf(void const* buffer) const
        {
            return static_cast<size_t>(std::count(reduced.begin(), reduced.end(), buffer));
        }
        size_t readsOf(void const* buffer) const
        {
            return static_cast<size_t>(std::count(read.begin(), read.end(), buffer));
        }

    protected:
        uint8_t* readBuffer(int deviceId, void* device, size_t bytes) override
        {
            read.push_back(device);
            return SynchronizerValidator::readBuffer(deviceId, device, bytes);
        }
        bool reduceBuffer(int deviceId, void const* device, size_t bytes, uint32_t& any) override
        {
            reduced.push_back(device);
            return SynchronizerValidator::reduceBuffer(deviceId, device, bytes, any);
        }
    };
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
        EXPECT_FALSE(in.fail()) << name;
        EXPECT_EQ(parsed, level);
    }
    EXPECT_EQ(ToString(LogLevel::Count), "Invalid");

    // A name that is not a level fails the read and leaves the level unchanged. Names are
    // matched exactly, so "Invalid" (the text of Count) and a different case are not levels.
    for(auto const* unknown : {"Loud", "Invalid", "terse"})
    {
        std::istringstream in(unknown);
        LogLevel           parsed = LogLevel::Terse;
        in >> parsed;
        EXPECT_TRUE(in.fail()) << unknown;
        EXPECT_EQ(parsed, LogLevel::Terse) << unknown;
    }
}

struct SynchronizerValidatorDeviceTest : public ::testing::Test
{
    std::shared_ptr<DeviceContext>              device;
    std::vector<std::shared_ptr<DeviceContext>> devices;
    std::shared_ptr<MiscReporter>         reporter = std::make_shared<MiscReporter>();
    ContractionProblemGemm                      problem
        = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 0.0, false, 1);

    // A context on the default stream makes no HIP call, so the fixture itself needs no
    // device. Only the tests that read device memory skip without one.
    void SetUp() override
    {
        device  = std::make_shared<DeviceContext>(0, true);
        devices = {device};
        problem.setSynchronizer(rocisa::DataType::Float, 64);
    }

    std::unique_ptr<CountingValidator> makeValidator()
    {
        auto v = std::make_unique<CountingValidator>(syncArgs());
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
    if(!haveDevice())
        GTEST_SKIP() << "needs a device";

    DeviceInts dirty(64), clean(64);
    dirty.set(5, 7);
    dirty.set(9, 1);

    auto v = makeValidator();
    v->preProblem(&problem);
    v->preSolution(nullptr);
    // The dirty buffer is listed twice; a missing buffer or input is skipped.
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
    // The residue is cleared when it is reported, so one message does not show that the
    // buffer listed twice was visited once: count the device accesses. A dirty buffer is read
    // back once (for the diagnostic, or as the host reduction) and reduced on the device at
    // most once; a clean one is either reduced on the device or read back, once.
    EXPECT_EQ(v->readsOf(dirty.ptr), 1u);
    EXPECT_LE(v->reductionsOf(dirty.ptr), 1u);
    EXPECT_EQ(v->readsOf(clean.ptr) + v->reductionsOf(clean.ptr), 1u);
    // The missing buffer is never handed to the device.
    EXPECT_EQ(v->readsOf(nullptr) + v->reductionsOf(nullptr), 0u);

    // A later solution that leaves the buffers clean passes.
    v->preSolution(nullptr);
    runIteration(*v);
    v->postSolution();
    EXPECT_EQ(v->error(), 1);
}

TEST_F(SynchronizerValidatorDeviceTest, NarrowOrEmptySynchronizerIsSkipped)
{
    // Neither case may touch the buffer, so it can live in host memory: no device needed.
    std::vector<uint32_t> dirty(64, 0);
    dirty[0] = 1;

    // Half alpha: the declared buffer is narrower than the ints the kernel uses.
    auto narrow = problem;
    narrow.setSynchronizer(rocisa::DataType::Half, 64);
    auto v = makeValidator();
    v->preProblem(&narrow);
    v->preSolution(nullptr);
    device->inputArr = {inputsWith(dirty.data())};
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
    // Neither reduced nor read back, and so not cleared either.
    EXPECT_TRUE(v->reduced.empty());
    EXPECT_TRUE(v->read.empty());
    EXPECT_EQ(dirty[0], 1u);
    EXPECT_EQ(std::count(dirty.begin(), dirty.end(), 0u), 63);
}

TEST_F(SynchronizerValidatorDeviceTest, UnknownProblemKindFailsTheSolution)
{
    // The check fails before it reaches the buffer, so host memory will do: no device needed.
    std::vector<uint32_t> buffer(64, 0);
    UnknownKindProblem    odd;
    auto                  v = makeValidator();
    v->preProblem(&odd);
    v->preSolution(nullptr);
    device->inputArr = {inputsWith(buffer.data())};
    // The check rethrows to the caller and remembers the failure for postSolution.
    expectThrowWith<std::runtime_error>([&] { runIteration(*v); },
                                        "Failed to cast to any ContractionProblem");
    v->postSolution();
    EXPECT_EQ(v->error(), 1);
    EXPECT_EQ(reporter->validations, (std::vector<std::string>{"FAILED"}));
    EXPECT_TRUE(v->reduced.empty());
    EXPECT_TRUE(v->read.empty());
}

TEST(ClientProblemFactoryOptions, AuxiliaryTensorOptions)
{
    auto args = factoryArgs();
    setArg(args, "use-gate-residual", true);
    // Half is neither the default gate type nor the type of A (both Float), which is what an
    // unset gate type resolves to.
    setArg(args, "gate-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Half});
    setArg(args, "use-e", true);
    setArg(args, "output-amaxD", true);
    setArg(args, "use-scaleAB", std::string("Vector"));
    setArg(args, "use-scaleCD", true);
    setArg(args, "activation-type", ActivationType::Relu);
    setArg(args, "activation-no-guard", true);
    setArg(args, "max-workspace-size", size_t(1) << 20);
    ClientProblemFactory factory(args);
    auto const&          p = gemmAt(factory);

    // Sizes are (M, N, batch, K): D, and with it E and the gate residual, is M x N x batch.
    EXPECT_EQ(p.d().sizes(), (std::vector<size_t>{32, 16, 1}));
    EXPECT_EQ(p.gateResidual().dataType(), rocisa::DataType::Half);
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
    // scaleC and scaleD are one beta-typed scalar each.
    for(auto t : {ContractionProblemGemm::TENSOR::SCALEC, ContractionProblemGemm::TENSOR::SCALED})
    {
        EXPECT_EQ(p.tensors()[t].dataType(), rocisa::DataType::Float) << t;
        EXPECT_EQ(p.tensors()[t].totalLogicalElements(), 1u) << t;
    }
    EXPECT_EQ(p.activationType(), ActivationType::Relu);
    EXPECT_TRUE(p.activationNoGuard());
    EXPECT_EQ(factory.workspaceSize(), size_t(1) << 20);
    EXPECT_EQ(p.workspaceSize(), size_t(1) << 20);

    // Scalar scaleAB: one element each. With gradient E is an input. Without amaxD the
    // Synchronizer is the alpha-typed buffer of 409600 elements, and without scaleCD there
    // are no scaleC and scaleD tensors.
    setArg(args, "use-scaleAB", std::string("Scalar"));
    setArg(args, "use-gradient", true);
    setArg(args, "output-amaxD", false);
    setArg(args, "use-scaleCD", false);
    ClientProblemFactory scalar(args);
    auto const&          q = gemmAt(scalar);
    EXPECT_EQ(q.tensors()[ContractionProblemGemm::TENSOR::SCALEA].totalLogicalElements(), 1u);
    EXPECT_EQ(q.tensors()[ContractionProblemGemm::TENSOR::SCALEB].totalLogicalElements(), 1u);
    EXPECT_FALSE(q.e().isOutput());
    auto const& qSync = q.tensors()[ContractionProblemGemm::TENSOR::Synchronizer];
    EXPECT_EQ(qSync.dataType(), rocisa::DataType::Float);
    EXPECT_EQ(qSync.totalLogicalElements(), 409600u);
    EXPECT_FALSE(q.useScaleCD());
    EXPECT_EQ(q.tensors()[ContractionProblemGemm::TENSOR::SCALEC].totalLogicalElements(), 0u);
    EXPECT_EQ(q.tensors()[ContractionProblemGemm::TENSOR::SCALED].totalLogicalElements(), 0u);
}

TEST(ClientProblemFactoryOptions, ExplicitStrides)
{
    using Sizes   = std::vector<size_t>;
    using PerSize = std::vector<Sizes>;

    // Sizes are (M, N, batch, K). A is M x K x batch; D, E and the gate residual are
    // M x N x batch; the bias (along M here) is M x 1 x batch. A stride list is given whole:
    // {1, leading dimension, batch stride}.
    auto args = factoryArgs();
    setArg(args, "problem-size", PerSize{{32, 16, 1, 8}, {16, 16, 1, 8}});
    setArg(args, "use-e", true);
    setArg(args, "use-bias", 1);
    setArg(args, "bias-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});
    setArg(args, "use-gate-residual", true);
    setArg(args, "gate-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});

    // No strides given: everything is tight, and the bias has no batch stride.
    {
        ClientProblemFactory factory(args);
        ASSERT_EQ(factory.problems().size(), 2u);
        EXPECT_EQ(gemmAt(factory, 0).a().strides(), (Sizes{1, 32, 32 * 8}));
        EXPECT_EQ(gemmAt(factory, 1).a().strides(), (Sizes{1, 16, 16 * 8}));
        EXPECT_EQ(gemmAt(factory, 0).bias().strides(), (Sizes{1, 32, 0}));
        EXPECT_EQ(gemmAt(factory, 1).bias().strides(), (Sizes{1, 16, 0}));
    }

    // One stride set applies to every problem. Only the batch stride (the third entry) of
    // bias-strides is used, so a list without one leaves the bias as it is by default.
    setArg(args, "a-strides", PerSize{{1, 40, 40 * 8}});
    setArg(args, "e-strides", PerSize{{1, 48, 48 * 16}});
    setArg(args, "gate-strides", PerSize{{1, 36, 36 * 16}});
    setArg(args, "bias-strides", PerSize{{1, 32}});
    {
        ClientProblemFactory factory(args);
        ASSERT_EQ(factory.problems().size(), 2u);
        for(size_t i = 0; i < 2; i++)
        {
            auto const& p = gemmAt(factory, i);
            EXPECT_EQ(p.a().strides(), (Sizes{1, 40, 320})) << i;
            EXPECT_EQ(p.e().strides(), (Sizes{1, 48, 768})) << i;
            EXPECT_EQ(p.gateResidual().strides(), (Sizes{1, 36, 576})) << i;
            // B was given no strides and stays tight: K x N x batch.
            EXPECT_EQ(p.b().strides(), (Sizes{1, 8, 8 * 16})) << i;
        }
        // The padded A spans (K - 1) leading dimensions and one column of M elements.
        EXPECT_EQ(gemmAt(factory, 0).a().totalAllocatedElements(), 7u * 40u + 32u);
        EXPECT_EQ(gemmAt(factory, 1).a().totalAllocatedElements(), 7u * 40u + 16u);
        EXPECT_EQ(gemmAt(factory, 0).bias().strides(), (Sizes{1, 32, 0}));
        EXPECT_EQ(gemmAt(factory, 1).bias().strides(), (Sizes{1, 16, 0}));
    }

    // One stride set per problem. The bias batch strides differ from the bias lengths, so
    // they can only come from the third entry.
    setArg(args, "a-strides", PerSize{{1, 40, 320}, {1, 24, 192}});
    setArg(args, "e-strides", PerSize{{1, 48, 768}, {1, 20, 320}});
    setArg(args, "gate-strides", PerSize{{1, 36, 576}, {1, 18, 288}});
    setArg(args, "bias-strides", PerSize{{1, 32, 64}, {1, 16, 48}});
    ClientProblemFactory factory(args);
    ASSERT_EQ(factory.problems().size(), 2u);
    EXPECT_EQ(gemmAt(factory, 0).a().strides(), (Sizes{1, 40, 320}));
    EXPECT_EQ(gemmAt(factory, 1).a().strides(), (Sizes{1, 24, 192}));
    EXPECT_EQ(gemmAt(factory, 0).e().strides(), (Sizes{1, 48, 768}));
    EXPECT_EQ(gemmAt(factory, 1).e().strides(), (Sizes{1, 20, 320}));
    EXPECT_EQ(gemmAt(factory, 0).gateResidual().strides(), (Sizes{1, 36, 576}));
    EXPECT_EQ(gemmAt(factory, 1).gateResidual().strides(), (Sizes{1, 18, 288}));
    EXPECT_EQ(gemmAt(factory, 0).bias().strides(), (Sizes{1, 32, 64}));
    EXPECT_EQ(gemmAt(factory, 1).bias().strides(), (Sizes{1, 16, 48}));
    EXPECT_EQ(gemmAt(factory, 1).a().totalAllocatedElements(), 7u * 24u + 16u);
}

TEST(ClientProblemFactoryOptions, MismatchedBiasAndScaleAlphaVecModesAreSkipped)
{
    // Sizes are (M, N, batch, K) = (32, 16, 1, 8). A problem has one factor dimension, shared
    // by the bias and the scaleAlphaVec: 0 is along M, 1 is along N.
    auto args = factoryArgs();
    setArg(args, "use-bias", 1);
    setArg(args, "bias-type-args", std::vector<rocisa::DataType>{rocisa::DataType::Float});
    setArg(args, "use-scaleAlphaVec", 1);
    setArg(args,
           "activation-enum-args",
           std::vector<ActivationType>{ActivationType::None, ActivationType::Relu});
    ClientProblemFactory same(args);
    ASSERT_EQ(same.problems().size(), 2u); // one per activation
    EXPECT_EQ(gemmAt(same, 0).getParams().activationEnum(), ActivationType::None);
    EXPECT_EQ(gemmAt(same, 1).getParams().activationEnum(), ActivationType::Relu);
    for(size_t i = 0; i < 2; i++)
    {
        // Both along M: M elements each.
        auto const& p = gemmAt(same, i);
        EXPECT_EQ(p.useBias(), 1) << i;
        EXPECT_EQ(p.useScaleAlphaVec(), 1) << i;
        EXPECT_EQ(p.getParams().factorDim(), 0) << i;
        EXPECT_EQ(p.bias().totalLogicalElements(), 32u) << i;
        EXPECT_EQ(p.scaleAlphaVec().totalLogicalElements(), 32u) << i;
        EXPECT_FALSE(p.getParams().deviceScalarAlpha()) << i;
    }

    // Both along N: N elements each.
    setArg(args, "use-bias", 2);
    setArg(args, "use-scaleAlphaVec", 2);
    ClientProblemFactory alongN(args);
    ASSERT_EQ(alongN.problems().size(), 2u);
    EXPECT_EQ(gemmAt(alongN).useBias(), 2);
    EXPECT_EQ(gemmAt(alongN).useScaleAlphaVec(), 2);
    EXPECT_EQ(gemmAt(alongN).getParams().factorDim(), 1);
    EXPECT_EQ(gemmAt(alongN).bias().totalLogicalElements(), 16u);
    EXPECT_EQ(gemmAt(alongN).scaleAlphaVec().totalLogicalElements(), 16u);

    // Current behaviour, recorded here and not endorsed: bias along M (1) with scaleAlphaVec
    // along N (2) cannot be one problem, and the factory drops every problem without an
    // error, where its other invalid option combinations throw. Whether this should throw
    // too is an open question for the owner of the factory.
    setArg(args, "use-bias", 1);
    setArg(args, "use-scaleAlphaVec", 2);
    ClientProblemFactory mixed(args);
    EXPECT_TRUE(mixed.problems().empty());

    // With a device scalar alpha the vector is not used, so the same two modes do combine:
    // nothing is skipped, the bias stays along M and the scaleAlphaVec is the one scalar.
    setArg(args, "use-scaleAlphaVec", 6); // along N, plus the device scalar
    setArg(args, "device-scalar-alpha", true);
    ClientProblemFactory scalar(args);
    ASSERT_EQ(scalar.problems().size(), 2u);
    for(size_t i = 0; i < 2; i++)
    {
        auto const& p = gemmAt(scalar, i);
        EXPECT_TRUE(p.getParams().deviceScalarAlpha()) << i;
        EXPECT_EQ(p.useScaleAlphaVec(), ScaleAlphaVecDeviceScalarBit) << i;
        EXPECT_EQ(p.useBias(), 1) << i;
        EXPECT_EQ(p.getParams().factorDim(), 0) << i;
        EXPECT_EQ(p.bias().totalLogicalElements(), 32u) << i;
        EXPECT_EQ(p.scaleAlphaVec().totalLogicalElements(), 1u) << i;
    }
}

TEST(ClientProblemFactoryOptions, InvalidOptionCombinationsAreRejected)
{
    auto const build = [](po::variables_map const& args) {
        return [&args] { ClientProblemFactory factory{args}; };
    };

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
    for(int mode : {7, 2, -1})
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", mode);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument) << mode;
        expectThrowWith<std::invalid_argument>(build(args), "batch-mode must be 0");
    }
    {
        // Control: the pointer-array batch mode is accepted for a plain strided-batched
        // problem, so the three rejections below are about what they add to it.
        auto args = factoryArgs();
        setArg(args, "batch-mode", 1);
        ClientProblemFactory factory(args);
        ASSERT_EQ(factory.problems().size(), 1u);
        EXPECT_EQ(gemmAt(factory).batchMode(), ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    }
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", 1);
        setArg(args, "strided-batched", false);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
        expectThrowWith<std::invalid_argument>(build(args),
                                               "requires a universal strided-batched problem");
    }
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", 1);
        setArg(args, "grouped-gemm", true);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
        expectThrowWith<std::invalid_argument>(build(args), "does not support grouped GEMM");
    }
    {
        auto args = factoryArgs();
        setArg(args, "batch-mode", 1);
        setArg(args, "sparse", 1);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
        expectThrowWith<std::invalid_argument>(build(args), "does not support sparse GEMM");
    }
    {
        auto args = factoryArgs();
        setArg(args, "device-scalar-alpha", true);
        EXPECT_THROW(ClientProblemFactory{args}, std::invalid_argument);
        expectThrowWith<std::invalid_argument>(build(args),
                                               "device-scalar-alpha requires use-scaleAlphaVec");
    }
    {
        auto args = factoryArgs();
        setArg(args, "split-devices", 2);
        setArg(args, "split-dim", std::string("M"));
        setArg(args, "split-align", std::string("sometimes"));
        EXPECT_THROW(ClientProblemFactory{args}, std::runtime_error);
        expectThrowWith<std::runtime_error>(build(args), "--split-align must be auto, off or force");

        // Control: the same split with a valid mode is accepted. "off" keeps the plain
        // share, so the two devices take 32 / 2 rows of M each.
        setArg(args, "split-align", std::string("off"));
        ClientProblemFactory factory(args);
        ASSERT_EQ(factory.numSlices(), 2u);
        ASSERT_EQ(factory.problems().size(), 1u);
        auto const* full = factory.problems()[0].get();
        for(size_t d = 0; d < 2; d++)
        {
            auto const* slice
                = dynamic_cast<ContractionProblemGemm const*>(factory.sliceProblem(full, d));
            ASSERT_NE(slice, nullptr) << d;
            EXPECT_EQ(slice->d().sizes()[0], 16u) << d;
        }
    }
}

TEST(RotatingMemoryChecks, MismatchedBufferCountsAndModesAreRejected)
{
    RotatingMemory memory(2);
    // One size per buffer: too few and too many are both rejected, two are accepted.
    EXPECT_THROW(memory.addRotatingSize({16}), std::runtime_error);
    expectThrowWith<std::runtime_error>([&] { memory.addRotatingSize({16}); },
                                        "Rotating buffer number is not equal to size number");
    expectThrowWith<std::runtime_error>([&] { memory.addRotatingSize({16, 32, 48}); },
                                        "Rotating buffer number is not equal to size number");
    EXPECT_THROW(memory.raiseOriginalSizes({16, 16, 16}), std::runtime_error);
    expectThrowWith<std::runtime_error>(
        [&] { memory.raiseOriginalSizes({16, 16, 16}); },
        "rotating buffer number is not equal to original size number");
    expectThrowWith<std::runtime_error>(
        [&] { memory.raiseOriginalSizes({16}); },
        "rotating buffer number is not equal to original size number");
    EXPECT_NO_THROW(memory.raiseOriginalSizes({16, 16}));
    EXPECT_NO_THROW(memory.addRotatingSize({16, 32}));
    // Only modes 0 and 1 exist; the mode is checked before device memory is allocated.
    EXPECT_THROW(memory.createRotatingMemory(2, 64), std::runtime_error);
    EXPECT_EQ(memory.getData(), nullptr);
    expectThrowWith<std::runtime_error>([&] { memory.createRotatingMemory(2, 64); },
                                        "Unsupported mode");
    EXPECT_EQ(memory.getData(), nullptr);
}
