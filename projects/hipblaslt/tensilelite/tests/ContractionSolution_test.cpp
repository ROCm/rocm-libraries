// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/AMDGPUPredicates.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/MagicDivision.hpp>

#include <array>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

using namespace TensileLite;

namespace
{
    using DT = rocisa::DataType;

    // Runs fn with stdout captured. The capture is released even when fn throws, so a
    // failure cannot leave a capturer active for the tests that follow.
    template <typename Fn>
    std::string capturedStdout(Fn&& fn)
    {
        ::testing::internal::CaptureStdout();
        try
        {
            fn();
        }
        catch(...)
        {
            ::testing::internal::GetCapturedStdout();
            throw;
        }
        return ::testing::internal::GetCapturedStdout();
    }

    AMDGPU gpu(int cus = 304)
    {
        return AMDGPU(AMDGPU::Processor::gfx942, cus, "gfx942");
    }

    ContractionProblemGemm makeProblem(size_t m     = 64,
                                       size_t n     = 64,
                                       size_t k     = 128,
                                       size_t batch = 1,
                                       DT     t     = DT::Float,
                                       double beta  = 0.0)
    {
        auto p = ContractionProblemGemm::GEMM_Strides(
            false, false, t, t, t, t, m, n, k, batch, m, m * k, k, k * n, m, m * n, m, m * n, beta);
        p.setComputeInputTypeA(t);
        p.setComputeInputTypeB(t);
        p.setAlphaType(DT::Float);
        p.setBetaType(DT::Float);
        p.setParams().setUniformSummationOrder(0);
        return p;
    }

    void configure(ContractionSolution&          s,
                   ContractionProblemGemm const& p,
                   int                           gsu = 1,
                   int                           ga  = 0,
                   size_t                        mt  = 64)
    {
        s.kernelName                        = "UnitTestKernel";
        s.problemType.aType                 = p.a().dataType();
        s.problemType.bType                 = p.b().dataType();
        s.problemType.cType                 = p.c().dataType();
        s.problemType.dType                 = p.d().dataType();
        s.problemType.computeInputTypeA     = p.computeInputTypeA();
        s.problemType.computeInputTypeB     = p.computeInputTypeB();
        s.sizeMapping.macroTile             = TensileLite::dim3(mt, mt, 1);
        s.sizeMapping.threadTile            = TensileLite::dim3(1, 1, 1);
        s.sizeMapping.workGroupSize         = TensileLite::dim3(256, 1, 1);
        s.sizeMapping.depthU                = 32;
        s.sizeMapping.matrixInstruction     = {16, 16, 4, 1};
        s.sizeMapping.globalSplitU          = gsu;
        s.sizeMapping.globalAccumulation    = ga;
        s.sizeMapping.workspaceSizePerElemC = sizeof(float);
        s.sizeMapping.workGroupMapping      = 1;
        s.sizeMapping.workGroupMappingXCC   = 1;
        s.sizeMapping.CUOccupancy           = 1;
    }

    struct Buffers
    {
        std::array<float, 16> a{}, b{}, c{}, d{}, e{}, bias{}, gate{}, scaleA{}, scaleB{}, scaleC{},
            scaleD{}, alphaVec{}, amax{}, mxsa{}, mxsb{}, compressed{}, peer{};
        std::array<unsigned char, 16> metadata{};
        std::vector<uint8_t>          ws   = std::vector<uint8_t>(1 << 16);
        std::vector<uint8_t>          sync = std::vector<uint8_t>(1 << 12);
        void const*                   batchA[1]{};
        void const*                   batchB[1]{};
        void const*                   batchC[1]{};
        void*                         batchD[1]{};
        void const*                   batchBias[1]{};
        void const*                   batchGate[1]{};

        ContractionInputs inputs(float alpha = 1.0f, float beta = 0.0f)
        {
            batchA[0]    = a.data();
            batchB[0]    = b.data();
            batchC[0]    = c.data();
            batchD[0]    = d.data();
            batchBias[0] = bias.data();
            batchGate[0] = gate.data();
            ContractionInputs in(a.data(), b.data(), c.data(), d.data(), alpha, beta);
            in.e                 = e.data();
            in.bias              = bias.data();
            in.gateResidual      = gate.data();
            in.scaleA            = scaleA.data();
            in.scaleB            = scaleB.data();
            in.scaleC            = scaleC.data();
            in.scaleD            = scaleD.data();
            in.scaleAlphaVec     = alphaVec.data();
            in.amaxD             = amax.data();
            in.peerD             = peer.data();
            in.mxsa              = mxsa.data();
            in.mxsb              = mxsb.data();
            in.metadata          = metadata.data();
            in.compressed        = compressed.data();
            in.ws                = ws.data();
            in.Synchronizer      = sync.data();
            in.batchA            = batchA;
            in.batchB            = batchB;
            in.batchC            = batchC;
            in.batchD            = batchD;
            in.batchBias         = batchBias;
            in.batchGateResidual = batchGate;
            in.batchOffsetA      = 11;
            in.batchOffsetB      = 22;
            in.batchOffsetC      = 33;
            in.batchOffsetD      = 44;
            return in;
        }
    };

    bool hasArg(KernelArguments const& args, std::string const& name)
    {
        return KernelArguments::const_iterator(args, name) != args.end();
    }

    template <typename T>
    T argValue(KernelArguments const& args, std::string const& name)
    {
        auto it = KernelArguments::const_iterator(args, name);
        if(it == args.end())
            throw std::runtime_error("missing kernel argument " + name);
        auto [bytes, size] = *it;
        if(size != sizeof(T))
            throw std::runtime_error("size mismatch for kernel argument " + name);
        T value;
        std::memcpy(&value, bytes, sizeof(T));
        return value;
    }

    std::vector<uint8_t> argBytes(KernelArguments const& args)
    {
        auto const* p = static_cast<uint8_t const*>(args.data());
        return std::vector<uint8_t>(p, p + args.size());
    }

    // Sets TENSILE_DB for the scope of a test and restores the previous value.
    class ScopedTensileDb
    {
    public:
        explicit ScopedTensileDb(char const* value)
        {
            if(char const* old = std::getenv("TENSILE_DB"))
                m_old = std::string(old);
            setenv("TENSILE_DB", value, 1);
            Debug::Instance().reloadDebugBitsForTest();
        }
        ~ScopedTensileDb()
        {
            if(m_old)
                setenv("TENSILE_DB", m_old->c_str(), 1);
            else
                unsetenv("TENSILE_DB");
            Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        std::optional<std::string> m_old;
    };
}

// ---------------------------------------------------------------------------
// String conversions
// ---------------------------------------------------------------------------

TEST(CustomKernelEnumNames, CustomArgDefinitionPrintsAndParses)
{
    // Name round-trips of the enums themselves are covered by EnumStrings_test.cpp.
    CustomArgDefinition def{CustomArgType::uint32, CustomArgSemantic::SizeFree1, 4};
    std::string const   typeStr = toString(CustomArgType::uint32);
    EXPECT_EQ(toString(def), typeStr + " SizeFree1 padding:4");
    def.padding = 0;
    std::stringstream out;
    out << def;
    EXPECT_EQ(out.str(), typeStr + " SizeFree1");

    std::stringstream   in(toString(CustomArgType::int64) + " AddressD");
    CustomArgDefinition parsed{CustomArgType::uint8, CustomArgSemantic::SizeFree0};
    in >> parsed;
    EXPECT_EQ(parsed.type, CustomArgType::int64);
    EXPECT_EQ(parsed.semantic, CustomArgSemantic::AddressD);
}

// ---------------------------------------------------------------------------
// Device user arguments
// ---------------------------------------------------------------------------

TEST(DeviceUserArguments, SetDeviceUserArgsFillsEveryProblem)
{
    Buffers                             buf0, buf1;
    std::vector<ContractionProblemGemm> problems{makeProblem(64, 32, 16, 1),
                                                 makeProblem(48, 80, 24, 2)};
    problems[1].setUseE(true);
    problems[1].setE(DT::Float, {48, 80, 2}, {1, 48, 48 * 80});
    problems[1].setParams().setActivationEnum(ActivationType::Relu);

    ContractionGroupedInputs inputs;
    inputs.grouped.push_back(buf0.inputs(2.0f, 0.5f));
    inputs.grouped.push_back(buf1.inputs(3.0f, 0.0f));
    for(auto& in : inputs.grouped)
        in.activationArgs = {1.5f, -2.5f};

    std::vector<DeviceUserArguments<float>> args(problems.size());
    setDeviceUserArgs(problems, inputs, args.data());

    EXPECT_EQ(args[0].m, 64u);
    EXPECT_EQ(args[0].n, 32u);
    EXPECT_EQ(args[0].batch, 1u);
    EXPECT_EQ(args[0].k, 16u);
    EXPECT_EQ(args[1].m, 48u);
    EXPECT_EQ(args[1].n, 80u);
    EXPECT_EQ(args[1].batch, 2u);
    EXPECT_EQ(args[1].k, 24u);
    EXPECT_EQ(args[0].a, buf0.a.data());
    EXPECT_EQ(args[1].d, buf1.d.data());
    EXPECT_EQ(args[1].bias, buf1.bias.data());
    EXPECT_EQ(args[1].scaleAlphaVec, buf1.alphaVec.data());
    EXPECT_EQ(args[0].strideD1, problems[0].d().strides()[1]);
    EXPECT_EQ(args[1].strideA2, problems[1].a().strides()[2]);
    float alpha0 = 0, beta0 = 0;
    std::memcpy(&alpha0, args[0].alpha, sizeof(float));
    std::memcpy(&beta0, args[0].beta, sizeof(float));
    EXPECT_EQ(alpha0, 2.0f);
    EXPECT_EQ(beta0, 0.5f);
    // E strides are only filled when the problem uses E.
    EXPECT_EQ(args[0].strideE1, 0u);
    EXPECT_EQ(args[1].strideE1, 48u);
    EXPECT_EQ(args[1].strideE2, 48u * 80u);
    EXPECT_EQ(args[0].act0, 1.5f);
    EXPECT_EQ(args[0].act1, -2.5f);
    EXPECT_EQ(args[1].activationType, static_cast<uint32_t>(ActivationType::Relu));
}

TEST(DeviceUserArguments, SetDeviceUserArgsEncodesEveryScalarType)
{
    struct Case
    {
        DT              type;
        ConstantVariant value;
        size_t          bytes;
    };
    std::vector<Case> cases{{DT::Double, 2.25, sizeof(double)},
                            {DT::Half, static_cast<Half>(1.5f), sizeof(Half)},
                            {DT::Int32, int32_t(-7), sizeof(int32_t)},
                            {DT::BFloat16, static_cast<BFloat16>(2.0f), sizeof(BFloat16)},
                            {DT::ComplexFloat, std::complex<float>(1.0f, -1.0f), 8},
                            {DT::ComplexDouble, std::complex<double>(2.0, 3.0), 16}};
    for(auto const& tc : cases)
    {
        SCOPED_TRACE(static_cast<int>(tc.type));
        std::vector<ContractionProblemGemm> problems{makeProblem()};
        problems[0].setAlphaType(tc.type);
        problems[0].setBetaType(tc.type);
        Buffers                  buf;
        ContractionGroupedInputs inputs;
        inputs.grouped.push_back(buf.inputs());
        inputs.grouped[0].alpha          = tc.value;
        inputs.grouped[0].beta           = tc.value;
        inputs.grouped[0].activationArgs = {0.0f, 0.0f};
        DeviceUserArguments<float> arg{};
        {
            // The debug dump decodes alpha/beta with the same per-type switch, complex included.
            ScopedTensileDb db("0x40");
            auto out = capturedStdout([&] { setDeviceUserArgs(problems, inputs, &arg); });
            EXPECT_NE(out.find("Alpha: "), std::string::npos);
            if(tc.type == DT::ComplexFloat)
                EXPECT_NE(out.find("(1,-1)"), std::string::npos) << out;
            if(tc.type == DT::ComplexDouble)
                EXPECT_NE(out.find("(2,3)"), std::string::npos) << out;
        }
        std::visit(
            [&](auto const& v) {
                EXPECT_EQ(std::memcmp(arg.alpha, &v, tc.bytes), 0);
                EXPECT_EQ(std::memcmp(arg.beta, &v, tc.bytes), 0);
            },
            tc.value);
    }

    // Unsupported scalar types are rejected.
    std::vector<ContractionProblemGemm> problems{makeProblem()};
    problems[0].setAlphaType(DT::Float8);
    Buffers                  buf;
    ContractionGroupedInputs inputs;
    inputs.grouped.push_back(buf.inputs());
    inputs.grouped[0].activationArgs = {0.0f, 0.0f};
    DeviceUserArguments<float> arg{};
    EXPECT_THROW(setDeviceUserArgs(problems, inputs, &arg), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Beta-only, reduction and output-conversion helper kernels
// ---------------------------------------------------------------------------

TEST(HelperKernelCalls, BetaOnlyCallIsPrependedForSplitKWithoutWorkspace)
{
    auto    problem = makeProblem(64, 64, 256, 2, DT::Float, 0.5);
    Buffers buf;
    auto    inputs = buf.inputs(1.0f, 0.5f);
    auto    hw     = gpu();

    for(bool debug : {false, true})
    {
        ContractionSolution s;
        configure(s, problem, /*gsu*/ 2, /*ga*/ 0);
        s.kernelArgsLog = debug;
        auto calls      = s.solve(problem, inputs, hw);
        ASSERT_EQ(calls.size(), 2u);
        EXPECT_EQ(calls[0].kernelName, s.betaOnlyKernelName(problem));
        EXPECT_EQ(calls[0].kernelName.rfind("C", 0), 0u);
        EXPECT_EQ(calls[0].workGroupSize.x, 256u);
        // 64 * 64 * 2 elements over 256 threads.
        EXPECT_EQ(calls[0].numWorkGroups.x, 32u);
        EXPECT_EQ(calls[1].kernelName, "UnitTestKernel");
        if(debug)
        {
            EXPECT_EQ(argValue<void*>(calls[0].args, "D"), buf.d.data());
            EXPECT_EQ(argValue<void const*>(calls[0].args, "C"), buf.c.data());
            EXPECT_EQ(argValue<float>(calls[0].args, "beta"), 0.5f);
            EXPECT_EQ(argValue<uint32_t>(calls[0].args, "size_2"), 2u);
        }
    }
}

TEST(HelperKernelCalls, BetaOnlyCallCarriesEpilogueInputs)
{
    auto    problem = makeProblem(64, 64, 256, 1, DT::Float, 1.0);
    Buffers buf;
    auto    inputs = buf.inputs(1.0f, 1.0f);

    problem.setUseBias(3);
    problem.setBias(DT::Float, 64, 64, false, ContractionProblemGemm::TENSOR::D, 2);
    problem.setUseGateResidual(true);
    problem.setGateResidual(DT::Half, problem.d().sizes(), problem.d().strides());

    ContractionSolution s;
    configure(s, problem, 2, 0);
    s.problemType.useBias          = 3;
    s.problemType.useScaleAB       = "Scalar";
    s.problemType.useScaleCD       = true;
    s.problemType.useScaleAlphaVec = 3;
    s.problemType.useGateResidual  = true;

    auto call = s.generateBetaOnlyCall<true>(problem, inputs);
    EXPECT_EQ(argValue<void const*>(call.args, "bias"), buf.bias.data());
    EXPECT_EQ(argValue<void const*>(call.args, "scaleA"), buf.scaleA.data());
    EXPECT_EQ(argValue<void const*>(call.args, "scaleD"), buf.scaleD.data());
    EXPECT_EQ(argValue<void const*>(call.args, "scaleAlphaVec"), buf.alphaVec.data());
    EXPECT_EQ(argValue<uint32_t>(call.args, "strideBias"), 64u);
    EXPECT_EQ(argValue<uint32_t>(call.args, "factorDim"), 2u);
    EXPECT_EQ(argValue<void const*>(call.args, "gateResidual"), buf.gate.data());
    EXPECT_EQ(argValue<uint32_t>(call.args, "gate_type"), static_cast<uint32_t>(DT::Half));
    EXPECT_EQ(argValue<uint32_t>(call.args, "strideGate1"), 64u);
    EXPECT_EQ(argValue<uint32_t>(call.args, "strideD1"), 64u);

    auto name = s.betaOnlyKernelName(problem);
    EXPECT_NE(name.find("_Bias"), std::string::npos);
    EXPECT_NE(name.find("_FDMN"), std::string::npos);
    EXPECT_NE(name.find("_GateR"), std::string::npos);
    EXPECT_EQ(name.find("_GA"), std::string::npos);

    // Same arguments with and without the argument log.
    auto quiet = s.generateBetaOnlyCall<false>(problem, inputs);
    EXPECT_EQ(argBytes(quiet.args), argBytes(call.args));

    // Accumulating into the workspace swaps D for WS and drops the epilogue.
    s.sizeMapping.globalAccumulation = 1;
    auto ws                          = s.generateBetaOnlyCall<true>(problem, inputs);
    EXPECT_EQ(argValue<void*>(ws.args, "WS"), buf.ws.data());
    EXPECT_FALSE(hasArg(ws.args, "bias"));
    EXPECT_EQ(argValue<uint32_t>(ws.args, "strideW1"), 64u);
    EXPECT_NE(s.betaOnlyKernelName(problem).find("_GA"), std::string::npos);

    // Non-strided batches pass pointer arrays; gradient bias reports factorDim 2 => FDN.
    s.sizeMapping.globalAccumulation = 0;
    s.problemType.stridedBatched     = false;
    s.problemType.useGradient        = true;
    s.problemType.useBias            = 1;
    s.problemType.useScaleAlphaVec   = 2;
    auto gb                          = s.generateBetaOnlyCall<true>(problem, inputs);
    EXPECT_TRUE(hasArg(gb.args, "batchD"));
    EXPECT_TRUE(hasArg(gb.args, "batchC"));
    EXPECT_TRUE(hasArg(gb.args, "batchGateResidual"));
    EXPECT_FALSE(hasArg(gb.args, "bias"));
    name = s.betaOnlyKernelName(problem);
    EXPECT_NE(name.find("_GB"), std::string::npos);
    EXPECT_NE(name.find("_FDN"), std::string::npos);

    s.problemType.useGradient = false;
    auto gbBias               = s.generateBetaOnlyCall<true>(problem, inputs);
    EXPECT_TRUE(hasArg(gbBias.args, "batchBias"));

    s.problemType.groupedGemm = true;
    EXPECT_NE(s.betaOnlyKernelName(problem).find("_GG"), std::string::npos);
}

TEST(HelperKernelCalls, BiasGradientReductionFollowsTheMainKernel)
{
    Buffers buf;
    auto    hw = gpu();
    // 31/32 and 8191/8192 are the two boundaries of the reduction kernel choice.
    for(size_t n : {1u, 3u, 8u, 17u, 31u, 32u, 48u, 64u, 8191u, 8192u})
    {
        SCOPED_TRACE(n);
        auto problem = makeProblem(128, n, 64, 1);
        problem.setUseBias(1);
        problem.setUseGradient(true);
        problem.setBias(DT::Float, 128, 128, true, ContractionProblemGemm::TENSOR::D);
        auto inputs = buf.inputs();

        ContractionSolution s;
        configure(s, problem, 1, 0);
        s.problemType.useBias          = 1;
        s.problemType.useGradient      = true;
        s.problemType.biasSrcWhiteList = {static_cast<int>(ContractionProblemGemm::TENSOR::D)};
        s.kernelArgsLog                = (n == 64);
        auto calls                     = s.solve(problem, inputs, hw);
        ASSERT_EQ(calls.size(), 2u);
        auto const& red = calls.back();
        EXPECT_NE(red.kernelName.find("_Reduction"), std::string::npos);
        // N below 32 uses the 256x1 reduction kernel, which loops over N.
        size_t threads = n >= 8192 ? 1024 : 256;
        size_t mt1     = n >= 32 ? 32 : 1;
        size_t vw      = n >= 8192 ? 4 : 1;
        size_t mt0     = threads / mt1;
        EXPECT_NE(red.kernelName.find("_MT" + std::to_string(mt0) + "x" + std::to_string(mt1)),
                  std::string::npos);
        EXPECT_NE(red.kernelName.find("_VW" + std::to_string(vw)), std::string::npos);
        EXPECT_EQ(red.workGroupSize.x, threads);
        EXPECT_EQ(red.numWorkGroups.x, (128 + mt0 * vw - 1) / (mt0 * vw));

        if(n < 32)
            continue;
        auto direct = s.generateReductionCall<true>(problem, inputs);
        EXPECT_EQ(argValue<void*>(direct.args, "WS"), buf.ws.data());
        EXPECT_EQ(argValue<void const*>(direct.args, "bias"), buf.bias.data());
        EXPECT_EQ(argValue<uint32_t>(direct.args, "size_1"), n);
        EXPECT_EQ(argValue<uint32_t>(direct.args, "strideDJ"), 128u);

        // The main kernel stores the bias partials in the workspace.
        if(s.kernelArgsLog)
            EXPECT_EQ(argValue<void const*>(calls[0].args, "ws_bias"), buf.ws.data());
    }

    // Null bias output: no reduction kernel.
    auto problem = makeProblem(128, 64, 64, 1);
    problem.setUseBias(1);
    problem.setUseGradient(true);
    problem.setBias(DT::Float, 128, 128, true, ContractionProblemGemm::TENSOR::D);
    auto inputs = buf.inputs();
    inputs.bias = nullptr;
    ContractionSolution s;
    configure(s, problem, 1, 0);
    s.problemType.useBias     = 1;
    s.problemType.useGradient = true;
    EXPECT_EQ(s.solve(problem, inputs, hw).size(), 1u);
}

TEST(HelperKernelCalls, OutputConversionNameEncodesEveryEpilogueFeature)
{
    auto    problem = makeProblem(64, 64, 256);
    Buffers buf;
    auto    inputs = buf.inputs();

    ContractionSolution s;
    configure(s, problem, 4, 2);
    s.sizeMapping.globalSplitUPGR = 16;

    auto base = s.outputConversionKernelName(problem, inputs, 4, 3);
    EXPECT_EQ(base.rfind("C", 0), 0u);
    EXPECT_NE(base.find("_PostGSU4"), std::string::npos);
    EXPECT_NE(base.find("_VW4"), std::string::npos);

    problem.setUseBias(1);
    problem.setBias(DT::Half, 64, 64);
    problem.setUseE(true);
    problem.setE(DT::Half, {64, 64, 1}, {1, 64, 4096});
    problem.setUseGateResidual(true);
    problem.setGateResidual(DT::BFloat16, problem.d().sizes(), problem.d().strides());

    s.problemType.useBias                   = 1;
    s.problemType.useE                      = true;
    s.problemType.useGateResidual           = true;
    s.problemType.activationType            = ActivationType::Relu;
    s.problemType.activationComputeDataType = DT::Float;
    s.problemType.activationNoGuard         = true;
    s.problemType.useScaleAB                = "Vector";
    s.problemType.useScaleCD                = true;
    s.problemType.useScaleAlphaVec          = 2 | 4; // vector N + device scalar
    auto full                               = s.outputConversionKernelName(problem, inputs, 1, 64);
    for(auto token :
        {"_Bias", "_FDN", "_Aux", "_Gate", "RELU", "ng", "_ScaleABVec", "_ScaleCD", "_ScaleAlphaVec",
         "_DSA", "_PostGSU16", "_VW1", "_GateR"})
        EXPECT_NE(full.find(token), std::string::npos) << token << " in " << full;

    // Gradient flavours: DBias with the bias sources, Grad for E.
    s.problemType.useGradient      = true;
    s.problemType.biasSrcWhiteList = {0, 1, 7};
    s.problemType.activationType   = ActivationType::All;
    s.problemType.useScaleAB       = "Scalar";
    s.problemType.useScaleAlphaVec = 3;
    auto grad                      = s.outputConversionKernelName(problem, inputs, 2, 2);
    for(auto token : {"_DBias", "_BiasSrcAB", "_Grad", "_A", "_ScaleAB", "_FDMN"})
        EXPECT_NE(grad.find(token), std::string::npos) << token << " in " << grad;

    // No bias output: no DBias tag.
    inputs.bias = nullptr;
    EXPECT_EQ(s.outputConversionKernelName(problem, inputs, 2, 2).find("_DBias"),
              std::string::npos);

    s.problemType.activationType = ActivationType::Hipblaslt_all;
    s.problemType.stridedBatched = false;
    auto gb                      = s.outputConversionKernelName(problem, inputs, 1, 1);
    EXPECT_NE(gb.find("_GB"), std::string::npos);
    EXPECT_NE(gb.find("_HA"), std::string::npos);
    s.problemType.groupedGemm = true;
    EXPECT_NE(s.outputConversionKernelName(problem, inputs, 1, 1).find("_GG"), std::string::npos);

    // Integer and double inputs pick their own accumulation type. Neither problem
    // carries a gate tensor, so the gate type falls back to the solution whitelist.
    s.problemType.gateResidualDataTypeWhiteList = {DT::Half};
    auto intProblem = makeProblem(64, 64, 64, 1, DT::Int8);
    auto dblProblem = makeProblem(64, 64, 64, 1, DT::Double);
    EXPECT_NE(s.outputConversionKernelName(intProblem, inputs, 1, 1)
                  .find("_Gate" + TypeAbbrev(DT::Half)),
              std::string::npos);
    EXPECT_NE(s.outputConversionKernelName(intProblem, inputs, 1, 1),
              s.outputConversionKernelName(dblProblem, inputs, 1, 1));
}

TEST(HelperKernelCalls, OutputConversionCallArguments)
{
    Buffers buf;
    auto    inputs           = buf.inputs(2.0f, 0.25f);
    inputs.activationArgs    = {1.0f, 3.0f};
    auto problem             = makeProblem(64, 64, 256, 2);
    problem.setUseBias(3);
    problem.setBias(DT::Float, 64, 64, false, ContractionProblemGemm::TENSOR::D, 1);
    problem.setUseE(true);
    problem.setE(DT::Float, {64, 64, 2}, {1, 64, 4096});
    problem.setUseGateResidual(true);
    problem.setGateResidual(DT::Float, problem.d().sizes(), problem.d().strides());
    problem.setParams().setActivationEnum(ActivationType::Gelu);

    ContractionSolution s;
    configure(s, problem, 4, 2);
    s.problemType.useBias                   = 3;
    s.problemType.useE                      = true;
    s.problemType.useGateResidual           = true;
    s.problemType.useScaleCD                = true;
    s.problemType.useScaleAlphaVec          = 4 | 1;
    s.problemType.activationType            = ActivationType::All;
    s.problemType.activationArgLength       = 2;
    s.problemType.activationComputeDataType = DT::Float;

    PersistentLaunchSettings launch;
    auto call = s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 2);
    EXPECT_EQ(argValue<void*>(call.args, "E"), buf.e.data());
    EXPECT_EQ(argValue<void*>(call.args, "D"), buf.d.data());
    EXPECT_EQ(argValue<void*>(call.args, "WS"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(call.args, "bias"), buf.bias.data());
    EXPECT_EQ(argValue<void const*>(call.args, "scaleC"), buf.scaleC.data());
    EXPECT_EQ(argValue<void const*>(call.args, "scaleAlphaVec"), buf.alphaVec.data());
    EXPECT_EQ(argValue<void const*>(call.args, "gateResidual"), buf.gate.data());
    EXPECT_EQ(argValue<float>(call.args, "alpha"), 2.0f);
    EXPECT_EQ(argValue<float>(call.args, "beta"), 0.25f);
    EXPECT_EQ(argValue<uint32_t>(call.args, "deviceScalarAlpha"), 0u);
    EXPECT_EQ(argValue<float>(call.args, "activation_0"), 1.0f);
    EXPECT_EQ(argValue<float>(call.args, "activation_1"), 3.0f);
    EXPECT_EQ(argValue<uint32_t>(call.args, "activationType"),
              static_cast<uint32_t>(ActivationType::Gelu));
    EXPECT_EQ(argValue<uint32_t>(call.args, "strideE1"), 64u);
    EXPECT_EQ(argValue<uint32_t>(call.args, "strideGate1"), 64u);
    EXPECT_EQ(argValue<uint32_t>(call.args, "strideBias"), 64u);
    EXPECT_EQ(argValue<uint32_t>(call.args, "gsu"), 4u);
    EXPECT_EQ(argValue<uint32_t>(call.args, "factorDim"), 1u);
    // 64*64*2 = 8192 > 2048 elements and M % 4 == 0: vector width 4.
    EXPECT_NE(call.kernelName.find("_VW4"), std::string::npos);
    EXPECT_EQ(call.numWorkGroups.x, 8192u / (256 * 4));
    EXPECT_EQ(argBytes(s.generateOutputConversionCall<false>(problem, inputs, launch, 4, 2).args),
              argBytes(call.args));

    // Too few activation arguments: every slot is zero-filled.
    {
        auto few           = inputs;
        few.activationArgs = {1.0f};
        auto zc            = s.generateOutputConversionCall<true>(problem, few, launch, 4, 2);
        EXPECT_EQ(argValue<float>(zc.args, "activation_0"), 0.0f);
        EXPECT_EQ(argValue<float>(zc.args, "activation_1"), 0.0f);
    }

    // Single-buffer accumulation uses unit alpha and zero beta in the conversion.
    auto sb = s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 1);
    EXPECT_EQ(argValue<float>(sb.args, "alpha"), 1.0f);
    EXPECT_EQ(argValue<float>(sb.args, "beta"), 0.0f);

    // BF16 activation arguments are widened to float.
    s.problemType.activationComputeDataType = DT::BFloat16;
    inputs.activationArgs = {static_cast<BFloat16>(0.5f), static_cast<BFloat16>(4.0f)};
    auto bf               = s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 2);
    EXPECT_EQ(argValue<float>(bf.args, "activation_1"), 4.0f);
    inputs.activationArgs.clear();
    auto bf0 = s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 2);
    EXPECT_EQ(argValue<float>(bf0.args, "activation_0"), 0.0f);

    // Odd M: vector width 2 is not possible either; general batched pads each batch.
    auto odd = makeProblem(63, 64, 256, 2);
    odd.setBatchMode(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    ContractionSolution plain;
    configure(plain, odd, 4, 2);
    auto oc = plain.generateOutputConversionCall<true>(odd, inputs, launch, 4, 2);
    EXPECT_NE(oc.kernelName.find("_VW1"), std::string::npos);
    size_t perBatch = (63 * 64 + 255) / 256;
    EXPECT_EQ(oc.numWorkGroups.x, perBatch * 2);
    EXPECT_EQ(argValue<uint32_t>(oc.args, "additionalPaddingPerBatch"),
              static_cast<uint32_t>(perBatch * 256 - 63 * 64));
    EXPECT_EQ(argValue<uint32_t>(oc.args, "batchMode"),
              static_cast<uint32_t>(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY));
    EXPECT_EQ(argValue<void*>(oc.args, "D"), static_cast<void*>(buf.batchD));

    // M % 4 != 0 but even: vector width 2.
    auto even = makeProblem(66, 64, 256, 1);
    EXPECT_NE(plain.generateOutputConversionCall<true>(even, inputs, launch, 4, 2)
                  .kernelName.find("_VW2"),
              std::string::npos);

    // Non-strided batches use pointer arrays for E/D/C and the bias.
    s.problemType.stridedBatched = false;
    s.problemType.activationType = ActivationType::None;
    auto gbCall                  = s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 2);
    EXPECT_TRUE(hasArg(gbCall.args, "batchE"));
    EXPECT_TRUE(hasArg(gbCall.args, "batchD"));
    EXPECT_TRUE(hasArg(gbCall.args, "batchC"));
    EXPECT_TRUE(hasArg(gbCall.args, "batchBias"));

    // Gradient with an A/B bias source writes the bias as an output.
    s.problemType.stridedBatched   = true;
    s.problemType.useGradient      = true;
    s.problemType.biasSrcWhiteList = {static_cast<int>(ContractionProblemGemm::TENSOR::A)};
    auto gradCall = s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 2);
    EXPECT_EQ(argValue<void*>(gradCall.args, "bias"), buf.bias.data());
    s.problemType.stridedBatched = false;
    gradCall = s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 2);
    EXPECT_TRUE(hasArg(gradCall.args, "batchBias"));

    // Stochastic rounding appends a seed.
    s.problemType.stochasticRounding = true;
    EXPECT_TRUE(hasArg(s.generateOutputConversionCall<true>(problem, inputs, launch, 4, 2).args,
                       "RNDSeed"));
}

// ---------------------------------------------------------------------------
// Handwritten custom kernels (generateCustomCall)
// ---------------------------------------------------------------------------

namespace
{
    ContractionProblemGemm makeCustomProblem()
    {
        auto problem = makeProblem(128, 64, 256, 2);
        problem.setUseE(true);
        problem.setE(DT::Float, {128, 64, 2}, {1, 128, 128 * 64});
        problem.setUseBias(1);
        problem.setBias(DT::Half, 128, 128);
        problem.setUseGateResidual(true);
        problem.setGateResidual(DT::BFloat16, problem.d().sizes(), problem.d().strides());
        problem.setParams().setActivationEnum(ActivationType::Relu);
        problem.setParams().setFactorDim(1);
        return problem;
    }

    void configureCustom(ContractionSolution& s, ContractionProblemGemm const& problem)
    {
        configure(s, problem, 1, 0);
        s.customKernel.name      = "covcs_custom";
        s.customKernel.macrotile = TensileLite::dim3(64, 64, 32);
        s.customKernel.threads   = TensileLite::dim3(256, 1, 1);
        s.customKernel.grid
            = {CustomGridSize::TilesX, CustomGridSize::TilesY, CustomGridSize::Batch};
    }

    bool needsSpecialTensor(CustomArgSemantic sem)
    {
        switch(sem)
        {
        // Not packed by this test. The Stride*2 semantics read a third stride that the
        // 3-D tensors used here do not have; the MX-scale and sparse-metadata ones need
        // those tensors set up. No other test covers the Stride*2 semantics.
        case CustomArgSemantic::StrideA2:
        case CustomArgSemantic::StrideB2:
        case CustomArgSemantic::StrideC2:
        case CustomArgSemantic::StrideD2:
        case CustomArgSemantic::StrideE2:
        case CustomArgSemantic::StrideGate2:
        case CustomArgSemantic::StrideScaleA0:
        case CustomArgSemantic::StrideScaleA1:
        case CustomArgSemantic::StrideScaleA2:
        case CustomArgSemantic::StrideScaleB0:
        case CustomArgSemantic::StrideScaleB1:
        case CustomArgSemantic::StrideScaleB2:
        case CustomArgSemantic::StrideMetadata0:
        case CustomArgSemantic::StrideMetadata1:
        case CustomArgSemantic::StrideMetadata2:
        case CustomArgSemantic::SizeSumScaleA: // needs an MX problem
        case CustomArgSemantic::FusedA2ASegment:
        case CustomArgSemantic::RNDSeed: // random, would break the byte comparison
            return true;
        // A kernel may use only one Stream-K argument family; this test packs the static
        // one. The dynamic and hybrid families are covered by CustomKernel_test.cpp and
        // PersistentArgumentLayout_test.cpp.
        case CustomArgSemantic::TotalItems:
        case CustomArgSemantic::SKTiles:
        case CustomArgSemantic::SKSplit:
        case CustomArgSemantic::SKItersPerWI:
        case CustomArgSemantic::HybridMagicNumberItersPerTileOrTotalItems:
        case CustomArgSemantic::HybridMagicShiftItersPerTileOrSKTiles:
        case CustomArgSemantic::HybridSKItersPerWGOrSKSplit:
        case CustomArgSemantic::HybridSKGridOrSKItersPerWI:
        case CustomArgSemantic::HybridSKTilesAndSplitOrSKGrid:
            return true;
        default:
            // rocRoller Stream-K kernargs (RR_SK*) need a single-batch problem; they are
            // covered by RocRollerStreamKKernargs_test.cpp.
            return toString(sem).rfind("RR_SK", 0) == 0;
        }
    }
}

TEST(CustomKernelCall, EverySemanticPacksItsValue)
{
    auto    problem = makeCustomProblem();
    Buffers buf;
    auto    inputs     = buf.inputs(1.5f, 0.0f);
    inputs.activationArgs = {2.5f};
    inputs.scaleZeroA     = buf.scaleA.data() + 1;
    auto hw               = gpu();

    ContractionSolution s;
    configureCustom(s, problem);
    for(int i = 0; i < static_cast<int>(CustomArgSemantic::COUNT); ++i)
    {
        auto sem = static_cast<CustomArgSemantic>(i);
        if(needsSpecialTensor(sem))
            continue;
        CustomArgType type = sem == CustomArgSemantic::ActivationArg ? CustomArgType::float32
                             : (sem == CustomArgSemantic::RR_NumTilesM
                                || sem == CustomArgSemantic::RR_NumTilesN)
                                 ? CustomArgType::int64 // tile counts are 64-bit
                                 : CustomArgType::uint32;
        s.customKernel.args.push_back({type, sem, 0, 0});
    }
    // A second debug pattern increments; a padded argument adds bytes.
    s.customKernel.args.push_back({CustomArgType::uint32, CustomArgSemantic::DebugPattern, 8, 0});

    KernelInvocation call;
    auto             out = capturedStdout([&] {
        call = s.generateCustomCall<true>(
            problem, inputs, hw, PersistentLaunchSettings{}, GSUSettings{});
    });
    EXPECT_NE(out.find("Custom call arguments:"), std::string::npos);
    EXPECT_NE(out.find("Semantic: AddressE"), std::string::npos);

    auto quiet
        = s.generateCustomCall<false>(problem, inputs, hw, PersistentLaunchSettings{}, GSUSettings{});
    EXPECT_EQ(argBytes(quiet.args), argBytes(call.args));

    auto const& a = call.args;
    EXPECT_EQ(argValue<uint32_t>(a, "SizeFree0"), 128u);
    EXPECT_EQ(argValue<uint32_t>(a, "SizeFree1"), 64u);
    EXPECT_EQ(argValue<uint32_t>(a, "SizeFree2"), 2u);
    EXPECT_EQ(argValue<uint32_t>(a, "SizeFree3"), 256u);
    EXPECT_EQ(argValue<uint32_t>(a, "SizeSum"), 256u);
    EXPECT_EQ(argValue<uint32_t>(a, "SizeSumDiv2"), 128u);
    EXPECT_EQ(argValue<uint32_t>(a, "SizeSum1"), 2u);
    EXPECT_EQ(argValue<uint32_t>(a, "SizeSum2"), 64u);
    EXPECT_EQ(argValue<uint32_t>(a, "StrideE0"), 128u);
    EXPECT_EQ(argValue<uint32_t>(a, "StrideE1"), 128u * 64u);
    EXPECT_EQ(argValue<uint32_t>(a, "StrideCK"), 0u);
    EXPECT_EQ(argValue<uint32_t>(a, "OutputBF16"), 0u);
    EXPECT_EQ(argValue<uint32_t>(a, "ConstantZero"), 0u);
    EXPECT_EQ(argValue<uint32_t>(a, "ConstantOne"), 1u);
    EXPECT_EQ(argValue<uint32_t>(a, "DebugPattern"), 0xDB000001u);
    EXPECT_EQ(argValue<void const*>(a, "AddressA"), buf.a.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressC"), buf.c.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressD"), buf.d.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressE"), buf.e.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressMetadata"), buf.metadata.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressWorkspace"), buf.ws.data());
    EXPECT_EQ(argValue<void*>(a, "AddressFlags"), buf.sync.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressSynchronizer"), buf.sync.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressTD"), buf.d.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressScaleZeroA"), buf.scaleA.data() + 1);
    EXPECT_EQ(argValue<void const*>(a, "AddressScaleA"), buf.scaleA.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressScaleB"), buf.scaleB.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressScaleC"), buf.scaleC.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressScaleD"), buf.scaleD.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressMXScaleA"), buf.mxsa.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressMXScaleB"), buf.mxsb.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressScaleAlphaVec"), buf.alphaVec.data());
    EXPECT_EQ(argValue<void const*>(a, "AddressBias"), buf.bias.data());
    EXPECT_EQ(argValue<void const*>(a, "gateResidual"), buf.gate.data());
    EXPECT_EQ(argValue<uint32_t>(a, "gate_type"), static_cast<uint32_t>(DT::BFloat16));
    EXPECT_EQ(argValue<uint32_t>(a, "StrideGate0"), 128u);
    EXPECT_EQ(argValue<uint32_t>(a, "StrideGate1"), 128u * 64u);
    EXPECT_EQ(argValue<int64_t>(a, "DeltaPeerD"),
              reinterpret_cast<intptr_t>(buf.peer.data()) - reinterpret_cast<intptr_t>(buf.d.data()));
    EXPECT_EQ(argValue<void const*>(a, "AddressAmaxOut"), buf.amax.data());
    EXPECT_EQ(argValue<void const*>(a, "AmaxWS"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(a, "AmaxSync"), buf.sync.data());
    // Not MBSK: the synchronizer is withheld.
    EXPECT_EQ(argValue<void const*>(a, "Synchronizer"), nullptr);
    EXPECT_EQ(argValue<void const*>(a, "DebugBuffer"), nullptr);
    EXPECT_EQ(argValue<uint32_t>(a, "gemm_count"), 1u);
    EXPECT_EQ(argValue<uint32_t>(a, "GemmCount"), 1u);
    EXPECT_EQ(argValue<uint32_t>(a, "ComputeUnits"), 304u);
    EXPECT_EQ(argValue<uint32_t>(a, "SplitK"), 0u);
    // No persistent grid: the scheduling arguments are all zero.
    EXPECT_EQ(argValue<uint32_t>(a, "TotalIters"), 0u);
    EXPECT_EQ(argValue<uint32_t>(a, "SKGrid"), 0u);
    EXPECT_EQ(argValue<uint32_t>(a, "BiasType"), static_cast<uint32_t>(DT::Half));
    EXPECT_EQ(argValue<uint32_t>(a, "StrideBias"), 128u);
    EXPECT_EQ(argValue<uint32_t>(a, "FactorDim"), 1u);
    EXPECT_EQ(argValue<uint32_t>(a, "ActivationType"), static_cast<uint32_t>(ActivationType::Relu));
    EXPECT_EQ(argValue<float>(a, "ActivationArg"), 2.5f);
    EXPECT_EQ(argValue<uint32_t>(a, "GSUSync"), 0u);
    EXPECT_EQ(argValue<int32_t>(a, "ESMRuntimeSupported"), 0);
    EXPECT_EQ(argValue<int64_t>(a, "batchOffsetA"), 11);
    EXPECT_EQ(argValue<int64_t>(a, "batchOffsetB"), 22);
    EXPECT_EQ(argValue<int64_t>(a, "batchOffsetC"), 33);
    EXPECT_EQ(argValue<int64_t>(a, "batchOffsetD"), 44);
    EXPECT_EQ(argValue<float>(a, "alpha"), 1.5f);
    uint32_t shift = 0;
    EXPECT_EQ(argValue<uint32_t>(a, "MagicNumberSizeAlg2"), magicNumberAlg2(128, &shift));
    EXPECT_EQ(argValue<uint32_t>(a, "MagicShiftSizeAlg2"), shift);
    EXPECT_EQ(argValue<uint32_t>(a, "MagicNumberSizeAlg1"), magicNumberAlg1(128, &shift));
    EXPECT_EQ(argValue<uint32_t>(a, "MagicShiftSizeAlg1"), shift);
    EXPECT_TRUE(hasArg(a, "RR_WorkgroupMapping"));
    EXPECT_TRUE(hasArg(a, "RR_MagicShiftAndSignWgmMainBlock"));
    EXPECT_TRUE(hasArg(a, "InternalArgs"));
    EXPECT_TRUE(hasArg(a, "TensileInternalArg1"));
    // Grid: 2 x 1 tiles x 2 batches of 256 threads.
    EXPECT_EQ(call.numWorkGroups.x, 2u);
    EXPECT_EQ(call.numWorkGroups.y, 1u);
    EXPECT_EQ(call.numWorkGroups.z, 2u);
    EXPECT_EQ(call.workGroupSize.x, 256u);

    // solve() routes a handwritten kernel through the same packer.
    for(bool debug : {false, true})
    {
        s.kernelArgsLog = debug;
        decltype(s.solve(problem, inputs, hw)) calls;
        capturedStdout([&] { calls = s.solve(problem, inputs, hw); });
        ASSERT_EQ(calls.size(), 1u);
        EXPECT_EQ(argBytes(calls[0].args), argBytes(call.args));
    }
}

TEST(CustomKernelCall, UninitializedMetadataIsRejected)
{
    auto                problem = makeProblem();
    ContractionSolution s;
    configure(s, problem);
    s.customKernel.name = "covcs_custom";
    Buffers buf;
    auto    inputs = buf.inputs();
    EXPECT_THROW(s.generateCustomCall<false>(
                     problem, inputs, gpu(), PersistentLaunchSettings{}, GSUSettings{}),
                 std::runtime_error);
}

TEST(CustomKernelCall, GridSizesFollowTheirDefinitions)
{
    auto    problem = makeCustomProblem();
    Buffers buf;
    auto    inputs = buf.inputs();
    auto    hw     = gpu();

    PersistentLaunchSettings launch;
    launch.grid = 3;
    struct Case
    {
        CustomGridSize size;
        size_t         expected;
    };
    // 128x64 over a 64x64 tile with 2 batches: tiles = {2, 1, 2}.
    for(auto tc : {Case{CustomGridSize::One, 1},
                   Case{CustomGridSize::TilesX, 2},
                   Case{CustomGridSize::TilesY, 1},
                   Case{CustomGridSize::Batch, 2},
                   Case{CustomGridSize::TilesXY, 2},
                   Case{CustomGridSize::TilesXYBatch, 4},
                   Case{CustomGridSize::TilesXYBatchGSU, 4},
                   Case{CustomGridSize::TilesYGSU, 1},
                   Case{CustomGridSize::StreamKWithBatch, 6},
                   Case{CustomGridSize::PersistentWithBatch, 6},
                   Case{CustomGridSize::StreamKNoBatch, 3},
                   Case{CustomGridSize::PersistentNoBatch, 3},
                   Case{CustomGridSize::PersistentGrid, 3},
                   Case{CustomGridSize::ComputeUnits, 304}})
    {
        SCOPED_TRACE(toString(tc.size));
        ContractionSolution s;
        configureCustom(s, problem);
        s.customKernel.grid = {tc.size, CustomGridSize::One, CustomGridSize::One};
        s.customKernel.args = {{CustomArgType::uint32, CustomArgSemantic::ItersPerTile}};
        auto call = s.generateCustomCall<false>(problem, inputs, hw, launch, GSUSettings{});
        EXPECT_EQ(call.numWorkGroups.x, tc.expected);
        EXPECT_EQ(call.numWorkItems.x, tc.expected * 256);
    }

    ContractionSolution s;
    configureCustom(s, problem);
    s.customKernel.grid
        = {static_cast<CustomGridSize>(CustomGridSize::CustomGridSize_Count), CustomGridSize::One,
           CustomGridSize::One};
    EXPECT_THROW(s.generateCustomCall<false>(problem, inputs, hw, launch, GSUSettings{}),
                 std::runtime_error);
}

TEST(CustomKernelCall, LegacyStreamKSchedulingArguments)
{
    auto    problem = makeCustomProblem();
    Buffers buf;
    auto    inputs = buf.inputs();
    auto    hw     = gpu();

    ContractionSolution s;
    configureCustom(s, problem);
    s.customKernel.workspaceType = CustomWorkspaceType::StreamK;
    s.customKernel.grid
        = {CustomGridSize::StreamKNoBatch, CustomGridSize::One, CustomGridSize::One};
    for(auto sem : {CustomArgSemantic::ItersPerTile,
                    CustomArgSemantic::MagicNumberItersPerTile,
                    CustomArgSemantic::MagicShiftItersPerTile,
                    CustomArgSemantic::TotalIters,
                    CustomArgSemantic::SKItersPerWG,
                    CustomArgSemantic::SKGrid,
                    CustomArgSemantic::SKTilesAndSplit,
                    CustomArgSemantic::AddressFlags})
        s.customKernel.args.push_back({CustomArgType::uint32, sem});

    // 4 tiles of 256 / 32 = 8 iterations each.
    const uint32_t itersPerTile = 8, numTiles = 4;
    uint32_t       magicShift   = 0;
    const uint32_t magic        = magicNumberAlg2(itersPerTile, &magicShift);

    // Parallel reduction: 8 workgroups => each tile split in 2.
    PersistentLaunchSettings parallel;
    parallel.grid      = 8;
    parallel.reduction = origami::reduction_t::parallel;
    auto p = s.generateCustomCall<true>(problem, inputs, hw, parallel, GSUSettings{});
    EXPECT_EQ(argValue<uint32_t>(p.args, "ItersPerTile"), itersPerTile);
    EXPECT_EQ(argValue<uint32_t>(p.args, "MagicNumberItersPerTile"), magic);
    EXPECT_EQ(argValue<uint32_t>(p.args, "MagicShiftItersPerTile"), magicShift);
    EXPECT_EQ(argValue<uint32_t>(p.args, "TotalIters"), itersPerTile * numTiles);
    EXPECT_EQ(argValue<uint32_t>(p.args, "SKItersPerWG"), itersPerTile / 2);
    EXPECT_EQ(argValue<uint32_t>(p.args, "SKGrid"), 8u);
    EXPECT_EQ(argValue<uint32_t>(p.args, "SKTilesAndSplit"), 2u);
    // Parallel reduction never uses the flag buffer.
    EXPECT_EQ(argValue<void*>(p.args, "AddressFlags"), nullptr);
    EXPECT_EQ(p.numWorkGroups.x, 8u);

    // Tree reduction with 3 workgroups and an uneven tile count.
    PersistentLaunchSettings tree;
    tree.grid      = 3;
    tree.reduction = origami::reduction_t::tree;
    auto           t = s.generateCustomCall<true>(problem, inputs, hw, tree, GSUSettings{});
    const uint32_t skTiles  = std::min<uint32_t>(3 * hw.skFullTiles + numTiles % 3, numTiles);
    EXPECT_EQ(argValue<uint32_t>(t.args, "SKTilesAndSplit"), skTiles);
    EXPECT_EQ(argValue<uint32_t>(t.args, "SKItersPerWG"), skTiles * itersPerTile / 3);
    EXPECT_EQ(argValue<void*>(t.args, "AddressFlags"), buf.sync.data());

    // An evenly divisible grid uses one Stream-K tile per workgroup.
    PersistentLaunchSettings even;
    even.grid      = 2;
    even.reduction = origami::reduction_t::tree;
    auto e = s.generateCustomCall<true>(problem, inputs, hw, even, GSUSettings{});
    EXPECT_EQ(argValue<uint32_t>(e.args, "SKTilesAndSplit"), 2u);
    EXPECT_EQ(argValue<uint32_t>(e.args, "SKItersPerWG"), itersPerTile);
}

TEST(CustomKernelCall, WorkspaceRedirectsForSplitKAndGradientBias)
{
    auto    problem = makeCustomProblem();
    Buffers buf;
    auto    inputs = buf.inputs();
    auto    hw     = gpu();

    ContractionSolution s;
    configureCustom(s, problem);
    s.customKernel.grid
        = {CustomGridSize::TilesX, CustomGridSize::TilesYGSU, CustomGridSize::Batch};
    s.customKernel.args = {{CustomArgType::uint64, CustomArgSemantic::AddressC},
                           {CustomArgType::uint64, CustomArgSemantic::AddressD},
                           {CustomArgType::uint32, CustomArgSemantic::StrideCK},
                           {CustomArgType::uint32, CustomArgSemantic::StrideC0},
                           {CustomArgType::uint32, CustomArgSemantic::StrideD1},
                           {CustomArgType::uint32, CustomArgSemantic::SplitK},
                           {CustomArgType::uint64, CustomArgSemantic::Synchronizer},
                           {CustomArgType::uint64, CustomArgSemantic::AddressBias},
                           {CustomArgType::uint64, CustomArgSemantic::AddressGateResidual}};

    // MultipleBuffer split-K: C and D are both the workspace, with packed strides.
    s.sizeMapping.globalSplitU       = 4;
    s.sizeMapping.globalAccumulation = 2;
    auto mb = s.generateCustomCall<true>(problem, inputs, hw, {}, GSUSettings{2});
    EXPECT_EQ(argValue<void const*>(mb.args, "AddressC"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(mb.args, "AddressD"), buf.ws.data());
    EXPECT_EQ(argValue<uint32_t>(mb.args, "StrideCK"), 128u * 64u);
    EXPECT_EQ(argValue<uint32_t>(mb.args, "StrideC0"), 128u);
    EXPECT_EQ(argValue<uint32_t>(mb.args, "StrideD1"), 128u * 64u);
    EXPECT_EQ(argValue<uint32_t>(mb.args, "SplitK"), 2u);
    EXPECT_EQ(mb.numWorkGroups.y, 4u);

    // SingleBuffer with a compute type different from D: D goes to the workspace, C does too.
    s.sizeMapping.globalAccumulation = 1;
    s.problemType.computeType        = DT::Double;
    auto sb = s.generateCustomCall<true>(problem, inputs, hw, {}, GSUSettings{1});
    EXPECT_EQ(argValue<void const*>(sb.args, "AddressC"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(sb.args, "AddressD"), buf.ws.data());

    // MBSK: C is read directly, D is the workspace and the synchronizer is real.
    s.sizeMapping.globalAccumulation = 3;
    auto mbsk = s.generateCustomCall<true>(problem, inputs, hw, {}, GSUSettings{3});
    EXPECT_EQ(argValue<void const*>(mbsk.args, "AddressC"), buf.c.data());
    EXPECT_EQ(argValue<void const*>(mbsk.args, "AddressD"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(mbsk.args, "Synchronizer"), buf.sync.data());

    // Bias gradient reduced from D lands in the workspace; non-strided gate uses the array.
    s.problemType.useGradient    = true;
    s.problemType.stridedBatched = false;
    problem.setUseGradient(true);
    auto grad = s.generateCustomCall<true>(problem, inputs, hw, {}, GSUSettings{3});
    EXPECT_EQ(argValue<void const*>(grad.args, "AddressBias"), buf.ws.data());
    EXPECT_EQ(argValue<void const* const*>(grad.args, "batchGateResidual"), buf.batchGate);
}

TEST(CustomKernelCall, SparseMetadataStrides)
{
    auto problem = makeProblem(64, 64, 128, 1);
    problem.setSparse(1, 0);
    Buffers buf;
    auto    inputs = buf.inputs();

    ContractionSolution s;
    configureCustom(s, problem);
    s.problemType.sparse = 1;
    s.customKernel.args  = {{CustomArgType::uint32, CustomArgSemantic::StrideMetadata0},
                           {CustomArgType::uint32, CustomArgSemantic::StrideMetadata1},
                           {CustomArgType::uint64, CustomArgSemantic::AddressA},
                           {CustomArgType::uint32, CustomArgSemantic::StrideA0}};
    auto call            = s.generateCustomCall<true>(problem, inputs, gpu(), {}, GSUSettings{});
    EXPECT_EQ(argValue<uint32_t>(call.args, "StrideMetadata0"), problem.metadata().strides()[1]);
    EXPECT_EQ(argValue<uint32_t>(call.args, "StrideMetadata1"), problem.metadata().strides()[2]);
    // Sparse A reads the compressed tensor.
    EXPECT_EQ(argValue<void const*>(call.args, "AddressA"), buf.compressed.data());
    EXPECT_EQ(argValue<uint32_t>(call.args, "StrideA0"), problem.compressed().strides()[1]);
}

// ---------------------------------------------------------------------------
// solve(): argument validation
// ---------------------------------------------------------------------------

TEST(SolveInputChecks, RejectsInconsistentInputs)
{
    auto    hw = gpu();
    Buffers buf;

    auto                problem = makeProblem();
    ContractionSolution s;
    configure(s, problem);

    {
        auto in = buf.inputs();
        in.a    = nullptr;
        EXPECT_THROW(s.solve(problem, in, hw), std::runtime_error);
        // alpha == 0 makes A unnecessary.
        in.alpha = 0.0f;
        EXPECT_NO_THROW(s.solve(problem, in, hw));
    }
    {
        auto np = problem;
        np.setStridedBatched(false);
        auto in   = buf.inputs();
        in.batchB = nullptr;
        EXPECT_THROW(s.solve(np, in, hw), std::runtime_error);
    }
    {
        auto rp = problem;
        rp.setAlphaRestriction(ScalarValue::One);
        auto in = buf.inputs(2.0f, 0.0f);
        EXPECT_THROW(s.solve(rp, in, hw), std::runtime_error);
        in.alpha = 1.0f;
        EXPECT_NO_THROW(s.solve(rp, in, hw));
    }
    {
        auto rp = problem;
        rp.setBetaRestriction(ScalarValue::One);
        auto in = buf.inputs(1.0f, 2.0f);
        EXPECT_THROW(s.solve(rp, in, hw), std::runtime_error);
    }
    {
        auto cp = problem;
        cp.setCEqualsD(true);
        auto in = buf.inputs();
        EXPECT_THROW(s.solve(cp, in, hw), std::runtime_error);
        in.c = in.d;
        EXPECT_NO_THROW(s.solve(cp, in, hw));
    }
    {
        ContractionSolution a2a;
        configure(a2a, problem);
        a2a.problemType.fusedA2A = FusedA2A::A2AGemm;
        auto in                  = buf.inputs();
        EXPECT_THROW(a2a.solve(problem, in, hw), std::runtime_error);
    }
    {
        // DataParallel persistent execution cannot split K.
        ContractionSolution dp;
        configure(dp, problem, 2, 2);
        dp.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::DataParallel;
        auto in                               = buf.inputs();
        EXPECT_THROW(dp.solve(problem, in, hw), std::runtime_error);
    }
}

TEST(SolveInputChecks, UnsetScalarTypesFallBackToTheSolutionTypes)
{
    auto hw      = gpu();
    auto problem = makeProblem();
    problem.setAlphaType(DT::None);
    problem.setBetaType(DT::None);
    Buffers             buf;
    auto                in = buf.inputs(1.0f, 0.0f);
    ContractionSolution s;
    configure(s, problem);
    s.kernelArgsLog = true;

    decltype(s.solve(problem, in, hw)) calls;
    capturedStdout([&] { calls = s.solve(problem, in, hw); });
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].kernelName, "UnitTestKernel");
    EXPECT_EQ(argValue<void const*>(calls[0].args, "a"), buf.a.data());
    EXPECT_EQ(argValue<void const*>(calls[0].args, "b"), buf.b.data());
    EXPECT_EQ(argValue<int64_t>(calls[0].args, "batchOffsetD"), 44);
    // With no scalar types on the problem, alpha and beta are packed as the solution's
    // float type.
    EXPECT_EQ(argValue<float>(calls[0].args, "alpha"), 1.0f);
    EXPECT_EQ(argValue<float>(calls[0].args, "beta"), 0.0f);
}

// ---------------------------------------------------------------------------
// solve(): per-feature kernel arguments of generated kernels
// ---------------------------------------------------------------------------

namespace
{
    KernelInvocation solveMain(ContractionSolution&          s,
                               ContractionProblemGemm const& problem,
                               ContractionInputs const&      inputs)
    {
        s.kernelArgsLog = true;
        decltype(s.solve(problem, inputs, gpu())) calls;
        capturedStdout([&] { calls = s.solve(problem, inputs, gpu()); });
        // The main kernel is the only one named after the solution.
        for(auto& c : calls)
            if(c.kernelName == s.kernelName)
                return c;
        throw std::runtime_error("main kernel missing");
    }
}

TEST(MainKernelArguments, PacksLaunchMappingWithAndWithoutUniformSummationOrder)
{
    Buffers             buf;
    auto                problem = makeProblem();
    ContractionSolution s;
    configure(s, problem);
    s.internalArgsSupport.version    = 1;
    s.sizeMapping.workGroupMapping   = 7;
    s.sizeMapping.staggerU           = 8;
    s.sizeMapping.staggerUMapping    = 1;
    s.sizeMapping.staggerStrideShift = 2;

    for(bool universal : {false, true})
    {
        SCOPED_TRACE(universal);
        s.internalArgsSupport.useUniversalArgs = universal;
        for(int uniform : {0, 1, 0})
        {
            SCOPED_TRACE(uniform);
            problem.setParams().setUniformSummationOrder(uniform);
            auto call = solveMain(s, problem, buf.inputs());
            EXPECT_EQ(argValue<int32_t>(call.args, "internalArgs1"), 7);
            // Uniform order clears the entire stagger group, not just StaggerU.
            auto word = argValue<uint32_t>(call.args, "internalArgs");
            EXPECT_EQ(word >> ContractionSolution::kInternalArg0StaggerUShift,
                      uniform ? 0u : (1u << 13) | (2u << 8) | 8u);
        }
    }
}

TEST(MainKernelArguments, EpilogueArguments)
{
    Buffers buf;
    auto    inputs     = buf.inputs(1.0f, 0.0f);
    inputs.activationArgs = {0.25f, 6.0f};
    auto problem          = makeProblem(64, 64, 128, 2);
    problem.setUseE(true);
    problem.setE(DT::Float, {64, 64, 2}, {1, 64, 4096});
    problem.setUseBias(3);
    problem.setBias(DT::Float, 64, 64, false, ContractionProblemGemm::TENSOR::D, 2);
    problem.setParams().setActivationEnum(ActivationType::Clippedrelu);

    ContractionSolution s;
    configure(s, problem);
    s.problemType.useE                      = true;
    s.problemType.useBias                   = 3;
    s.problemType.useScaleCD                = true;
    s.problemType.useScaleAlphaVec          = 1;
    s.problemType.activationType            = ActivationType::All;
    s.problemType.activationArgLength       = 2;
    s.problemType.activationComputeDataType = DT::Float;
    s.problemType.outputAmaxD               = true;
    s.problemType.outputPeerD               = true;

    auto call = solveMain(s, problem, inputs);
    auto const& a = call.args;
    EXPECT_EQ(argValue<void const*>(a, "scaleC"), buf.scaleC.data());
    EXPECT_EQ(argValue<void const*>(a, "scaleD"), buf.scaleD.data());
    EXPECT_EQ(argValue<void const*>(a, "scaleAlphaVec"), buf.alphaVec.data());
    EXPECT_EQ(argValue<void const*>(a, "bias"), buf.bias.data());
    EXPECT_EQ(argValue<uint32_t>(a, "bias_type"), static_cast<uint32_t>(DT::Float));
    EXPECT_EQ(argValue<uint32_t>(a, "factorDim"), 2u);
    EXPECT_EQ(argValue<void*>(a, "e"), buf.e.data());
    EXPECT_EQ(argValue<uint32_t>(a, "strideE1"), 64u);
    EXPECT_EQ(argValue<uint32_t>(a, "strideE2"), 4096u);
    EXPECT_EQ(argValue<float>(a, "activation_0"), 0.25f);
    EXPECT_EQ(argValue<float>(a, "activation_1"), 6.0f);
    EXPECT_EQ(argValue<uint32_t>(a, "activationType"),
              static_cast<uint32_t>(ActivationType::Clippedrelu));
    EXPECT_EQ(argValue<int64_t>(a, "DeltaPeerD"),
              reinterpret_cast<intptr_t>(buf.peer.data()) - reinterpret_cast<intptr_t>(buf.d.data()));
    EXPECT_EQ(argValue<void const*>(a, "AddrAmaxOut"), buf.amax.data());
    EXPECT_EQ(argValue<void const*>(a, "AmaxWS"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(a, "AmaxSync"), buf.sync.data());

    // Without the activation arguments every slot is zero, BF16 included.
    for(DT act : {DT::Float, DT::BFloat16})
    {
        SCOPED_TRACE(static_cast<int>(act));
        s.problemType.activationComputeDataType = act;
        auto noArgs                             = inputs;
        noArgs.activationArgs.clear();
        auto zc = solveMain(s, problem, noArgs);
        EXPECT_EQ(argValue<float>(zc.args, "activation_0"), 0.0f);
        EXPECT_EQ(argValue<float>(zc.args, "activation_1"), 0.0f);
    }
    // BF16 arguments are widened to float.
    auto bf           = inputs;
    bf.activationArgs = {static_cast<BFloat16>(1.0f), static_cast<BFloat16>(-2.0f)};
    auto bc           = solveMain(s, problem, bf);
    EXPECT_EQ(argValue<float>(bc.args, "activation_1"), -2.0f);

    // The assembly signature reserves a packed pair of halves for each argument.
    auto activationOffset
        = static_cast<uint8_t const*>(KernelArguments::const_iterator(a, "activation_0")->first)
          - static_cast<uint8_t const*>(a.data());
    s.problemType.activationComputeDataType = DT::Half;
    for(bool provideArgs : {false, true})
    {
        SCOPED_TRACE(provideArgs);
        auto halfInputs = inputs;
        // Too few arguments means both slots must be zero-filled.
        halfInputs.activationArgs = {static_cast<Half>(0.25f)};
        if(provideArgs)
            halfInputs.activationArgs.emplace_back(-2.0f);

        auto hc = solveMain(s, problem, halfInputs);
        ASSERT_EQ(hc.args.size(), a.size());
        auto const* bytes = static_cast<uint8_t const*>(hc.args.data());
        EXPECT_EQ(KernelArguments::const_iterator(hc.args, "activationType")->first,
                  bytes + activationOffset + 8);
        EXPECT_EQ(KernelArguments::const_iterator(hc.args, "DeltaPeerD")->first,
                  bytes + activationOffset + 12);
        EXPECT_EQ(argValue<uint32_t>(hc.args, "activationType"),
                  static_cast<uint32_t>(ActivationType::Clippedrelu));

        std::array<uint32_t, 2> packed;
        std::memcpy(packed.data(), bytes + activationOffset, sizeof(packed));
        EXPECT_EQ(packed[0], provideArgs ? 0x34003400u : 0u);
        EXPECT_EQ(packed[1], provideArgs ? 0xc000c000u : 0u);
    }

    // An unfused activation emits no activation arguments.
    s.sizeMapping.activationFused = false;
    EXPECT_FALSE(hasArg(solveMain(s, problem, inputs).args, "activation_0"));
}

TEST(MainKernelArguments, PointerArraysAndGateResidual)
{
    Buffers buf;
    auto    inputs  = buf.inputs();
    auto    problem = makeProblem(64, 64, 128, 1);
    problem.setStridedBatched(false);
    problem.setUseBias(1);
    problem.setBias(DT::Float, 64, 64);
    problem.setUseGateResidual(true);
    problem.setGateResidual(DT::Float, problem.d().sizes(), problem.d().strides());

    ContractionSolution s;
    configure(s, problem);
    s.problemType.stridedBatched  = false;
    s.problemType.useBias         = 1;
    s.problemType.useGateResidual = true;
    auto call                     = solveMain(s, problem, inputs);
    EXPECT_EQ(argValue<void const* const*>(call.args, "batchA"), buf.batchA);
    EXPECT_EQ(argValue<void const* const*>(call.args, "batchB"), buf.batchB);
    EXPECT_EQ(argValue<void const* const*>(call.args, "batchD"),
              reinterpret_cast<void const* const*>(buf.batchD));
    EXPECT_EQ(argValue<void const* const*>(call.args, "batchC"), buf.batchC);
    EXPECT_EQ(argValue<void const* const*>(call.args, "batchBias"), buf.batchBias);
    EXPECT_EQ(argValue<void const* const*>(call.args, "batchGateResidual"), buf.batchGate);
    EXPECT_EQ(argValue<uint32_t>(call.args, "gate_type"), static_cast<uint32_t>(DT::Float));
    EXPECT_EQ(argValue<uint32_t>(call.args, "strideGate1"), 64u);

    // Strided gate.
    s.problemType.stridedBatched = true;
    problem.setStridedBatched(true);
    auto strided = solveMain(s, problem, inputs);
    EXPECT_EQ(argValue<void const*>(strided.args, "gateResidual"), buf.gate.data());
}

TEST(MainKernelArguments, SparseMxAndHalfScalars)
{
    Buffers buf;
    auto    inputs = buf.inputs(1.0f, 1.0f);

    auto problem = makeProblem(64, 64, 128, 1, DT::Float, 1.0);
    problem.setSparse(1, 0);
    problem.setAlphaType(DT::Half);
    problem.setBetaType(DT::Half);
    inputs.alpha = static_cast<Half>(1.0f);
    inputs.beta  = static_cast<Half>(1.0f);

    ContractionSolution s;
    configure(s, problem);
    s.problemType.sparse   = 1;
    s.problemType.mxBlockA = 32;
    s.problemType.mxBlockB = 32;
    auto call              = solveMain(s, problem, inputs);
    EXPECT_EQ(argValue<void const*>(call.args, "a"), buf.compressed.data());
    EXPECT_EQ(argValue<void const*>(call.args, "mxsa"), buf.mxsa.data());
    EXPECT_EQ(argValue<void const*>(call.args, "mxsb"), buf.mxsb.data());
    EXPECT_EQ(argValue<unsigned char const*>(call.args, "metadata"), buf.metadata.data());
    EXPECT_TRUE(hasArg(call.args, "alpha_2"));
    EXPECT_TRUE(hasArg(call.args, "beta_2"));

    // Argument layout v3 moves alpha/beta and always emits the beta slot.
    s.internalArgsSupport.version = 3;
    s.problemType.useBeta         = false;
    s.problemType.sparse          = 0;
    problem.setSparse(0, 0);
    auto v3 = solveMain(s, problem, inputs);
    EXPECT_TRUE(hasArg(v3.args, "alpha_2"));
    EXPECT_EQ(argValue<float>(v3.args, "beta"), 0.0f);
    EXPECT_TRUE(hasArg(v3.args, "beta_2"));
    s.problemType.useBeta = true;
    EXPECT_TRUE(hasArg(solveMain(s, problem, inputs).args, "beta_2"));
}

TEST(MainKernelArguments, SplitKWorkspaceRedirection)
{
    Buffers buf;
    auto    inputs  = buf.inputs();
    auto    problem = makeProblem(64, 64, 256, 1);

    // SingleBuffer with a wider compute type stages D in the workspace.
    ContractionSolution s;
    configure(s, problem, 2, 1);
    s.problemType.computeType = DT::Double;
    auto sb                   = solveMain(s, problem, inputs);
    EXPECT_EQ(argValue<void const*>(sb.args, "ws_d"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(sb.args, "ws_c"), buf.ws.data());

    // MBSK reads C directly and appends the synchronizer tail.
    ContractionSolution mbsk;
    configure(mbsk, problem, 2, 3);
    mbsk.sizeMapping.synchronizerSizePerWG = 1;
    auto m                                 = solveMain(mbsk, problem, inputs);
    EXPECT_EQ(argValue<void const*>(m.args, "ws_d"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(m.args, "c"), buf.c.data());
    EXPECT_EQ(argValue<void const*>(m.args, "dstD"), buf.d.data());
    EXPECT_EQ(argValue<void const*>(m.args, "Synchronizer"), buf.sync.data());

    // Argument layout v3 with split-K: the main kernel still accumulates into WS.
    ContractionSolution v3;
    configure(v3, problem, 2, 2);
    v3.internalArgsSupport.version = 3;
    auto c3                        = solveMain(v3, problem, inputs);
    EXPECT_EQ(argValue<void const*>(c3.args, "ws_d"), buf.ws.data());
    EXPECT_EQ(argValue<void const*>(c3.args, "ws_c"), buf.ws.data());
    v3.problemType.computeType     = DT::Double;
    v3.sizeMapping.globalAccumulation = 1;
    EXPECT_TRUE(hasArg(solveMain(v3, problem, inputs).args, "ws_c"));
    v3.sizeMapping.globalAccumulation = 3;
    EXPECT_EQ(argValue<void const*>(solveMain(v3, problem, inputs).args, "c"), buf.c.data());
}

TEST(MainKernelArguments, LegacyArgumentsAndPackedBatchGrid)
{
    Buffers buf;
    auto    inputs  = buf.inputs();
    auto    problem = makeProblem(64, 64, 128, 2);

    ContractionSolution s;
    configure(s, problem);
    // Kernels without universal arguments put the internal args at the end.
    s.internalArgsSupport.useUniversalArgs = false;
    s.internalArgsSupport.version          = 1;
    auto legacy                            = solveMain(s, problem, inputs);
    EXPECT_TRUE(hasArg(legacy.args, "internalArgs"));
    EXPECT_TRUE(hasArg(legacy.args, "internalArgs1"));
    EXPECT_FALSE(hasArg(legacy.args, "gemm_count"));

    // Stochastic rounding adds a seed argument.
    s.problemType.stochasticRounding = true;
    EXPECT_TRUE(hasArg(solveMain(s, problem, inputs).args, "RNDSeed"));

    // Packed batches fold into the grid.
    ContractionSolution packed;
    configure(packed, problem);
    packed.sizeMapping.packBatchDims = 1;
    auto p                           = solveMain(packed, problem, inputs);
    EXPECT_EQ(p.numWorkGroups.x, 2u);
    EXPECT_EQ(p.numWorkGroups.z, 1u);
    packed.sizeMapping.packBatchDims = 2;
    p                                = solveMain(packed, problem, inputs);
    EXPECT_EQ(p.numWorkGroups.y, 2u);
}

// ---------------------------------------------------------------------------
// Heuristic helpers: auto GSU, adaptive non-temporal hints, internal args
// ---------------------------------------------------------------------------

TEST(SolutionHeuristics, AutoGsuFromProblemShape)
{
    auto                hw = gpu();
    ContractionSolution s;
    auto                problem = makeProblem(64, 64, 4096);
    configure(s, problem, -1, 0);

    // One tile, 304 CUs: limited by K / DepthU / 3 = 42.
    EXPECT_EQ(s.calculateAutoGSU(problem, &hw), 42u);

    // Many tiles: GSU 1.
    auto big = makeProblem(4096, 4096, 128);
    EXPECT_EQ(s.calculateAutoGSU(big, &hw), 1u);

    // Empty problem: no work groups => 1.
    auto empty = makeProblem(0, 64, 128);
    EXPECT_EQ(s.calculateAutoGSU(empty, &hw), 1u);

    // MBSK clamps to 1 when the synchronizer would overflow.
    s.sizeMapping.globalAccumulation    = 3;
    s.sizeMapping.synchronizerSizePerWG = GsuSynchronizerElements * SynchronizerGroupedSlots + 1;
    EXPECT_EQ(s.calculateAutoGSU(problem, &hw), 1u);
    s.sizeMapping.synchronizerSizePerWG = 1;
    EXPECT_EQ(s.calculateAutoGSU(problem, &hw), 42u);
    auto grouped = problem;
    grouped.setGroupedGemm(true);
    grouped.setGroupedGemmCount(2);
    EXPECT_EQ(s.calculateAutoGSU(grouped, &hw), 42u);

    // solve() uses the auto value: GSU 42 in MultipleBuffer adds a conversion kernel.
    ContractionSolution autoSol;
    configure(autoSol, problem, -1, 2);
    Buffers buf;
    auto    in    = buf.inputs();
    auto    calls = autoSol.solve(problem, in, hw);
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].numWorkGroups.y, 42u);
}

TEST(SolutionHeuristics, AdaptiveNonTemporalHints)
{
    auto                hw = gpu();
    ContractionSolution s;
    auto                skinnyA = makeProblem(64 * 256, 16, 1024);
    configure(s, skinnyA, 1, 0);
    s.sizeMapping.macroTile = TensileLite::dim3(64, 16, 1);

    // Disabled: no hints.
    auto off = s.calculateAdaptiveGemmNTAB(skinnyA, &hw);
    EXPECT_EQ(off.nta, 0u);
    EXPECT_EQ(off.ntb, 0u);

    s.sizeMapping.adaptiveGemmNTAB = 1;
    auto a                         = s.calculateAdaptiveGemmNTAB(skinnyA, &hw);
    EXPECT_EQ(a.nta, 4u);
    EXPECT_EQ(a.ntb, 0u);

    // Skinny B: M fits in one tile and N spans many.
    s.sizeMapping.macroTile = TensileLite::dim3(16, 64, 1);
    auto skinnyB            = makeProblem(16, 64 * 128, 1024);
    auto b                  = s.calculateAdaptiveGemmNTAB(skinnyB, &hw);
    EXPECT_EQ(b.nta, 0u);
    EXPECT_EQ(b.ntb, 4u);

    // Too few iterations: no hints.
    auto shortK = makeProblem(64 * 256, 16, 64);
    s.sizeMapping.macroTile = TensileLite::dim3(64, 16, 1);
    EXPECT_EQ(s.calculateAdaptiveGemmNTAB(shortK, &hw).nta, 0u);

    // Layout v3 forwards the hints in internalArg0 bits 12/13.
    s.internalArgsSupport.version = 3;
    uint32_t arg0 = 0, arg1 = 0;
    s.calculateInternalArgs<false>(
        arg0, arg1, &hw, skinnyA.getParams(), 1, 1, 0, 0, 0, 0, 0, 1, {4, 4});
    EXPECT_EQ((arg0 >> 12) & 1u, 1u);
    EXPECT_EQ((arg0 >> 13) & 1u, 1u);

}

TEST(SolutionHeuristics, InternalArgumentLayouts)
{
    auto                hw      = gpu();
    auto                problem = makeProblem();
    ContractionSolution s;
    configure(s, problem);
    uint32_t arg0 = 0, arg1 = 0;

    // v0 clamps WGM and GSU to 8 bits.
    s.internalArgsSupport.version = 0;
    s.calculateInternalArgs<false>(
        arg0, arg1, &hw, problem.getParams(), 1000, 1, 0, 0, 0, 0, 0, 1000, {});
    EXPECT_EQ((arg0 >> 8) & 0xFFu, 255u);
    EXPECT_EQ(arg0 & 0xFFu, 255u);

    // v1 passes WGM through internalArg1.
    s.internalArgsSupport.version = 1;
    s.calculateInternalArgs<false>(
        arg0, arg1, &hw, problem.getParams(), 7, 1, 0, 0, 0, 0, 0, 3, {});
    EXPECT_EQ(arg1, 7u);
    EXPECT_EQ(arg0 & 0x3FFFu, 3u);

    // v2 old layout: wgmxccg(31:22) | wgmxcc(21:16) | wgm(15:0); XCCG defaults to the CU count.
    s.internalArgsSupport.version              = 2;
    s.sizeMapping.workGroupMappingXCC          = 2;
    s.sizeMapping.workGroupMappingXCCGroup     = -1;
    s.sizeMapping.globalSplitUCoalesced        = true;
    s.sizeMapping.globalSplitUWorkGroupMappingRoundRobin = true;
    s.calculateInternalArgs<false>(
        arg0, arg1, &hw, problem.getParams(), 5, 2, 0, 0, 0, 0, 0, 1, {});
    EXPECT_EQ(arg1 & 0xFFFFu, 5u);
    EXPECT_EQ((arg1 >> 16) & 0x3Fu, 2u);
    EXPECT_EQ(arg1 >> 22, 304u);
    EXPECT_EQ((arg0 >> 15) & 1u, 1u);
    EXPECT_EQ((arg0 >> 14) & 1u, 1u);

    // v2 new layout (WGMXCC = -1): K | chunk | xcc | wgm.
    s.sizeMapping.workGroupMappingXCC = -1;
    s.calculateInternalArgs<false>(
        arg0, arg1, &hw, problem.getParams(), 3, 4, 5, 6, 0, 0, 0, 1, {});
    EXPECT_EQ(arg1 & 0x3FFu, 3u);
    EXPECT_EQ((arg1 >> 10) & 0xFu, 4u);
    EXPECT_EQ((arg1 >> 14) & 0xFFu, 5u);
    EXPECT_EQ(arg1 >> 22, 6u);

    // Space-filling curve kernels take the raw WGM.
    s.internalArgsSupport.useSFC = true;
    s.calculateInternalArgs<false>(
        arg0, arg1, &hw, problem.getParams(), 0x12345, 1, 0, 0, 0, 0, 0, 1, {});
    EXPECT_EQ(arg1, 0x12345u);

    // GSU that does not fit its field is rejected.
    s.internalArgsSupport.version = 1;
    EXPECT_THROW(s.calculateInternalArgs<false>(
                     arg0, arg1, &hw, problem.getParams(), 1, 1, 0, 0, 0, 0, 0, 0x4000, {}),
                 std::runtime_error);

    // Device scalar alpha needs the scalar-capable epilogue.
    auto dsa = problem;
    dsa.setParams().setDeviceScalarAlpha(true);
    EXPECT_THROW(s.calculateInternalArgs<false>(
                     arg0, arg1, &hw, dsa.getParams(), 1, 1, 0, 0, 0, 0, 0, 1, {}),
                 std::runtime_error);
    s.problemType.useScaleAlphaVec = 4;
    s.calculateInternalArgs<false>(arg0, arg1, &hw, dsa.getParams(), 1, 1, 0, 0, 0, 0, 0, 1, {});
    EXPECT_EQ((arg0 >> 11) & 1u, 1u);

    // A2AGemm refuses negative WGM.
    s.problemType.fusedA2A = FusedA2A::A2AGemm;
    EXPECT_THROW(s.calculateInternalArgs<false>(
                     arg0, arg1, &hw, problem.getParams(), -1, 1, 0, 0, 0, 0, 0, 1, {}),
                 std::runtime_error);

    // No configurable StaggerU: the debug variant says so when StaggerU is disabled.
    ContractionSolution ns;
    configure(ns, problem);
    ns.internalArgsSupport.staggerU = false;
    ns.calculateInternalArgs<false>(
        arg0, arg1, &hw, problem.getParams(), 1, 1, 0, 0, 3, 8, 2, 1, {});
    EXPECT_EQ(arg0 >> 16, 0u);
}

TEST(SolutionHeuristics, FixedWgmAndStaggerOverrides)
{
    auto hw              = gpu();
    hw.fixedWGM          = 6;
    hw.fixedWGMXCC       = 2;
    hw.fixedWGMXCCCHUNK  = 3;
    hw.fixedWGMXCCSPLITK = 4;
    hw.fixedStaggerUMapping     = 1;
    hw.fixedStaggerU            = 16;
    hw.fixedStaggerUStrideShift = 2;

    auto                problem = makeProblem();
    ContractionSolution s;
    configure(s, problem);
    auto [wgm, xcc, chunk, splitk] = s.calculateAutoWGM(problem, &hw, 0);
    EXPECT_EQ(wgm, 6);
    EXPECT_EQ(xcc, 2u);
    EXPECT_EQ(chunk, 3u);
    EXPECT_EQ(splitk, 4u);
    auto [mapping, stagger, shift] = s.calculateAutoStaggerU(problem, &hw, 0, wgm);
    EXPECT_EQ(mapping, 1u);
    EXPECT_EQ(stagger, 16u);
    EXPECT_EQ(shift, 2u);

    // Uniform summation order forces StaggerU off even over an override.
    auto uso = problem;
    uso.setParams().setUniformSummationOrder(1);
    auto [m2, s2, sh2] = s.calculateAutoStaggerU(uso, &hw, 0, wgm);
    EXPECT_EQ(m2, 0u);
    EXPECT_EQ(s2, 0u);
    EXPECT_EQ(sh2, 0u);
}

// gfx1170 staggers TN solutions tuned without a stagger when a row stride hits the same one or two
// memory channels: a multiple of 512 B. Half: 768 elements = 1536 B, 1536 = 3072 B, 1600 = 3200 B.
TEST(SolutionHeuristics, AliasedStrideStagger)
{
    using Stagger = std::tuple<size_t, size_t, size_t>; // mapping, StaggerU, stride shift
    const Stagger none{0, 0, 0};

    struct Case
    {
        size_t            lda, ldb;
        size_t            n         = 4096;
        size_t            depthU    = 64;
        AMDGPU::Processor processor = AMDGPU::Processor::gfx1170;
        rocisa::DataType  type      = rocisa::DataType::Half;
        bool              transA    = true;
        int               uso       = 0;
        size_t            tuned     = 0;
        bool              supported = true;
        size_t            k         = 768;
    };
    auto stagger = [&](Case const& c) {
        ContractionSolution s;
        configure(s, makeProblem());
        s.sizeMapping.tileProcessingStrategy = TileProcessingStrategy::None;
        s.sizeMapping.macroTile              = TensileLite::dim3(96, 128, 1);
        s.sizeMapping.depthU                 = c.depthU;
        s.sizeMapping.staggerU               = c.tuned;
        s.sizeMapping.staggerUMapping        = 0;
        s.sizeMapping.staggerStrideShift     = 0;
        s.internalArgsSupport.staggerU       = c.supported;
        auto hw                              = gpu();
        hw.processor                         = c.processor;
        auto problem = ContractionProblemGemm::GEMM_Strides(c.transA, false, c.type, c.type, c.type,
            c.type, 768, c.n, c.k, 1, c.lda, 0, c.ldb, 0, 768, 0, 768, 0, 1.0);
        problem.setParams().setUniformSummationOrder(c.uso);
        return s.calculateAutoStaggerU(problem, &hw, 0, 4);
    };

    // 1024 B strides: 256 B steps, for any DepthU.
    EXPECT_EQ(stagger({1536, 1536}), (Stagger{1, 16, 1}));
    EXPECT_EQ(stagger({1536, 1536, 4096, 32}), (Stagger{1, 16, 2}));
    EXPECT_EQ(stagger({1536, 1536, 4096, 128}), (Stagger{1, 16, 0}));
    // 512 B strides: 128 B steps.
    EXPECT_EQ(stagger({768, 768}), (Stagger{1, 16, 0}));
    EXPECT_EQ(stagger({768, 768, 4096, 32}), (Stagger{1, 16, 1}));
    // Only B: offset by N tile. Only A: offset by M tile. Neither: no stagger.
    EXPECT_EQ(stagger({1600, 1536}), (Stagger{1, 16, 1}));
    EXPECT_EQ(stagger({1536, 1600}), (Stagger{0, 16, 1}));
    EXPECT_EQ(stagger({1600, 1600}), none);
    // Fewer N tiles than channels: offset by M tile. 385 is four tiles of 128.
    EXPECT_EQ(stagger({1536, 1536, 384}), (Stagger{0, 16, 1}));
    EXPECT_EQ(stagger({1536, 1536, 385}), (Stagger{1, 16, 1}));
    // Few N tiles and K >= 5120: 128 B steps on 1024 B strides, none on 512 B strides.
    auto deep = [&](size_t ld, size_t n, size_t k) {
        Case c{ld, ld, n};
        c.k = k;
        return stagger(c);
    };
    EXPECT_EQ(deep(5120, 128, 5120), (Stagger{0, 16, 0}));
    EXPECT_EQ(deep(5120, 128, 5119), (Stagger{0, 16, 1}));
    EXPECT_EQ(deep(5376, 128, 5376), none);
    EXPECT_EQ(deep(5376, 4096, 5376), (Stagger{1, 16, 0}));

    EXPECT_EQ(stagger({1536, 1536, 4096, 64, AMDGPU::Processor::gfx1151}), none);
    EXPECT_EQ(stagger({1536, 1536, 4096, 64, AMDGPU::Processor::gfx1170, rocisa::DataType::Float}), none);
    auto other   = Case{1536, 1536};
    other.transA = false;
    EXPECT_EQ(stagger(other), none);
    other     = Case{1536, 1536};
    other.uso = 1;
    EXPECT_EQ(stagger(other), none);
    other           = Case{1536, 1536};
    other.supported = false;
    EXPECT_EQ(stagger(other), none);
    other       = Case{1536, 1536};
    other.tuned = 32; // a solution tuned with its own stagger keeps it
    EXPECT_EQ(stagger(other), (Stagger{0, 32, 0}));
}

// ---------------------------------------------------------------------------
// Miscellaneous queries
// ---------------------------------------------------------------------------

TEST(SolutionQueries, InternalArgumentSupportCheck)
{
    auto                problem = makeProblem();
    ContractionSolution s;
    configure(s, problem);
    std::ostringstream log;
    EXPECT_TRUE(s.checkInternalArgumentsSupport(problem, log, true));

    problem.setParams().setGSU(4);
    problem.setParams().setWgm(8);
    EXPECT_TRUE(s.checkInternalArgumentsSupport(problem, log, true));
    s.internalArgsSupport.gsu = false;
    s.internalArgsSupport.wgm = false;
    EXPECT_FALSE(s.checkInternalArgumentsSupport(problem, log, true));
    EXPECT_NE(log.str().find("does not support custom gsu"), std::string::npos);
    EXPECT_NE(log.str().find("does not support custom wgm"), std::string::npos);
    std::ostringstream quiet;
    EXPECT_FALSE(s.checkInternalArgumentsSupport(problem, quiet, false));
    EXPECT_TRUE(quiet.str().empty());
}

TEST(SolutionQueries, InternalArgumentSupportCheckGroupedGemm)
{
    // Grouped problems carry their tuning parameters on each gemm of the group.
    auto                plain = makeProblem();
    ContractionSolution s;
    configure(s, plain);
    ContractionProblemGroupedGemm grouped;
    grouped.gemms = {plain, plain};
    std::ostringstream log;
    EXPECT_TRUE(s.checkInternalArgumentsSupport(grouped, log, true));
    EXPECT_TRUE(log.str().empty());

    // A solution without custom-wgm support still accepts a group that asks for none.
    s.internalArgsSupport.wgm = false;
    EXPECT_TRUE(s.checkInternalArgumentsSupport(grouped, log, true));
    EXPECT_TRUE(log.str().empty());

    // A custom gsu on any gemm is rejected for grouped gemm, even if the solution allows it.
    grouped.gemms[1].setParams().setGSU(4);
    EXPECT_FALSE(s.checkInternalArgumentsSupport(grouped, log, true));
    EXPECT_NE(log.str().find("grouped gemm does not support custom arguments tuning"),
              std::string::npos);
    // The first gemm of the group is checked as well as the last.
    grouped.gemms[1].setParams().setGSU(0);
    grouped.gemms[0].setParams().setGSU(4);
    EXPECT_FALSE(s.checkInternalArgumentsSupport(grouped, log, false));
    grouped.gemms[1].setParams().setGSU(2);
    EXPECT_FALSE(s.checkInternalArgumentsSupport(grouped, log, false));
    grouped.gemms[0].setParams().setGSU(0);

    // A custom wgm is accepted only when the solution supports it.
    grouped.gemms[1].setParams().setGSU(0);
    grouped.gemms[0].setParams().setWgm(8);
    s.internalArgsSupport.wgm = true;
    EXPECT_TRUE(s.checkInternalArgumentsSupport(grouped, log, false));
    s.internalArgsSupport.wgm = false;
    std::ostringstream wgmLog;
    EXPECT_FALSE(s.checkInternalArgumentsSupport(grouped, wgmLog, true));
    EXPECT_NE(wgmLog.str().find("does not support custom wgm"), std::string::npos);
}

TEST(SolutionQueries, GroupedHostAndSynchronizerSizes)
{
    auto                hw      = gpu();
    auto                problem = makeProblem(128, 128, 256, 2);
    ContractionSolution s;
    configure(s, problem, 1, 0);
    // Not a grouped solution: no host argument buffer.
    EXPECT_EQ(s.requiredHostSizeGroupedGemmSingle(problem, hw), 0u);

    s.problemType.groupedGemm = true;
    problem.setGroupedGemm(true);
    size_t hostSize = s.requiredHostSizeGroupedGemmSingle(problem, hw);
    EXPECT_GT(hostSize, 0u);
    std::vector<ContractionProblemGemm> problems{problem, problem};
    size_t grouped = s.requiredWorkspaceSizeGroupedGemm(problems, hw);
    EXPECT_GE(grouped, hostSize);

    // MultipleBuffer adds the conversion kernel arguments to the host buffer.
    s.sizeMapping.globalAccumulation = 2;
    s.sizeMapping.globalSplitU       = 2;
    EXPECT_GT(s.requiredHostSizeGroupedGemmSingle(problem, hw), hostSize);
    EXPECT_GT(s.requiredWorkspaceSizeGroupedGemm(problems, hw), grouped);

    // The MBSK synchronizer holds one slot per tile and batch.
    EXPECT_EQ(s.requiredSynchronizerSize(problem, hw), 0u);
    s.sizeMapping.globalAccumulation    = 3;
    s.sizeMapping.synchronizerSizePerWG = 3;
    EXPECT_EQ(s.requiredSynchronizerSize(problem, hw), 2u * 2u * 2u * 3u * sizeof(int));
}

TEST(SolutionQueries, Int32ClampParametersHaveTypedConstantDescriptors)
{
    auto problem = makeProblem(16, 16, 64);
    problem.setBetaType(DT::Int32);
    problem.setActivationComputeType(DT::Int32);
    problem.setParams().setActivationEnum(ActivationType::Clamp);
    for(auto type : {ActivationType::Clamp, ActivationType::All, ActivationType::Hipblaslt_all})
    {
        SCOPED_TRACE(ToString(type));
        problem.setActivationType(type);
        auto constants = problem.constants();
        ASSERT_EQ(constants.size(), ContractionProblemGemm::CONST_COUNT);
        EXPECT_EQ(constants[ContractionProblemGemm::ACTALPHA].dataType, DT::Int32);
        EXPECT_EQ(constants[ContractionProblemGemm::ACTBETA].dataType, DT::Int32);
    }
}

TEST(SolutionQueries, GroupedActivationWorkspaceMatchesSerializedArguments)
{
    struct Case
    {
        DT              type;
        ConstantVariant lower;
        ConstantVariant upper;
        size_t          mainArgSize;
        size_t          conversionArgSize;
    };
    const Case cases[] = {{DT::Int32, int32_t(-2), int32_t(3), 4, 4},
                          {DT::Half, static_cast<Half>(-2.0f), 3.0f, 4, 2},
                          {DT::Float, -2.0f, 3.0f, 4, 4},
                          {DT::Double, -2.0, 3.0, 8, 8}};

    auto    hw      = gpu();
    auto    problem = makeProblem(16, 16, 64);
    Buffers buf;
    // Include room for every problem's reduction workspace in the SplitK case.
    buf.ws.resize(1 << 17);
    problem.setGroupedGemm(true);
    problem.setGroupedGemmCount(3);
    problem.setParams().setActivationEnum(ActivationType::Clamp);
    std::vector<ContractionProblemGemm> problems(3, problem);

    for(auto const& tc : cases)
        for(bool convert : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "type=" << int(tc.type) << " convert=" << convert);
            ContractionSolution s;
            configure(s, problem, convert ? 2 : 1, convert ? 2 : 0);
            s.problemType.groupedGemm                = true;
            s.problemType.activationType            = ActivationType::Clamp;
            s.problemType.activationArgLength       = 2;
            s.problemType.activationComputeDataType = tc.type;
            s.sizeMapping.activationFused           = true;

            ContractionGroupedInputs inputs;
            inputs.ws      = buf.ws.data();
            inputs.grouped = {buf.inputs(), buf.inputs(), buf.inputs()};
            // Sizing sees empty arguments even when dispatch gets a complete or partial list.
            inputs.grouped[0].activationArgs = {tc.lower, tc.upper};
            inputs.grouped[2].activationArgs = {tc.lower};

            const auto groupSize = problems.size();
            const auto hostSize  = s.requiredHostSizeGroupedGemmSingle(problem, hw);
            s.requiredHostWorkspaceSizePerProblem = hostSize;
            KernelArguments args(true);
            s.generateSingleCallGroupedGemm<true>(problems, inputs, hw, args);
            if(convert)
                s.generateOutputConversionCallGroupedGemm<true>(problems, inputs, hw, args);

            EXPECT_EQ(hostSize * groupSize, args.size());
            EXPECT_EQ(s.requiredWorkspaceSizeGroupedGemm(problems, hw),
                      s.requiredWorkspaceSize(problem, hw) * groupSize + args.size());
            if(tc.type == DT::Int32)
            {
                EXPECT_EQ(argValue<int32_t>(args, "activation_0"), -2);
                EXPECT_EQ(argValue<int32_t>(args, "activation_1"), 3);
                EXPECT_EQ(argValue<int32_t>(args, "activation_0_1"), 0);
                EXPECT_EQ(argValue<int32_t>(args, "activation_0_2"), 0);
            }
            if(tc.type == DT::Half)
            {
                // The high half of problem 0 must not alias problem 2's debug name.
                EXPECT_EQ(static_cast<float>(argValue<Half>(args, "activation_0_hi")), -2.0f);
                EXPECT_EQ(static_cast<float>(argValue<Half>(args, "activation_0_2")), 0.0f);
            }

            s.sizeMapping.activationFused = false;
            KernelArguments noActivationArgs(false);
            s.generateSingleCallGroupedGemm<true>(problems, inputs, hw, noActivationArgs);
            if(convert)
                s.generateOutputConversionCallGroupedGemm<true>(
                    problems, inputs, hw, noActivationArgs);
            EXPECT_EQ(args.size(),
                      noActivationArgs.size()
                          + groupSize * 2 * (tc.mainArgSize + (convert ? tc.conversionArgSize : 0)));
        }
}

TEST(SolutionQueries, StaticPerformanceModelByteCounts)
{
    auto                problem = makeProblem(256, 256, 512, 4);
    ContractionSolution s;
    configure(s, problem);

    // Split-K static model: no beta => D is zeroed then updated atomically (1 + 3 writes).
    s.problemType.useBeta = false;
    auto spm              = s.staticPerformanceModel(16, 16, 32, 1, 16, 16, 304, 1.0, 2);
    EXPECT_EQ(spm.memReadBytesA, 16.0 * 16 * 32 * 4 / 16);
    EXPECT_EQ(spm.memReadBytesC, 0.0);
    EXPECT_EQ(spm.memWriteBytesD, 16.0 * 16 * 4 * 4);
    // beta == 1 just updates D atomically.
    s.problemType.useBeta = true;
    spm                   = s.staticPerformanceModel(16, 16, 32, 1, 16, 16, 304, 1.0, 2);
    EXPECT_EQ(spm.memWriteBytesD, 16.0 * 16 * 3 * 4);
}

TEST(SolutionQueries, UniformSummationOrderSelectionTally)
{
    auto hw      = gpu();
    auto problem = makeProblem();
    problem.setParams().setUniformSummationOrder(1);
    ContractionSolution s;
    configure(s, problem);
    s.customKernel.name      = "covcs_handwritten";
    s.customKernel.macrotile = TensileLite::dim3(64, 64, 32);
    s.customKernel.threads   = TensileLite::dim3(256, 1, 1);

    uniformSummationOrderSelectionTallyReset();
    size_t examined = 99, refused = 99;
    EXPECT_EQ(uniformSummationOrderSelectionTallyReport(examined, refused), "none");
    EXPECT_EQ(examined, 0u);
    EXPECT_EQ(refused, 0u);

    {
        ScopedTensileDb db("0x400000");
        EXPECT_FALSE(s.uniformSummationOrderSupported(problem, hw));
        EXPECT_FALSE(s.uniformSummationOrderSupported(problem, hw));
        s.customKernel.uniformSummationOrder = true;
        s.sizeMapping.staggerU               = 4;
        EXPECT_FALSE(s.uniformSummationOrderSupported(problem, hw));
    }
    auto report = uniformSummationOrderSelectionTallyReport(examined, refused);
    EXPECT_EQ(examined, 3u);
    EXPECT_EQ(refused, 3u);
    EXPECT_EQ(report, "CustomKernel:2,CompiledInStaggerU:1");
    uniformSummationOrderSelectionTallyReset();
}
