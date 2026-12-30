// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// ContractionSolution::solve() rejects launches that set an input, an epilogue or a batch mode
// the selected solution was not generated for. Host-only: no GPU or device library.

#include <functional>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <vector>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/Activation.hpp>
#include <Tensile/ContractionProblemProperties.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/hip/HipHardware.hpp>

using namespace TensileLite;

static void* const fake = reinterpret_cast<void*>(0x1000);

namespace
{
    // An epilogue feature a solution may support: how to enable it on the solution and how a
    // launch uses it.
    struct Feature
    {
        char const* name;
        // Features that one ProblemType flag enables share a group.
        int32_t                                                          group;
        std::function<void(ContractionSolution::ProblemType&)>           enable;
        std::function<void(ContractionProblemGemm&, ContractionInputs&)> use;
    };
}

static std::vector<Feature> const& features()
{
    static void const* const          batchPointers[1] = {fake};
    static std::vector<Feature> const list             = {
        {"bias",
         0,
         [](ContractionSolution::ProblemType& t) { t.useBias = 1; },
         [](ContractionProblemGemm&, ContractionInputs& i) { i.bias = fake; }},
        {"batchBias",
         0,
         [](ContractionSolution::ProblemType& t) { t.useBias = 1; },
         [](ContractionProblemGemm&, ContractionInputs& i) { i.batchBias = batchPointers; }},
        {"scaleAlphaVec",
         1,
         [](ContractionSolution::ProblemType& t) { t.useScaleAlphaVec = 1; },
         [](ContractionProblemGemm&, ContractionInputs& i) { i.scaleAlphaVec = fake; }},
        {"scaleAB",
         2,
         [](ContractionSolution::ProblemType& t) { t.useScaleAB = "Scalar"; },
         [](ContractionProblemGemm&, ContractionInputs& i) {
             i.scaleA = fake;
             i.scaleB = fake;
         }},
        {"scaleCD",
         3,
         [](ContractionSolution::ProblemType& t) { t.useScaleCD = true; },
         [](ContractionProblemGemm&, ContractionInputs& i) {
             i.scaleC = fake;
             i.scaleD = fake;
         }},
        {"e",
         4,
         [](ContractionSolution::ProblemType& t) { t.useE = true; },
         [](ContractionProblemGemm&, ContractionInputs& i) { i.e = fake; }},
        {"amaxD",
         5,
         [](ContractionSolution::ProblemType& t) { t.outputAmaxD = true; },
         [](ContractionProblemGemm&, ContractionInputs& i) { i.amaxD = fake; }},
        {"activation",
         6,
         [](ContractionSolution::ProblemType& t) { t.activationType = ActivationType::All; },
         [](ContractionProblemGemm& p, ContractionInputs&) {
             p.setParams().setActivationEnum(ActivationType::Relu);
         }},
    };
    return list;
}

static hip::HipAMDGPU makeDevice()
{
    hip::HipAMDGPU device;
    device.processor        = AMDGPU::Processor::gfx950;
    device.computeUnitCount = 256;
    device.deviceName       = "test-gfx950";
    return device;
}

// A solution without any epilogue feature: no bias, scale, E, amaxD or activation.
static std::shared_ptr<ContractionSolution> makeNoFeatureSolution()
{
    std::shared_ptr<ContractionSolution> solution = std::make_shared<ContractionSolution>();
    solution->kernelName                          = "launch_check_probe";
    solution->sizeMapping.macroTile               = TensileLite::dim3(128, 128, 1);
    solution->sizeMapping.workGroupSize           = TensileLite::dim3(256, 1, 1);
    solution->sizeMapping.threadTile              = TensileLite::dim3(1, 1, 1);
    solution->sizeMapping.depthU                  = 64;
    solution->sizeMapping.matrixInstruction       = {16, 16, 32, 1};
    solution->sizeMapping.LocalSplitU             = 1;
    solution->sizeMapping.workGroupMapping        = 1;
    solution->sizeMapping.globalSplitU            = 1;
    solution->sizeMapping.globalAccumulation      = 0;
    solution->internalArgsSupport.staggerU        = true;
    solution->problemType.useBias                 = 0;
    solution->problemType.useScaleAlphaVec        = 0;
    solution->problemType.useScaleAB              = "";
    solution->problemType.activationType          = ActivationType::None;
    return solution;
}

// The no-feature solution with a single feature enabled.
static std::shared_ptr<ContractionSolution> makeSolutionWith(Feature const& feature)
{
    std::shared_ptr<ContractionSolution> solution = makeNoFeatureSolution();
    solution->kernelName                          = std::string("only_") + feature.name;
    feature.enable(solution->problemType);
    return solution;
}

static ContractionProblemGemm makeProblem(size_t batch = 1)
{
    ContractionProblemGemm problem = ContractionProblemGemm::GEMM(
        false, false, 256, 256, 256, 256, 256, 256, 1.0, false, batch);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    return problem;
}

static ContractionInputs makeInputs()
{
    ContractionInputs inputs;
    inputs.a     = fake;
    inputs.b     = fake;
    inputs.c     = fake;
    inputs.d     = fake;
    inputs.alpha = static_cast<float>(1);
    inputs.beta  = static_cast<float>(1);
    return inputs;
}

static void solveWith(ContractionSolution const&    solution,
                      ContractionProblemGemm const& problem,
                      ContractionInputs const&      inputs)
{
    hip::HipAMDGPU device = makeDevice();
    solution.solve(problem, inputs, device);
}

// The launch check is the only thing under test, so any other failure is tolerated.
static bool rejectedByLaunchCheck(ContractionSolution const&    solution,
                                  ContractionProblemGemm const& problem,
                                  ContractionInputs const&      inputs)
{
    try
    {
        solveWith(solution, problem, inputs);
    }
    catch(LaunchInputsMismatchError const&)
    {
        return true;
    }
    catch(std::exception const&)
    {
    }
    return false;
}

static bool rejectsFeatureUse(ContractionSolution const& solution, Feature const& feature)
{
    ContractionProblemGemm problem = makeProblem();
    ContractionInputs      inputs  = makeInputs();
    feature.use(problem, inputs);
    return rejectedByLaunchCheck(solution, problem, inputs);
}

TEST(SolveLaunchCheck, NoFeatureSolutionAcceptsInputsWithoutFeatures)
{
    EXPECT_NO_THROW(solveWith(*makeNoFeatureSolution(), makeProblem(), makeInputs()));
}

TEST(SolveLaunchCheck, NoFeatureSolutionRejectsEachFeature)
{
    std::shared_ptr<ContractionSolution> solution = makeNoFeatureSolution();
    for(Feature const& feature : features())
    {
        SCOPED_TRACE(feature.name);
        EXPECT_TRUE(rejectsFeatureUse(*solution, feature));
    }
}

TEST(SolveLaunchCheck, ASolutionWithOneFeatureAcceptsOnlyThatFeature)
{
    for(Feature const& supported : features())
    {
        SCOPED_TRACE(supported.name);
        std::shared_ptr<ContractionSolution> solution = makeSolutionWith(supported);
        for(Feature const& used : features())
        {
            SCOPED_TRACE(used.name);
            bool const sameGroup = supported.group == used.group;
            EXPECT_EQ(rejectsFeatureUse(*solution, used), !sameGroup);
        }
    }
}

TEST(SolveLaunchCheck, MessageNamesTheSolutionAndTheInput)
{
    ContractionInputs inputs = makeInputs();
    inputs.bias              = fake;
    try
    {
        solveWith(*makeNoFeatureSolution(), makeProblem(), inputs);
        FAIL() << "expected LaunchInputsMismatchError";
    }
    catch(LaunchInputsMismatchError const& e)
    {
        std::string const what = e.what();
        EXPECT_NE(what.find("launch_check_probe"), std::string::npos) << what;
        EXPECT_NE(what.find("bias"), std::string::npos) << what;
    }
}

TEST(SolveLaunchCheck, MxBlockScalesAreNeverChecked)
{
    ContractionInputs inputs = makeInputs();
    inputs.mxsa              = fake;
    inputs.mxsb              = fake;
    EXPECT_FALSE(rejectedByLaunchCheck(*makeNoFeatureSolution(), makeProblem(), inputs));
}

TEST(SolveLaunchCheck, GroupScaledOperandSkipsTheScaleCheck)
{
    ContractionProblemGemm problem = makeProblem();
    problem.setW4A16ScaleBlockSizeA(32, rocisa::DataType::Half, 256, 8);
    ContractionInputs inputs = makeInputs();
    inputs.scaleA            = fake;
    EXPECT_FALSE(rejectedByLaunchCheck(*makeNoFeatureSolution(), problem, inputs));
}

TEST(SolveLaunchCheck, PlainLaunchRejectsPointerArrayBatches)
{
    std::shared_ptr<ContractionSolution> solution = makeNoFeatureSolution();
    solution->internalArgsSupport.plainLaunch     = true;
    ContractionProblemGemm problem                = makeProblem();

    EXPECT_NO_THROW(solveWith(*solution, problem, makeInputs()));

    problem.setBatchMode(ContractionProblemGemm::BATCHMODE::POINTER_ARRAY);
    EXPECT_THROW(solveWith(*solution, problem, makeInputs()), LaunchInputsMismatchError);

    solution->internalArgsSupport.plainLaunch = false;
    EXPECT_FALSE(rejectedByLaunchCheck(*solution, problem, makeInputs()));
}

TEST(SolveLaunchCheck, PlainLaunchRejectsMoreThanOneBatch)
{
    std::shared_ptr<ContractionSolution> solution = makeNoFeatureSolution();
    solution->internalArgsSupport.plainLaunch     = true;
    EXPECT_THROW(solveWith(*solution, makeProblem(2), makeInputs()), LaunchInputsMismatchError);
    EXPECT_NO_THROW(solveWith(*solution, makeProblem(1), makeInputs()));

    // Without PlainLaunch a batched launch is not this check's concern.
    solution->internalArgsSupport.plainLaunch = false;
    EXPECT_FALSE(rejectedByLaunchCheck(*solution, makeProblem(2), makeInputs()));
}

// The grouped entry points skip checkLaunchInputs, so they need their own PlainLaunch rejection.
TEST(SolveLaunchCheck, PlainLaunchRejectsGroupedGemm)
{
    std::shared_ptr<ContractionSolution> solution    = makeNoFeatureSolution();
    solution->problemType.supportDeviceUserArguments = true;
    hip::HipAMDGPU                      device       = makeDevice();
    std::vector<ContractionProblemGemm> problems     = {makeProblem(), makeProblem()};
    ContractionGroupedInputs            inputs;
    inputs.grouped.assign(problems.size(), makeInputs());

    solution->internalArgsSupport.plainLaunch = true;
    EXPECT_THROW(solution->solveGroupedGemm(problems, inputs, device, nullptr, 0, nullptr),
                 LaunchInputsMismatchError);
    EXPECT_THROW(solution->solveGroupedGemmGPU(problems, inputs, device, nullptr, nullptr, nullptr),
                 LaunchInputsMismatchError);

    // Without PlainLaunch the grouped entry points do not reject the launch.
    solution->internalArgsSupport.plainLaunch = false;
    EXPECT_NO_THROW(
        solution->solveGroupedGemmGPU(problems, inputs, device, nullptr, nullptr, nullptr));
}

TEST(SolveLaunchCheck, HandwrittenKernelsAreNotChecked)
{
    std::shared_ptr<ContractionSolution> solution = makeNoFeatureSolution();
    solution->customKernel.name                   = "hand_written";
    solution->customKernel.generated              = false;
    ContractionInputs inputs                      = makeInputs();
    inputs.bias                                   = fake;
    EXPECT_FALSE(rejectedByLaunchCheck(*solution, makeProblem(), inputs));
}
