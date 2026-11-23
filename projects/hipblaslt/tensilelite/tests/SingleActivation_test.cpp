// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Consumer-visible ActivationCheck decisions and helper launch names. A single
// activation type has its single-activation meaning only for a bespokeNarrowing
// solution; an unmarked solution keeps the develop matching and helper name.
#include <gtest/gtest.h>
#include <array>
#include <sstream>
#include <Tensile/Activation.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionSolution.hpp>
#include "FallbackTestUtils.hpp"
using namespace TensileLite;
using namespace TensileLite::testing;
namespace
{
    constexpr std::array<ActivationType, 4> singles = {ActivationType::Gelu,
        ActivationType::Relu, ActivationType::Silu, ActivationType::Clamp};
    ContractionProblemGemm makeProblem(ActivationType type, ActivationType activationEnum)
    {
        auto problem = dummyProblem();
        problem.setActivationType(type);
        problem.setParams().setActivationEnum(activationEnum);
        return problem;
    }

    std::string describe(ActivationType value, ContractionProblemGemm const& problem)
    {
        return "sol=" + ToString(value) + " prob=" + ToString(problem.activationType())
               + " enum=" + ToString(problem.getParams().activationEnum());
    }

    // The solution's problem predicate as the library loader leaves it: deserialized, then
    // collectNarrowedFactPredicate() (Serialization/ContractionSolution.hpp).
    std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>>
        loadedActivationCheck(ActivationType value, bool bespokeNarrowing)
    {
        ContractionSolution solution;
        solution.bespokeNarrowing           = bespokeNarrowing;
        solution.problemType.activationType = value;
        solution.problemPredicate = std::make_shared<Predicates::And<ContractionProblemGemm>>(
            std::vector<std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>>>{
                std::make_shared<Predicates::Contraction::ActivationCheck>(value)});
        solution.collectNarrowedFactPredicate();
        return solution.problemPredicate;
    }

    std::string conversionKernelName(ActivationType type, bool bespokeNarrowing)
    {
        ContractionSolution solution;
        solution.bespokeNarrowing             = bespokeNarrowing;
        solution.problemType.useBias          = 1;
        solution.problemType.useScaleAlphaVec = 1;
        solution.problemType.activationType   = type;
        solution.sizeMapping.globalSplitUPGR  = 16;

        auto problem = dummyProblem();
        problem.setUseBias(1);
        problem.setBias(rocisa::DataType::Float, problem.d().sizes()[0], problem.d().sizes()[0]);
        ContractionInputs inputs;
        return solution.outputConversionKernelName(problem, inputs, 1, 16);
    }

    std::vector<ActivationType> allTypes()
    {
        std::vector<ActivationType> rv;
        for(uint32_t i = 0; i < static_cast<uint32_t>(ActivationType::Count); ++i)
            rv.push_back(static_cast<ActivationType>(i));
        return rv;
    }
}

// Feature: a bespoke single-activation solution matches by enum-aware single-type
// equality, including refusal of plain calls. Removing that branch, or not enabling it
// for bespoke solutions, makes both the matching Hipblaslt_all and plain cells fail.
TEST(SingleActivation, BespokeActivationCheckSingleRowsFullTable)
{
    for(auto value : singles)
    {
        auto check = loadedActivationCheck(value, true);
        for(auto type : allTypes())
            for(auto activationEnum : allTypes())
            {
                auto problem = makeProblem(type, activationEnum);
                bool expected = type == value
                    || ((type == ActivationType::All || type == ActivationType::Hipblaslt_all)
                        && activationEnum == value);
                EXPECT_EQ(expected, (*check)(problem)) << describe(value, problem);
            }
    }
}

TEST(SingleActivation, BespokeActivationCheckHipblasltCalls)
{
    auto gelu = loadedActivationCheck(ActivationType::Gelu, true);
    EXPECT_TRUE((*gelu)(makeProblem(ActivationType::Hipblaslt_all, ActivationType::Gelu)));
    EXPECT_FALSE((*gelu)(makeProblem(ActivationType::Hipblaslt_all, ActivationType::Relu)));
    EXPECT_FALSE((*gelu)(makeProblem(ActivationType::Hipblaslt_all, ActivationType::Silu)));
    EXPECT_FALSE((*gelu)(makeProblem(ActivationType::Hipblaslt_all, ActivationType::Sigmoid)));
    EXPECT_FALSE((*gelu)(makeProblem(ActivationType::Hipblaslt_all, ActivationType::Clamp)));
    EXPECT_FALSE((*gelu)(makeProblem(ActivationType::Hipblaslt_all, ActivationType::None)));
    EXPECT_FALSE((*gelu)(makeProblem(ActivationType::None, ActivationType::None)));
    EXPECT_TRUE((*gelu)(makeProblem(ActivationType::Gelu, ActivationType::None)));
    EXPECT_FALSE((*gelu)(makeProblem(ActivationType::Relu, ActivationType::None)));
}

// Preservation: an unmarked solution (and a bare predicate) with a single activation
// type keeps the develop rule: the same type or no activation, regardless of the enum.
// Applying the single-activation rule without the marker fails this test.
TEST(SingleActivation, StockActivationCheckSingleRowsKeepDevelopRule)
{
    for(auto value : singles)
    {
        auto                                     loaded = loadedActivationCheck(value, false);
        Predicates::Contraction::ActivationCheck bare(value);
        for(auto type : allTypes())
            for(auto activationEnum : allTypes())
            {
                auto problem  = makeProblem(type, activationEnum);
                bool expected = type == value || type == ActivationType::None;
                EXPECT_EQ(expected, (*loaded)(problem)) << describe(value, problem);
                EXPECT_EQ(expected, bare(problem)) << describe(value, problem);
            }
    }
}

// Feature: a bespoke solution's host name matches the generated single-activation
// reduction helper.
TEST(SingleActivation, BespokeConversionKernelName)
{
    EXPECT_EQ("Cijk_SS_BiasS_GELUS_ScaleAlphaVec_Bespoke_PostGSU16_VW1",
              conversionKernelName(ActivationType::Gelu, true));
    EXPECT_EQ("Cijk_SS_BiasS_CLAMPS_ScaleAlphaVec_Bespoke_PostGSU16_VW1",
              conversionKernelName(ActivationType::Clamp, true));
}

// Preservation: an unmarked solution keeps the develop helper spelling.
TEST(SingleActivation, StockConversionKernelNameKeepsDevelopSpelling)
{
    EXPECT_EQ("Cijk_SS_BiasSGELUS_ScaleAlphaVec_PostGSU16_VW1",
              conversionKernelName(ActivationType::Gelu, false));
    EXPECT_EQ("Cijk_SS_BiasSCLAMPS_ScaleAlphaVec_PostGSU16_VW1",
              conversionKernelName(ActivationType::Clamp, false));
    EXPECT_EQ("Cijk_SS_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW1",
              conversionKernelName(ActivationType::Hipblaslt_all, false));
}

// Preservation: widening an already-general row must not be lost in this cutover.
TEST(SingleActivation, RunTimeRowsUnchanged)
{
    for(bool bespoke : {false, true})
    {
        auto all  = loadedActivationCheck(ActivationType::All, bespoke);
        auto ha   = loadedActivationCheck(ActivationType::Hipblaslt_all, bespoke);
        auto none = loadedActivationCheck(ActivationType::None, bespoke);
        for(auto type : {ActivationType::None, ActivationType::Gelu, ActivationType::Relu,
                         ActivationType::Silu, ActivationType::Clamp, ActivationType::Hipblaslt_all})
        {
            EXPECT_TRUE((*all)(makeProblem(type, ActivationType::None)));
            EXPECT_TRUE((*ha)(makeProblem(type, ActivationType::None)));
            EXPECT_EQ(type == ActivationType::None, (*none)(makeProblem(type, ActivationType::None)));
        }
    }
}

// Preservation: whitelist alone is deliberately not the plain-call guard.
TEST(SingleActivation, EnumWhiteListAloneDoesNotRejectPlainCalls)
{
    Predicates::Contraction::ActivationEnumWhiteList whiteList;
    whiteList.value = {ActivationType::Gelu};
    EXPECT_TRUE(whiteList(makeProblem(ActivationType::Hipblaslt_all, ActivationType::Gelu)));
    EXPECT_FALSE(whiteList(makeProblem(ActivationType::Hipblaslt_all, ActivationType::Relu)));
    EXPECT_TRUE(whiteList(makeProblem(ActivationType::None, ActivationType::None)));
}
