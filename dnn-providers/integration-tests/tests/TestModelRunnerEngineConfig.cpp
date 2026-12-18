// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "harness/TestSettings.hpp"
#include "model-runner/EngineConfig.hpp"
#include "model-runner/ModelLoader.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

const char* const MODEL = R"MODEL(
operation: Unit
axes:
  - id: dtype
    base: bf16
    values: [{id: bf16, usage: common}, {id: fp16, usage: common}, {id: fp32, usage: rare}]
  - id: head_dim
    base: d128
    values: [{id: d64, usage: common}, {id: d128, usage: common}, {id: d192, usage: rare}]
  - id: mask
    base: absent
    values: [{id: absent, usage: common}, {id: present, usage: common}]
  - id: mask_kind
    parent: {mask: present}
    base: causal
    values: [{id: causal, usage: common}, {id: band, usage: rare}]
bases:
  masked: {mask: present}
tiers: {quick: 4, standard: 8, comprehensive: 12, full: 16}
generation: {seed: 0, generator_version: 1}
)MODEL";

class ScratchToml
{
public:
    explicit ScratchToml(const std::string& body)
        : _dir(hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
              hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_toml"))
        , _path(_dir.path() / "engine.toml")
    {
        std::ofstream out(_path, std::ios::binary | std::ios::trunc);
        out << "[meta]\nversion = 1\n" << body;
    }

    const std::filesystem::path& path() const
    {
        return _path;
    }

private:
    hipdnn_test_sdk::utilities::ScopedDirectory _dir;
    std::filesystem::path _path;
};

mr::Model model()
{
    return mr::parseModel(MODEL, "unit");
}

// dtype, head_dim, mask, mask_kind as value indices; -1 for an axis the case does not hold.
mr::Case makeCase(int dtype, int headDim, int mask, int maskKind = mr::INACTIVE)
{
    return {dtype, headDim, mask, maskKind};
}

mr::EngineConfig load(const std::string& body, std::ostream& warnings)
{
    const ScratchToml file(body);
    return mr::EngineConfig(file.path(), model(), "unit_op", warnings);
}

mr::EngineConfig load(const std::string& body)
{
    std::ostringstream warnings;
    return load(body, warnings);
}

} // namespace

TEST(TestModelRunnerEngineConfig, BaseComesFromTheOperationSection)
{
    EXPECT_EQ(load("").base(), "");
    EXPECT_EQ(load("[model_runner.unit_op]\nbase = \"masked\"\n").base(), "masked");
    EXPECT_EQ(load("[model_runner.other_op]\nbase = \"masked\"\n").base(), "");
    EXPECT_THROW(load("[model_runner.unit_op]\nbase = \"nope\"\n"), std::runtime_error);
}

TEST(TestModelRunnerEngineConfig, WhenMatchesEqualNotEqualAndLists)
{
    const mr::EngineConfig equal = load(R"(
[[defect_skips]]
ticket = "F1"
cause = "engine"
reason = "r"
when = { dtype = "fp16", head_dim = "= d64" }
)");
    EXPECT_TRUE(equal.findSkip(makeCase(1, 0, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(equal.findSkip(makeCase(1, 1, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(equal.findSkip(makeCase(0, 0, 0), "gfx942", "linux").has_value());

    const mr::EngineConfig notEqual = load(R"(
[[defect_skips]]
ticket = "F2"
cause = "engine"
reason = "r"
when = { head_dim = "!= d128" }
)");
    EXPECT_TRUE(notEqual.findSkip(makeCase(0, 0, 0), "gfx942", "linux").has_value());
    EXPECT_TRUE(notEqual.findSkip(makeCase(0, 2, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(notEqual.findSkip(makeCase(0, 1, 0), "gfx942", "linux").has_value());

    const mr::EngineConfig list = load(R"(
[[defect_skips]]
ticket = "F3"
cause = "reference"
reason = "r"
when = { dtype = ["bf16", "fp16"], mask_kind = "band" }
)");
    EXPECT_TRUE(list.findSkip(makeCase(0, 1, 1, 1), "gfx942", "linux").has_value());
    EXPECT_TRUE(list.findSkip(makeCase(1, 1, 1, 1), "gfx942", "linux").has_value());
    EXPECT_FALSE(list.findSkip(makeCase(2, 1, 1, 1), "gfx942", "linux").has_value());
    // A term on an axis that the case does not hold does not match.
    EXPECT_FALSE(list.findSkip(makeCase(0, 1, 0), "gfx942", "linux").has_value());
}

TEST(TestModelRunnerEngineConfig, ArchPlatformAndFirstMatch)
{
    const mr::EngineConfig config = load(R"(
[[defect_skips]]
ticket = "F-ARCH"
cause = "engine"
reason = "gfx950 only"
archs = ["gfx950"]
platforms = ["linux"]
when = { dtype = "fp16" }

[[defect_skips]]
ticket = "F-ALL"
cause = "engine"
reason = "every case"
)");
    const mr::Case fp16 = makeCase(1, 1, 0);
    EXPECT_EQ(config.findSkip(fp16, "gfx950:sramecc+:xnack-", "linux")->ticket, "F-ARCH");
    EXPECT_EQ(config.findSkip(fp16, "gfx950", "windows")->ticket, "F-ALL");
    EXPECT_EQ(config.findSkip(fp16, "gfx942", "linux")->ticket, "F-ALL");
    EXPECT_EQ(config.findSkip(makeCase(0, 1, 0), "gfx942", "linux")->cause, "engine");
}

TEST(TestModelRunnerEngineConfig, OpLimitsAnEntryToItsOperation)
{
    const mr::EngineConfig config = load(R"(
[[defect_skips]]
ticket = "F-OTHER"
op = "other_op"
cause = "engine"
reason = "another operation"
when = { no_such_setting = "x" }

[[defect_skips]]
ticket = "F-UNIT"
op = "unit_op"
cause = "engine"
reason = "this operation"
)");
    EXPECT_EQ(config.findSkip(makeCase(0, 1, 0), "gfx942", "linux")->ticket, "F-UNIT");
    EXPECT_THROW(load("[[defect_skips]]\nticket = \"T\"\nop = \"\"\ncause = \"engine\"\n"
                      "reason = \"r\"\n"),
                 std::runtime_error);
}

TEST(TestModelRunnerEngineConfig, UnknownSettingWarnsAndMatchesNothing)
{
    std::ostringstream warnings;
    const mr::EngineConfig config = load(R"(
[[defect_skips]]
ticket = "F-CONV"
cause = "engine"
reason = "a setting of another operation"
when = { conv_mode = "cross_correlation" }
)",
                                         warnings);
    EXPECT_FALSE(config.findSkip(makeCase(0, 1, 0), "gfx942", "linux").has_value());
    EXPECT_NE(warnings.str().find("conv_mode"), std::string::npos);
}

TEST(TestModelRunnerEngineConfig, StrictParsing)
{
    const char* const bad[] = {
        "[[defect_skips]]\ncause = \"engine\"\nreason = \"r\"\n",
        "[[defect_skips]]\nticket = \"T\"\ncause = \"kernel\"\nreason = \"r\"\n",
        "[[defect_skips]]\nticket = \"T\"\ncause = \"engine\"\n",
        "[[defect_skips]]\nticket = \"T\"\ncause = \"engine\"\nreason = \"r\"\nfilters = [\"*\"]\n",
        "[[defect_skips]]\nticket = \"T\"\ncause = \"engine\"\nreason = \"r\"\nwhen = { dtype = 3 "
        "}\n",
        "[[defect_skips]]\nticket = \"T\"\ncause = \"engine\"\nreason = \"r\"\nwhen = { dtype = [] "
        "}\n",
        "[[defect_skips]]\nticket = \"T\"\ncause = \"engine\"\nreason = \"r\"\nwhen = { dtype = "
        "\"!=\" }\n",
        "[[defect_skips]]\nticket = \"T\"\ncause = \"engine\"\nreason = \"r\"\nwhen = { dtype = "
        "\"int8\" }\n",
        "[model_runner.unit_op]\nbse = \"masked\"\n",
        "[model_runner.unit_op]\nbase = 1\n",
        "[model_runner]\nbase = \"masked\"\n",
        "[defect_skip]\nticket = \"T\"\n",
    };
    for(const char* body : bad)
    {
        EXPECT_THROW(load(body), std::runtime_error) << body;
    }
}

TEST(TestModelRunnerEngineConfig, EveryEngineTomlInTheTreeLoads)
{
    const std::filesystem::path root = MODEL_RUNNER_DNN_PROVIDERS_DIR;
    if(!std::filesystem::is_directory(root))
    {
        GTEST_SKIP() << "no source tree at " << root.string();
    }
    std::vector<std::filesystem::path> files;
    for(const auto& entry : std::filesystem::recursive_directory_iterator(root))
    {
        if(entry.is_regular_file() && entry.path().extension() == ".toml"
           && entry.path().parent_path().filename() == "config")
        {
            files.push_back(entry.path());
        }
    }
    EXPECT_GE(files.size(), 10u);
    for(const auto& file : files)
    {
        EXPECT_NO_THROW(static_cast<void>(hipdnn_integration_tests::TestSettings(file)))
            << file.string();
    }
}

namespace
{

// The load error text of an engine TOML with `body`; empty when it loads.
std::string loadError(const std::string& body)
{
    try
    {
        static_cast<void>(load(body));
    }
    catch(const std::runtime_error& e)
    {
        return e.what();
    }
    return "";
}

} // namespace

TEST(TestModelRunnerEngineConfig, ToleranceRuleAppliesToTheCasesItsWhenSelects)
{
    const mr::EngineConfig equal = load(R"(
[[tolerance_overrides]]
reason = "bf16 sums differ"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
)");
    const auto hit = equal.findTolerance("n", "t", makeCase(0, 0, 0), "gfx942", "linux");
    ASSERT_TRUE(hit.has_value());
    EXPECT_FLOAT_EQ(hit->atol, 0.25F);
    EXPECT_FLOAT_EQ(hit->rtol, 0.125F);
    EXPECT_FALSE(equal.findTolerance("n", "t", makeCase(1, 0, 0), "gfx942", "linux").has_value());

    const mr::EngineConfig notEqual = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { head_dim = "!= d128" }
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(notEqual.findTolerance("n", "t", makeCase(0, 0, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(
        notEqual.findTolerance("n", "t", makeCase(0, 1, 0), "gfx942", "linux").has_value());

    const mr::EngineConfig list = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = ["bf16", "fp32"] }
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(list.findTolerance("n", "t", makeCase(0, 0, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(list.findTolerance("n", "t", makeCase(1, 0, 0), "gfx942", "linux").has_value());
    EXPECT_TRUE(list.findTolerance("n", "t", makeCase(2, 0, 0), "gfx942", "linux").has_value());

    const mr::EngineConfig otherOp = load(R"(
[[tolerance_overrides]]
reason = "r"
op = "other_op"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125

[[tolerance_overrides]]
reason = "r"
op = "unit_op"
when = { dtype = "fp16" }
atol = 0.5
rtol = 0.125
)");
    EXPECT_FALSE(otherOp.findTolerance("n", "t", makeCase(0, 0, 0), "gfx942", "linux").has_value());
    const auto own = otherOp.findTolerance("n", "t", makeCase(1, 0, 0), "gfx942", "linux");
    ASSERT_TRUE(own.has_value());
    EXPECT_FLOAT_EQ(own->atol, 0.5F);
}

TEST(TestModelRunnerEngineConfig, ToleranceRuleScopeAndOrder)
{
    const mr::EngineConfig archs = load(R"(
[[tolerance_overrides]]
reason = "r"
archs = ["gfx94"]
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(archs.findTolerance("n", "t", makeCase(0, 0, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(archs.findTolerance("n", "t", makeCase(0, 0, 0), "gfx1100", "linux").has_value());

    const mr::EngineConfig platforms = load(R"(
[[tolerance_overrides]]
reason = "r"
platforms = ["windows"]
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(
        platforms.findTolerance("n", "t", makeCase(0, 0, 0), "gfx942", "windows").has_value());
    EXPECT_FALSE(
        platforms.findTolerance("n", "t", makeCase(0, 0, 0), "gfx942", "linux").has_value());

    const char* const globEntry = R"(
[[tolerance_overrides]]
filters = ["*Alpha*"]
atol = 0.25
rtol = 0.125
)";
    const char* const whenEntry = R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.5
rtol = 0.125
)";
    const mr::EngineConfig globFirst = load(std::string(globEntry) + whenEntry);
    const auto laterWhen
        = globFirst.findTolerance("Alpha", "t", makeCase(0, 0, 0), "gfx942", "linux");
    ASSERT_TRUE(laterWhen.has_value());
    EXPECT_FLOAT_EQ(laterWhen->atol, 0.5F);
    const mr::EngineConfig whenFirst = load(std::string(whenEntry) + globEntry);
    const auto laterGlob
        = whenFirst.findTolerance("Alpha", "t", makeCase(0, 0, 0), "gfx942", "linux");
    ASSERT_TRUE(laterGlob.has_value());
    EXPECT_FLOAT_EQ(laterGlob->atol, 0.25F);

    const mr::EngineConfig both = load(R"(
[[tolerance_overrides]]
reason = "r"
filters = ["*Alpha*"]
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(both.findTolerance("Alpha", "t", makeCase(0, 0, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(both.findTolerance("Beta", "t", makeCase(0, 0, 0), "gfx942", "linux").has_value());
    EXPECT_FALSE(
        both.findTolerance("Alpha", "t", makeCase(1, 0, 0), "gfx942", "linux").has_value());
}

TEST(TestModelRunnerEngineConfig, ToleranceRuleWithAnUnknownAxisMatchesNothingAndWarns)
{
    std::ostringstream warnings;
    const mr::EngineConfig config = load(R"(
[[tolerance_overrides]]
ticket = "T-CONV"
reason = "a setting of another operation"
when = { conv_mode = "cross_correlation" }
atol = 0.25
rtol = 0.125
)",
                                         warnings);
    EXPECT_FALSE(config.findTolerance("n", "t", makeCase(0, 1, 0), "gfx942", "linux").has_value());
    EXPECT_NE(warnings.str().find("conv_mode"), std::string::npos);
    EXPECT_NE(warnings.str().find("[[tolerance_overrides]] T-CONV"), std::string::npos);
    const std::string warningText = warnings.str();
    EXPECT_EQ(std::count(warningText.begin(), warningText.end(), '\n'), 1);

    const std::string withTicket = loadError(R"(
[[tolerance_overrides]]
ticket = "T-VALUE"
reason = "some reason"
when = { dtype = "int8" }
atol = 0.25
rtol = 0.125
)");
    EXPECT_NE(withTicket.find("T-VALUE"), std::string::npos) << withTicket;
    EXPECT_NE(withTicket.find("int8"), std::string::npos) << withTicket;

    const std::string withReason = loadError(R"(
[[tolerance_overrides]]
reason = "only a reason"
when = { dtype = "int8" }
atol = 0.25
rtol = 0.125
)");
    EXPECT_NE(withReason.find("only a reason"), std::string::npos) << withReason;
}

TEST(TestModelRunnerEngineConfig, ToleranceTensorsLimitAnEntryToItsOutputTensors)
{
    const mr::Case bf16 = makeCase(0, 0, 0);
    const mr::EngineConfig named = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
tensors = ["op::dQ", "*::dK"]
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(named.findTolerance("n", "op::dQ", bf16, "gfx942", "linux").has_value());
    EXPECT_TRUE(named.findTolerance("n", "op::dK", bf16, "gfx942", "linux").has_value());
    EXPECT_FALSE(named.findTolerance("n", "op::dBias", bf16, "gfx942", "linux").has_value());

    const mr::EngineConfig unnamed = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
tensors = ["uid=4"]
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(unnamed.findTolerance("n", "uid=4", bf16, "gfx942", "linux").has_value());
    EXPECT_FALSE(unnamed.findTolerance("n", "uid=15", bf16, "gfx942", "linux").has_value());
    EXPECT_FALSE(unnamed.findTolerance("n", "op::dQ", bf16, "gfx942", "linux").has_value());

    const mr::EngineConfig all = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(all.findTolerance("n", "op::dQ", bf16, "gfx942", "linux").has_value());
    EXPECT_TRUE(all.findTolerance("n", "op::dBias", bf16, "gfx942", "linux").has_value());

    const mr::EngineConfig emptyList = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
tensors = []
atol = 0.25
rtol = 0.125
)");
    EXPECT_TRUE(emptyList.findTolerance("n", "op::dQ", bf16, "gfx942", "linux").has_value());
    EXPECT_TRUE(emptyList.findTolerance("n", "op::dBias", bf16, "gfx942", "linux").has_value());
}

TEST(TestModelRunnerEngineConfig, ToleranceTensorsAreEvaluatedPerTensorLastWins)
{
    const mr::Case bf16 = makeCase(0, 0, 0);
    const mr::EngineConfig sameWhen = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
tensors = ["op::dQ"]
atol = 0.25
rtol = 0.125

[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
tensors = ["op::dBias"]
atol = 0.5
rtol = 0.0625
)");
    const auto forQ = sameWhen.findTolerance("n", "op::dQ", bf16, "gfx942", "linux");
    ASSERT_TRUE(forQ.has_value());
    EXPECT_FLOAT_EQ(forQ->atol, 0.25F);
    const auto forBias = sameWhen.findTolerance("n", "op::dBias", bf16, "gfx942", "linux");
    ASSERT_TRUE(forBias.has_value());
    EXPECT_FLOAT_EQ(forBias->atol, 0.5F);
    EXPECT_FALSE(sameWhen.findTolerance("n", "op::dV", bf16, "gfx942", "linux").has_value());

    const mr::EngineConfig laterNamed = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125

[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
tensors = ["op::dBias"]
atol = 0.5
rtol = 0.0625
)");
    const auto otherTensor = laterNamed.findTolerance("n", "op::dQ", bf16, "gfx942", "linux");
    ASSERT_TRUE(otherTensor.has_value());
    EXPECT_FLOAT_EQ(otherTensor->atol, 0.25F);
    const auto namedTensor = laterNamed.findTolerance("n", "op::dBias", bf16, "gfx942", "linux");
    ASSERT_TRUE(namedTensor.has_value());
    EXPECT_FLOAT_EQ(namedTensor->atol, 0.5F);

    const mr::EngineConfig earlierNamed = load(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
tensors = ["op::dBias"]
atol = 0.5
rtol = 0.0625

[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
)");
    const auto lastAll = earlierNamed.findTolerance("n", "op::dBias", bf16, "gfx942", "linux");
    ASSERT_TRUE(lastAll.has_value());
    EXPECT_FLOAT_EQ(lastAll->atol, 0.25F);
}

TEST(TestModelRunnerEngineConfig, ToleranceOverrideRejectsUnknownKeysAndBadTensors)
{
    const std::string unknown = loadError(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
tensor = ["op::dQ"]
)");
    EXPECT_NE(unknown.find("'tensor'"), std::string::npos) << unknown;

    const std::string notAnArray = loadError(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
tensors = "op::dQ"
)");
    EXPECT_NE(notAnArray.find("'tensors'"), std::string::npos) << notAnArray;

    const std::string emptyGlob = loadError(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.25
rtol = 0.125
tensors = [""]
)");
    EXPECT_NE(emptyGlob.find("'tensors'"), std::string::npos) << emptyGlob;
}
