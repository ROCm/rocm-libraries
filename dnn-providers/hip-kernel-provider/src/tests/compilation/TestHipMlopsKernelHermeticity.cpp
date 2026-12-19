// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "kernel_includes.hpp"
#include "kernel_sources.hpp"

/**
 * @file TestHipMlopsKernelHermeticity.cpp
 * @brief The embedded HIP MLOps kernels see nothing but embedded text and the hipRTC builtins.
 *
 * KernelCompileOptions passes -nostdinc -nostdinc++, so a kernel that includes a standard
 * header, or names std::, fails to compile on the GPU at plan-build time. These checks catch
 * that on the CPU, from the same embedded table the plugin compiles from.
 */
namespace
{

/// The embedded headers that give kernels their fixed-width types and type traits.
constexpr std::array<const char*, 2> TYPE_HEADERS = {"FixedWidthTypes.hpp", "TypeTraits.hpp"};

struct EmbeddedText
{
    std::string name;
    std::string_view text;
};

struct IncludeDirective
{
    std::string target;
    bool angled;
    /// hipRTC never reads it: it is inside an `#ifndef __HIPCC_RTC__` (or equivalent) branch,
    /// or inside `#if __has_include(<target>)`, which -nostdinc keeps false for a standard
    /// header.
    bool hiddenFromHiprtc;
};

/// How an open preprocessor conditional's current branch relates to hipRTC.
enum class RtcBranch
{
    NEUTRAL,
    HIDDEN_FROM_RTC,
    RTC_ONLY,
};

std::string_view trimmed(std::string_view text)
{
    const auto first = text.find_first_not_of(" \t\r");
    if(first == std::string_view::npos)
    {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

bool startsWith(std::string_view text, std::string_view prefix)
{
    return text.substr(0, prefix.size()) == prefix;
}

std::string withoutWhitespace(std::string_view text)
{
    std::string result;
    std::copy_if(text.begin(), text.end(), std::back_inserter(result), [](char c) {
        return c != ' ' && c != '\t' && c != '\r';
    });
    return result;
}

RtcBranch branchForIfCondition(std::string_view condition)
{
    const auto compact = withoutWhitespace(condition);
    if(compact == "!defined(__HIPCC_RTC__)" || compact == "!defined__HIPCC_RTC__")
    {
        return RtcBranch::HIDDEN_FROM_RTC;
    }
    if(compact == "defined(__HIPCC_RTC__)" || compact == "defined__HIPCC_RTC__")
    {
        return RtcBranch::RTC_ONLY;
    }
    return RtcBranch::NEUTRAL;
}

/// The header named by `__has_include(<header>)` when that is the whole of @p condition, else
/// empty.
std::string hasIncludeTarget(std::string_view condition)
{
    const auto compact = withoutWhitespace(condition);
    const std::string_view prefix = "__has_include(<";
    const std::string_view suffix = ">)";
    if(compact.size() <= prefix.size() + suffix.size() || !startsWith(compact, prefix)
       || compact.substr(compact.size() - suffix.size()) != suffix)
    {
        return {};
    }
    return compact.substr(prefix.size(), compact.size() - prefix.size() - suffix.size());
}

/// Every `#include` in @p text, in order, with whether hipRTC would read it.
///
/// Tracks the conditionals that test `__HIPCC_RTC__` and those of the form
/// `__has_include(<header>)`; any other conditional is taken as visible to hipRTC, which errs
/// towards reporting an include.
std::vector<IncludeDirective> includeDirectives(std::string_view text)
{
    std::vector<IncludeDirective> directives;
    std::vector<RtcBranch> openBranches;
    // For each open conditional, the header its branch is guarded on by __has_include, if any.
    std::vector<std::string> availabilityGuards;

    size_t lineStart = 0;
    while(lineStart < text.size())
    {
        auto lineEnd = text.find('\n', lineStart);
        if(lineEnd == std::string_view::npos)
        {
            lineEnd = text.size();
        }
        const auto line = trimmed(text.substr(lineStart, lineEnd - lineStart));
        lineStart = lineEnd + 1;

        if(line.empty() || line.front() != '#')
        {
            continue;
        }
        const auto directive = trimmed(line.substr(1));

        if(startsWith(directive, "ifndef"))
        {
            openBranches.push_back(trimmed(directive.substr(6)) == "__HIPCC_RTC__"
                                       ? RtcBranch::HIDDEN_FROM_RTC
                                       : RtcBranch::NEUTRAL);
            availabilityGuards.emplace_back();
        }
        else if(startsWith(directive, "ifdef"))
        {
            openBranches.push_back(trimmed(directive.substr(5)) == "__HIPCC_RTC__"
                                       ? RtcBranch::RTC_ONLY
                                       : RtcBranch::NEUTRAL);
            availabilityGuards.emplace_back();
        }
        else if(startsWith(directive, "if"))
        {
            openBranches.push_back(branchForIfCondition(directive.substr(2)));
            availabilityGuards.push_back(hasIncludeTarget(directive.substr(2)));
        }
        else if(startsWith(directive, "elif"))
        {
            if(!openBranches.empty())
            {
                openBranches.back() = RtcBranch::NEUTRAL;
                availabilityGuards.back().clear();
            }
        }
        else if(startsWith(directive, "else"))
        {
            if(!openBranches.empty())
            {
                auto& branch = openBranches.back();
                if(branch == RtcBranch::HIDDEN_FROM_RTC)
                {
                    branch = RtcBranch::RTC_ONLY;
                }
                else if(branch == RtcBranch::RTC_ONLY)
                {
                    branch = RtcBranch::HIDDEN_FROM_RTC;
                }
                availabilityGuards.back().clear();
            }
        }
        else if(startsWith(directive, "endif"))
        {
            if(!openBranches.empty())
            {
                openBranches.pop_back();
                availabilityGuards.pop_back();
            }
        }
        else if(startsWith(directive, "include"))
        {
            const auto operand = trimmed(directive.substr(7));
            if(operand.empty() || (operand.front() != '<' && operand.front() != '"'))
            {
                continue;
            }
            const bool angled = operand.front() == '<';
            const auto close = operand.find(angled ? '>' : '"', 1);
            const std::string target(operand.substr(1, close - 1));
            const bool hidden
                = std::find(openBranches.begin(), openBranches.end(), RtcBranch::HIDDEN_FROM_RTC)
                      != openBranches.end()
                  || (angled
                      && std::find(availabilityGuards.begin(), availabilityGuards.end(), target)
                             != availabilityGuards.end());
            directives.push_back(IncludeDirective{target, angled, hidden});
        }
    }
    return directives;
}

std::vector<EmbeddedText> embeddedHipMlopsTexts()
{
    std::vector<std::string_view> sourceTexts;
    std::vector<const char*> sourceNames;
    hip_plugin::getKernelSrcList(sourceTexts, sourceNames);

    std::vector<std::string_view> includeTexts;
    std::vector<const char*> includeNames;
    hip_plugin::getKernelIncList(includeTexts, includeNames);

    std::vector<EmbeddedText> texts;
    texts.reserve(sourceNames.size() + includeNames.size());
    for(size_t i = 0; i < sourceNames.size(); ++i)
    {
        texts.push_back(EmbeddedText{sourceNames[i], sourceTexts[i]});
    }
    for(size_t i = 0; i < includeNames.size(); ++i)
    {
        texts.push_back(EmbeddedText{includeNames[i], includeTexts[i]});
    }
    return texts;
}

std::set<std::string> embeddedHeaderNames()
{
    std::vector<std::string_view> includeTexts;
    std::vector<const char*> includeNames;
    hip_plugin::getKernelIncList(includeTexts, includeNames);
    return {includeNames.begin(), includeNames.end()};
}

} // namespace

namespace hip_kernel_provider::tests
{

TEST(TestHipMlopsKernelHermeticity, IncludeScanSeesWhichIncludesHiprtcNeverReads)
{
    const std::string_view text = "#include \"Local.hpp\"\n"
                                  "#ifndef __HIPCC_RTC__\n"
                                  "#include <hip/hip_fp16.h>\n"
                                  "#else\n"
                                  "#include <rtc_branch.h>\n"
                                  "#endif\n"
                                  "  #  if !defined( __HIPCC_RTC__ )\n"
                                  "#include <hip/hip_runtime.h>\n"
                                  "#endif\n"
                                  "#if SOMETHING_ELSE\n"
                                  "#include <cstdint>\n"
                                  "#endif\n"
                                  "#include <type_traits>\n"
                                  "#if defined(__has_include)\n"
                                  "#if __has_include( <cstdint> )\n"
                                  "#include <cstdint>\n"
                                  "#include <cstddef>\n"
                                  "#else\n"
                                  "#include <stdint.h>\n"
                                  "#endif\n"
                                  "#endif\n";

    const auto directives = includeDirectives(text);

    ASSERT_EQ(directives.size(), 9u);
    EXPECT_EQ(directives[0].target, "Local.hpp");
    EXPECT_FALSE(directives[0].angled);
    EXPECT_FALSE(directives[0].hiddenFromHiprtc);

    EXPECT_EQ(directives[1].target, "hip/hip_fp16.h");
    EXPECT_TRUE(directives[1].angled);
    EXPECT_TRUE(directives[1].hiddenFromHiprtc);

    EXPECT_EQ(directives[2].target, "rtc_branch.h");
    EXPECT_FALSE(directives[2].hiddenFromHiprtc);

    EXPECT_EQ(directives[3].target, "hip/hip_runtime.h");
    EXPECT_TRUE(directives[3].hiddenFromHiprtc);

    EXPECT_EQ(directives[4].target, "cstdint");
    EXPECT_FALSE(directives[4].hiddenFromHiprtc);

    EXPECT_EQ(directives[5].target, "type_traits");
    EXPECT_FALSE(directives[5].hiddenFromHiprtc);

    // An include guarded by its own availability is never read under -nostdinc; a different
    // header in that branch, or one in its #else, is.
    EXPECT_EQ(directives[6].target, "cstdint");
    EXPECT_TRUE(directives[6].hiddenFromHiprtc);
    EXPECT_EQ(directives[7].target, "cstddef");
    EXPECT_FALSE(directives[7].hiddenFromHiprtc);
    EXPECT_EQ(directives[8].target, "stdint.h");
    EXPECT_FALSE(directives[8].hiddenFromHiprtc);
}

TEST(TestHipMlopsKernelHermeticity, EmbeddedSourceListCoversRegisteredKernelsIncludingPrelu)
{
    std::vector<std::string_view> sourceTexts;
    std::vector<const char*> sourceNames;
    hip_plugin::getKernelSrcList(sourceTexts, sourceNames);

    ASSERT_FALSE(sourceNames.empty());
    ASSERT_EQ(sourceTexts.size(), sourceNames.size());
    EXPECT_NE(std::find_if(
                  sourceNames.begin(),
                  sourceNames.end(),
                  [](const char* name) { return std::string_view(name) == "kernels/Prelu.cpp"; }),
              sourceNames.end());
}

TEST(TestHipMlopsKernelHermeticity, TypeHeadersAreEmbeddedAndIncludeNothingHiprtcReads)
{
    const auto names = embeddedHeaderNames();
    for(const char* header : TYPE_HEADERS)
    {
        ASSERT_EQ(names.count(header), 1u) << header;
        for(const auto& directive : includeDirectives(hip_plugin::getKernelInc(header)))
        {
            EXPECT_TRUE(directive.hiddenFromHiprtc) << header << " includes " << directive.target;
        }
    }
}

TEST(TestHipMlopsKernelHermeticity, NoKernelOrHeaderIncludesAStandardHeaderVisibleToHiprtc)
{
    for(const auto& [name, text] : embeddedHipMlopsTexts())
    {
        for(const auto& directive : includeDirectives(text))
        {
            if(!directive.angled)
            {
                continue;
            }
            EXPECT_TRUE(directive.hiddenFromHiprtc)
                << name << " includes <" << directive.target
                << ">; under -nostdinc only an embedded header, a HIP header behind "
                   "#ifndef __HIPCC_RTC__, or a header behind __has_include of itself may be "
                   "included";
        }
    }
}

TEST(TestHipMlopsKernelHermeticity, EveryQuotedIncludeResolvesToAnEmbeddedHeader)
{
    const auto headers = embeddedHeaderNames();
    for(const auto& [name, text] : embeddedHipMlopsTexts())
    {
        for(const auto& directive : includeDirectives(text))
        {
            if(directive.angled)
            {
                continue;
            }
            EXPECT_EQ(headers.count(directive.target), 1u)
                << name << " includes \"" << directive.target
                << "\", which is not in the embedded include table";
        }
    }
}

TEST(TestHipMlopsKernelHermeticity, NoKernelOrHeaderNamesTheStdNamespace)
{
    for(const auto& [name, text] : embeddedHipMlopsTexts())
    {
        size_t lineStart = 0;
        size_t lineNumber = 1;
        while(lineStart < text.size())
        {
            auto lineEnd = text.find('\n', lineStart);
            if(lineEnd == std::string_view::npos)
            {
                lineEnd = text.size();
            }
            auto line = text.substr(lineStart, lineEnd - lineStart);
            line = line.substr(0, line.find("//"));
            EXPECT_EQ(line.find("std::"), std::string_view::npos)
                << name << ":" << lineNumber << " names std::, which -nostdinc++ leaves "
                << "undeclared; use hip_kernel_provider::traits (TypeTraits.hpp)";
            lineStart = lineEnd + 1;
            ++lineNumber;
        }
    }
}

} // namespace hip_kernel_provider::tests

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
