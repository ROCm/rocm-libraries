// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "TestDescriptorRoot.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaAdditiveBias.hpp"

/**
 * @file AdditiveBiasCases.hpp
 * @brief The one additive-bias (attn_mask) layout case list every copy of the rule runs.
 *
 * `src/tests/fixtures/additive_bias_layout_cases.json` is shared with the rocKE host checks
 * (rocke/library/tests/dispatch/attention/test_additive_bias_layout_cases.py): the same bias
 * must be accepted or refused, with the same strides, by every caller. A case names the
 * bias's dims and strides and, for each addressing, what the launch gets. The file is
 * staged beside the test binary like the other fixtures; a missing or empty one throws, so
 * the cases fail instead of running nothing.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::testing::additive_bias_cases
{

namespace sdpa_graph = hip_kernel_provider::kernel_ingestor_engine::sdpa_graph;

/// How a kernel bounds the largest bias element index it reaches.
enum class Addressing
{
    ELEMENTS, ///< 32-bit element offsets (the dense packs).
    BYTES4, ///< 32-bit byte offsets of 4-byte elements (the gfx1151 packs, FP32 bias).
    BYTES2, ///< 32-bit byte offsets of 2-byte elements (the gfx1151 packs, Q-dtype bias).
};

inline constexpr std::array<Addressing, 3> ALL_ADDRESSINGS{
    Addressing::ELEMENTS, Addressing::BYTES4, Addressing::BYTES2};

inline const char* addressingName(Addressing addressing)
{
    if(addressing == Addressing::BYTES4)
    {
        return "bytes4";
    }
    return addressing == Addressing::BYTES2 ? "bytes2" : "elements";
}

/// The inclusive limit on the largest element index under @p addressing.
inline int64_t maxIndexFor(Addressing addressing)
{
    if(addressing == Addressing::BYTES4)
    {
        return sdpa_graph::maxBiasIndexForByteOffsets(4);
    }
    if(addressing == Addressing::BYTES2)
    {
        return sdpa_graph::maxBiasIndexForByteOffsets(2);
    }
    return sdpa_graph::MAX_BIAS_INDEX;
}

/// What a bias is: readable, malformed (any refusal but the size one), or past the limit.
enum class Kind
{
    ACCEPT,
    LAYOUT,
    LIMIT,
};

inline Kind kindOf(sdpa_graph::AdditiveBiasRefusal refusal)
{
    if(refusal == sdpa_graph::AdditiveBiasRefusal::NONE)
    {
        return Kind::ACCEPT;
    }
    return refusal == sdpa_graph::AdditiveBiasRefusal::SIZE_LIMIT ? Kind::LIMIT : Kind::LAYOUT;
}

/// What one addressing does with a case's bias.
struct Outcome
{
    Kind kind = Kind::ACCEPT;
    /// The strides the launch gets, when accepted.
    std::array<int64_t, 3> strides{0, 0, 0};

    bool accepted() const
    {
        return kind == Kind::ACCEPT;
    }

    /// The logged decline cause of a refused bias; a layout the kernel cannot read is
    /// "attn_mask", one past the limit "size_limit".
    const char* cause() const
    {
        return kind == Kind::LIMIT ? "size_limit" : "attn_mask";
    }
};

struct Case
{
    std::string name;
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    std::array<Outcome, 3> outcomes; ///< By Addressing.

    const Outcome& at(Addressing addressing) const
    {
        return outcomes[static_cast<size_t>(addressing)];
    }
};

/// A mask of an element type the dense kernels cannot read (they read FP32), over a layout
/// that is readable or past the limit. The data type is checked first, so the outcome is
/// always a refusal of the mask itself ("attn_mask"), never a size limit.
struct DenseDtypeCase
{
    std::string name;
    std::string dtype; ///< "fp16" or "bf16".
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    Outcome expected;
};

struct Table
{
    sdpa_graph::AdditiveBiasExtents problem;
    std::vector<Case> cases;
    std::vector<DenseDtypeCase> denseDtypeCases;
};

namespace detail
{

inline Outcome parseOutcome(const nlohmann::json& expect)
{
    Outcome outcome;
    if(expect.is_string())
    {
        const auto word = expect.get<std::string>();
        if(word == "layout")
        {
            outcome.kind = Kind::LAYOUT;
        }
        else if(word == "limit")
        {
            outcome.kind = Kind::LIMIT;
        }
        else
        {
            throw std::runtime_error("additive bias cases: unknown outcome '" + word + "'");
        }
    }
    else
    {
        const auto strides = expect.get<std::vector<int64_t>>();
        if(strides.size() != outcome.strides.size())
        {
            throw std::runtime_error("additive bias cases: an outcome needs three strides");
        }
        std::copy(strides.begin(), strides.end(), outcome.strides.begin());
    }
    return outcome;
}

inline Table load(const std::filesystem::path& path)
{
    std::ifstream in(path);
    if(!in)
    {
        throw std::runtime_error("cannot open the additive bias cases '" + path.string() + "'");
    }
    const auto document = nlohmann::json::parse(in);
    const auto& problem = document.at("problem");
    Table table;
    table.problem = {problem.at("batch").get<int64_t>(),
                     problem.at("num_query_heads").get<int64_t>(),
                     problem.at("seqlen_q").get<int64_t>(),
                     problem.at("seqlen_kv").get<int64_t>()};
    for(const auto& entry : document.at("cases"))
    {
        Case testCase;
        testCase.name = entry.at("name").get<std::string>();
        testCase.dims = entry.at("dims").get<std::vector<int64_t>>();
        testCase.strides = entry.at("strides").get<std::vector<int64_t>>();
        const auto& expect = entry.at("expect");
        for(const auto addressing : ALL_ADDRESSINGS)
        {
            testCase.outcomes[static_cast<size_t>(addressing)]
                = parseOutcome(expect.is_object() ? expect.at(addressingName(addressing)) : expect);
        }
        table.cases.push_back(std::move(testCase));
    }
    for(const auto& entry : document.at("dense_dtype_cases"))
    {
        DenseDtypeCase testCase;
        testCase.name = entry.at("name").get<std::string>();
        testCase.dtype = entry.at("dtype").get<std::string>();
        testCase.dims = entry.at("dims").get<std::vector<int64_t>>();
        testCase.strides = entry.at("strides").get<std::vector<int64_t>>();
        testCase.expected = parseOutcome(entry.at("expect"));
        table.denseDtypeCases.push_back(std::move(testCase));
    }
    return table;
}

} // namespace detail

/// The case list, loaded once. Throws when the staged file is missing or holds no cases.
inline const Table& table()
{
    static const Table s_cases = [] {
#ifdef HIPKERNELPROVIDER_ADDITIVE_BIAS_CASES_RELDIR
        const auto path = hip_kernel_provider::testing::descriptorSetRoot(
                              HIPKERNELPROVIDER_ADDITIVE_BIAS_CASES_RELDIR)
                          / "additive_bias_layout_cases.json";
#else
        const std::filesystem::path path;
#endif
        auto loaded = detail::load(path);
        if(loaded.cases.empty() || loaded.denseDtypeCases.empty())
        {
            throw std::runtime_error("the additive bias case list '" + path.string()
                                     + "' holds no cases");
        }
        return loaded;
    }();
    return s_cases;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing::additive_bias_cases

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
