// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx1250ConvWgradAotTestVectors.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx950ConvWgradAotTestVectors.hpp"

/// @file ConvWgradTestCatalog.hpp
/// The generated catalogs of Gfx950ConvWgradAotTestVectors.hpp and
/// Gfx1250ConvWgradAotTestVectors.hpp, decoded for the wgrad AOT engine tests: each
/// instance's KMD metadata as name -> int or string (KMD defaults applied), read through
/// conv_wgrad_aot::parseAotInstance as the native pack of its engine (Target) reads a
/// descriptor. The free functions in wgrad_test_catalog are gfx950's; the gfx1250 ones are
/// in wgrad_test_catalog::gfx1250.
namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_test_catalog
{

namespace wgrad = conv_wgrad_aot;
namespace vectors = gfx950_wgrad_test_vectors;

using FieldValue = std::variant<int64_t, std::string>;
using Fields = std::map<std::string, FieldValue>;

/// "name=value;..." into fields, ints except @p stringFields.
template <typename StringFields>
Fields parseFields(std::string_view text, const StringFields& stringFields)
{
    Fields fields;
    size_t position = 0;
    while(position < text.size())
    {
        auto end = text.find(';', position);
        if(end == std::string_view::npos)
        {
            end = text.size();
        }
        const auto item = text.substr(position, end - position);
        const auto equals = item.find('=');
        const auto name = std::string(item.substr(0, equals));
        const auto value = std::string(item.substr(equals + 1));
        const bool isString
            = std::find(stringFields.begin(), stringFields.end(), name) != stringFields.end();
        fields[name] = isString ? FieldValue(value) : FieldValue(std::stoll(value));
        position = end + 1;
    }
    return fields;
}

/// Fields as parseAotInstance reads metadata.
struct FieldsMetadata
{
    const Fields& fields;

    std::optional<int64_t> intField(std::string_view name) const
    {
        const auto it = fields.find(std::string(name));
        const auto* value = it == fields.end() ? nullptr : std::get_if<int64_t>(&it->second);
        return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
    }

    const std::string* stringField(std::string_view name) const
    {
        const auto it = fields.find(std::string(name));
        return it == fields.end() ? nullptr : std::get_if<std::string>(&it->second);
    }
};

/// One decoded catalog instance.
struct Entry
{
    std::string dtype;
    Fields fields;
    std::optional<wgrad::AotInstance> instance;

    int64_t integer(const std::string& name) const
    {
        return std::get<int64_t>(fields.at(name));
    }

    const std::string& text(const std::string& name) const
    {
        return std::get<std::string>(fields.at(name));
    }

    bool isHelper() const
    {
        return integer("kernel_family") == 2;
    }
};

/// One engine's generated vectors: its catalog, KMD string fields and defaults, and the
/// Target its native pack parses the catalog with.
struct Gfx950Vectors
{
    static const auto& catalogInstances()
    {
        return gfx950_wgrad_test_vectors::catalogInstances();
    }
    static constexpr const auto& STRING_FIELDS = gfx950_wgrad_test_vectors::STRING_FIELDS;
    static constexpr const char* DEFAULT_FIELDS = gfx950_wgrad_test_vectors::DEFAULT_FIELDS;
    static constexpr const wgrad::Target& TARGET = wgrad::GFX950;
};

struct Gfx1250Vectors
{
    static const auto& catalogInstances()
    {
        return gfx1250_wgrad_test_vectors::catalogInstances();
    }
    static constexpr const auto& STRING_FIELDS = gfx1250_wgrad_test_vectors::STRING_FIELDS;
    static constexpr const char* DEFAULT_FIELDS = gfx1250_wgrad_test_vectors::DEFAULT_FIELDS;
    static constexpr const wgrad::Target& TARGET = wgrad::GFX1250;
};

template <typename Vectors>
std::map<std::string, std::vector<Entry>> decodeCatalogOf()
{
    std::map<std::string, std::vector<Entry>> byDtype;
    for(const auto& instance : Vectors::catalogInstances())
    {
        auto fields = parseFields(Vectors::DEFAULT_FIELDS, Vectors::STRING_FIELDS);
        for(auto& [name, value] : parseFields(instance.fields, Vectors::STRING_FIELDS))
        {
            fields[name] = std::move(value);
        }
        Entry entry{instance.dtype, std::move(fields), std::nullopt};
        entry.instance = wgrad::parseAotInstance(FieldsMetadata{entry.fields}, Vectors::TARGET);
        byDtype[instance.dtype].push_back(std::move(entry));
    }
    return byDtype;
}

/// The catalog instances of @p dtype, in the generated (and served-matrix) order.
template <typename Vectors>
const std::vector<Entry>& catalogOf(const std::string& dtype)
{
    static const auto s_catalog = decodeCatalogOf<Vectors>();
    return s_catalog.at(dtype);
}

template <typename Vectors>
const Entry& firstEntryOf(const std::string& dtype, const std::function<bool(const Entry&)>& pick)
{
    const auto& entries = catalogOf<Vectors>(dtype);
    const auto it = std::find_if(entries.begin(), entries.end(), pick);
    if(it == entries.end())
    {
        throw std::runtime_error("no catalog instance matches");
    }
    return *it;
}

inline std::map<std::string, std::vector<Entry>> decodeCatalog()
{
    return decodeCatalogOf<Gfx950Vectors>();
}

/// gfx950's catalog instances of @p dtype, in the generated (and served-matrix) order.
inline const std::vector<Entry>& catalog(const std::string& dtype)
{
    return catalogOf<Gfx950Vectors>(dtype);
}

inline const Entry& firstEntry(const std::string& dtype,
                               const std::function<bool(const Entry&)>& pick)
{
    return firstEntryOf<Gfx950Vectors>(dtype, pick);
}

/// gfx1250's catalog (Gfx1250ConvWgradAotTestVectors.hpp).
namespace gfx1250
{
inline const std::vector<Entry>& catalog(const std::string& dtype)
{
    return catalogOf<Gfx1250Vectors>(dtype);
}

inline const Entry& firstEntry(const std::string& dtype,
                               const std::function<bool(const Entry&)>& pick)
{
    return firstEntryOf<Gfx1250Vectors>(dtype, pick);
}
} // namespace gfx1250

/// Hand-built single-stage split-K (packed 16-bit atomic) instances of @p dtype. The gfx950
/// catalog ships none (they run as two-stage instances), but parseAotInstance, the plan and
/// the dispatch still serve one a descriptor states, so the tests that pin how they treat
/// one build it here: every shipped single-stage unsplit implicit-GEMM instance whose
/// cshuffle epilogue states an even store width (as the packed atomic needs), restated at
/// split_k 2 with the atomic_16bit_split_k its parser requires.
inline const std::vector<Entry>& singleStageSplitKEntries(const std::string& dtype)
{
    static const auto s_entries = [] {
        std::map<std::string, std::vector<Entry>> byDtype;
        for(const auto* each : {"fp16", "bf16"})
        {
            auto& entries = byDtype[each];
            for(const auto& entry : catalog(each))
            {
                if(entry.integer("kernel_family") != 0 || entry.integer("two_stage") != 0
                   || entry.integer("split_k") != 1 || entry.text("epilogue") != "cshuffle"
                   || entry.integer("group_merge") != 1 || entry.integer("vector_size_c") <= 0
                   || entry.integer("vector_size_c") % 2 != 0)
                {
                    continue;
                }
                auto fields = entry.fields;
                fields["split_k"] = int64_t{2};
                fields["atomic_16bit_split_k"] = int64_t{1};
                fields["instance_id"] = entry.text("instance_id") + "_single_stage_split_k2";
                Entry single{entry.dtype, std::move(fields), std::nullopt};
                single.instance = wgrad::parseAotInstance(FieldsMetadata{single.fields});
                entries.push_back(std::move(single));
            }
        }
        return byDtype;
    }();
    const auto& entries = s_entries.at(dtype);
    if(entries.empty())
    {
        throw std::runtime_error("no catalog instance to build a single-stage split-K one from");
    }
    return entries;
}

/// The first of singleStageSplitKEntries(@p dtype).
inline const Entry& singleStageSplitKEntry(const std::string& dtype)
{
    return singleStageSplitKEntries(dtype).front();
}

inline wgrad::Problem toProblem(const vectors::ProblemValues& v)
{
    return wgrad::Problem{
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13]};
}

/// A problem as a test failure prints it.
inline std::string describe(const wgrad::Problem& p)
{
    return "{N" + std::to_string(p.n) + " C" + std::to_string(p.c) + " K" + std::to_string(p.k)
           + " " + std::to_string(p.hi) + "x" + std::to_string(p.wi) + " f" + std::to_string(p.y)
           + "x" + std::to_string(p.x) + " s" + std::to_string(p.strideH) + "x"
           + std::to_string(p.strideW) + " p" + std::to_string(p.padH) + "x"
           + std::to_string(p.padW) + " g" + std::to_string(p.groups) + "}";
}

/// The FNV-1a fold of a served-matrix row's plan digests, as
/// make_conv_wgrad_aot_test_vectors.py writes it.
inline constexpr uint64_t FNV_OFFSET = 0xCBF29CE484222325ULL;

inline void foldPlanDigest(uint64_t& folded, uint64_t digest)
{
    for(int byte = 0; byte < 8; ++byte)
    {
        folded ^= (digest >> (8 * byte)) & 0xFFU;
        folded *= 0x100000001B3ULL;
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_test_catalog
