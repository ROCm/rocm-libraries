// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/BatchnormAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/BatchnormAotOrder.hpp"

/// @file BatchnormAotTestCatalog.hpp
/// The golden vectors of the batchnorm AOT engines (Gfx950Batchnorm{Infer,FwdTrain,Bwd}
/// TestVectors.hpp, written by IngestorGenerator's make_bn_aot_test_vectors.py) as the geometry
/// reads them: each catalog instance decoded from its KMD fields, the pack's labels, the
/// problems. Shared by the three engines' tests; host-only.
namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot_test
{

namespace bn = batchnorm_aot;

/// A catalog instance's "name=value;..." KMD fields, read like a kernel's metadata.
struct TextFields
{
    std::map<std::string, std::string, std::less<>> values;
    std::vector<std::string> stringFields;

    const std::string* stringField(std::string_view name) const
    {
        const auto it = values.find(name);
        return it == values.end() ? nullptr : &it->second;
    }

    std::optional<int64_t> intField(std::string_view name) const
    {
        const auto* text = stringField(name);
        if(text == nullptr || text->empty())
        {
            return std::nullopt;
        }
        size_t used = 0;
        const auto value = std::stoll(*text, &used);
        return used == text->size() ? std::optional<int64_t>(value) : std::nullopt;
    }
};

inline TextFields parseFields(std::string_view text)
{
    TextFields fields;
    while(!text.empty())
    {
        const auto end = text.find(';');
        const auto item = text.substr(0, end);
        const auto equals = item.find('=');
        fields.values.emplace(std::string(item.substr(0, equals)),
                              std::string(item.substr(equals + 1)));
        text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
    }
    return fields;
}

/// One catalog instance of one dtype, in catalog order.
struct Entry
{
    std::string label;
    TextFields fields;
    std::optional<bn::Instance> instance;
};

/// The catalog instances of @p dtype, in catalog order (@p instances is the vectors'
/// catalogInstances()).
template <typename CatalogInstances>
std::vector<Entry> catalog(const CatalogInstances& instances, std::string_view dtype)
{
    std::vector<Entry> out;
    for(const auto& entry : instances)
    {
        if(dtype != entry.dtype)
        {
            continue;
        }
        const auto fields = parseFields(entry.fields);
        out.push_back({entry.label, fields, bn::parseInstance(fields)});
    }
    return out;
}

/// The pack's labels: every instance of @p entries by its fields (helpers too). An instance
/// the pack does not hold has none, as in the native pack.
inline bn::LabelOf labelsOf(const std::vector<Entry>& entries)
{
    const auto labels = std::make_shared<std::map<bn::Instance, std::string>>();
    for(const auto& entry : entries)
    {
        if(entry.instance)
        {
            labels->emplace(*entry.instance, entry.label);
        }
    }
    return [labels](const bn::Instance& instance) -> std::optional<std::string> {
        const auto it = labels->find(instance);
        return it == labels->end() ? std::nullopt : std::optional<std::string>(it->second);
    };
}

/// Every read-once kernel at the vectors' fixed co-resident capacity.
inline bn::CapacityOf fixedCapacity(int64_t capacity)
{
    return [capacity](const bn::Instance&, const std::string&) -> std::optional<int64_t> {
        return capacity;
    };
}

/// The problem a ProblemValues row codes (op, layout, n, c, h, w, dtype, out_dtype, stat_form,
/// running, saved).
inline bn::Problem toProblem(const std::array<int64_t, 11>& values)
{
    bn::Problem problem;
    problem.op = static_cast<bn::Op>(values[0]);
    problem.layout = static_cast<bn::Layout>(values[1]);
    problem.n = values[2];
    problem.c = values[3];
    problem.h = values[4];
    problem.w = values[5];
    problem.dtype = static_cast<bn::Dtype>(values[6]);
    problem.outDtype = static_cast<bn::OutDtype>(values[7]);
    problem.statForm = static_cast<bn::StatForm>(values[8]);
    problem.running = values[9] != 0;
    problem.saved = values[10] != 0;
    return problem;
}

inline std::string describe(const bn::Problem& p)
{
    return std::string("op=") + std::to_string(static_cast<int>(p.op))
           + " layout=" + std::to_string(static_cast<int>(p.layout)) + " n=" + std::to_string(p.n)
           + " c=" + std::to_string(p.c) + " h=" + std::to_string(p.h) + " w=" + std::to_string(p.w)
           + " dtype=" + std::string(bn::nameOf(bn::DTYPE_NAMES, p.dtype))
           + " out=" + std::string(bn::nameOf(bn::OUT_NAMES, p.outDtype))
           + " stat=" + std::to_string(static_cast<int>(p.statForm))
           + " running=" + std::to_string(static_cast<int>(p.running))
           + " saved=" + std::to_string(static_cast<int>(p.saved));
}

/// The plans' fold the vectors' ServedRow.digest holds: FNV-1a 64 over each served plan's
/// digest, as 8 little-endian bytes, in catalog order.
inline uint64_t foldDigests(const std::vector<uint64_t>& digests)
{
    uint64_t hash = bn::FNV_OFFSET;
    for(const auto digest : digests)
    {
        hash = bn::foldWord(hash, digest);
    }
    return hash;
}

/// The engine's score of every entry of @p entries on @p problem (nullopt when it does not
/// serve): priority 0 plus the static order model plus the tie-break by the catalog order (one
/// minus the place of the label among the sorted labels of the pack's primaries over their count
/// plus one), as the native score computes it.
inline std::vector<std::optional<double>> orderScores(const std::vector<Entry>& entries,
                                                      bn::Op op,
                                                      const bn::Problem& problem,
                                                      const bn::LabelOf& labels,
                                                      const bn::CapacityOf& capacity)
{
    std::vector<std::string> primaries;
    for(const auto& entry : entries)
    {
        if(entry.instance && entry.instance->helper == 0)
        {
            primaries.push_back(entry.label);
        }
    }
    std::sort(primaries.begin(), primaries.end());
    std::vector<std::optional<double>> out;
    for(const auto& entry : entries)
    {
        const auto result
            = bn::instancePlan(*entry.instance, op, problem, bn::GFX950, labels, capacity);
        if(!result.plan)
        {
            out.emplace_back(std::nullopt);
            continue;
        }
        const auto place = static_cast<double>(
            std::lower_bound(primaries.begin(), primaries.end(), entry.label) - primaries.begin());
        const double order = 1.0 - place / static_cast<double>(primaries.size() + 1);
        const double model
            = bn::orderScore(op, bn::orderFeatures(*entry.instance, problem, *result.plan));
        out.emplace_back(0.0 + model + bn::ORDER_TIE_WEIGHT * order);
    }
    return out;
}

/// The IEEE-754 bit pattern of @p value (the vectors' scoreDigest folds these).
inline uint64_t doubleBits(double value)
{
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

/// The labels of a HelperRow, split at ';'.
inline std::vector<std::string> splitLabels(std::string_view text)
{
    std::vector<std::string> out;
    while(!text.empty())
    {
        const auto end = text.find(';');
        out.emplace_back(text.substr(0, end));
        text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
    }
    return out;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot_test
