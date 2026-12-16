// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model-runner/OpHooks.hpp"
#include "model-runner/SplitMix64.hpp"
#include "model-runner/ops/Ops.hpp"

namespace hipdnn_integration_tests::model_runner::ops
{
namespace
{

// The value id of the axis, or an empty string when the case does not hold it. A missing axis
// reads as an empty string. In the SDPA forward model a missing axis throws, because that model
// has every axis that the hooks read.
std::string valueOf(const Model& model, const Case& c, const std::string& axisId)
{
    const int a = model.axisIndex(axisId);
    if(a < 0)
    {
        if(model.operation == "SdpaFwd")
        {
            throw std::runtime_error("SdpaFwd hooks: the model has no axis " + axisId);
        }
        return {};
    }
    const int v = c[static_cast<std::size_t>(a)];
    return v == INACTIVE
               ? std::string()
               : model.axes[static_cast<std::size_t>(a)].values[static_cast<std::size_t>(v)].id;
}

std::string floatText(double value)
{
    std::ostringstream out;
    out << std::setprecision(9) << value;
    return out.str();
}

std::vector<std::int64_t> lengths(const std::string& kind, std::int64_t s, std::int64_t b)
{
    std::vector<std::int64_t> out(static_cast<std::size_t>(b), s);
    for(std::int64_t i = 0; i < b; ++i)
    {
        auto& len = out[static_cast<std::size_t>(i)];
        if(kind == "all_equal_partial")
        {
            len = std::max<std::int64_t>(1, (s + 1) / 2);
        }
        else if(kind == "mixed")
        {
            len = std::max<std::int64_t>(1, s - (i * s) / b);
        }
        else if(kind == "some_zero" && i == 0)
        {
            len = 0;
        }
    }
    return out;
}

nlohmann::json valuesRecipe(const std::vector<std::int64_t>& values, bool repeat)
{
    return nlohmann::json{{"kind", "values"}, {"repeat", repeat}, {"values", values}};
}

nlohmann::json valuesRecipe(const std::vector<double>& values, bool repeat)
{
    return nlohmann::json{{"kind", "values"}, {"repeat", repeat}, {"values", values}};
}

// A repeating pattern for a tensor of `elements` elements. A values list may not be longer
// than its tensor.
nlohmann::json pattern(std::vector<double> values, std::int64_t elements)
{
    values.resize(std::min(values.size(), static_cast<std::size_t>(elements)));
    return valuesRecipe(values, true);
}

std::int64_t elementCount(const std::vector<std::int64_t>& dims)
{
    return std::accumulate(dims.begin(), dims.end(), std::int64_t{1}, std::multiplies<>());
}

// Start of each batch in elements, plus the end: the lengths packed one after another, each
// token `tokenStride` elements long.
std::vector<std::int64_t> offsets(const std::vector<std::int64_t>& len, std::int64_t tokenStride)
{
    std::vector<std::int64_t> out = {0};
    for(const std::int64_t l : len)
    {
        out.push_back(out.back() + l * tokenStride);
    }
    return out;
}

// The hooks of the SDPA forward and backward models. A setting that a model does not have takes
// its default.
class SdpaHooks final : public OpHooks
{
public:
    CaseExtras extras(const Model& model, const CaseScope& scope, std::uint64_t key) const override
    {
        const Case& c = scope.values();
        const auto var = [&](const char* name) { return scope.variable(name); };
        const auto uid = [&](const char* id) {
            const TensorDef* def = findTensor(model, id);
            if(def == nullptr)
            {
                throw std::runtime_error(std::string("SDPA hooks: the model has no tensor ") + id);
            }
            return def->uid;
        };
        const auto shape = [&](const char* id) -> std::optional<TensorShape> {
            const TensorDef* def = findTensor(model, id);
            if(def == nullptr)
            {
                return std::nullopt;
            }
            return scope.tensor(*def);
        };

        CaseExtras out;
        const std::int64_t b = var("B");
        const std::int64_t sq = var("S_q");
        const std::int64_t skv = var("S_kv");

        const double scale = valueOf(model, c, "scale_value") == "other_positive"
                                 ? 0.5
                                 : 1.0 / std::sqrt(static_cast<double>(var("D_qk")));
        const bool scaleAttribute = valueOf(model, c, "scale_source") == "attribute_value";
        out.bindings["attn_scale_value"] = scaleAttribute ? floatText(scale) : "null";
        out.bindings["attn_scale"] = floatText(scale);

        std::string leftBound = "null";
        std::string rightBound = "null";
        std::string alignment = "TOP_LEFT";
        if(valueOf(model, c, "sliding_window") == "present")
        {
            const std::string left = valueOf(model, c, "window_left");
            leftBound = std::to_string(left == "zero"      ? 1
                                       : left == "partial" ? std::max<std::int64_t>(2, skv / 2)
                                                           : skv + 1);
            const std::string right = valueOf(model, c, "window_right");
            rightBound = std::to_string(right == "zero"      ? 0
                                        : right == "partial" ? std::max<std::int64_t>(1, skv / 2)
                                                             : skv);
            alignment = valueOf(model, c, "window_alignment") == "bottom_right" ? "BOTTOM_RIGHT"
                                                                                : "TOP_LEFT";
        }
        if(valueOf(model, c, "causal_mask") == "present")
        {
            rightBound = "0";
            alignment = valueOf(model, c, "causal_alignment") == "bottom_right" ? "BOTTOM_RIGHT"
                                                                                : "TOP_LEFT";
        }
        out.bindings["left_bound"] = leftBound;
        out.bindings["right_bound"] = rightBound;
        out.bindings["diagonal_alignment"] = alignment;

        const std::string dropout = valueOf(model, c, "dropout");
        const bool seeded
            = dropout == "philox4x32_10_with_dump" || dropout == "philox4x32_10_no_dump";
        out.bindings["dropout_probability"]
            = seeded ? (valueOf(model, c, "dropout_probability") == "zero" ? "0.0" : "0.1")
                     : "null";
        out.bindings["dropout_scale"] = "1.0";
        out.bindings["dropout_scale_inv"] = "1.0";
        if(seeded)
        {
            out.inputs[uid("DropoutSeed")] = valuesRecipe(std::vector<std::int64_t>{1234}, true);
            out.inputs[uid("DropoutOffset")] = valuesRecipe(std::vector<std::int64_t>{0}, true);
        }
        if(dropout == "caller_mask")
        {
            out.inputs[uid("DropoutMask")]
                = pattern({1, 0, 1, 1}, elementCount(shape("DropoutMask")->dims));
        }

        const bool paged = valueOf(model, c, "paged_kv") == "present";
        out.bindings["max_seq_len_kv"] = paged ? std::to_string(skv) : "null";

        const bool variable = valueOf(model, c, "sequence_lengths") == "variable";
        std::vector<std::int64_t> lenQ(static_cast<std::size_t>(b), sq);
        std::vector<std::int64_t> lenKv(static_cast<std::size_t>(b), skv);
        if(variable)
        {
            lenQ = lengths(valueOf(model, c, "per_seq_len_q"), sq, b);
            lenKv = lengths(valueOf(model, c, "per_seq_len_kv"), skv, b);
            out.inputs[uid("SeqLenQ")] = valuesRecipe(lenQ, false);
            out.inputs[uid("SeqLenKv")] = valuesRecipe(lenKv, false);
        }

        const std::string totalKind
            = model.operation == "SdpaBwd" ? valueOf(model, c, "max_total_seq_len") : std::string();
        std::string totalQ = "null";
        std::string totalKv = "null";
        if(totalKind == "exact" || totalKind == "larger")
        {
            const std::int64_t extra = totalKind == "larger" ? 3 : 0;
            totalQ = std::to_string(std::accumulate(lenQ.begin(), lenQ.end(), std::int64_t{0})
                                    + extra);
            totalKv = std::to_string(std::accumulate(lenKv.begin(), lenKv.end(), std::int64_t{0})
                                     + extra);
        }
        out.bindings["max_total_seq_len_q"] = totalQ;
        out.bindings["max_total_seq_len_kv"] = totalKv;

        if(paged)
        {
            const std::int64_t pages = var("pages_per_sequence");
            std::vector<std::int64_t> table(static_cast<std::size_t>(b * pages));
            std::iota(table.begin(), table.end(), std::int64_t{0});
            if(valueOf(model, c, "page_table_order") == "shuffled")
            {
                SplitMix64 rng(splitMix64(key ^ 0x50414745ULL));
                for(std::size_t i = table.size(); i > 1; --i)
                {
                    std::swap(table[i - 1], table[static_cast<std::size_t>(rng.below(i))]);
                }
            }
            out.inputs[uid("PageTableK")] = valuesRecipe(table, false);
            out.inputs[uid("PageTableV")] = valuesRecipe(table, false);
        }

        for(const char* id : {"DescaleQHeads",
                              "DescaleKHeads",
                              "DescaleVHeads",
                              "DescaleQDevice",
                              "DescaleKDevice",
                              "DescaleVDevice"})
        {
            if(const auto tensor = shape(id))
            {
                out.inputs[uid(id)] = pattern({0.25, 0.5, 1.0, 2.0}, elementCount(tensor->dims));
            }
        }

        const std::string packing = valueOf(model, c, "batch_packing");
        if(!packing.empty() && packing != "padded")
        {
            // A shared table counts tokens. A table of one tensor counts that tensor's elements.
            const bool sharedTables = packing == "ragged_shared_offsets";
            const std::pair<const char*, const char*> packed[] = {{"OffsetQ", "Q"},
                                                                  {"OffsetK", "K"},
                                                                  {"OffsetV", "V"},
                                                                  {"OffsetO", "O"},
                                                                  {"OffsetdO", "dO"},
                                                                  {"OffsetdQ", "dQ"},
                                                                  {"OffsetdK", "dK"},
                                                                  {"OffsetdV", "dV"},
                                                                  {"OffsetStats", "Stats"}};
            for(const auto& [offsetId, tensorId] : packed)
            {
                const auto tensor = shape(tensorId);
                if(!tensor || !shape(offsetId))
                {
                    continue;
                }
                const std::string tensorName = tensorId;
                const bool kv = tensorName == "K" || tensorName == "V" || tensorName == "dK"
                                || tensorName == "dV";
                const bool tokens = sharedTables && std::string(tensorId) != "Stats";
                out.inputs[uid(offsetId)] = valuesRecipe(
                    offsets(kv ? lenKv : lenQ, tokens ? 1 : tensor->strides[2]), false);
            }
        }
        else if(variable && model.operation == "SdpaFwd")
        {
            for(const char* id : {"Stats", "Max", "SumExp"})
            {
                if(shape(id))
                {
                    out.liveRows.push_back({uid(id), 2, uid("SeqLenQ")});
                }
            }
        }
        return out;
    }
};

} // namespace

const OpHooks& sdpaHooks()
{
    static const SdpaHooks hooks;
    return hooks;
}

} // namespace hipdnn_integration_tests::model_runner::ops
