// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAot3d.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file Conv3dWanGeometry.hpp
/// The launch plans of the NDHWC bf16 3x3x3 instances of the gfx942 engines
/// (rocke/library/builders/common/convolution_wan_3d.py), whose kernels are the emitters in
/// rocke/library/kernels/conv3d_wan. Pure functions of the problem and the instance's label:
/// the kernarg blocks of conv3d_wan/conv_abi.py, the backward-data record table
/// (pp_box_sub_gemms and pack_sub_gemm_buffer of conv_implicit_gemm_dgrad.py) and the second
/// launch of a two-stage kernel (conv_wgrad_workspace_reduce.py, conv_dgrad_box_det.py).
namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wan
{

inline constexpr std::string_view LABEL_PREFIX = "wan3d-";

/// What the plans read of an instance.
struct Instance
{
    conv_aot::Direction direction;
    int64_t tileM;
    int64_t tileN;
    int64_t tileK;
    int64_t warpM;
    int64_t warpN;
    /// Backward data: the largest split-K degree of a record; above 1 the slices accumulate
    /// into dX. Backward weight: above 1 for a two-stage kernel, whose degree the plan picks.
    int64_t split;
    int64_t boxes; ///< Backward data: 0 = one record, 7 / 8 = pixel lists, 77 = cheap tail.
    int64_t boxUnits; ///< Backward data: the workgroup budget of the split degrees (0: default).
    int64_t replicas; ///< Two-stage backward weight: scratch slabs the kernel addresses.
    int64_t wsStore; ///< Two-stage backward weight: slabs are stored (2: as bf16), not added.
    int64_t groups; ///< Backward weight: K slices one workgroup runs.
    int64_t window; ///< Backward weight: the filter width of an X-window kernel, else 0.
    int64_t diet; ///< Backward weight: the X-window kernel's address shortcuts (bit 2: N = 1).
    int64_t quads; ///< Forward: the kernel stores its output channels in whole runs.
    int64_t runC; ///< The channels one store covers.
    bool shared; ///< Backward weight: the slices of a workgroup share consecutive N tiles.
    /// Two-stage kernels that package a fold per slab count of ANY_SLABS and take any of them
    /// as their degree: backward weight with padded tiles, and the split forward kernels.
    bool anyDegree = false;
    /// Forward: 3 = a K slice stores its f32 partial tile into a slab.
    int64_t partials = 0;
    /// Backward data: 1 = the slices of a split record store f32 accumulators into workspace
    /// slots, which a second launch adds in slice order.
    int64_t slots = 0;
    int64_t boxOrder = 0; ///< Backward data: bit 0 = the slices of a record run side by side.
};

/// The digits after @p tag in the '-'-separated token @p token, or nullopt.
inline std::optional<int64_t> tagValue(std::string_view token, std::string_view tag)
{
    if(token.substr(0, tag.size()) != tag)
    {
        return std::nullopt;
    }
    token.remove_prefix(tag.size());
    int64_t value = 0;
    const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
    return parsed.ec == std::errc{} && parsed.ptr == token.data() + token.size()
               ? std::optional<int64_t>(value)
               : std::nullopt;
}

/// The instance @p label names, or nullopt for any other label. The tokens the plans do not
/// read are the emitters' knobs.
inline std::optional<Instance> parseInstance(std::string_view label)
{
    if(label.substr(0, LABEL_PREFIX.size()) != LABEL_PREFIX)
    {
        return std::nullopt;
    }
    label.remove_prefix(LABEL_PREFIX.size());
    Instance out{conv_aot::Direction::FWD, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, false};
    bool named = false;
    while(!label.empty())
    {
        const auto end = std::min(label.find('-'), label.size());
        const auto token = label.substr(0, end);
        label.remove_prefix(std::min(end + 1, label.size()));
        if(!named)
        {
            named = true;
            if(token == "dgrad")
            {
                out.direction = conv_aot::Direction::DGRAD;
            }
            else if(token == "wgrad")
            {
                out.direction = conv_aot::Direction::WGRAD;
            }
            else if(token != "fwd")
            {
                return std::nullopt;
            }
            continue;
        }
        if(token.size() > 1 && (token[0] == 't' || token[0] == 'w' || token[0] == 'v')
           && token[1] >= '0' && token[1] <= '9')
        {
            std::vector<int64_t> values;
            auto rest = token.substr(1);
            while(!rest.empty())
            {
                const auto cut = std::min(rest.find('x'), rest.size());
                const auto value = tagValue(rest.substr(0, cut), "");
                if(!value)
                {
                    break;
                }
                values.push_back(*value);
                rest.remove_prefix(std::min(cut + 1, rest.size()));
            }
            if(token[0] == 't' && values.size() == 3)
            {
                out.tileM = values[0];
                out.tileN = values[1];
                out.tileK = values[2];
            }
            else if(token[0] == 'v' && values.size() == 3)
            {
                out.runC = values[2];
            }
            else if(token[0] == 'w' && values.size() == 2)
            {
                out.warpM = values[0];
                out.warpN = values[1];
            }
            continue;
        }
        for(const auto& [tag, field] :
            std::initializer_list<std::pair<std::string_view, int64_t*>>{{"sk", &out.split},
                                                                         {"pbx", &out.boxes},
                                                                         {"pbc", &out.boxUnits},
                                                                         {"wsr", &out.replicas},
                                                                         {"wss", &out.wsStore},
                                                                         {"xg", &out.groups},
                                                                         {"xw", &out.window},
                                                                         {"xdt", &out.diet},
                                                                         {"eqx", &out.quads},
                                                                         {"pbd", &out.slots},
                                                                         {"pbo", &out.boxOrder},
                                                                         {"sdet", &out.partials}})
        {
            if(const auto value = tagValue(token, tag))
            {
                *field = *value;
            }
        }
        out.shared = out.shared || token == "xgn2";
        out.anyDegree = out.anyDegree || token == "kpr" || token == "sdet3";
    }
    const bool sized = out.tileM > 0 && out.tileN > 0 && out.tileK > 0 && out.warpM > 0
                       && out.warpN > 0 && out.split > 0 && out.groups > 0 && out.runC > 0;
    return sized ? std::optional<Instance>(out) : std::nullopt;
}

/// One launch: its grid in workgroups and its workgroup's x extent.
struct Launch
{
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 1;
};

/// What a kernarg holds.
enum class Slot
{
    VALUE, ///< An i32.
    FIRST, ///< The kernel's first tensor: X, or dY for the gradients.
    SECOND, ///< W, or X for backward weight.
    THIRD, ///< The tensor written.
    WORKSPACE, ///< The two-stage slabs or slots.
    TABLE, ///< The backward-data record table.
};

/// A kernarg.
struct Argument
{
    std::string_view name;
    Slot slot;
    int64_t value;
};

/// The launches of one instance on one problem.
struct Plan
{
    Launch launch;
    std::vector<Argument> arguments;
    /// The split-K degree (1 for backward data, whose records carry theirs), and the slabs the
    /// fold of a two-stage kernel sums (a kernel per slab count; 0 for a kernel without a fold, or
    /// with one fold for all).
    int64_t slices = 1;
    int64_t slabs = 0;
    /// The slab fold of a two-stage kernel, launched after it; no argument for any other.
    Launch fold;
    std::vector<Argument> foldArguments;
    /// First, second and third tensor.
    std::array<int64_t, 3> graphBytes{};
    int64_t workspaceBytes = 0;
    bool zeroWorkspace = false;
    bool zeroOutput = false;
    /// The backward-data record table (makePlan's withTable only).
    std::vector<int32_t> table;
    /// A static cost, in arbitrary units, for the fallback score.
    double cost = 0.0;
};

/// The workgroups of one round of the split-K launch (PP_BOX_SPLIT_CUS of the emitter).
inline constexpr int64_t BOX_SPLIT_UNITS = 228;

/// A run of input coordinates of one axis that reach the same filter taps [lo, hi].
struct AxisRun
{
    int64_t begin;
    int64_t size;
    int64_t lo;
    int64_t hi;
};

inline std::vector<AxisRun> axisRuns(int64_t extent, int64_t outExtent, int64_t taps)
{
    std::vector<AxisRun> runs;
    for(int64_t i = 0; i < extent; ++i)
    {
        const auto lo = std::max<int64_t>(0, i - outExtent + 1);
        const auto hi = std::min(taps - 1, i);
        if(!runs.empty() && runs.back().lo == lo && runs.back().hi == hi)
        {
            ++runs.back().size;
        }
        else
        {
            runs.push_back({i, 1, lo, hi});
        }
    }
    return runs;
}

/// Filter taps per axis: depth, height and width [lo, hi].
using TapBox = std::array<int64_t, 6>;

inline int64_t tapsOf(const TapBox& b)
{
    return (b[1] - b[0] + 1) * (b[3] - b[2] + 1) * (b[5] - b[4] + 1);
}

inline TapBox hull(const TapBox& a, const TapBox& b)
{
    return {std::min(a[0], b[0]),
            std::max(a[1], b[1]),
            std::min(a[2], b[2]),
            std::max(a[3], b[3]),
            std::min(a[4], b[4]),
            std::max(a[5], b[5])};
}

/// One record of the table: the rows of dX (pixels) that run the taps of `box`.
struct BoxRecord
{
    std::vector<int32_t> rows;
    TapBox box;
    int64_t split;
    int64_t tilesM;
};

/// _pp_pixel_list_sub_gemms: whole tiles of every tap class, the class remainders packed
/// together, one record per tap box, longest slice first.
inline std::vector<BoxRecord> boxRecords(const Instance& instance, const conv_aot::Problem3d& p)
{
    using conv_aot::ceilDiv;
    struct Part
    {
        std::vector<int32_t> rows;
        TapBox box;
    };
    const auto tileM = static_cast<size_t>(instance.tileM);
    std::vector<Part> classes;
    size_t pixels = 0;
    const auto heights = axisRuns(p.hi, p.ho, p.y);
    const auto widths = axisRuns(p.wi, p.wo, p.x);
    for(const auto& d : axisRuns(p.di, p.dout, p.z))
    {
        for(const auto& h : heights)
        {
            for(const auto& w : widths)
            {
                Part part{{}, {d.lo, d.hi, h.lo, h.hi, w.lo, w.hi}};
                part.rows.reserve(static_cast<size_t>(p.n * d.size * h.size * w.size));
                for(int64_t n = 0; n < p.n; ++n)
                {
                    for(auto z = d.begin; z < d.begin + d.size; ++z)
                    {
                        for(auto y = h.begin; y < h.begin + h.size; ++y)
                        {
                            for(auto x = w.begin; x < w.begin + w.size; ++x)
                            {
                                part.rows.push_back(
                                    static_cast<int32_t>(((n * p.di + z) * p.hi + y) * p.wi + x));
                            }
                        }
                    }
                }
                pixels += part.rows.size();
                classes.push_back(std::move(part));
            }
        }
    }
    const auto takeFront = [](std::vector<int32_t>& from, size_t count) {
        std::vector<int32_t> out(from.begin(), from.begin() + static_cast<ptrdiff_t>(count));
        from.erase(from.begin(), from.begin() + static_cast<ptrdiff_t>(count));
        return out;
    };
    std::optional<Part> tail;
    if(const auto rest = pixels % tileM; instance.boxes == 77 && rest != 0)
    {
        // The launch's one partial tile takes the class with the fewest taps that fills it.
        Part* best = nullptr;
        for(auto& part : classes)
        {
            if(part.rows.size() >= rest && (!best || tapsOf(part.box) < tapsOf(best->box)))
            {
                best = &part;
            }
        }
        if(best != nullptr)
        {
            tail = Part{takeFront(best->rows, rest), best->box};
        }
    }
    std::vector<Part> tiles;
    std::vector<Part> remainders;
    for(const auto& part : classes)
    {
        size_t at = 0;
        for(; at + tileM <= part.rows.size(); at += tileM)
        {
            const auto first = part.rows.begin() + static_cast<ptrdiff_t>(at);
            tiles.push_back({{first, first + static_cast<ptrdiff_t>(tileM)}, part.box});
        }
        if(at < part.rows.size())
        {
            remainders.push_back(
                {{part.rows.begin() + static_cast<ptrdiff_t>(at), part.rows.end()}, part.box});
        }
    }
    std::stable_sort(remainders.begin(), remainders.end(), [](const Part& a, const Part& b) {
        const auto ta = tapsOf(a.box);
        const auto tb = tapsOf(b.box);
        return ta != tb ? ta > tb : a.rows.front() < b.rows.front();
    });
    while(!remainders.empty())
    {
        auto tile = std::move(remainders.front());
        remainders.erase(remainders.begin());
        while(tile.rows.size() < tileM && !remainders.empty())
        {
            size_t best = 0;
            const auto key = [&](size_t i) {
                return std::pair(tapsOf(hull(tile.box, remainders[i].box)),
                                 -static_cast<int64_t>(remainders[i].rows.size()));
            };
            for(size_t i = 1; i < remainders.size(); ++i)
            {
                best = key(i) < key(best) ? i : best;
            }
            auto& from = remainders[best];
            tile.box = hull(tile.box, from.box);
            const auto moved
                = takeFront(from.rows, std::min(tileM - tile.rows.size(), from.rows.size()));
            tile.rows.insert(tile.rows.end(), moved.begin(), moved.end());
            if(from.rows.empty())
            {
                remainders.erase(remainders.begin() + static_cast<ptrdiff_t>(best));
            }
        }
        std::sort(tile.rows.begin(), tile.rows.end());
        tiles.push_back(std::move(tile));
    }
    if(tail)
    {
        std::sort(tail->rows.begin(), tail->rows.end());
        tiles.push_back(std::move(*tail));
    }
    // Tiles of one tap box form one record, a partial tile last.
    std::vector<std::pair<TapBox, std::vector<Part>>> groups;
    std::map<TapBox, size_t> groupOf;
    for(auto& tile : tiles)
    {
        const auto [it, added] = groupOf.try_emplace(tile.box, groups.size());
        if(added)
        {
            groups.push_back({tile.box, {}});
        }
        groups[it->second].second.push_back(std::move(tile));
    }
    std::vector<BoxRecord> records;
    for(auto& [box, parts] : groups)
    {
        std::stable_sort(parts.begin(), parts.end(), [&](const Part& a, const Part& b) {
            const bool pa = a.rows.size() < tileM;
            const bool pb = b.rows.size() < tileM;
            return pa != pb ? pb : a.rows.front() < b.rows.front();
        });
        BoxRecord record{{}, box, 1, 0};
        for(const auto& part : parts)
        {
            record.rows.insert(record.rows.end(), part.rows.begin(), part.rows.end());
        }
        record.tilesM = ceilDiv(static_cast<int64_t>(record.rows.size()), instance.tileM);
        records.push_back(std::move(record));
    }
    const auto tilesN = ceilDiv(p.c, instance.tileN);
    const auto stepsK = ceilDiv(p.k, instance.tileK);
    const auto slice = [&](const BoxRecord& r) { return ceilDiv(tapsOf(r.box) * stepsK, r.split); };
    if(instance.split > 1)
    {
        const auto budget = instance.boxUnits > 0 ? instance.boxUnits : BOX_SPLIT_UNITS;
        int64_t total = 0;
        for(const auto& record : records)
        {
            total += record.tilesM * tilesN;
        }
        while(true)
        {
            auto& longest = *std::max_element(
                records.begin(), records.end(), [&](const BoxRecord& a, const BoxRecord& b) {
                    return slice(a) < slice(b);
                });
            if(longest.split >= instance.split || total + longest.tilesM * tilesN > budget)
            {
                break;
            }
            ++longest.split;
            total += longest.tilesM * tilesN;
        }
    }
    std::stable_sort(records.begin(), records.end(), [&](const BoxRecord& a, const BoxRecord& b) {
        return slice(a) > slice(b);
    });
    return records;
}

/// The backward-data table and its record count and workgroups.
struct Table
{
    std::vector<int32_t> words;
    int64_t records;
    int64_t blocks;
    /// The tiles of the split records (Instance::slots only): where their entries start.
    int64_t splitWord = 0;
    int64_t splitTiles = 0;
};

/// The magic-division entry of a record: kpg, its width taps, its rows and its columns.
inline void appendMagic(std::vector<int32_t>& words, const std::array<int64_t, 4>& divisors)
{
    for(const auto divisor : divisors)
    {
        const auto magic = conv_aot::magicDivision(divisor);
        words.push_back(magic ? static_cast<int32_t>(magic->multiplier) : 0);
        words.push_back(magic ? static_cast<int32_t>(magic->shift) : 0);
    }
}

inline Table makeTable(const Instance& instance, const conv_aot::Problem3d& p)
{
    using conv_aot::ceilDiv;
    const auto tilesN = ceilDiv(p.c, instance.tileN);
    std::vector<int64_t> words;
    if(instance.boxes == 0)
    {
        const auto rows = p.n * p.di * p.hi * p.wi;
        const auto tilesM = ceilDiv(rows, instance.tileM);
        const auto step = instance.tileK * instance.split;
        const auto reduction = p.y * p.x * p.k;
        words = {0,         tilesM,
                 tilesN,    rows,
                 reduction, p.hi,
                 p.wi,      0,
                 0,         p.y,
                 p.x,       -1,
                 -1,        1,
                 0,         1,
                 0,         1,
                 0,         1,
                 0,         ceilDiv(reduction, step) * step};
        Table table{{words.begin(), words.end()}, 1, tilesM * tilesN};
        appendMagic(table.words, {p.k, p.x, p.hi * p.wi, p.wi});
        return table;
    }
    const auto records = boxRecords(instance, p);
    Table table{{}, static_cast<int64_t>(records.size()), 0};
    for(const auto& r : records)
    {
        const auto rows = static_cast<int64_t>(r.rows.size());
        const auto ys = r.box[3] - r.box[2] + 1;
        const auto xs = r.box[5] - r.box[4] + 1;
        words = {table.blocks,
                 r.tilesM,
                 tilesN,
                 rows,
                 ys * xs * p.k,
                 p.hi,
                 p.wi,
                 0,
                 0,
                 ys,
                 xs,
                 p.di,
                 0,
                 r.box[0],
                 r.box[2],
                 r.split,
                 r.box[4],
                 1,
                 0,
                 1,
                 0,
                 r.box[1] - r.box[0] + 1};
        table.words.insert(table.words.end(), words.begin(), words.end());
        table.blocks += r.tilesM * tilesN * r.split;
    }
    for(const auto& r : records)
    {
        appendMagic(table.words, {p.k, r.box[5] - r.box[4] + 1, p.hi * p.wi, p.wi});
    }
    int64_t base = 0;
    for(const auto& r : records)
    {
        table.words.push_back(static_cast<int32_t>(base));
        base += r.tilesM * instance.tileM;
    }
    for(const auto& r : records)
    {
        table.words.insert(table.words.end(), r.rows.begin(), r.rows.end());
        // The padding of the last tile repeats a row: read in bounds, never stored.
        table.words.insert(table.words.end(),
                           static_cast<size_t>(r.tilesM * instance.tileM) - r.rows.size(),
                           r.rows.front());
    }
    if(instance.slots != 0)
    {
        // Per split tile: its first slot, slices, slot step, row list, column and valid rows.
        table.splitWord = static_cast<int64_t>(table.words.size());
        auto rowsWord = table.splitWord - base;
        int64_t block = 0;
        for(const auto& r : records)
        {
            const auto rows = static_cast<int64_t>(r.rows.size());
            for(int64_t m = 0; r.split > 1 && m < r.tilesM; ++m)
            {
                for(int64_t n = 0; n < tilesN; ++n)
                {
                    const bool sideBySide = (instance.boxOrder & 1) != 0;
                    const auto slot
                        = sideBySide ? n * r.split * r.tilesM + m : (m * tilesN + n) * r.split;
                    for(const auto word : {block + slot,
                                           r.split,
                                           sideBySide ? r.tilesM : int64_t{1},
                                           rowsWord + m * instance.tileM,
                                           n * instance.tileN,
                                           std::min(instance.tileM, rows - m * instance.tileM),
                                           int64_t{0},
                                           int64_t{0}})
                    {
                        table.words.push_back(static_cast<int32_t>(word));
                    }
                    ++table.splitTiles;
                }
            }
            block += r.tilesM * tilesN * r.split;
            rowsWord += r.tilesM * instance.tileM;
        }
    }
    return table;
}

/// The slab counts a two-stage instance packages a fold for.
inline constexpr std::array<int64_t, 4> FOLD_SLABS{1, 2, 4, 8};
/// The same for an instance that takes any degree.
inline constexpr std::array<int64_t, 7> ANY_SLABS{2, 3, 4, 5, 6, 7, 8};

/// What a launch of @p slices K slices per tile costs: its rounds of workgroups, each weighed by
/// its slices' K tiles and @p epilogue.
inline int64_t splitCost(const Instance& instance,
                         int64_t tiles,
                         int64_t stepsK,
                         int64_t slices,
                         int64_t epilogue,
                         int64_t computeUnits)
{
    using conv_aot::ceilDiv;
    const auto rounds = ceilDiv(tiles * slices, instance.groups * computeUnits);
    return rounds * (ceilDiv(stepsK, slices) * instance.groups + epilogue);
}

/// What the epilogue of a two-stage kernel costs, in K tiles.
inline constexpr int64_t EPILOGUE_STEPS = 64;

/// The split-K degree a two-stage instance launches: the power of two (Instance::anyDegree:
/// the packaged slab count) of the smallest splitCost; 0 when none is legal.
inline int64_t
    pickSlices(const Instance& instance, int64_t tiles, int64_t stepsK, int64_t computeUnits)
{
    constexpr int64_t MAX_SLICES = 256;
    int64_t best = 0;
    int64_t bestCost = 0;
    for(int64_t slices = 2; slices <= std::min(stepsK, MAX_SLICES);
        slices += instance.anyDegree ? 1 : slices)
    {
        if((instance.anyDegree && slices > ANY_SLABS.back()) || slices % instance.groups != 0
           || (instance.wsStore != 0 && slices > instance.replicas))
        {
            continue;
        }
        const auto cost = splitCost(instance, tiles, stepsK, slices, EPILOGUE_STEPS, computeUnits);
        if(best == 0 || cost < bestCost)
        {
            best = slices;
            bestCost = cost;
        }
    }
    return best;
}

/// The plan of @p instance on @p p (3x3x3 filter, stride 1, no padding), or nullopt when it
/// does not serve it. The table is built only @p withTable: it lists every pixel of dX.
inline std::optional<Plan> makePlan(const Instance& instance,
                                    const conv_aot::Problem3d& p,
                                    int64_t computeUnits,
                                    bool withTable = false)
{
    using conv_aot::ceilDiv;
    using conv_aot::Direction;
    constexpr int64_t WAVE = 64;
    // The kernels load runs of eight channels.
    constexpr int64_t RUN = 8;
    const bool fwd = instance.direction == Direction::FWD;
    const bool wgrad = instance.direction == Direction::WGRAD;
    const auto storeK = fwd ? instance.runC : RUN;
    if(p.c < RUN || p.c % RUN != 0 || p.k < 1 || p.k % storeK != 0
       || (instance.quads != 0 && (p.c % instance.tileK != 0 || p.k % RUN != 0)))
    {
        return std::nullopt;
    }
    // The X-halo kernels share the input loads along a row, and repeat them for every tile of
    // output channels: with many of those the wide tiles are the ones, by a wide margin.
    constexpr int64_t HALO_CHANNELS = 256;
    if(fwd && instance.quads != 0 && p.k > HALO_CHANNELS)
    {
        return std::nullopt;
    }
    // The backward-data K loop runs whole K tiles per filter tap.
    if(!fwd && !wgrad && p.k % instance.tileK != 0)
    {
        return std::nullopt;
    }
    const auto xBytes = conv_aot::boundedProduct({p.n, p.di, p.hi, p.wi, p.c, 2});
    const auto wBytes = conv_aot::boundedProduct({p.k, p.z, p.y, p.x, p.c, 2});
    const auto yBytes = conv_aot::boundedProduct({p.n, p.dout, p.ho, p.wo, p.k, 2});
    if(!xBytes || !wBytes || !yBytes || *xBytes >= conv_aot::I32_MAX || *wBytes >= conv_aot::I32_MAX
       || *yBytes >= conv_aot::I32_MAX)
    {
        return std::nullopt;
    }
    const auto outputs = p.n * p.dout * p.ho * p.wo;
    const auto inputs = p.n * p.di * p.hi * p.wi;
    const auto taps = p.z * p.y * p.x;
    const auto gemmM = fwd ? outputs : wgrad ? p.k : inputs;
    const auto gemmN = fwd ? p.k : wgrad ? taps * p.c : p.c;
    const auto gemmK = fwd ? taps * p.c : wgrad ? outputs : taps * p.k;
    // 24-bit address products.
    if(fwd && gemmK >= (int64_t{1} << 23))
    {
        return std::nullopt;
    }
    const auto tilesM = ceilDiv(gemmM, instance.tileM);
    const auto tilesN = ceilDiv(gemmN, instance.tileN);
    Plan plan;
    // A workgroup runs the waves of each of its K slices.
    plan.launch.block = instance.warpM * instance.warpN * instance.groups * WAVE;
    plan.graphBytes = fwd     ? std::array{*xBytes, *wBytes, *yBytes}
                      : wgrad ? std::array{*yBytes, *xBytes, *wBytes}
                              : std::array{*yBytes, *wBytes, *xBytes};
    auto& args = plan.arguments;
    const auto value
        = [&](std::string_view name, int64_t v) { args.push_back({name, Slot::VALUE, v}); };
    const auto values = [&](std::initializer_list<std::pair<std::string_view, int64_t>> list) {
        for(const auto& [name, v] : list)
        {
            value(name, v);
        }
    };
    const std::array<std::string_view, 6> leading
        = fwd ? std::array<std::string_view, 6>{"A", "B", "D", "A_bytes", "B_bytes", "D_bytes"}
          : wgrad
              ? std::array<std::string_view, 6>{"dY", "X", "dW", "dY_bytes", "X_bytes", "dW_bytes"}
              : std::array<std::string_view, 6>{"dY", "W", "dX", "dY_bytes", "W_bytes", "dX_bytes"};
    args = {
        {leading[0], Slot::FIRST, 0}, {leading[1], Slot::SECOND, 0}, {leading[2], Slot::THIRD, 0}};
    for(size_t i = 0; i < 3; ++i)
    {
        value(leading[i + 3], plan.graphBytes[i]);
    }
    values({{"p_N", p.n},     {"p_Hi", p.hi},        {"p_Wi", p.wi},        {"p_C", p.c},
            {"p_K", p.k},     {"p_Y", p.y},          {"p_X", p.x},          {"p_Z", p.z},
            {"p_Di", p.di},   {"p_sH", p.strideH},   {"p_sW", p.strideW},   {"p_pH", p.padH},
            {"p_pW", p.padW}, {"p_dH", p.dilationH}, {"p_dW", p.dilationW}, {"p_sD", p.strideD},
            {"p_pD", p.padD}, {"p_dD", p.dilationD}, {"p_groups", 1},       {"p_Ho", p.ho},
            {"p_Wo", p.wo},   {"p_Do", p.dout},      {"p_cpg", p.c},        {"p_kpg", p.k}});
    // The strides of the N D H W channel tensors and of the filter.
    const auto x0 = p.di * p.hi * p.wi * p.c;
    const auto y0 = p.dout * p.ho * p.wo * p.k;
    const auto xs1 = p.hi * p.wi * p.c;
    const auto ys1 = p.ho * p.wo * p.k;
    bool divisible = true;
    const auto magic = [&](std::string_view mult, std::string_view shift, int64_t divisor) {
        const auto m = conv_aot::magicDivision(divisor);
        divisible = divisible && m.has_value();
        value(mult, m ? static_cast<int64_t>(m->multiplier) : 0);
        value(shift, m ? static_cast<int64_t>(m->shift) : 0);
    };
    if(fwd)
    {
        values({{"p_K_gemm", gemmK},
                {"p_M", gemmM},
                {"p_A_stride_n", x0},
                {"p_A_stride_di", xs1},
                {"p_A_stride_hi", p.wi * p.c},
                {"p_A_stride_wi", p.c},
                {"p_B_stride_k", taps * p.c},
                {"p_B_stride_z", p.y * p.x * p.c},
                {"p_B_stride_y", p.x * p.c},
                {"p_B_stride_x", p.c},
                {"p_D_stride_n", y0},
                {"p_D_stride_do", ys1},
                {"p_D_stride_ho", p.wo * p.k},
                {"p_D_stride_wo", p.k}});
        magic("p_magic_m_Do_mult", "p_magic_m_Do_shift", p.dout);
        magic("p_magic_m_Ho_mult", "p_magic_m_Ho_shift", p.ho);
        magic("p_magic_m_Wo_mult", "p_magic_m_Wo_shift", p.wo);
        magic("p_magic_k_Y_mult", "p_magic_k_Y_shift", p.y);
        magic("p_magic_k_X_mult", "p_magic_k_X_shift", p.x);
        magic("p_magic_k_cpg_mult", "p_magic_k_cpg_shift", p.c);
        plan.launch.grid = {tilesN, tilesM, 1};
    }
    else if(wgrad)
    {
        values({{"p_wg_M", gemmM},
                {"p_wg_N", gemmN},
                {"p_wg_K", gemmK},
                {"p_dY_stride_n", y0},
                {"p_dY_stride_do", ys1},
                {"p_dY_stride_ho", p.wo * p.k},
                {"p_dY_stride_wo", p.k},
                {"p_X_stride_n", x0},
                {"p_X_stride_di", xs1},
                {"p_X_stride_hi", p.wi * p.c},
                {"p_X_stride_wi", p.c},
                {"p_dW_stride_k", taps * p.c},
                {"p_dW_stride_z", p.y * p.x * p.c},
                {"p_dW_stride_y", p.x * p.c},
                {"p_dW_stride_x", p.c}});
        magic("p_magic_k_Do_mult", "p_magic_k_Do_shift", p.dout);
        magic("p_magic_k_Ho_mult", "p_magic_k_Ho_shift", p.ho);
        magic("p_magic_k_Wo_mult", "p_magic_k_Wo_shift", p.wo);
        magic("p_magic_n_Y_mult", "p_magic_n_Y_shift", p.y);
        magic("p_magic_n_X_mult", "p_magic_n_X_shift", p.x);
        magic("p_magic_n_cpg_mult", "p_magic_n_cpg_shift", p.c);
        // An X-window kernel walks whole output rows, and whole channel blocks per N tile.
        if(instance.window != 0
           && (p.x != instance.window || p.wo % instance.tileK != 0
               || p.c % std::max<int64_t>(1, instance.tileN / instance.window) != 0
               || ((instance.diet & 2) != 0 && p.n != 1)))
        {
            return std::nullopt;
        }
        if(instance.shared && tilesN < instance.groups)
        {
            return std::nullopt;
        }
        // A single tile of rows reloads its dY for every N tile: the X-window kernels, which
        // share the loads, are the ones for it.
        if(instance.anyDegree && tilesM < 2)
        {
            return std::nullopt;
        }
        if(instance.split > 1)
        {
            plan.slices = pickSlices(
                instance, tilesM * tilesN, ceilDiv(gemmK, instance.tileK), computeUnits);
            if(plan.slices == 0)
            {
                return std::nullopt;
            }
        }
        plan.launch.grid = {tilesN, tilesM, plan.slices / instance.groups};
    }
    else
    {
        values({{"p_dg_M", gemmM},
                {"p_dg_N", gemmN},
                {"p_dg_K", gemmK},
                {"p_dY_stride_n", y0},
                {"p_dY_stride_do", ys1},
                {"p_dY_stride_ho", p.wo * p.k},
                {"p_dY_stride_wo", p.k},
                {"p_W_stride_k", taps * p.c},
                {"p_W_stride_z", p.y * p.x * p.c},
                {"p_W_stride_y", p.x * p.c},
                {"p_W_stride_x", p.c},
                {"p_dX_stride_n", x0},
                {"p_dX_stride_di", xs1},
                {"p_dX_stride_hi", p.wi * p.c},
                {"p_dX_stride_wi", p.c}});
        magic("p_magic_m_Di_mult", "p_magic_m_Di_shift", p.di);
        magic("p_magic_m_Hi_mult", "p_magic_m_Hi_shift", p.hi);
        magic("p_magic_m_Wi_mult", "p_magic_m_Wi_shift", p.wi);
        plan.zeroOutput = instance.split > 1 && instance.slots == 0;
    }
    if(!divisible)
    {
        return std::nullopt;
    }
    value("p_num_pid_m", tilesM);
    value("p_num_pid_n", tilesN);
    // The fold of f32 slabs of the output matrix into the tensor written.
    const auto foldSlabs = [&](int64_t slabs) {
        const auto bytes = conv_aot::boundedProduct({slabs, gemmM, gemmN, 4});
        constexpr int64_t FOLD_ROWS = 4;
        constexpr int64_t FOLD_COLUMNS = 256;
        if(!bytes || *bytes >= conv_aot::I32_MAX || gemmN % 4 != 0
           || (!instance.anyDegree
               && std::find(FOLD_SLABS.begin(), FOLD_SLABS.end(), slabs) == FOLD_SLABS.end()))
        {
            return false;
        }
        plan.slabs = slabs;
        plan.workspaceBytes = *bytes;
        // A thread per four columns.
        plan.fold.block = FOLD_ROWS * FOLD_COLUMNS / 4;
        plan.fold.grid = {ceilDiv(gemmN, FOLD_COLUMNS), ceilDiv(gemmM, FOLD_ROWS), 1};
        plan.foldArguments = {{"ws_ptr", Slot::WORKSPACE, 0},
                              {"dw_ptr", Slot::THIRD, 0},
                              {"wg_M", Slot::VALUE, gemmM},
                              {"wg_N", Slot::VALUE, gemmN},
                              {"ws_bytes", Slot::VALUE, *bytes},
                              {"dw_bytes", Slot::VALUE, plan.graphBytes[2]},
                              {"groups", Slot::VALUE, 1}};
        return true;
    };
    if(fwd && instance.partials != 0)
    {
        const auto tiles = tilesM * tilesN;
        const auto stepsK = ceilDiv(gemmK, instance.tileK);
        plan.slices = pickSlices(instance, tiles, stepsK, computeUnits);
        // A short K loop, or tiles that fill the compute units, gain nothing from slabs: the
        // instances of one launch, which need no workspace, are the ones for them.
        const auto whole = ceilDiv(tiles, computeUnits) * stepsK;
        if(plan.slices == 0
           || splitCost(instance, tiles, stepsK, plan.slices, EPILOGUE_STEPS, computeUnits) >= whole
           || !foldSlabs(plan.slices))
        {
            return std::nullopt;
        }
        plan.launch.grid[2] = plan.slices;
        value("ks", ceilDiv(gemmK, instance.tileK * plan.slices) * instance.tileK);
        value("ks_count", plan.slices);
        // The counters of the single-launch split kernels: not read by these.
        args.push_back({"sk_flags", Slot::WORKSPACE, 0});
        args.push_back({"sk_partials", Slot::WORKSPACE, 0});
    }
    if(wgrad)
    {
        if(instance.split > 1)
        {
            // The slabs the launch reaches: slice z adds into slab z % replicas.
            if(!foldSlabs(std::min(instance.replicas, plan.slices)))
            {
                return std::nullopt;
            }
            plan.zeroWorkspace = instance.wsStore == 0;
            args.push_back({"ws_ptr", Slot::WORKSPACE, 0});
            value("ws_bytes", plan.workspaceBytes);
        }
        value("ks", ceilDiv(gemmK, instance.tileK * plan.slices) * instance.tileK);
        value("ks_count", plan.slices);
    }
    if(!fwd && !wgrad)
    {
        Table table{{}, 1, tilesM * tilesN * std::max<int64_t>(1, instance.split)};
        if(instance.slots != 0)
        {
            // Without a split record the instance has nothing to fold: not its problem. The
            // budget bounds the table to a few thousand rows, so it is built for every plan.
            const auto budget = instance.boxUnits > 0 ? instance.boxUnits : BOX_SPLIT_UNITS;
            if(tilesM * tilesN >= budget)
            {
                return std::nullopt;
            }
            table = makeTable(instance, p);
            if(table.splitTiles == 0)
            {
                return std::nullopt;
            }
            plan.workspaceBytes = table.blocks * instance.tileM * instance.tileN * 4;
            if(plan.workspaceBytes >= conv_aot::I32_MAX)
            {
                return std::nullopt;
            }
            plan.fold.block = plan.launch.block;
            plan.fold.grid = {table.splitTiles, 1, 1};
            plan.foldArguments = {{"tab", Slot::TABLE, 0},
                                  {"ws_ptr", Slot::WORKSPACE, 0},
                                  {"dX", Slot::THIRD, 0},
                                  {"tab_word", Slot::VALUE, table.splitWord},
                                  {"p_C", Slot::VALUE, p.c},
                                  {"dX_bytes", Slot::VALUE, *xBytes}};
        }
        else if(withTable)
        {
            table = makeTable(instance, p);
        }
        args.push_back({"sub_gemm_buf", Slot::TABLE, 0});
        value("num_sub_gemms", table.records);
        if(instance.slots != 0)
        {
            args.push_back({"ws_ptr", Slot::WORKSPACE, 0});
        }
        plan.launch.grid = {table.blocks, 1, 1};
        plan.table = std::move(table.words);
    }
    if(!conv_aot::gridFits(plan.launch.grid, plan.launch.block, conv_aot::I32_MAX)
       || (!plan.foldArguments.empty()
           && !conv_aot::gridFits(plan.fold.grid, plan.fold.block, conv_aot::I32_MAX)))
    {
        return std::nullopt;
    }
    // Rounds of eight waves per compute unit, each a wave's MFMAs plus its loads.
    const auto waves = tilesM * tilesN * instance.warpM * instance.warpN * plan.slices;
    const auto perWave = static_cast<double>(instance.tileM * instance.tileN)
                         / static_cast<double>(instance.warpM * instance.warpN);
    plan.cost = static_cast<double>(ceilDiv(waves, 8 * computeUnits)) * static_cast<double>(gemmK)
                / static_cast<double>(plan.slices) * (perWave + 512.0);
    return plan;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv3d_wan
