// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The knob space of a descriptor and the one walker over it (`jitkc enumerate`, `jitkc hipdnn` with and without
// a hipdnn.catalog filter). A point is one value per axis; its index is mixed-radix with the first axis varying
// fastest (index = sum digit[i] * prod(size[j], j < i)), the order the tools have always listed points in. A product
// past 2^64 (a catalog descriptor with thirty-odd knobs) has no 64-bit index: its points keep that order through
// their digits (knobIndexLess), and the walk's cost still follows the constraints and filter entries, not the product.
//
// The walk binds one axis at a time and prunes a subtree as soon as it cannot hold a valid point: a constraint is
// evaluated once every knob it reads (through lets) is bound, per target, and a target is dropped from the subtree
// when the constraint is false or fails to evaluate (it would fail for every completion); a catalog filter entry is
// dropped when a bound knob takes a value it excludes. A point is reported only when resolveKnobs accepts it on at
// least one target, so pruning never changes which points are valid, only how many are visited. Nothing is
// materialised: points stream to the caller. A budget on visited nodes bounds the time.
#pragma once

#include "desc/descriptor.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace jitkc::desc
{

// One axis: a knob and its domain, in Knob::enumerate() order.
struct KnobAxis
{
    std::string name;
    std::vector<Val> values;
};

// Visited nodes (axis bindings, at any depth) per walk unless overridden: about a minute of walking.
constexpr uint64_t DEFAULT_KNOB_WALK_BUDGET = uint64_t(1) << 25;
// The most JITKC_KNOB_WALK_BUDGET can set: about two hours of walking.
constexpr uint64_t MAX_KNOB_WALK_BUDGET = uint64_t(1) << 32;
// JITKC_KNOB_WALK_BUDGET (visited nodes) or DEFAULT_KNOB_WALK_BUDGET. The environment relaxes a limit, so it is
// bounded (0 or more than MAX_KNOB_WALK_BUDGET gives MAX_KNOB_WALK_BUDGET) and ignored in secure execution (`secure`
// is for tests). err: a malformed value. The command line's --walk-budget is not bounded (0: none).
uint64_t knobWalkBudget(std::string& err, bool secure);
uint64_t knobWalkBudget(std::string& err);

struct KnobWalk
{
    std::vector<std::string> targets; // a point is reported with its validity on each
    // Catalog filter: entries, each with one allowed-digit mask per axis (empty mask: every digit). A point passes
    // when some entry allows every digit of it. No entries: no filter.
    std::vector<std::vector<std::vector<bool>>> filter;
    // true: bind the most significant axis first, so points arrive in increasing index order and the caller may
    // stop early. false: bind axes in the order that lets constraints and filter entries prune soonest; points
    // arrive in no particular order (the caller sorts the ones it keeps by index).
    bool indexOrder = true;
    uint64_t maxVisits = DEFAULT_KNOB_WALK_BUDGET; // 0 = no budget
};

struct KnobWalkResult
{
    uint64_t visited = 0;
    bool budgetHit
        = false; // the walk stopped at maxVisits: the points reported so far are not all of them
    bool stopped = false; // onPoint returned false
};

// onPoint(index, digits per axis, validOn per target): return false to stop the walk. index is the point's index
// modulo 2^64, exact only when knobSpaceSize succeeds; the digits are exact in any space.
using KnobPointFn = std::function<bool(
    uint64_t index, const std::vector<size_t>& digits, const std::vector<char>& validOn)>;

KnobWalkResult walkKnobSpace(const Descriptor& d,
                             const std::vector<KnobAxis>& axes,
                             const KnobWalk& w,
                             const KnobPointFn& onPoint);

// The product of the axis sizes; false when it does not fit in 64 bits.
bool knobSpaceSize(const std::vector<KnobAxis>& axes, uint64_t& out);

// Whether point x (digits per axis) comes before point y in index order, in a space of any size: the last axis
// is the most significant.
bool knobIndexLess(const std::vector<size_t>& x, const std::vector<size_t>& y);

// The number of points that pass the filter (the union of its entries' sub-products), counted without visiting
// them. No entries: the whole product. Requires knobSpaceSize to succeed.
uint64_t filterSize(const std::vector<KnobAxis>& axes,
                    const std::vector<std::vector<std::vector<bool>>>& filter);

// The structured diagnostic for a walk that reached its budget: names the descriptor, the target(s), the visited
// nodes and the product (nullopt: past 2^64), and the policy (a budget hit is a defect to root-cause).
std::string knobWalkBudgetDiagnostic(const Descriptor& d,
                                     const std::string& command,
                                     const std::vector<std::string>& targets,
                                     uint64_t visited,
                                     std::optional<uint64_t> product);

} // namespace jitkc::desc
