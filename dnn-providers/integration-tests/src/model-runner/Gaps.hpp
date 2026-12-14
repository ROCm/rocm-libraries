// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

// The number of cases after which a record gets no extra combinations. The base case and the
// one-at-a-time cases are always built, so a record with more of them has more cases.
inline constexpr std::size_t GAP_COMBINATION_CAP = 100;

// A case that breaks at least one declared model-reference gap, and the ids of every gap record
// that it breaks, in the order of the model's rules.
struct GapCase
{
    Case values;
    std::vector<std::string> gaps;
};

// The ids of `gapCase.gaps` joined by commas.
std::string gapIdsText(const GapCase& gapCase);

// The cases of every rule record that has a reference_unsupported gap, in the order of the
// model's rules. A record with one term gives one case per marked value. A record with several
// terms gives the base case (every term at its first marked value), the one-at-a-time cases (each
// other marked value of each term, the other terms at their first marked value), and then extra
// combinations until the record holds GAP_COMBINATION_CAP cases: first those that cover a pair of
// values (from two different terms) that no case so far covers, then the rest, each group in
// odometer order (the first term changes slowest). The values of a term come in the order that
// the entry lists them.
//
// Every case is built on a copy of the model without its record: it breaks that record, and
// every other rule and gap record of the model holds. A deterministic search finds the other
// settings. The search tries the builder's ordered changes and their repairs; in a model with a
// deep chain of dependent axes it can miss a legal case, which is then reported as not found. An
// extra combination for which the search finds no case is skipped. The base case and the
// one-at-a-time cases of every record that cannot be built are collected, and one
// std::runtime_error names all of them.
//
// `summaryLines` gets one line for each record that has combinations that no case covers or whose
// base and one-at-a-time cases are over GAP_COMBINATION_CAP.
std::vector<GapCase> modelReferenceGapCases(const Model& model,
                                            std::vector<std::string>& summaryLines);

} // namespace hipdnn_integration_tests::model_runner
