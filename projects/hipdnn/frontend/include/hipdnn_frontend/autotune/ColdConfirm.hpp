// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file ColdConfirm.hpp
 * @brief Cold confirmation stage of autotune ranking
 *
 * A warm sweep ranks candidates with their inputs resident in cache, which favours
 * candidates whose advantage disappears when the data is cold (tiny graphs are also
 * launch bound). The cold confirmation re-times a few leading candidates, plus the
 * heuristic's first choice, behind a cache-scrub write, and ranks those by the median
 * of the cold repetitions. Everything the confirmation does that needs a device lives
 * behind the injected timing callable, so the selection and ordering are testable on
 * the host with scripted timings.
 */

#pragma once

#include <hipdnn_frontend/autotune/AutotuneTypes.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <vector>

namespace hipdnn_frontend::autotune::detail
{

/// Median of a non-empty sample (mean of the two middle values for an even count).
inline float medianOf(std::vector<float> samples)
{
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    return n % 2 == 1 ? samples[n / 2] : 0.5f * (samples[n / 2 - 1] + samples[n / 2]);
}

/// Indices into @p results of the candidates to confirm cold: the @p topK succeeded results
/// with the lowest robustTimeMs (ties keep sweep order), then, when @p includeHeuristic, the
/// first succeeded result @p isHeuristic accepts, if it is not already in. Empty when @p topK <= 0 or fewer than two results succeeded (nothing to choose between).
inline std::vector<size_t>
    selectColdConfirmCandidates(const std::vector<AutotuneResult>& results,
                                int topK,
                                bool includeHeuristic,
                                const std::function<bool(const AutotuneResult&)>& isHeuristic)
{
    std::vector<size_t> ok;
    for(size_t i = 0; i < results.size(); ++i)
    {
        if(results[i].succeeded)
        {
            ok.push_back(i);
        }
    }
    if(topK <= 0 || ok.size() < 2)
    {
        return {};
    }
    std::stable_sort(ok.begin(), ok.end(), [&](size_t a, size_t b) {
        return results[a].robustTimeMs < results[b].robustTimeMs;
    });
    std::vector<size_t> chosen(
        ok.begin(),
        ok.begin() + static_cast<std::ptrdiff_t>(std::min(ok.size(), static_cast<size_t>(topK))));
    if(includeHeuristic)
    {
        for(const size_t i : ok)
        {
            if(isHeuristic(results[i]))
            {
                if(std::find(chosen.begin(), chosen.end(), i) == chosen.end())
                {
                    chosen.push_back(i);
                }
                break;
            }
        }
    }
    return chosen;
}

/// Measure the selected candidates with @p coldTime (a callable (const AutotuneResult&) ->
/// std::optional<float> returning the median cold time in ms, or nullopt on failure) and store
/// it in AutotuneResult::coldTimeMs. A candidate whose cold timing failed stays unconfirmed
/// (coldTimeMs 0) and is ranked by its warm time like the rest. Returns how many were confirmed.
inline size_t
    applyColdConfirm(std::vector<AutotuneResult>& results,
                     const AutotuneConfig& config,
                     const std::function<bool(const AutotuneResult&)>& isHeuristic,
                     const std::function<std::optional<float>(const AutotuneResult&)>& coldTime)
{
    size_t confirmed = 0;
    for(const size_t i : selectColdConfirmCandidates(
            results, config.coldConfirmTopK, config.coldConfirmIncludeHeuristic, isHeuristic))
    {
        const auto t = coldTime(results[i]);
        if(t.has_value() && *t > 0.0f)
        {
            results[i].coldTimeMs = *t;
            ++confirmed;
        }
    }
    return confirmed;
}

/// Whether the heuristic's choice is already within @p capPercent of the fastest warm
/// candidate (robustTimeMs), so no cold confirmation is needed and it stays first. False when
/// @p capPercent <= 0 (cap off), when fewer than two results succeeded, or when the heuristic's
/// candidate is not among the succeeded results.
inline bool heuristicWithinCap(const std::vector<AutotuneResult>& results,
                               double capPercent,
                               const std::function<bool(const AutotuneResult&)>& isHeuristic)
{
    if(capPercent <= 0.0)
    {
        return false;
    }
    size_t succeeded = 0;
    float bestWarm = 0.0f;
    std::optional<float> heuristicWarm;
    for(const auto& r : results)
    {
        if(!r.succeeded)
        {
            continue;
        }
        bestWarm = succeeded == 0 ? r.robustTimeMs : std::min(bestWarm, r.robustTimeMs);
        ++succeeded;
        if(!heuristicWarm && isHeuristic(r))
        {
            heuristicWarm = r.robustTimeMs;
        }
    }
    return succeeded >= 2 && heuristicWarm
           && static_cast<double>(*heuristicWarm)
                  <= static_cast<double>(bestWarm) * (1.0 + capPercent / 100.0);
}

/// The config rankAndSelectWinner should rank with after a cold confirmation: confirmed
/// candidates (coldTimeMs > 0) come first, ordered by cold time, followed by the rest in the
/// order the base ranking (the caller's rankingFn, else minTimeMs) gives them. A non-empty
/// @p pinFirst moves the candidate it accepts ahead of everything (the heuristic kept by
/// heuristicWithinCap). With nothing confirmed and nothing pinned the original config is
/// returned unchanged.
inline AutotuneConfig
    coldConfirmedRankingConfig(AutotuneConfig config,
                               size_t confirmedCount,
                               const std::function<bool(const AutotuneResult&)>& pinFirst = nullptr)
{
    if(confirmedCount == 0 && !pinFirst)
    {
        return config;
    }
    const AutotuneRankingFn base = config.rankingFn;
    config.rankingFn = [base, pinFirst](std::vector<AutotuneResult>& succeeded) {
        if(base)
        {
            base(succeeded);
        }
        else
        {
            std::stable_sort(succeeded.begin(),
                             succeeded.end(),
                             [](const AutotuneResult& a, const AutotuneResult& b) {
                                 return a.minTimeMs < b.minTimeMs;
                             });
        }
        std::stable_sort(succeeded.begin(),
                         succeeded.end(),
                         [](const AutotuneResult& a, const AutotuneResult& b) {
                             const bool ca = a.coldTimeMs > 0.0f;
                             const bool cb = b.coldTimeMs > 0.0f;
                             if(ca != cb)
                             {
                                 return ca;
                             }
                             return ca && a.coldTimeMs < b.coldTimeMs;
                         });
        if(pinFirst)
        {
            std::stable_partition(succeeded.begin(), succeeded.end(), pinFirst);
        }
    };
    return config;
}

} // namespace hipdnn_frontend::autotune::detail
