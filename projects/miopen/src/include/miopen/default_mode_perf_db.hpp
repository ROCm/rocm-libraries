// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <miopen/config.h>
#include <miopen/logger.hpp>

#include <string>
#include <string_view>

namespace miopen {

/// The perf-db key of a problem without its "deterministic" field: the key that default mode uses
/// for the same problem. It skips the field instead of clearing the attribute, because
/// MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC overrides the attribute.
template <class Problem>
struct DefaultModePerfDbKey
{
    const Problem& problem;

    template <class Self, class Visitor>
    static void VisitAll(Self&& self, const Visitor& f)
    {
        Problem::VisitAll(self.problem, [&](auto&& value, auto&& name) {
            if(!IsDeterministicField(name))
                f(value, name);
        });
    }

    /// DbRecord::SerializeKey() calls this for find-db keys only, but needs it to compile.
    template <class Stream>
    void Serialize(Stream& stream) const
    {
        problem.Serialize(stream);
    }

    /// Whether the key differs from the key of the problem itself.
    bool DiffersFromProblemKey() const
    {
        bool differs = false;
        Problem::VisitAll(problem,
                          [&](auto&&, auto&& name) { differs |= IsDeterministicField(name); });
        return differs;
    }

private:
    static bool IsDeterministicField(std::string_view name) { return name == "deterministic"; }
};

/// Loads the config that default mode has for a deterministic problem in the system perf-db.
///
/// The shipped perf-db has no deterministic records, but many of its configs are deterministic.
/// Call this after the lookup with the problem's own key misses. User records of default mode are
/// not read. A config that the solver rejects for the deterministic problem is expected here, so
/// it does not cause a warning.
///
/// Returns true and sets \p config only for a config that is valid for \p problem.
template <class Solver, class Context, class Problem, class Db, class Config>
bool LoadDefaultModeSystemConfig([[maybe_unused]] const Solver& s,
                                 [[maybe_unused]] const Context& context,
                                 [[maybe_unused]] const Problem& problem,
                                 [[maybe_unused]] Db& db,
                                 [[maybe_unused]] Config& config)
{
// The SQLite perf-db does not separate the modes, so the first lookup already covers both.
#if !(MIOPEN_ENABLE_SQLITE && MIOPEN_USE_SQLITE_PERFDB)
    const DefaultModePerfDbKey<Problem> key{problem};
    if(!key.DiffersFromProblemKey())
        return false;

    const auto load = [&](const std::string& id) {
        Config candidate{};
        if(id.empty() || !db.LoadInstalled(key, id, candidate))
            return false;
        if(!s.IsValidPerformanceConfig(context, problem, candidate))
        {
            MIOPEN_LOG_I2("Perf Db: default-mode record is not valid in deterministic mode: "
                          << id << ": " << candidate);
            return false;
        }
        MIOPEN_LOG_I2("Perf Db: default-mode system record loaded: " << id);
        config = candidate;
        return true;
    };
    return load(s.SolverDbId()) || load(s.AltSolverDbId());
#else
    return false;
#endif
}

} // namespace miopen
