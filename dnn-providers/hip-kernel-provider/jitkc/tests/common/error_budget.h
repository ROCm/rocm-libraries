// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The tolerance policy (kb/policy/tolerances.md) and ErrorBudget for the C++ tests.
// ErrorBudget: derived from rocKE library/tests/reference_common/numeric.py.
//
//   double tol = jitkc_test::policy::tolerance(desc, "dot", "f16", K);    // row lookup + sqrt(n / n_ref) scaling
//   jitkc_test::policy::ErrorBudget eb(tol);                              // vs an f64 CPU reference: B = 0
//   bool ok = eb.ok(maxErr);                                            // maxErr = relmax1
//   jitkc_test::policy::ErrorBudget pinned(tol, qualifiedBound);          // vs a pinned object: d < T - B
//
// desc is the kernel's descriptor path. A row in the kernel's own <kernel>.test.json beside it ("tolerances")
// replaces the default row with the same (class, dtype, acc). The default rows come from
// kb/policy/tolerances.json through the generated tolerances.inc (never edit it).
#pragma once

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>

namespace jitkc_test::policy
{

struct Row
{
    const char* cls;
    const char* dtype;
    const char* acc;
    double tol;
    long nRef;
};

inline const Row* rows(size_t* count)
{
    static const Row r[] = {
#include "tolerances.inc"
    };
    *count = sizeof(r) / sizeof(r[0]);
    return r;
}

inline double scaled(double tol, long nRef, long n)
{
    return (nRef > 0 && n > nRef) ? tol * std::sqrt(double(n) / double(nRef)) : tol;
}

/// The kernel's own rows: "tolerances" of <descriptor stem>.test.json (none when the file does not exist).
inline const nlohmann::json& kernelRows(const std::string& descriptor)
{
    static std::map<std::string, nlohmann::json> cache;
    auto it = cache.find(descriptor);
    if(it != cache.end())
        return it->second;
    const std::string suffix = ".jitkcd.json";
    nlohmann::json rows = nlohmann::json::array();
    if(descriptor.size() > suffix.size()
       && descriptor.compare(descriptor.size() - suffix.size(), suffix.size(), suffix) == 0)
    {
        const std::string path
            = descriptor.substr(0, descriptor.size() - suffix.size()) + ".test.json";
        std::ifstream f(path);
        if(f)
        {
            nlohmann::json t = nlohmann::json::parse(f, nullptr, false);
            if(t.is_discarded() || !t.is_object())
            {
                std::fprintf(stderr, "tolerance policy: %s is not a JSON object\n", path.c_str());
                std::abort();
            }
            if(t.contains("tolerances"))
                rows = t["tolerances"];
        }
    }
    return cache[descriptor] = rows;
}

/// The policy tolerance for one kernel (its descriptor path) and (op class, output dtype, accumulation);
/// n = reduction length (0 = unknown). The kernel's own row wins over the default. A missing row aborts: add it,
/// with its derivation, to kb/policy/tolerances.json (a default) or to the kernel's <kernel>.test.json.
inline double tolerance(const std::string& descriptor,
                        const char* cls,
                        const std::string& dtype,
                        long n = 0,
                        const char* acc = nullptr)
{
    for(const auto& r : kernelRows(descriptor))
        if(r.value("class", "") == cls && r.value("dtype", "") == dtype
           && (!acc || r.value("acc", "") == acc))
            return scaled(r.at("tol").get<double>(), r.value("n_ref", 0L), n);
    size_t c;
    const Row* r = rows(&c);
    for(size_t i = 0; i < c; ++i)
        if(!std::strcmp(r[i].cls, cls) && dtype == r[i].dtype
           && (!acc || !std::strcmp(r[i].acc, acc)))
            return scaled(r[i].tol, r[i].nRef, n);
    std::fprintf(stderr,
                 "tolerance policy: no row for class=%s dtype=%s acc=%s for %s "
                 "(kb/policy/tolerances.json or the kernel's .test.json)\n",
                 cls,
                 dtype.c_str(),
                 acc ? acc : "*",
                 descriptor.c_str());
    std::abort();
}

/// Pinned-reference budget: a distance d to a pinned reference whose own error is <= B certifies
/// tolerance T iff d <= limit() < T - B - M. Each subtraction is rounded one step down, so the limit is
/// strictly below the exact remainder.
struct ErrorBudget
{
    double tolerance, baselineBound, margin;
    explicit ErrorBudget(double t, double b = 0.0, double m = 0.0)
        : tolerance(t)
        , baselineBound(b)
        , margin(m)
    {
        if(!(std::isfinite(t) && std::isfinite(b) && std::isfinite(m)) || t <= 0 || b < 0 || m < 0
           || !(limit() > 0))
        {
            std::fprintf(stderr, "ErrorBudget: invalid (T=%g B=%g M=%g)\n", t, b, m);
            std::abort();
        }
    }
    double limit() const
    {
        double r = std::nextafter(tolerance - baselineBound, -INFINITY);
        if(margin > 0)
            r = std::nextafter(r - margin, -INFINITY);
        return r;
    }
    bool ok(double distance) const
    {
        return std::isfinite(distance) && distance >= 0 && distance <= limit();
    }
};

} // namespace jitkc_test::policy
