// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// tests/common/error_budget.h on the host: the error reduction the GPU tests use (policy::maxErr) and
// ErrorBudget::ok must fail a NaN error. The GPU tests fill outputs with hipMemset(0x7f) before a launch, and
// read as f16 that pattern (0x7f7f) is a NaN, so an output the kernel never wrote must fail the comparison.
#include "common/error_budget.h"
#include "core/portable_math.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace
{

int g_failures = 0;

void check(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    g_failures += static_cast<int>(!ok);
}

/// The reduction of conv_ref.h's convMaxErr and the rmsnorm/conv fusion tests, over host values.
double relMax(const std::vector<double>& got, const std::vector<double>& ref)
{
    double e = 0;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        e = jitkc_test::policy::maxErr(
            e, std::fabs(got[i] - ref[i]) / std::max(1.0, std::fabs(ref[i])));
    }
    return e;
}

} // namespace

int main()
{
    using jitkc_test::policy::ErrorBudget;
    using jitkc_test::policy::maxErr;
    const ErrorBudget budget(0.004);
    const double poison = jitkc::halfBitsToFloat(0x7f7f);
    check(std::isnan(poison), "f16 0x7f7f (the 0x7f poison fill) is a NaN");

    const std::vector<double> ref = {1.0, 2.0, -3.0, 0.5};
    check(budget.ok(relMax({1.0, 2.0, -3.0, 0.5}, ref)), "exact outputs pass");
    check(budget.ok(relMax({1.001, 2.0, -3.0, 0.5}, ref)), "an error inside the budget passes");
    check(!budget.ok(relMax({1.1, 2.0, -3.0, 0.5}, ref)), "an error over the budget fails");
    check(!budget.ok(relMax({1.0, poison, poison, poison}, ref)),
          "unwritten (poisoned) f16 outputs fail");
    check(!budget.ok(relMax({NAN, 2.0, -3.0, 0.5}, ref)), "a NaN first output fails");
    check(!budget.ok(relMax({1.0, 2.0, -3.0, NAN}, ref)), "a NaN last output fails");
    check(!budget.ok(relMax({1.0, 2.0, -3.0, 0.5}, {1.0, NAN, -3.0, 0.5})),
          "a NaN reference fails");
    check(!budget.ok(relMax({1.0, INFINITY, -3.0, 0.5}, ref)), "an infinite output fails");
    check(std::isinf(maxErr(maxErr(0.0, NAN), 0.5)), "a NaN error stays in the maximum");
    check(maxErr(0.25, 0.5) == 0.5 && maxErr(0.5, 0.25) == 0.5,
          "maxErr is the maximum of finite errors");

    // The per-element form test_rmsnorm uses: !(err <= tol) fails a NaN error.
    const double tol = budget.limit();
    const double nanErr = std::fabs(poison - 1.0);
    check(!(nanErr <= tol), "a per-element NaN error is over the tolerance");

    std::printf("%s (%d failures)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
