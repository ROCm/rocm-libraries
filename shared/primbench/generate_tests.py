#!/usr/bin/env python3

# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# This script generates C++ test cases for primbench its math functions, which it outputs to test_math.cpp.
# The tests assert that the C++ math functions generate roughly the same values as numpy/scipy.
#
# All primbench math functions are tested:
# - get_mean()
# - get_stddev()
# - get_cv()
# - get_entropy()
# - get_ordinary_least_squares()
#
# Run with:
# python generate_tests.py
# hipcc -o test_math test_math.cpp -I. -lamd_smi && ./test_math

import math
import random
import statistics
from typing import List, Tuple
import numpy as np
from scipy.stats import entropy


RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def cpp_vector(values: List[float]) -> str:
    return "{" + ", ".join(f"{v:.17g}" for v in values) + "}"

def approx(value: float) -> str:
    if math.isnan(value):
        return "std::numeric_limits<double>::quiet_NaN()"
    if math.isinf(value):
        return "std::numeric_limits<double>::infinity()"
    return f"{value:.17g}"

def get_mean(times: List[float]) -> float:
    return statistics.mean(times)

def get_stddev(times: List[float]) -> float:
    return statistics.stdev(times)

def get_cv(times: List[float], stddev: float, mean: float) -> float:
    return stddev / mean if len(times) >= 2 and abs(mean) >= 1e-12 else 0.0

def get_entropy(times: List[float], bin_size: float, median: float, limit: int) -> float:
    times = times[:limit]
    start = median - bin_size / 2
    k_min = np.floor((min(times) - start) / bin_size)
    k_max = np.ceil((max(times) - start) / bin_size)

    bins = start + np.arange(k_min, k_max + 1) * bin_size
    hist, _ = np.histogram(times, bins=bins)
    p = hist / hist.sum()

    H = entropy(p, base=2)
    return float(H)

def get_ordinary_least_squares(y):
    # Fit a polynomial of degree 1 (a line)
    slope, intercept = np.polyfit(np.arange(len(y)), y, 1)
    return float(slope), float(intercept)

def generate_test_case(values: List[float], bin_size: float, limit: int) -> str:
    values = np.asarray(values, dtype=float)
    mean = get_mean(values)
    stddev = get_stddev(values)
    cv = get_cv(values, stddev, mean)
    entropy = get_entropy(values, bin_size, mean, limit)

    slope, intercept = get_ordinary_least_squares(values)

    vec = cpp_vector(values)

    return f"""
    {{
        const std::vector<double> values = {vec};

        assert(approx_equal(subject.get_mean(values), {approx(mean)}));

        assert(approx_equal(subject.get_stddev(values), {approx(stddev)}));

        assert(approx_equal(
            subject.get_cv(values, {approx(stddev)}, {approx(mean)}),
            {approx(cv)}
        ));

        assert(approx_equal(
            subject.get_entropy(values, {approx(mean)}, {bin_size}, {limit}),
            {approx(entropy)}
        ));

        const auto [slope, intercept] =
            subject.get_ordinary_least_squares(
                values,
                {approx(mean)}
            );

        assert(approx_equal(slope, {approx(slope)}));
        assert(approx_equal(intercept, {approx(intercept)}));
    }}
    """.strip()

def main() -> None:
    test_cases = []

    # Uniform random distribuion
    test_cases.append(
        (
            [random.uniform(0.0, 100.0) for _ in range(16)]
        )
    )

    # Gaussian random distribuion
    test_cases.append(
        (
            [random.gauss(50.0, 15.0) for _ in range(32)]
        )
    )

    # Increasing sequence
    test_cases.append(
        (
            [float(i) for i in range(1, 21)]
        )
    )

    # Uniform values
    test_cases.append(
        (
            [1.0]*5
        )
    )

    with open("test_math.cpp", "w") as file:
        file.write("""#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <limits>
#include <numeric>
#include "primbench.hpp"

/*
* This file contains runtime tests for the mathematical functions in primbench.
* These tests are designed to verify the correctness of the mathematical computations by comparing the results to the expected results of numpy and scipy.
*/

// Test helper: Approximate floating-point equality
bool approx_equal(double a, double b, double epsilon = 0.0001)
{
    if(std::abs(a - b) < epsilon) {
        return true;
    }
    else {
        std::printf("Values not approximately equal: %f vs %f\\n", a, b);
        return false;
    }
}

primbench::state setup_state()
{
    primbench::settings settings;
    primbench::detail::cache_thrasher cache(1 * primbench::KiB);
    primbench::detail::stream_blocker blocker(primbench::default_stream,
                                            settings.stream_blocking_timeout_secs);

    return primbench::state("math_tests",
                            primbench::json{},
                            0,
                            1,
                            primbench::default_stream,
                            primbench::detail::logger::instance(),
                            blocker,
                            settings,
                            primbench::flags::none,
                            0,
                            0,
                            false,
                            cache);
}

int main()
{
    auto subject = setup_state();

            // Automatically generated by generate_tests.py :
    """)
        for values in test_cases:
             # Test a random limit
             limit = random.randint(1, len(values))
             file.write(generate_test_case(values, 0.1, limit))
        file.write("""
    std::printf("All tests passed.\\n");
}""");
        file.close()

if __name__ == "__main__":
    main()