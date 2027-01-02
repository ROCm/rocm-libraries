/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#ifndef HIPTENSOR_TEST_CONTRACTION_PERF_MODEL_HPP
#define HIPTENSOR_TEST_CONTRACTION_PERF_MODEL_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace hiptensor
{
    namespace test
    {
        // One tensor of a contraction: its modes, their extents and strides (strides empty
        // for a packed tensor whose first mode is fastest), and its element size in bytes.
        struct ContractionOperand
        {
            std::vector<int32_t> modes;
            std::vector<size_t>  lengths;
            std::vector<size_t>  strides;
            size_t               elementBytes = 0;
        };

        // FLOPs, bytes and problem class of D = alpha * A * B + beta * C, derived from the
        // modes rather than from their position, so any mode order is accounted for.
        struct ContractionPerf
        {
            double      flops            = 0.0; // 2 (real) or 8 (complex) per multiply-add
            size_t      contractedLength = 1; // product of the contracted extents (K)
            uint64_t    bytesMoved       = 0; // A + B + D, plus C when beta is not zero
            uint64_t    footprintBytes   = 0; // A + B + D, plus C when the problem has one
            std::string problemClass;
        };

        namespace detail
        {
            inline size_t elementCount(ContractionOperand const& t)
            {
                return std::accumulate(
                    t.lengths.begin(), t.lengths.end(), size_t{1}, std::multiplies<size_t>());
            }

            // Modes ordered from fastest to slowest varying.
            inline std::vector<int32_t> fastestFirst(ContractionOperand const& t)
            {
                if(t.strides.size() != t.modes.size())
                {
                    return t.modes;
                }
                std::vector<size_t> order(t.modes.size());
                std::iota(order.begin(), order.end(), size_t{0});
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return t.strides[a] < t.strides[b];
                });
                std::vector<int32_t> modes;
                for(auto i : order)
                {
                    modes.push_back(t.modes[i]);
                }
                return modes;
            }

            inline bool contains(std::vector<int32_t> const& modes, int32_t mode)
            {
                return std::find(modes.begin(), modes.end(), mode) != modes.end();
            }

            // The modes of `ordered` that belong to `group`, keeping their order.
            inline std::vector<int32_t> keep(std::vector<int32_t> const& ordered,
                                             std::vector<int32_t> const& group)
            {
                std::vector<int32_t> result;
                for(auto mode : ordered)
                {
                    if(contains(group, mode))
                    {
                        result.push_back(mode);
                    }
                }
                return result;
            }

            // True when `ordered` is `first` followed by `second`.
            inline bool isConcat(std::vector<int32_t> const& ordered,
                                 std::vector<int32_t> const& first,
                                 std::vector<int32_t> const& second)
            {
                std::vector<int32_t> joined(first);
                joined.insert(joined.end(), second.begin(), second.end());
                return ordered == joined;
            }

            // True when `ordered` is made of the two groups, each contiguous, in either order.
            inline bool isTwoBlocks(std::vector<int32_t> const& ordered,
                                    std::vector<int32_t> const& x,
                                    std::vector<int32_t> const& y)
            {
                return isConcat(ordered, x, y) || isConcat(ordered, y, x);
            }
        } // namespace detail

        // Problem classes, from easiest to hardest to map onto a GEMM:
        //  - "canonical":        A = [M, K], B = [N, K], D = [M, N] (fastest mode first), the
        //                        layout hipTensor documents; it flattens to one GEMM directly.
        //  - "gemm-transposed":  every tensor is two contiguous blocks of mode groups in the same
        //                        order in every tensor, so it flattens to one GEMM with
        //                        transposes and no data permutation.
        //  - "interleaved":      it does not flatten, but the fastest modes of A, B and D can be
        //                        the GEMM modes of a loop over GEMMs.
        //  - "stride1-conflict": two tensors have different fastest modes from the same group
        //                        (M, N or K), so no loop over GEMMs can keep unit stride in all
        //                        three tensors (the "LoG impossible" contractions of TCCG).
        //  - "other":            modes outside the M/N/K groups (e.g. batched modes).
        inline std::string classifyContraction(ContractionOperand const& a,
                                               ContractionOperand const& b,
                                               ContractionOperand const& d)
        {
            using detail::contains;
            using detail::keep;

            std::vector<int32_t> m, n, k;
            for(auto mode : a.modes)
            {
                bool inB = contains(b.modes, mode);
                bool inD = contains(d.modes, mode);
                if(inD && !inB)
                    m.push_back(mode);
                else if(inB && !inD)
                    k.push_back(mode);
                else
                    return "other";
            }
            for(auto mode : b.modes)
            {
                bool inA = contains(a.modes, mode);
                bool inD = contains(d.modes, mode);
                if(inD && !inA)
                    n.push_back(mode);
                else if(!(inA && !inD))
                    return "other";
            }
            for(auto mode : d.modes)
            {
                if(!contains(m, mode) && !contains(n, mode))
                    return "other";
            }

            auto orderA = detail::fastestFirst(a);
            auto orderB = detail::fastestFirst(b);
            auto orderD = detail::fastestFirst(d);

            // Each group keeps one order across the tensors that hold it.
            auto mA = keep(orderA, m), mD = keep(orderD, m);
            auto nB = keep(orderB, n), nD = keep(orderD, n);
            auto kA = keep(orderA, k), kB = keep(orderB, k);

            if(detail::isConcat(orderA, mA, kA) && detail::isConcat(orderB, nB, kB)
               && detail::isConcat(orderD, mD, nD) && mA == mD && nB == nD && kA == kB)
            {
                return "canonical";
            }

            if(detail::isTwoBlocks(orderA, mA, kA) && detail::isTwoBlocks(orderB, nB, kB)
               && detail::isTwoBlocks(orderD, mD, nD) && mA == mD && nB == nD && kA == kB)
            {
                return "gemm-transposed";
            }

            auto groupOf = [&](int32_t mode) {
                return contains(m, mode) ? 'm' : contains(n, mode) ? 'n' : 'k';
            };
            auto conflict = [&](std::vector<int32_t> const& x, std::vector<int32_t> const& y) {
                return !x.empty() && !y.empty() && groupOf(x.front()) == groupOf(y.front())
                       && x.front() != y.front();
            };
            if(conflict(orderA, orderB) || conflict(orderA, orderD) || conflict(orderB, orderD))
            {
                return "stride1-conflict";
            }
            return "interleaved";
        }

        // c is the C tensor, or nullptr for a scale contraction (D = alpha * A * B).
        inline ContractionPerf contractionPerf(ContractionOperand const& a,
                                               ContractionOperand const& b,
                                               ContractionOperand const* c,
                                               ContractionOperand const& d,
                                               bool                      isComplex,
                                               bool                      betaIsZero)
        {
            ContractionPerf perf;

            // Every distinct mode is one loop of the contraction: FLOPs = 2 x the product of
            // all distinct extents (x4 again for complex, whose multiply-add is 8 real FLOPs).
            std::map<int32_t, size_t> extents;
            for(auto const* t : {&a, &b, &d})
            {
                for(size_t i = 0; i < t->modes.size() && i < t->lengths.size(); ++i)
                {
                    extents[t->modes[i]] = t->lengths[i];
                }
            }
            double loopLength = 1.0;
            for(auto const& [mode, extent] : extents)
            {
                loopLength *= static_cast<double>(extent);
                if(detail::contains(a.modes, mode) && detail::contains(b.modes, mode)
                   && !detail::contains(d.modes, mode))
                {
                    perf.contractedLength *= extent;
                }
            }
            perf.flops = (isComplex ? 8.0 : 2.0) * loopLength;

            auto bytes = [](ContractionOperand const& t) {
                return static_cast<uint64_t>(detail::elementCount(t)) * t.elementBytes;
            };
            uint64_t abd        = bytes(a) + bytes(b) + bytes(d);
            uint64_t cBytes     = (c != nullptr) ? bytes(*c) : 0;
            perf.bytesMoved     = abd + (betaIsZero ? 0 : cBytes);
            perf.footprintBytes = abd + cBytes;
            perf.problemClass   = classifyContraction(a, b, d);
            return perf;
        }

    } // namespace test
} // namespace hiptensor

#endif // HIPTENSOR_TEST_CONTRACTION_PERF_MODEL_HPP
