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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// Measured selection (HIPTENSOR_ALGO_DEFAULT_PATIENT) for any backend: times prepared candidates
// of a problem on buffers of its own, never the caller's.

#ifndef HIPTENSOR_BACKENDS_COMMON_AUTOTUNE_HPP
#define HIPTENSOR_BACKENDS_COMMON_AUTOTUNE_HPP

#include <string>
#include <vector>

#include "backend.hpp"

namespace hiptensor
{
    namespace backend
    {
        struct TimingResult
        {
            int                 winner = -1; // index of the fastest candidate; -1: none timed
            std::vector<double> medianUs; // per candidate; -1 when not timed
            std::string         note; // why candidates were not timed
        };

        // Times `candidates` (prepared for `problem`): scratch tensors sized for the problem
        // (every element 0x3C bytes) and one workspace of the largest candidate's size, scalars
        // of 1, one untimed run each, then `reps` timed runs of each, interleaved, on a stream
        // of its own. The winner has the smallest median. When the buffers do not fit in half of
        // the free device memory, or no candidate launches, nothing is timed (winner -1, the
        // note says why). Errors of the timing launches are cleared before it returns.
        hiptensorStatus_t timeCandidates(Problem const&                       problem,
                                         std::vector<IPrepared const*> const& candidates,
                                         PlanContext const&                   context,
                                         int                                  reps,
                                         TimingResult&                        result);
    } // namespace backend
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_COMMON_AUTOTUNE_HPP
