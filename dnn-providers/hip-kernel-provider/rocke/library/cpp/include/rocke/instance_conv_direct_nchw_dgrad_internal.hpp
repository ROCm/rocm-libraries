/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_nchw_dgrad_internal.hpp -- PRIVATE glue between the
 * native-NCHW dgrad port (conv_direct_nchw_dgrad.cpp) and its tap-GEMM
 * builder (conv_direct_nchw_dgrad_tapgemm.cpp, the port of
 * library/kernels/common/conv_direct_nchw_dgrad_tapgemm.py). Declares no
 * public API.
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_NCHW_DGRAD_INTERNAL_HPP
#define ROCKE_INSTANCE_CONV_DIRECT_NCHW_DGRAD_INTERNAL_HPP

#include <stddef.h>

#include <utility>
#include <vector>

#include "rocke/instance_conv_direct_nchw_dgrad.h"
#include "rocke/ir.h"

namespace rocke_dnd
{

/* Per stride phase, the (tap, d) pairs that reach it. */
using Taps = std::vector<std::vector<std::pair<int, int>>>;

/* phase_taps(n_taps, pad, stride, dil): per stride phase, the (tap, d) pairs
 * that reach it (tap t at filter offset t*dil). Since every pair here has an
 * exact ((ph + pad - t*dil) % stride == 0) division, C++'s truncating `/`
 * agrees with Python's floor `//`. */
inline Taps phase_taps(int n_taps, int pad, int stride, int dil)
{
    Taps out;
    for(int ph = 0; ph < stride; ++ph)
    {
        std::vector<std::pair<int, int>> row;
        for(int t = 0; t < n_taps; ++t)
        {
            int num = ph + pad - t * dil;
            if(num % stride == 0)
            {
                row.push_back({t, num / stride});
            }
        }
        out.push_back(row);
    }
    return out;
}

/* _span(taps): (min, max) of every d over every phase; (0, 0) if empty. */
inline void span(const Taps& taps, int* lo, int* hi)
{
    bool any = false;
    int mn = 0, mx = 0;
    for(const auto& ph : taps)
    {
        for(const auto& td : ph)
        {
            int d = td.second;
            if(!any)
            {
                mn = mx = d;
                any = true;
            }
            else
            {
                if(d < mn)
                {
                    mn = d;
                }
                if(d > mx)
                {
                    mx = d;
                }
            }
        }
    }
    *lo = mn;
    *hi = mx;
}

/* tapgemm_reason(spec): false + the reason when the spec is not a legal
 * tap-GEMM configuration, true (reason untouched) when it is. */
bool tapgemm_ok(const rocke_direct_nchw_dgrad_spec_t* spec, char* reason, size_t reason_cap);

/* tapgemm_lds_bytes(spec). */
long long tapgemm_lds_bytes(const rocke_direct_nchw_dgrad_spec_t* spec);

/* build_nchw_dgrad_tapgemm(spec, arch) into an initialised builder; the spec
 * is already validated. */
rocke_kernel_def_t* build_tapgemm(rocke_ir_builder_t* b,
                                  const rocke_direct_nchw_dgrad_spec_t* spec);

} // namespace rocke_dnd

#endif /* ROCKE_INSTANCE_CONV_DIRECT_NCHW_DGRAD_INTERNAL_HPP */
