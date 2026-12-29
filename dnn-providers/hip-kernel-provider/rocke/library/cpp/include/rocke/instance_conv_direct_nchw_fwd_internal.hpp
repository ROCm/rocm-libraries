/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_nchw_fwd_internal.hpp -- PRIVATE glue between the
 * native-NCHW forward port (conv_direct_nchw_fwd.cpp) and its small-K builder
 * (conv_direct_nchw_fwd_smallk.cpp, the port of
 * library/kernels/common/conv_direct_nchw_fwd_smallk.py). Declares no public
 * API.
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_NCHW_FWD_INTERNAL_HPP
#define ROCKE_INSTANCE_CONV_DIRECT_NCHW_FWD_INTERNAL_HPP

#include <stddef.h>

#include "rocke/instance_conv_direct_nchw_fwd.h"
#include "rocke/ir.h"

namespace rocke_dnf
{

/* smallk_reason(spec): false + the reason when the spec is not a legal
 * small-K configuration, true (reason untouched) when it is. */
bool smallk_ok(const rocke_direct_nchw_fwd_spec_t* spec, char* reason, size_t reason_cap);

/* smallk_lds_bytes(spec). */
long long smallk_lds_bytes(const rocke_direct_nchw_fwd_spec_t* spec);

/* build_nchw_fwd_smallk(spec, arch) into an initialised builder; the spec is
 * already validated for `arch`. */
rocke_kernel_def_t*
    build_smallk(rocke_ir_builder_t* b, const rocke_direct_nchw_fwd_spec_t* spec, const char* arch);

} // namespace rocke_dnf

#endif /* ROCKE_INSTANCE_CONV_DIRECT_NCHW_FWD_INTERNAL_HPP */
