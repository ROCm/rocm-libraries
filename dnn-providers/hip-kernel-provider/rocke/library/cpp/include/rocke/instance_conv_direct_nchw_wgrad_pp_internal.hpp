/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_nchw_wgrad_pp_internal.hpp -- PRIVATE entry points
 * of the C++ port of library/kernels/common/conv_direct_nchw_wgrad_pp.py (the
 * row-pipelined `pp` mode of DirectNchwWgradSpec), shared by
 * conv_direct_nchw_wgrad.cpp (validation, LDS size, dispatch) and
 * conv_direct_nchw_wgrad_pp.cpp (the builder). Declares no public API.
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_NCHW_WGRAD_PP_INTERNAL_HPP
#define ROCKE_INSTANCE_CONV_DIRECT_NCHW_WGRAD_PP_INTERNAL_HPP

#include <stddef.h>

#include "rocke/arch_target.h"
#include "rocke/instance_conv_direct_nchw_wgrad.h"
#include "rocke/ir.h"

namespace rocke_dnwpp
{

/* pp_validate(spec): false + Python's ValueError text on the first check that
 * fails, in Python's order. */
bool validate(const rocke_direct_nchw_wgrad_spec_t* s, char* reason, size_t reason_cap);

/* pp_lds_bytes(spec); call after validate() succeeded. */
long long lds_bytes(const rocke_direct_nchw_wgrad_spec_t* s);

/* build_direct_conv_nchw_wgrad_pp(spec, arch) into an initialised builder;
 * call after the spec passed rocke_direct_nchw_wgrad_is_valid_spec for the
 * arch of `target`. */
rocke_kernel_def_t* build(rocke_ir_builder_t* b,
                          const rocke_direct_nchw_wgrad_spec_t* s,
                          const rocke_arch_target_t* target);

} // namespace rocke_dnwpp

#endif /* ROCKE_INSTANCE_CONV_DIRECT_NCHW_WGRAD_PP_INTERNAL_HPP */
