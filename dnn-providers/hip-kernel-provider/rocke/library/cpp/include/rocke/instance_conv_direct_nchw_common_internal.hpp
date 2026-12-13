// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_direct_nchw_common_internal.hpp -- what the native-NCHW direct
 * conv C++ ports share: the C++ twin of
 * library/kernels/common/conv_direct_nchw_common.py.
 *
 * The forward (conv_direct_nchw_fwd.cpp) and dgrad (conv_direct_nchw_dgrad.cpp)
 * ports use the same MFMA atom table, problem guards, tile / wave / chunk
 * checks and arch checks; the wgrad port (conv_direct_nchw_wgrad.cpp) shares
 * the masked-access offset and the halo load width. Everything here is
 * host-side spec validation and geometry; nothing emits IR, so byte identity
 * is unaffected by where it lives. Internal: not part of the public C API.
 */
#pragma once

#include <stdint.h>
#include <string.h>

#include "rocke/arch_target.h"
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_direct_conv_problem_* */
#include "rocke/instance_conv_direct_nongrouped_internal.hpp" /* OOB base, atom table */
#include "rocke/instance_conv_direct_wgrad_internal.hpp" /* problem_dtype_ok */

namespace rocke_dnchw
{

/* Elements in 16 bytes of a 16-bit dtype: one aligned run along w (ALIGN). */
constexpr int kAlign = 8;
/* Masked accesses are redirected to this byte offset, past every operand's
 * num_records (reads zero, writes dropped): conv_direct_nongrouped's. */
constexpr int32_t kOobBase = ROCKE_DCONV_NONGROUPED_OOB_BASE;

/* One entry of conv_direct_nongrouped's atom table: name -> (tile, K, frag)
 * and the f16 / bf16 MFMA emitters. */
using Atom = rocke_dconv_nongrouped_atom_t;

inline bool atom_lookup(const char* atom, Atom* out)
{
    const Atom* a = rocke_dconv_nongrouped_atom_lookup(atom);
    if(a == NULL)
    {
        return false;
    }
    *out = *a;
    return true;
}

/* The MFMA emitter of `atom` for the 16-bit storage type (bf16 or f16). */
inline rocke_dconv_nongrouped_mfma_fn atom_mfma(const char* atom, bool bf16)
{
    const Atom* a = rocke_dconv_nongrouped_atom_lookup(atom);
    return bf16 ? a->bf16 : a->f16;
}

/* halo_vec: the smallest power of two >= h, at least one dword. */
inline int halo_vec(int h)
{
    int v = 2;
    while(v < h)
    {
        v *= 2;
    }
    return v;
}

/* max_operand_bytes: bytes of the largest operand (activations, weights,
 * output) of the dense problem p. */
inline long long max_operand_bytes(const rocke_direct_conv_problem_t* p, long long eb = 2)
{
    long long total_c = rocke_direct_conv_problem_total_c(p);
    long long total_k = rocke_direct_conv_problem_total_k(p);
    long long Ho = rocke_direct_conv_problem_Ho(p);
    long long Wo = rocke_direct_conv_problem_Wo(p);
    long long big = eb * p->N * total_c * p->H * p->W;
    long long b2 = eb * total_c * total_k * p->KH * p->KW;
    long long b3 = eb * p->N * total_k * Ho * Wo;
    if(b2 > big)
    {
        big = b2;
    }
    if(b3 > big)
    {
        big = b3;
    }
    return big;
}

/* check_positive: false + "<name> must be a positive integer (got <v>)" for the
 * first knob below 1. Every tile, wave and chunk knob is a divisor somewhere in
 * the derived geometry, so validators call this before computing any of it. */
struct PositiveKnob
{
    const char* name;
    int value;
};

template <size_t N>
inline bool check_positive(const PositiveKnob (&knobs)[N], char* reason, size_t reason_cap)
{
    for(const PositiveKnob& k : knobs)
    {
        if(k.value < 1)
        {
            rocke_spec_set_reasonf(
                reason, reason_cap, "%s must be a positive integer (got %d)", k.name, k.value);
            return false;
        }
    }
    return true;
}

/* check_nchw_problem: 16-bit storage, one group, no dilation, stride 1 or 2. */
inline bool
    check_nchw_problem(const rocke_direct_conv_problem_t* p, char* reason, size_t reason_cap)
{
    if(!rocke_dwg::problem_dtype_ok(p))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "unsupported dtype %s (16-bit storage only)", p->dtype);
        return false;
    }
    if(p->groups != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "groups==1 only");
        return false;
    }
    if(p->dil_h != 1 || p->dil_w != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "dilation is not supported");
        return false;
    }
    if(p->stride != 1 && p->stride != 2)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "stride %d not supported (1 or 2)", p->stride);
        return false;
    }
    return true;
}

/* NchwMfmaTiling.check_tiling: the tile / wave / chunk checks of the forward
 * and dgrad specs once the atom is known, in Python's order. m_name / m_tile is
 * the output-channel tile ("tile_k" forward, "tile_c" dgrad). */
inline bool check_tiling(const Atom& a,
                         int tile_i,
                         int tile_j,
                         const char* m_name,
                         int m_tile,
                         int ck,
                         int waves_m,
                         int waves_n,
                         int stage_group,
                         int lds_pad,
                         char* reason,
                         size_t reason_cap)
{
    int t = a.tile;
    if(tile_j % t != 0 || tile_j % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "tile_j must be a multiple of %d and %d", t, kAlign);
        return false;
    }
    if(m_tile % t != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "%s must be a multiple of %d", m_name, t);
        return false;
    }
    if((m_tile / t) % waves_m != 0)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "%s / atom not divisible by waves_m", m_name);
        return false;
    }
    if(tile_i % waves_n != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "tile_i not divisible by waves_n");
        return false;
    }
    if(ck % a.k != 0 || ck % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "ck must be a multiple of %d and %d", a.k, kAlign);
        return false;
    }
    if((stage_group != 1 && stage_group != 2 && stage_group != 4 && stage_group != 8)
       || ck % stage_group != 0)
    {
        rocke_spec_set_reason(reason, reason_cap, "stage_group must be 1/2/4/8 and divide ck");
        return false;
    }
    if(lds_pad < 0 || lds_pad % kAlign != 0)
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "lds_pad must be a non-negative multiple of %d", kAlign);
        return false;
    }
    return true;
}

/* mfma_arch_reason: whether target can run an already-validated forward /
 * dgrad spec (its atom, wave size, block size and LDS). */
inline bool mfma_arch_check(const rocke_arch_target_t* target,
                            const char* arch,
                            const char* atom_name,
                            const Atom& atom,
                            bool bf16,
                            int wave_size,
                            int threads_per_block,
                            long long lds_bytes,
                            char* reason,
                            size_t reason_cap)
{
    const char* ab = bf16 ? "bf16" : "f16";
    if(!rocke_mma_catalog_has_shape(
           &target->mma, "mma", ab, ab, "fp32", atom.tile, atom.tile, atom.k))
    {
        rocke_spec_set_reasonf(reason, reason_cap, "missing mfma %s %s on %s", atom_name, ab, arch);
        return false;
    }
    if(wave_size != target->wave_size)
    {
        rocke_spec_set_reason(reason, reason_cap, "wave size mismatch");
        return false;
    }
    if(threads_per_block > rocke_arch_max_threads_per_block(target))
    {
        rocke_spec_set_reason(reason, reason_cap, "too many threads for arch");
        return false;
    }
    if(!rocke_arch_fits_lds(target, lds_bytes))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "LDS %lld B exceeds %d B", lds_bytes, target->lds_capacity_bytes);
        return false;
    }
    return true;
}

} // namespace rocke_dnchw
