// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_direct_nongrouped_internal.hpp -- what the non-grouped direct
 * conv port (conv_direct_nongrouped.cpp) shares with the native-NCHW ports
 * (conv_direct_nchw_{fwd,dgrad,wgrad}.cpp): the masked-access byte offset and
 * the MFMA atom table, the C++ twins of conv_direct_nongrouped.py's _OOB_BASE
 * and _ATOMS. One home, so a new atom reaches every family that reads it.
 * Internal: not part of the public C API.
 */
#pragma once

#include <stddef.h>
#include <string.h>

#include "rocke/ir.h" /* rocke_b_mfma_* */

/* Canonical i32 byte offset for every masked-out buffer access (staging loads
 * and epilogue stores); see the Python `_OOB_BASE` comment. Loop-invariant
 * predication is folded into the base offset, and a buffer access past
 * num_records is dropped (a load returns zero). */
#define ROCKE_DCONV_NONGROUPED_OOB_BASE 0x7F000000

/* ===================================================================== *
 *  Atom table  (Python _ATOMS: name -> (tile, K, frag))
 * ===================================================================== */
typedef rocke_value_t* (*rocke_dconv_nongrouped_mfma_fn)(rocke_ir_builder_t*,
                                                         rocke_value_t*,
                                                         rocke_value_t*,
                                                         rocke_value_t*);

typedef struct rocke_dconv_nongrouped_atom
{
    const char* name;
    int tile; /* MFMA M == N                         */
    int k; /* MFMA K                              */
    int frag; /* elements per lane in an A/B fragment (halves, or floats
               * with fp32 storage)                                      */
    rocke_dconv_nongrouped_mfma_fn f16;
    rocke_dconv_nongrouped_mfma_fn bf16;
} rocke_dconv_nongrouped_atom_t;

inline constexpr rocke_dconv_nongrouped_atom_t k_nongrouped_atoms[] = {
    {"32x32x16", 32, 16, 8, rocke_b_mfma_f32_32x32x16_f16, rocke_b_mfma_f32_32x32x16_bf16},
    {"32x32x8", 32, 8, 4, rocke_b_mfma_f32_32x32x8_f16, rocke_b_mfma_f32_32x32x8_bf16},
    {"16x16x32", 16, 32, 8, rocke_b_mfma_f32_16x16x32_f16, rocke_b_mfma_f32_16x16x32_bf16},
    {"16x16x16", 16, 16, 4, rocke_b_mfma_f32_16x16x16_f16, rocke_b_mfma_f32_16x16x16_bf16},
};

/* The k_nongrouped_atoms entry named `name`, or NULL. */
inline const rocke_dconv_nongrouped_atom_t* rocke_dconv_nongrouped_atom_lookup(const char* name)
{
    if(name == NULL)
    {
        return NULL;
    }
    for(const rocke_dconv_nongrouped_atom_t& a : k_nongrouped_atoms)
    {
        if(strcmp(a.name, name) == 0)
        {
            return &a;
        }
    }
    return NULL;
}
