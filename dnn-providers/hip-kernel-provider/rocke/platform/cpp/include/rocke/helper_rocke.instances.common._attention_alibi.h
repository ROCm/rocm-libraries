/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/helper_rocke.instances.common._attention_alibi.h -- C port of the
 * ALiBi helpers of library/kernels/common/_attention_alibi.py used by the
 * unified tiled attention kernels.
 *
 *   Python (_attention_alibi.py)                    C (this header)
 *   ----------------------------------------------  ----------------------------
 *   ALIBI_MODES[mode]                           rocke_attn_alibi_mode_token(mode)
 *   check_alibi_mode(mode, use_alibi=..., ...)      rocke_attn_alibi_check_mode(mode, ..., msg, cap)
 *   alibi_mask_reason(use_alibi=..., ...)           rocke_attn_alibi_mask_reason(alibi, sinks, lse, tl)
 *   alibi_slope(b, head, num_heads=H, slopes=p)     rocke_attn_alibi_slope(b, head, H, p)
 *   alibi_slope_log2(b, head, num_heads=H, ...)     rocke_attn_alibi_slope_log2(b, head, H, p)
 *   alibi_tile_key_offset(i)                        rocke_attn_alibi_tile_key_offset(i)
 *   alibi_tile_base(b, s, k0, lk, a)                rocke_attn_alibi_tile_base(b, s, k0, lk, a)
 *   alibi_tile_term(b, s, base, c)                  rocke_attn_alibi_tile_term(b, s, base, c)
 *   alibi_tile_bias(b, s, k0, lk, a, n_sub)         rocke_attn_alibi_tile_bias(b, s, k0, lk, a, n_sub, out)
 *   alibi_invariant_lane_terms(b, s, lane_key)      rocke_attn_alibi_invariant_lane_terms(b, s, lane_key, out)
 *   alibi_invariant_tile_offsets(b, s, k0, a0, n)   rocke_attn_alibi_invariant_tile_offsets(b, s, k0, a0, n, out)
 *
 * Only the runtime (i32 value) head count is ported: the tiled kernels read the
 * head count as a kernel argument, and the dense kernels that bake it have no
 * hand-written C++ twin. The emitted op sequence (constants included) matches
 * the Python helper exactly, so callers stay byte-identical with their Python
 * kernels.
 */
#ifndef ROCKE_HELPER_ROCKE_INSTANCES_COMMON__ATTENTION_ALIBI_H
#define ROCKE_HELPER_ROCKE_INSTANCES_COMMON__ATTENTION_ALIBI_H

#include "rocke/ir.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* slope(head) as f32. ``slopes`` is the alibi_slopes_ptr kernel argument: a
 * non-null pointer gives slopes[head] (fp32, one per query head, 0 past
 * ``num_heads``), a null one hipDNN's built-in slope of ``head`` among
 * ``num_heads`` query heads (SdpaSemanticsRegister SEM-021), chosen at run time
 * by a uniform branch. ``num_heads`` is the i32 query head count kernel
 * argument. */
rocke_value_t* rocke_attn_alibi_slope(rocke_ir_builder_t* b,
                                      rocke_value_t* head,
                                      rocke_value_t* num_heads,
                                      rocke_value_t* slopes);

/* The kernel-name token of an ALiBi mode ("pre_qk" -> "pre", "post_qk" ->
 * "post", "pre_qk_invariant" -> "prei", "post_score" -> "posts"), NULL for any
 * other string. The modes
 * are described at ALIBI_MODES in the Python helper. */
const char* rocke_attn_alibi_mode_token(const char* mode);

/* The tiled 2D spec check of ``mode`` (NULL or "auto" = the path's pick): NULL when
 * it passes, else ``msg`` holding the Python check_alibi_mode message.
 * ``score_bias_kinds`` names the path's
 * score biases in the message ("QQ", "QQ or additive"). */
const char* rocke_attn_alibi_check_mode(const char* mode,
                                        bool use_alibi,
                                        bool has_softcap,
                                        bool has_score_bias,
                                        const char* score_bias_kinds,
                                        bool non_transposed_32x32,
                                        bool transposed_mask_limit,
                                        char* msg,
                                        size_t msg_cap);

/* NULL when ALiBi combines with the sinks and LSE output asked for, else the
 * Python alibi_mask_reason message (a static string): both need the top-left
 * diagonal. */
const char* rocke_attn_alibi_mask_reason(bool use_alibi,
                                         bool use_sinks,
                                         bool emit_lse,
                                         bool causal_top_left);

/* slope(head) * log2(e): the slope in log2-domain score units. */
rocke_value_t* rocke_attn_alibi_slope_log2(rocke_ir_builder_t* b,
                                           rocke_value_t* head,
                                           rocke_value_t* num_heads,
                                           rocke_value_t* slopes);

/* Key offset of accumulator element i (0..15) within its 32-key block in the
 * transposed 32x32 MFMA C layout, the lane's (lane / 32) * 4 not included. */
int rocke_attn_alibi_tile_key_offset(int i);

/* slope * (tile_key0 + lane_key_off - anchor): the term of the lane's first key
 * in a KV tile (transposed 32x32 C layout, lane_key_off = (lane / 32) * 4). */
rocke_value_t* rocke_attn_alibi_tile_base(rocke_ir_builder_t* b,
                                          rocke_value_t* slope,
                                          rocke_value_t* tile_key0,
                                          rocke_value_t* lane_key_off,
                                          rocke_value_t* anchor);

/* The term c keys past base's key: one FMA against a compile-time offset (base
 * itself for c == 0). */
rocke_value_t* rocke_attn_alibi_tile_term(rocke_ir_builder_t* b,
                                          rocke_value_t* slope,
                                          rocke_value_t* base,
                                          int c);

/* slope * (key - anchor) for one KV tile in the transposed 32x32 MFMA C layout:
 * out[nsub * 16 + i] for the key ``tile_key0 + lane_key_off + nsub * 32 +
 * rocke_attn_alibi_tile_key_offset(i)``. ``out`` holds n_sub * 16 values, in the units
 * of ``slope``. */
void rocke_attn_alibi_tile_bias(rocke_ir_builder_t* b,
                                rocke_value_t* slope,
                                rocke_value_t* tile_key0,
                                rocke_value_t* lane_key_off,
                                rocke_value_t* anchor,
                                int n_sub,
                                rocke_value_t** out);

/* pre_qk_invariant: the loop-invariant accumulator seed slope * (lane_key + c_i)
 * for one 32-key sub-block (c_i as in rocke_attn_alibi_tile_bias); lane_key is
 * the lane's key offset minus its query's distance to the wave's first anchor;
 * out[16]. */
void rocke_attn_alibi_invariant_lane_terms(rocke_ir_builder_t* b,
                                           rocke_value_t* slope,
                                           rocke_value_t* lane_key,
                                           rocke_value_t** out);

/* pre_qk_invariant: the wave-uniform offset slope * (tile_key0 + 32 n - anchor0)
 * of sub-block n, anchor0 the wave's first anchor; out[n_sub]. Unclamped: added
 * after masking, masked keys' -inf or sentinel scores absorb a positive offset;
 * added in the scale FMA before masking, the mask overwrites those keys. */
void rocke_attn_alibi_invariant_tile_offsets(rocke_ir_builder_t* b,
                                             rocke_value_t* slope,
                                             rocke_value_t* tile_key0,
                                             rocke_value_t* anchor0,
                                             int n_sub,
                                             rocke_value_t** out);

#ifdef __cplusplus
}
#endif

#endif /* ROCKE_HELPER_ROCKE_INSTANCES_COMMON__ATTENTION_ALIBI_H */
