/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_wmma_rdna_internal.h -- PRIVATE port of
 * library/kernels/common/conv_wmma_rdna.py: the 16x16x16 WMMA atom and the
 * register-staged LDS accesses of the wave32 WMMA direct families on RDNA
 * (forward: conv_direct_fwd_wmma.cpp, conv_fwd_small_wmma.cpp,
 * conv_direct_fwd_gstream_wmma.cpp, conv_direct_fwd_tapouter_wmma.cpp and
 * the gate in conv_fwd_wmma_gate.cpp; dgrad: conv_direct_dgrad_wmma.cpp,
 * conv_dgrad_patch_wmma.cpp and conv_dgrad_smallc_wmma.cpp). Declares no
 * public API.
 *
 *   Python (conv_wmma_rdna.py)              C++ (this header)
 *   --------------------------------------  ---------------------------------
 *   OOB_VOFF                                ROCKE_RDNA_OOB_VOFF
 *   RDNA_WMMA_K                             ROCKE_RDNA_WMMA_K
 *   RDNA_LDS_BYTES                          ROCKE_RDNA_LDS_BYTES
 *   RDNA_STAGED_FAMILIES[target_family]     rocke_rdna_wmma_frag (0: no row)
 *   rdna_wmma_reason(target, arch, dtype)   rocke_rdna_wmma_ok
 *   rdna_wmma_atom(arch, dtype).op          rocke_rdna_wmma_op_id
 *   RdnaWmmaAtom.split_k                    frag == 8
 *   RdnaWmmaAtom.rows_interleaved           frag == 16
 *   read_frag(b, smem, c0, addr, io_type,   rocke_rdna_read_frag
 *             frag)
 *   stage_acc(b, smem, c0, row_base, col0,  rocke_rdna_stage_acc
 *             lhalf, val, interleaved)
 *   transpose8(b, rows, elem)               rocke_rdna_transpose8
 *
 * The ops are emitted in the Python order (byte identity).
 */
#ifndef ROCKE_INSTANCE_CONV_WMMA_RDNA_INTERNAL_H
#define ROCKE_INSTANCE_CONV_WMMA_RDNA_INTERNAL_H

#include <stddef.h>

#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_t */
#include "rocke/ir.h" /* rocke_ir_builder_t */

/* Byte offset of a masked lane's buffer access: past any tensor the
 * validators admit (< 2**31 bytes), with room for a uniform offset (no 32-bit
 * wrap), so the buffer returns zeros for a load and drops a store. */
#define ROCKE_RDNA_OOB_VOFF (-2147483647LL - 1)
/* K of the RDNA fp16 / bf16 WMMA atom. */
#define ROCKE_RDNA_WMMA_K 16
/* LDS of one workgroup on RDNA. */
#define ROCKE_RDNA_LDS_BYTES 65536

/* A / B halves per lane of the 16x16x16 atom on `target` when its family has
 * a register-staged layout row (gfx12_rdna: 8, the lane halves split K;
 * gfx11_rdna: 16, the lane halves repeat K and the accumulator rows
 * interleave), else 0. */
int rocke_rdna_wmma_frag(const rocke_archtarget_t* target);

/* rdna_wmma_reason: true when `target` has a register-staged 16x16x16 WMMA for
 * conv `dtype`; otherwise writes the reason ("no register-staged WMMA layout
 * on <arch>" or "missing wmma_f32_16x16x16_<ab> on <arch>") and returns
 * false. */
bool rocke_rdna_wmma_ok(const rocke_archtarget_t* target,
                        const char* arch,
                        const char* dtype,
                        char* reason,
                        size_t reason_cap);

/* rdna_wmma_atom(arch, dtype).op: the op id of the 16x16x16 fp32-accumulating
 * WMMA of conv `dtype` on `arch`. Emits no IR; on a missing atom sets the
 * builder error "<who>: no WMMA atom" and returns NULL. */
const char* rocke_rdna_wmma_op_id(rocke_ir_builder_t* b,
                                  const char* dtype,
                                  const char* arch,
                                  const char* who);

/* read_frag: one lane's A / B fragment, the `frag` consecutive halves at LDS
 * element `addr` of `smem` (one 16-byte read for 8, two concatenated for
 * 16). */
rocke_value_t* rocke_rdna_read_frag(rocke_ir_builder_t* b,
                                    rocke_value_t* smem,
                                    rocke_value_t* c0,
                                    rocke_value_t* addr,
                                    const rocke_type_t* io_type,
                                    int frag = 8);

/* stage_acc: store one lane's 8 accumulator rows `val` (already cast to the
 * I/O type) of a 16-row tile whose row 0 is LDS element row_base + col0: rows
 * 8 * lhalf .. + 7 are contiguous, one 16-byte store; with `interleaved`
 * (gfx11_rdna) the rows are 2 * i + lhalf, eight 2-byte stores. */
void rocke_rdna_stage_acc(rocke_ir_builder_t* b,
                          rocke_value_t* smem,
                          rocke_value_t* c0,
                          rocke_value_t* row_base,
                          rocke_value_t* col0,
                          rocke_value_t* lhalf,
                          rocke_value_t* val,
                          bool interleaved = false);

/* transpose8: transpose eight <8 x elem> (2-byte) rows `rows[8]`: out[j] is
 * element j of every row. 32 v_perm_b32: dword e of out[j] pairs element j of
 * rows 2e and 2e + 1. */
void rocke_rdna_transpose8(rocke_ir_builder_t* b,
                           rocke_value_t* const rows[8],
                           const rocke_type_t* elem,
                           rocke_value_t* out[8]);

#endif /* ROCKE_INSTANCE_CONV_WMMA_RDNA_INTERNAL_H */
