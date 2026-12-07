// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_implicit_gemm_conv_compute_phase.c -- C99 port of the MFMA/WMMA
 * K-tile compute closures + small math helpers of build_implicit_gemm_conv
 * (rocke/instances/common/conv_implicit_gemm.py).
 *
 * SCOPE (this TU only):
 *   _emit_mfma           (py 637-638)  -> rocke_conv_emit_mfma
 *   _emit_frag_smem_load (py 692-719)  -> rocke_conv_emit_frag_smem_load
 *   emit_wmma_phase      (py 1108-1162)-> rocke_conv_emit_wmma_phase
 *   emit_mfma_phase      (py 1164-1255)-> rocke_conv_emit_mfma_phase
 *
 * Every IR op is emitted in the byte-identical builder-call order of the Python
 * source. Peers (emit_smem_load, descriptors, loaders, k-loop, epilogue) are
 * declared in the internal header and resolved at link time.
 */

#include <stddef.h>
#include <string.h> /* strcmp -- operand dtype string -> transpose-read elem type */

#include "rocke/helper_rocke.helpers.io.h" /* rocke_b_concat_tree */
#include "rocke/helper_rocke.helpers.mfma_gemm_inner.h" /* rocke_lane_decode_t, rocke_decode_mfma_lanes */
#include "rocke/instance_conv_implicit_gemm_internal.h"
#include "rocke/instance_conv_layouts.h" /* rocke_conv_tr_lane_offsets32 */
#include "rocke/ir_internal.h" /* rocke_i_set_err */

/* ====================================================================== *
 * _emit_mfma(b, atom, a, bv, c)  (py 637-638)
 *
 *   def _emit_mfma(b, atom, a, bv, c):
 *       return atom.emit(b, a, bv, c)
 *
 * MfmaAtom.emit dispatches to the ISA-named builder method keyed by the atom's
 * backend op_id. The atoms.h port does not expose atom.emit() as a symbol; the
 * faithful inline reproduction (mfma_gemm_inner.h:44) is
 *     emit -> rocke_b_mma(b, atom->name, a, b, c)
 * so the conv _emit_mfma is the same single mma() call by atom name.
 * ====================================================================== */
rocke_value_t* rocke_conv_emit_mfma(rocke_ir_builder_t* b,
                                    const rocke_mfma_atom_t* atom,
                                    rocke_value_t* a,
                                    rocke_value_t* bv,
                                    rocke_value_t* c)
{
    return rocke_b_mma(b, atom->name, a, bv, c, NULL, 0);
}

/* ====================================================================== *
 * _emit_frag_smem_load(b, src, mn_in_atom, k_in_atom, atom_mn_base,
 *                      k_tile_base, frag_len)  (py 692-719)
 *
 *   lds_row = b.add(atom_mn_base, mn_in_atom)
 *   lds_col = b.add(k_tile_base, k_in_atom)
 *   if frag_len <= 8:
 *       return _emit_smem_load(b, src, lds_row, lds_col, frag_len, smem_dtype=smem_dtype)
 *   frag = None
 *   for off in range(0, frag_len, 8):
 *       chunk = _emit_smem_load(b, src, lds_row, b.add(lds_col, b.const_i32(off)), 8,
 *                               smem_dtype=smem_dtype)
 *       frag = chunk if frag is None else b.vec_concat(frag, chunk)
 *   return frag
 * ====================================================================== */

/* K-outer transpose-read fragment feed (wgrad's lds_k_outer path).
 *
 * For a K-outer tile T[k][mn] the MFMA operand of lane l is n/4
 * ds_read_b64_tr_b16 at
 *     row(r) = k_base  + (l // MN)*n + ((l % 16)//4) + 4*r    r in [0, n/4)
 *     col    = mn_base + ((l % MN)//16)*16 + (l % 4)*4
 * after which lane l holds T[k_base .. k_base+n-1][mn_base + l % MN].
 *
 * n is the per-lane operand length, which is what sets the k-stride between
 * lane groups: MFMA lane l owns k = (l // MN)*n .. +n-1. It is 8 for 32x32x16
 * and 16x16x32, and 4 for 16x16x16. Hardcoding the stride at 8 made the
 * 16x16x16 atom read k rows 8..27 of a 16-row tile -- past the end of the
 * K-outer tile. The emitted IR is unchanged for the two 8-element atoms.
 * Mirrors _tr_frag() in conv_implicit_gemm_wgrad.py, a thin binding of
 * ConvKOuterFragmentReader.fragment (library/kernels/common/_conv_layouts.py). */
/* Element type for the K-outer transpose read, from the operand dtype string.
 * Mirrors Python's
 *   _smem_dtype = BF16 if a_dtype == "bf16" else F32 if a_dtype == "fp32" else None
 *   tr_dtype    = _smem_dtype if _smem_dtype is not None else F16
 * Never returns NULL: rocke_b_ds_read_tr16_b128 defaults a NULL dtype to f16,
 * and the gfx1250 opcode is element-typed, so a bf16 kernel would silently
 * select .v8f16 and feed half fragments to a bf16 WMMA. The wave64
 * ds_read_b64_tr_b16 is type-agnostic, which is why gfx950 parity never caught
 * a NULL here. */
const rocke_type_t* rocke_conv_tr_elem_dtype(const char* a_dtype)
{
    if(a_dtype != NULL && strcmp(a_dtype, "bf16") == 0)
        return rocke_bf16();
    if(a_dtype != NULL && strcmp(a_dtype, "fp32") == 0)
        return rocke_f32();
    return rocke_f16();
}

rocke_value_t* rocke_conv_tr_frag(rocke_ir_builder_t* b,
                                  rocke_value_t* lane,
                                  rocke_value_t* tr_lane_mod4,
                                  rocke_value_t* tr_grp16,
                                  rocke_value_t* smem,
                                  rocke_value_t* mn_base,
                                  rocke_value_t* k_base,
                                  int mn_atom,
                                  int n,
                                  int wave_size,
                                  const rocke_type_t* dtype)
{
    /* wave32 (gfx1250 WMMA 16x16x32): the RESULT layout is lane l owning column
     * l % 16 and K-half l // 16 -- but that is what the lane must end up
     * holding, not the address it supplies. ds_load_tr16_b128 transposes an 8x8
     * element block within each group of 8 lanes: the 8 lanes of a group each
     * read 8 contiguous elements, and lane j of the group receives element j
     * from all 8 of those runs. So the group addresses the 8-column block
     * containing l % 16, and lane l supplies the (l % 8)-th K row of the run:
     *     col  = mn_base + ((l % 16) / 8) * 8
     *     row0 = k_base  + (l / 16) * n + (l % 8)
     * Verified on silicon. Mirrors the wave32 branch of
     * _BoundConvKOuterFragmentReader.fragment() in Python; the lane map itself
     * is the shared rocke_conv_tr_lane_offsets32. */
    if(wave_size == 32)
    {
        rocke_value_t* col32;
        rocke_value_t* row032;
        rocke_conv_tr_lane_offsets32(b, lane, n, mn_base, k_base, &col32, &row032);
        rocke_value_t* out32 = NULL;
        for(int r = 0; r < n / 8; ++r)
        {
            rocke_value_t* row = rocke_b_add(b, row032, rocke_b_const_i32(b, 8 * r));
            rocke_value_t* idx32[2];
            idx32[0] = row;
            idx32[1] = col32;
            rocke_value_t* part = rocke_b_ds_read_tr16_b128(b, smem, idx32, 2, dtype);
            out32 = (out32 == NULL) ? part : rocke_b_vec_concat(b, out32, part);
        }
        return out32;
    }
    /* Every operand is sequenced into a temporary: Python evaluates these
     * builder calls strictly left-to-right (innermost first) and C argument
     * evaluation order is unspecified, so nesting them would drift the SSA ids. */
    rocke_value_t* c_mn = rocke_b_const_i32(b, mn_atom);

    /* col = mn_base + (((lane % MN) / 16) * 16 + tr_lane_mod4) */
    rocke_value_t* lane_mod_mn = rocke_b_mod(b, lane, c_mn);
    rocke_value_t* c16a = rocke_b_const_i32(b, 16);
    rocke_value_t* grp = rocke_b_div(b, lane_mod_mn, c16a);
    rocke_value_t* c16b = rocke_b_const_i32(b, 16);
    rocke_value_t* col_mul = rocke_b_mul(b, grp, c16b);
    rocke_value_t* col_inner = rocke_b_add(b, col_mul, tr_lane_mod4);
    rocke_value_t* col = rocke_b_add(b, mn_base, col_inner);

    /* row0 = k_base + ((lane / MN) * n + tr_grp16) */
    rocke_value_t* lane_div_mn = rocke_b_div(b, lane, c_mn);
    rocke_value_t* c_n = rocke_b_const_i32(b, n);
    rocke_value_t* row_mul = rocke_b_mul(b, lane_div_mn, c_n);
    rocke_value_t* row_inner = rocke_b_add(b, row_mul, tr_grp16);
    rocke_value_t* row0 = rocke_b_add(b, k_base, row_inner);

    rocke_value_t* out = NULL;
    for(int r = 0; r < n / 4; ++r)
    {
        rocke_value_t* row = rocke_b_add(b, row0, rocke_b_const_i32(b, 4 * r));
        rocke_value_t* idx[2];
        idx[0] = row;
        idx[1] = col;
        rocke_value_t* part = rocke_b_ds_read_tr16_b64(b, smem, idx, 2, dtype);
        out = (out == NULL) ? part : rocke_b_vec_concat(b, out, part);
    }
    return out;
}

rocke_value_t* rocke_conv_emit_frag_smem_load(rocke_ir_builder_t* b,
                                              rocke_value_t* src,
                                              rocke_value_t* mn_in_atom,
                                              rocke_value_t* k_in_atom,
                                              rocke_value_t* atom_mn_base,
                                              rocke_value_t* k_tile_base,
                                              int frag_len,
                                              const rocke_type_t* smem_dtype)
{
    rocke_value_t* lds_row = rocke_b_add(b, atom_mn_base, mn_in_atom);
    rocke_value_t* lds_col = rocke_b_add(b, k_tile_base, k_in_atom);
    if(frag_len <= 8)
        return rocke_conv_emit_smem_load(b, src, lds_row, lds_col, frag_len, smem_dtype);

    rocke_value_t* frag = NULL;
    for(int off = 0; off < frag_len; off += 8)
    {
        rocke_value_t* col = rocke_b_add(b, lds_col, rocke_b_const_i32(b, off));
        rocke_value_t* chunk = rocke_conv_emit_smem_load(b, src, lds_row, col, 8, smem_dtype);
        frag = (frag == NULL) ? chunk : rocke_b_vec_concat(b, frag, chunk);
    }
    return frag;
}

/* ====================================================================== *
 * emit_wmma_phase(A_src, B_src, iter_vars) -> new_accs  (py 1108-1162)
 *
 * One K-tile of WMMA atoms, fully MMA-contract driven (gfx1151). Operand
 * fragments come from the op's A/B layout maps; the matmul is emitted
 * target-neutrally via b.mma(op, ...). Reads iter_vars (length ctx->num_accs);
 * writes the new accs into out_accs.
 * ====================================================================== */
void rocke_conv_emit_wmma_phase(rocke_conv_build_ctx_t* ctx,
                                rocke_value_t* A_src,
                                rocke_value_t* B_src,
                                rocke_value_t* const* iter_vars,
                                int num_iter_vars,
                                rocke_value_t** out_accs)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_implicit_gemm_conv_spec_t* spec = ctx->spec;
    const rocke_mmaop_t* op = ctx->op;

    /* a_map = op.a_layout(); b_map = op.b_layout() */
    const rocke_arch_layout_map_t* a_map = rocke_mmaop_a_layout(op, b);
    const rocke_arch_layout_map_t* b_map = rocke_mmaop_b_layout(op, b);

    /* a_row_in_atom, a_k_in_atom = a_map.coord(b, lane, 0)
     * b_k_in_atom, b_col_in_atom = b_map.coord(b, lane, 0) */
    rocke_value_t* a_row_in_atom = NULL;
    rocke_value_t* a_k_in_atom = NULL;
    rocke_value_t* b_k_in_atom = NULL;
    rocke_value_t* b_col_in_atom = NULL;
    rocke_arch_layout_map_coord(a_map, b, ctx->lane, 0, &a_row_in_atom, &a_k_in_atom);
    rocke_arch_layout_map_coord(b_map, b, ctx->lane, 0, &b_k_in_atom, &b_col_in_atom);

    rocke_value_t* warp_m_off = rocke_warp_grid_warp_m_off(b, &ctx->grid);
    rocke_value_t* warp_n_off = rocke_warp_grid_warp_n_off(b, &ctx->grid);

    /* new_accs = list(iter_vars) */
    for(int i = 0; i < num_iter_vars; ++i)
        out_accs[i] = iter_vars[i];

    /* fragment-row scratch (max mfmas_m / mfmas_n bounded by acc geometry). */
    rocke_value_t* a_rows[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* b_cols[ROCKE_CONV_MAX_ACCS];

    for(int kk = 0; kk < ctx->k_atoms; ++kk)
    {
        rocke_value_t* k_tile_base = rocke_b_const_i32(b, kk * spec->warp_tile_k);

        for(int mi = 0; mi < ctx->mfmas_m; ++mi)
        {
            rocke_value_t* atom_row
                = rocke_b_add(b, warp_m_off, rocke_b_const_i32(b, mi * spec->warp_tile_m));
            if(ctx->lds_k_outer)
            {
                /* Python skips the frag load entirely on this path. */
                a_rows[mi] = rocke_conv_tr_frag(b,
                                                ctx->lane,
                                                ctx->tr_lane_mod4,
                                                ctx->tr_grp16,
                                                A_src,
                                                atom_row,
                                                k_tile_base,
                                                spec->warp_tile_m,
                                                ctx->a_per_lane,
                                                spec->wave_size,
                                                ctx->tr_dtype);
                continue;
            }
            a_rows[mi] = rocke_conv_emit_frag_smem_load(b,
                                                        A_src,
                                                        a_row_in_atom,
                                                        a_k_in_atom,
                                                        atom_row,
                                                        k_tile_base,
                                                        ctx->a_per_lane,
                                                        ctx->smem_dtype);
        }

        for(int ni = 0; ni < ctx->mfmas_n; ++ni)
        {
            rocke_value_t* atom_row
                = rocke_b_add(b, warp_n_off, rocke_b_const_i32(b, ni * spec->warp_tile_n));
            if(ctx->lds_k_outer)
            {
                b_cols[ni] = rocke_conv_tr_frag(b,
                                                ctx->lane,
                                                ctx->tr_lane_mod4,
                                                ctx->tr_grp16,
                                                B_src,
                                                atom_row,
                                                k_tile_base,
                                                spec->warp_tile_n,
                                                ctx->b_per_lane,
                                                spec->wave_size,
                                                ctx->tr_dtype);
                continue;
            }
            b_cols[ni] = rocke_conv_emit_frag_smem_load(b,
                                                        B_src,
                                                        b_col_in_atom,
                                                        b_k_in_atom,
                                                        atom_row,
                                                        k_tile_base,
                                                        ctx->b_per_lane,
                                                        ctx->smem_dtype);
        }

        int flat = 0;
        for(int mi = 0; mi < ctx->mfmas_m; ++mi)
        {
            for(int ni = 0; ni < ctx->mfmas_n; ++ni)
            {
                out_accs[flat]
                    = rocke_b_mma(b, op->op_id, a_rows[mi], b_cols[ni], out_accs[flat], NULL, 0);
                ++flat;
            }
        }
    }
}

bool rocke_conv_f32_k_pack_applies(const char* arch,
                                   const char* dtype_a,
                                   const char* dtype_b,
                                   const char* mma_dtype,
                                   bool lds_k_outer,
                                   int wave_size,
                                   const char* pipeline)
{
    return arch != NULL && strcmp(arch, ROCKE_CONV_F32_K_PACK_ARCH) == 0 && wave_size == 64
           && dtype_a != NULL && strcmp(dtype_a, "fp32") == 0 && dtype_b != NULL
           && strcmp(dtype_b, "fp32") == 0 && mma_dtype == NULL && !lds_k_outer
           && !(pipeline != NULL && strcmp(pipeline, "wavelet") == 0);
}

int rocke_conv_f32_k_pack_degree(const rocke_conv_lds_layout_t* layout, int k_atoms)
{
    if(layout->swizzle != NULL)
        return 1;
    int k_pack = ROCKE_CONV_F32_K_PACK_MAX;
    while(k_pack > 1 && ((k_atoms % k_pack) != 0 || (layout->row_stride % k_pack) != 0))
        k_pack /= 2;
    return k_pack;
}

/* Python _PRESPLIT_NEG_CAP / _PRESPLIT_POS_CAP: the split's saturation as two
 * clamps on the fp32 word of the widened bf16 (0xff7f0000 unsigned, then
 * 0x7f7f0000 signed). */
#define ROCKE_CONV_PRESPLIT_NEG_CAP (-0x00810000)
#define ROCKE_CONV_PRESPLIT_POS_CAP 0x7F7F0000

void rocke_conv_tf32_presplit_layout(
    int atom_m, int tile_k, int row_stride, int* out_row_len, int* out_small_col)
{
    if(atom_m == 32)
    {
        for(int r = row_stride; r >= tile_k; --r)
        {
            if(r % 8 == 4)
            {
                *out_row_len = 2 * r;
                *out_small_col = 2 * r - tile_k;
                return;
            }
        }
    }
    *out_row_len = 2 * row_stride;
    *out_small_col = row_stride;
}

bool rocke_conv_tf32_presplit_applies(const rocke_mmaop_t* op,
                                      bool is_wmma,
                                      bool is_tf32,
                                      const rocke_conv_lds_layout_t* layout)
{
    return is_tf32 && !is_wmma && op != NULL && !rocke_arch_mma_op_is_native(op)
           && op->emulation_recipe == ROCKE_MMA_EMULATION_BF16X3 && layout->swizzle == NULL
           && (layout->row_stride % 8) == 0;
}

/* Python _tf32_presplit_elem: (big, small) bf16 halves of the fp32 scalar x. */
void rocke_conv_tf32_presplit_elem(rocke_ir_builder_t* b,
                                   rocke_value_t* x,
                                   rocke_value_t** out_big,
                                   rocke_value_t** out_small)
{
    rocke_value_t* rounded = rocke_b_trunc_f32_to_bf16(b, x);
    rocke_value_t* widened = rocke_b_cast_to_f32(b, rounded);
    rocke_value_t* bits = rocke_b_bitcast(b, widened, rocke_i32());
    rocke_value_t* neg_cap = rocke_b_const_i32(b, ROCKE_CONV_PRESPLIT_NEG_CAP);
    rocke_value_t* below = rocke_b_cmp_ult(b, bits, neg_cap);
    rocke_value_t* neg = rocke_b_select(b, below, bits, neg_cap);
    rocke_value_t* pos_cap = rocke_b_const_i32(b, ROCKE_CONV_PRESPLIT_POS_CAP);
    rocke_value_t* sat = rocke_b_smin(b, neg, pos_cap);
    rocke_value_t* c16 = rocke_b_const_i32(b, 16);
    rocke_value_t* hi = rocke_b_lshr(b, sat, c16);
    rocke_value_t* hi16 = rocke_b_trunc(b, hi, rocke_i16());
    *out_big = rocke_b_bitcast(b, hi16, rocke_bf16());
    rocke_value_t* sat_f32 = rocke_b_bitcast(b, sat, rocke_f32());
    rocke_value_t* rest = rocke_b_fsub(b, x, sat_f32);
    *out_small = rocke_b_trunc_f32_to_bf16(b, rest);
}

/* Python _tf32_presplit_vec: (big, small) bf16 vectors of the n-element fp32
 * vector v, in the packed form of the BF16x3 lowering (one convert per lane
 * pair, the two caps as packed 16-bit clamps on the bf16 lanes). */
void rocke_conv_tf32_presplit_vec(rocke_ir_builder_t* b,
                                  rocke_value_t* v,
                                  int n,
                                  rocke_value_t** out_big,
                                  rocke_value_t** out_small)
{
    rocke_value_t* words[16];
    rocke_value_t* lanes[32];
    if(n > 32 || n % 2)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "conv_tf32_presplit_vec: n must be even and at most 32");
        return;
    }
    for(int j = 0; j < n / 2; ++j)
    {
        rocke_value_t* pair[2];
        pair[0] = rocke_b_vec_extract(b, v, 2 * j);
        pair[1] = rocke_b_vec_extract(b, v, 2 * j + 1);
        rocke_value_t* packed = rocke_b_vec_pack(b, pair, 2, rocke_f32());
        rocke_value_t* rounded = rocke_b_vec_trunc_f32_to_bf16(b, packed);
        words[j] = rocke_b_bitcast(b, rounded, rocke_i32());
    }
    rocke_value_t* word_vec = rocke_b_vec_pack(b, words, n / 2, rocke_i32());
    const rocke_type_t* i16v = rocke_vector_type(b, rocke_i16(), n);
    rocke_value_t* bits = rocke_b_vec_bitcast(b, word_vec, i16v);
    rocke_value_t* neg_c = rocke_b_const_i32(b, ROCKE_CONV_PRESPLIT_NEG_CAP >> 16);
    rocke_value_t* neg_c16 = rocke_b_trunc(b, neg_c, rocke_i16());
    rocke_value_t* neg_cap = rocke_b_vector_splat(b, neg_c16, n);
    rocke_value_t* pos_c = rocke_b_const_i32(b, ROCKE_CONV_PRESPLIT_POS_CAP >> 16);
    rocke_value_t* pos_c16 = rocke_b_trunc(b, pos_c, rocke_i16());
    rocke_value_t* pos_cap = rocke_b_vector_splat(b, pos_c16, n);
    rocke_value_t* below = rocke_b_vector_cmp(b, "ult", bits, neg_cap);
    rocke_value_t* neg = rocke_b_vector_select(b, below, bits, neg_cap);
    rocke_value_t* sat = rocke_b_vector_smin(b, neg, pos_cap);
    rocke_value_t* big = rocke_b_vec_bitcast(b, sat, rocke_vector_type(b, rocke_bf16(), n));
    for(int i = 0; i < n; ++i)
    {
        rocke_value_t* lane = rocke_b_vec_extract(b, big, i);
        lanes[i] = rocke_b_cast_to_f32(b, lane);
    }
    rocke_value_t* big_f32 = rocke_b_vec_pack(b, lanes, n, rocke_f32());
    rocke_value_t* rest = rocke_b_vector_sub(b, v, big_f32);
    *out_big = big;
    *out_small = rocke_b_vec_trunc_f32_to_bf16(b, rest);
}

/* Python _tf32_presplit_unpack: reinterpret a chunk loaded from a pre-split
 * image as its n big halves followed by its n small halves. */
void rocke_conv_tf32_presplit_unpack(rocke_ir_builder_t* b,
                                     rocke_value_t* v,
                                     int n,
                                     rocke_value_t** out_big,
                                     rocke_value_t** out_small)
{
    rocke_value_t* halves[2] = {NULL, NULL};
    if(n == 1)
    {
        rocke_value_t* pair = rocke_b_bitcast(b, v, rocke_vector_type(b, rocke_bf16(), 2));
        *out_big = rocke_b_vec_extract(b, pair, 0);
        *out_small = rocke_b_vec_extract(b, pair, 1);
        return;
    }
    if(n % 2 || n > 32)
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "_tf32_presplit_unpack: n must be 1 or even, got %d", n);
        *out_big = *out_small = NULL;
        return;
    }
    rocke_value_t* words = rocke_b_vec_bitcast(b, v, rocke_vector_type(b, rocke_i32(), n));
    const int half = n / 2;
    for(int h = 0; h < 2; ++h)
    {
        const int first = h * half;
        if(half == 1)
        {
            rocke_value_t* word = rocke_b_vec_extract(b, words, first);
            halves[h] = rocke_b_bitcast(b, word, rocke_vector_type(b, rocke_bf16(), 2));
        }
        else
        {
            rocke_value_t* lanes[16];
            for(int i = 0; i < half; ++i)
                lanes[i] = rocke_b_vec_extract(b, words, first + i);
            rocke_value_t* part = rocke_b_vec_pack(b, lanes, half, rocke_i32());
            halves[h] = rocke_b_vec_bitcast(b, part, rocke_vector_type(b, rocke_bf16(), n));
        }
    }
    *out_big = halves[0];
    *out_small = halves[1];
}

void rocke_conv_tf32_presplit_store(rocke_ir_builder_t* b,
                                    rocke_value_t* smem,
                                    rocke_value_t* row,
                                    rocke_value_t* col,
                                    rocke_value_t* v,
                                    int n,
                                    int small_col)
{
    rocke_conv_tf32_presplit_store_ex(b, smem, row, col, v, n, small_col, false);
}

void rocke_conv_tf32_presplit_store_ex(rocke_ir_builder_t* b,
                                       rocke_value_t* smem,
                                       rocke_value_t* row,
                                       rocke_value_t* col,
                                       rocke_value_t* v,
                                       int n,
                                       int small_col,
                                       bool pre_split)
{
    rocke_value_t* big = NULL;
    rocke_value_t* small = NULL;
    if(pre_split)
        rocke_conv_tf32_presplit_unpack(b, v, n, &big, &small);
    else if(n == 1)
        rocke_conv_tf32_presplit_elem(b, v, &big, &small);
    else
        rocke_conv_tf32_presplit_vec(b, v, n, &big, &small);
    rocke_value_t* big_idx[2] = {row, col};
    rocke_b_smem_store_vN(b, smem, big_idx, 2, big, n);
    rocke_value_t* c_small = rocke_b_const_i32(b, small_col);
    rocke_value_t* small_idx[2] = {row, rocke_b_add(b, col, c_small)};
    rocke_b_smem_store_vN(b, smem, small_idx, 2, small, n);
}

void rocke_conv_tf32_presplit_frag(rocke_ir_builder_t* b,
                                   rocke_value_t* smem,
                                   rocke_value_t* row,
                                   rocke_value_t* col,
                                   int n,
                                   int small_col,
                                   rocke_value_t** out_big,
                                   rocke_value_t** out_small)
{
    rocke_value_t* big_idx[2] = {row, col};
    *out_big = rocke_b_smem_load_vN(b, smem, big_idx, 2, rocke_bf16(), n);
    rocke_value_t* c_small = rocke_b_const_i32(b, small_col);
    rocke_value_t* small_idx[2] = {row, rocke_b_add(b, col, c_small)};
    *out_small = rocke_b_smem_load_vN(b, smem, small_idx, 2, rocke_bf16(), n);
}

rocke_value_t* rocke_conv_emit_tf32_presplit_mma(rocke_ir_builder_t* b,
                                                 const rocke_mmaop_t* op,
                                                 rocke_value_t* a_big,
                                                 rocke_value_t* a_small,
                                                 rocke_value_t* b_big,
                                                 rocke_value_t* b_small,
                                                 rocke_value_t* c)
{
    const char* physical = op->emulation_physical_op_id;
    rocke_value_t* acc = rocke_b_mma(b, physical, a_small, b_big, c, NULL, 0);
    acc = rocke_b_mma(b, physical, a_big, b_small, acc, NULL, 0);
    return rocke_b_mma(b, physical, a_big, b_big, acc, NULL, 0);
}

/* Python wgrad _presplit_frag: both bf16 halves of a pre-split K-outer
 * fragment by the 16-bit transpose read, small small_col columns right. */
static void conv_presplit_kouter_frag(const rocke_conv_build_ctx_t* ctx,
                                      rocke_ir_builder_t* b,
                                      rocke_value_t* smem,
                                      rocke_value_t* mn_base,
                                      rocke_value_t* k_base,
                                      int mn_atom,
                                      int n,
                                      int small_col,
                                      rocke_value_t** out_big,
                                      rocke_value_t** out_small)
{
    const int wave_size = ctx->spec->wave_size;
    *out_big = rocke_conv_tr_frag(b,
                                  ctx->lane,
                                  ctx->tr_lane_mod4,
                                  ctx->tr_grp16,
                                  smem,
                                  mn_base,
                                  k_base,
                                  mn_atom,
                                  n,
                                  wave_size,
                                  rocke_bf16());
    rocke_value_t* c_small = rocke_b_const_i32(b, small_col);
    rocke_value_t* mn_small = rocke_b_add(b, mn_base, c_small);
    *out_small = rocke_conv_tr_frag(b,
                                    ctx->lane,
                                    ctx->tr_lane_mod4,
                                    ctx->tr_grp16,
                                    smem,
                                    mn_small,
                                    k_base,
                                    mn_atom,
                                    n,
                                    wave_size,
                                    rocke_bf16());
}

/* ====================================================================== *
 * emit_mfma_phase(A_src, B_src, iter_vars) -> new_accs  (py 1164-1255)
 *
 * One K-tile worth of MFMAs across all per-warp atom positions. Delegates to
 * emit_wmma_phase on the WMMA family, otherwise decodes the lane, walks the
 * K-atom loop, honours the a_operand_override hook, and emits the compv3/compv4
 * sched_group_barrier hints at each kk step's tail.
 * ====================================================================== */
/* Python wgrad _kouter_operand: an fp32-storage K-outer fragment of n elements
 * down k at column mn_col -- one single-element read each, joined in k order
 * and handed to the MMA. n == 1 (the fp32 atoms) is the ordinary operand load
 * at (k, mn). */
static rocke_value_t* conv_kouter_operand(rocke_ir_builder_t* b,
                                          rocke_value_t* smem,
                                          rocke_value_t* k_row,
                                          rocke_value_t* mn_col,
                                          int n,
                                          const rocke_type_t* smem_dtype,
                                          bool is_tf32)
{
    if(n == 1)
        return rocke_conv_load_mma_operand(b, smem, k_row, mn_col, 1, smem_dtype, is_tf32);
    rocke_value_t* parts[32];
    if(n > 32)
        return NULL;
    for(int i = 0; i < n; ++i)
    {
        rocke_value_t* row = k_row;
        if(i != 0)
        {
            rocke_value_t* ci = rocke_b_const_i32(b, i);
            row = rocke_b_add(b, k_row, ci);
        }
        rocke_value_t* idx[2] = {row, mn_col};
        parts[i] = rocke_b_smem_load_vN(b, smem, idx, 2, rocke_f32(), 1);
    }
    return rocke_conv_to_mma_operand(b, rocke_b_concat_tree(b, parts, n), is_tf32);
}

void rocke_conv_emit_mfma_phase(rocke_conv_build_ctx_t* ctx,
                                rocke_value_t* A_src,
                                rocke_value_t* B_src,
                                rocke_value_t* const* iter_vars,
                                int num_iter_vars,
                                rocke_value_t** out_accs)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_implicit_gemm_conv_spec_t* spec = ctx->spec;
    const rocke_mfma_atom_t* atom = ctx->atom;

    /* if op.family == "wmma": return emit_wmma_phase(...) */
    if(ctx->is_wmma)
    {
        rocke_conv_emit_wmma_phase(ctx, A_src, B_src, iter_vars, num_iter_vars, out_accs);
        return;
    }

    /* decoded = decode_mfma_lanes(b, atom, lane) */
    rocke_lane_decode_t decoded = rocke_decode_mfma_lanes(b, atom, ctx->lane);
    rocke_value_t* m_in_atom = decoded.m_in_atom;
    rocke_value_t* n_in_atom = decoded.n_in_atom;
    rocke_value_t* k_blk = decoded.k_blk;

    rocke_value_t* warp_m_off = rocke_warp_grid_warp_m_off(b, &ctx->grid);
    rocke_value_t* warp_n_off = rocke_warp_grid_warp_n_off(b, &ctx->grid);

    /* new_accs = list(iter_vars) */
    for(int i = 0; i < num_iter_vars; ++i)
        out_accs[i] = iter_vars[i];

    rocke_value_t* a_rows[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* b_cols[ROCKE_CONV_MAX_ACCS];
    /* Pre-split TF32: the small halves next to a_rows / b_cols (the big ones). */
    rocke_value_t* a_small[ROCKE_CONV_MAX_ACCS];
    rocke_value_t* b_small[ROCKE_CONV_MAX_ACCS];

    /* a_operand_override hook + its opaque user (Python `a_operand_override`). */
    const rocke_conv_build_overrides_t* ov = ctx->ov;

    /* Python k_pack: k_pack > 1 reads k_pack atoms' K columns per lane in one
     * packed step and issues the k_pack atoms, atom j on element j. */
    const int k_pack = ctx->f32_k_pack > 1 ? ctx->f32_k_pack : 1;

    for(int kk = 0; kk < ctx->k_atoms / k_pack; ++kk)
    {
        /* col_base = b.add(b.mul(k_blk, const(a_per_lane * k_pack)),
         *                  const(kk * warp_tile_k * k_pack))
         *
         * Python evaluates the builder calls strictly left-to-right: the inner
         * b.const_i32(a_per_lane) and b.mul(...) run (consuming two SSA ids)
         * before b.const_i32(kk*warp_tile_k). C argument evaluation order is
         * unspecified, so the operands must be sequenced into temporaries to
         * keep the SSA numbering byte-identical with the Python emitter. */
        rocke_value_t* col_mul
            = rocke_b_mul(b, k_blk, rocke_b_const_i32(b, ctx->a_per_lane * k_pack));
        rocke_value_t* col_off = rocke_b_const_i32(b, kk * spec->warp_tile_k * k_pack);
        rocke_value_t* col_base = rocke_b_add(b, col_mul, col_off);

        for(int mi = 0; mi < ctx->mfmas_m; ++mi)
        {
            if(ctx->lds_k_outer && !ctx->kouter_plain_read)
            {
                /* Python skips the a_row computation entirely on this path
                 * (it `continue`s before it), so emitting it here would add
                 * ops the Python engine never emits. Operands sequenced into
                 * temporaries to preserve left-to-right evaluation. */
                rocke_value_t* mn_c = rocke_b_const_i32(b, mi * spec->warp_tile_m);
                rocke_value_t* mn_base = rocke_b_add(b, warp_m_off, mn_c);
                rocke_value_t* k_c = rocke_b_const_i32(b, kk * spec->warp_tile_k);
                if(ctx->tf32_presplit_kouter)
                {
                    conv_presplit_kouter_frag(ctx,
                                              b,
                                              A_src,
                                              mn_base,
                                              k_c,
                                              spec->warp_tile_m,
                                              ctx->a_per_lane,
                                              ctx->presplit_kouter_col_a,
                                              &a_rows[mi],
                                              &a_small[mi]);
                    continue;
                }
                a_rows[mi] = rocke_conv_tr_frag(b,
                                                ctx->lane,
                                                ctx->tr_lane_mod4,
                                                ctx->tr_grp16,
                                                A_src,
                                                mn_base,
                                                k_c,
                                                spec->warp_tile_m,
                                                ctx->a_per_lane,
                                                spec->wave_size,
                                                ctx->tr_dtype);
                continue;
            }
            /* a_row = warp_m_off + (mi*warp_tile_m + m_in_atom) */
            rocke_value_t* a_row = rocke_b_add(
                b,
                warp_m_off,
                rocke_b_add(b, rocke_b_const_i32(b, mi * spec->warp_tile_m), m_in_atom));
            if(ctx->whalo_map)
            {
                /* Python _emit_whalo_loop row_map: the tap's row of the staged
                 * A run, or the zero row when the tap leaves the image. */
                rocke_value_t* wi = rocke_b_add(b, ctx->whalo_wo[mi], ctx->whalo_dw);
                rocke_value_t* w_ok = rocke_b_cmp_ult(b, wi, ctx->p_Wi);
                rocke_value_t* tap_ok = rocke_b_land(b, ctx->whalo_dh_ok[mi], w_ok);
                rocke_value_t* shifted = rocke_b_add(b, a_row, ctx->whalo_xt);
                a_row = rocke_b_select(b, tap_ok, shifted, ctx->whalo_zero_row);
            }
            if(ctx->tf32_presplit)
            {
                rocke_conv_tf32_presplit_frag(b,
                                              A_src,
                                              a_row,
                                              col_base,
                                              ctx->a_per_lane,
                                              ctx->presplit_col,
                                              &a_rows[mi],
                                              &a_small[mi]);
            }
            else if(ctx->kouter_plain_read)
            {
                /* fp32-storage K-outer: read in place down k at column m. */
                a_rows[mi] = conv_kouter_operand(
                    b, A_src, col_base, a_row, ctx->a_per_lane, ctx->smem_dtype, ctx->is_tf32);
            }
            else if(ov != NULL && ov->a_operand_override != NULL)
            {
                a_rows[mi] = ov->a_operand_override(b,
                                                    spec,
                                                    a_row,
                                                    ctx->k_off_capture,
                                                    col_base,
                                                    ctx->a_per_lane,
                                                    &ctx->grid,
                                                    ctx->input_cache_context,
                                                    ov->user);
            }
            else
            {
                a_rows[mi] = rocke_conv_load_mma_operand(b,
                                                         A_src,
                                                         a_row,
                                                         col_base,
                                                         ctx->a_per_lane * k_pack,
                                                         ctx->smem_dtype,
                                                         ctx->is_tf32);
            }
        }

        for(int ni = 0; ni < ctx->mfmas_n; ++ni)
        {
            if(ctx->lds_k_outer && !ctx->kouter_plain_read)
            {
                rocke_value_t* mn_c = rocke_b_const_i32(b, ni * spec->warp_tile_n);
                rocke_value_t* mn_base = rocke_b_add(b, warp_n_off, mn_c);
                rocke_value_t* k_c = rocke_b_const_i32(b, kk * spec->warp_tile_k);
                if(ctx->tf32_presplit_kouter)
                {
                    conv_presplit_kouter_frag(ctx,
                                              b,
                                              B_src,
                                              mn_base,
                                              k_c,
                                              spec->warp_tile_n,
                                              ctx->b_per_lane,
                                              ctx->presplit_kouter_col_b,
                                              &b_cols[ni],
                                              &b_small[ni]);
                    continue;
                }
                b_cols[ni] = rocke_conv_tr_frag(b,
                                                ctx->lane,
                                                ctx->tr_lane_mod4,
                                                ctx->tr_grp16,
                                                B_src,
                                                mn_base,
                                                k_c,
                                                spec->warp_tile_n,
                                                ctx->b_per_lane,
                                                spec->wave_size,
                                                ctx->tr_dtype);
                continue;
            }
            /* b_row = warp_n_off + (ni*warp_tile_n + n_in_atom) */
            rocke_value_t* b_row = rocke_b_add(
                b,
                warp_n_off,
                rocke_b_add(b, rocke_b_const_i32(b, ni * spec->warp_tile_n), n_in_atom));
            if(ctx->tf32_presplit)
            {
                rocke_conv_tf32_presplit_frag(b,
                                              B_src,
                                              b_row,
                                              col_base,
                                              ctx->b_per_lane,
                                              ctx->presplit_col,
                                              &b_cols[ni],
                                              &b_small[ni]);
                continue;
            }
            b_cols[ni] = ctx->kouter_plain_read
                             ? conv_kouter_operand(b,
                                                   B_src,
                                                   col_base,
                                                   b_row,
                                                   ctx->b_per_lane,
                                                   ctx->smem_dtype,
                                                   ctx->is_tf32)
                             : rocke_conv_load_mma_operand(b,
                                                           B_src,
                                                           b_row,
                                                           col_base,
                                                           ctx->b_per_lane * k_pack,
                                                           ctx->smem_dtype,
                                                           ctx->is_tf32);
        }

        for(int j = 0; j < k_pack; ++j)
        {
            int flat = 0;
            for(int mi = 0; mi < ctx->mfmas_m; ++mi)
            {
                for(int ni = 0; ni < ctx->mfmas_n; ++ni)
                {
                    rocke_value_t* a_op = a_rows[mi];
                    rocke_value_t* b_op = b_cols[ni];
                    if(ctx->tf32_presplit || ctx->tf32_presplit_kouter)
                    {
                        out_accs[flat] = rocke_conv_emit_tf32_presplit_mma(
                            b, ctx->op, a_op, a_small[mi], b_op, b_small[ni], out_accs[flat]);
                        ++flat;
                        continue;
                    }
                    if(k_pack > 1)
                    {
                        a_op = rocke_b_vec_extract(b, a_op, j);
                        b_op = rocke_b_vec_extract(b, b_op, j);
                    }
                    out_accs[flat] = rocke_conv_emit_mfma(b, atom, a_op, b_op, out_accs[flat]);
                    ++flat;
                }
            }
        }

        /* schedule.emit_after_mfma_step(
         *     b, ds_read_count=(mfmas_m + mfmas_n) * _ds_reads_per_frag,
         *     mfma_count=mfmas_m * mfmas_n * _mfmas_per_mma * k_pack) */
        /* Pre-split K-outer: two transpose reads per bf16 half, two halves. */
        rocke_schedule_policy_emit_after_mfma_step(
            &ctx->schedule,
            b,
            (ctx->mfmas_m + ctx->mfmas_n) * ctx->ds_reads_per_frag
                * (ctx->tf32_presplit_kouter ? 2 : 1),
            ctx->mfmas_m * ctx->mfmas_n * ctx->mfmas_per_mma * k_pack);
        /* if between_steps is not None: between_steps(kk, k_atoms // k_pack) */
        if(ctx->between_steps != NULL)
            ctx->between_steps(ctx, kk, ctx->k_atoms / k_pack);
    }
}
