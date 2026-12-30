// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_implicit_gemm_conv_build_glue.c -- PUBLIC build entry + the
 * build prologue glue for the C99 chunked port of build_implicit_gemm_conv
 * (rocke/instances/common/conv_implicit_gemm.py).
 *
 * SCOPE (this TU only):
 *   - rocke_conv_build_ctx_init               (Python prologue, lines 787-1032)
 *   - rocke_build_implicit_gemm_conv          (driver: ctx_init -> selected
 *                                            K-loop driver -> epilogue, return
 *                                            b->kernel)  (lines 730-1378)
 *   - rocke_build_implicit_gemm_conv_new      (init b from spec.kernel_name then
 *                                            build)
 *   - rocke_conv_implicit_gemm_lower_to_llvm  (build stock body -> lower .ll)
 *
 * The phase functions (a_descriptor / b_descriptor / emit_load_phase /
 * emit_mfma_phase / emit_wmma_phase, the three K-loop drivers, the epilogue, and
 * the module-level pure helpers) are peers implemented in sibling TUs and
 * declared in rocke/instance_conv_implicit_gemm_internal.h. This TU calls them but
 * does not implement them.
 *
 * Byte-identical builder-call sequence: rocke_conv_build_ctx_init walks the Python
 * prologue (787-1032) top-to-bottom, computing each local in source order and
 * stashing it into the shared rocke_conv_build_ctx_t. The driver then selects the
 * one K-loop driver Python would (unroll_k / sync / async) and runs the epilogue
 * phase, returning b->kernel.
 *
 * PEER NOTES (helpers reached without a dedicated public C symbol):
 *   - WarpGrid.from_atom(...).bind(...) has no standalone C helper, so its exact
 *     builder-op sequence is INLINED below in byte-identical order (the
 *     max_workgroup_size kernel attr, the wave/warp consts, the tid/lane/warp
 *     decomposition, and the block_*_off muls). ctx->grid and ctx->tid/lane/
 *     warp_* are populated with the bound SSA the descriptor/epilogue phases read.
 *   - spec.atom (the legacy MfmaAtom) is resolved via rocke_mfma_atom into the same
 *     immutable static catalog the epilogues use, so ctx->atom matches spec.atom
 *     exactly. It is NULL on the WMMA family, matching Python.
 *   - spec.effective_lds_layout() is ported (LdsLayout peer in the
 *     spec_descriptors TU): rocke_implicit_gemm_conv_spec_effective_lds_layout
 *     fills ctx->lds_layout and rocke_conv_lds_layout_validate_for_async runs the
 *     async-only assert. The lds_layout override branch is still a peer port
 *     (the spec field is an opaque void* with no C constructor).
 *   - make_buffer_resource() has no C helper yet; the buffer-resource slice is
 *     filled directly via rocke_b_buffer_rsrc + a pre-bound const_i32(0) soffset,
 *     exactly as make_buffer_resource does.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/arena.h" /* rocke_arena_strdup */
#include "rocke/error_boundary.hpp" /* ckc::guard_builder boundary shim */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_async_lds_max_dwords */
#include "rocke/helper_rocke.helpers.grid.h" /* chiplet_aware_super_tile_dynamic */
#include "rocke/instance_conv_abi.h"
#include "rocke/instance_conv_implicit_gemm.h"
#include "rocke/instance_conv_implicit_gemm_internal.h"
#include "rocke/instance_conv_m_band.h"
#include "rocke/ir_internal.h" /* rocke_i_set_err */
#include "rocke/lower_llvm.h"

/* ===================================================================== *
 *  make_buffer_resource(b, ptr, num_bytes) (helpers/tensor_view.py)
 *
 *  Wraps b.buffer_rsrc(ptr, num_bytes) + a pre-bound zero soffset. Fills the
 *  value-type slice the conv body reads. Mirrors the Python constructor exactly
 *  (the BufferResource peer carries the full type; the conv body only reads
 *  .rsrc / .soffset). No-op-safe: if b is in error the rsrc come back NULL.
 * ===================================================================== */
static void rocke_conv_make_buffer_resource(rocke_ir_builder_t* b,
                                            rocke_value_t* ptr,
                                            rocke_value_t* num_bytes,
                                            rocke_conv_buffer_resource_t* out)
{
    out->ptr = ptr;
    out->num_bytes = num_bytes;
    out->rsrc = rocke_b_buffer_rsrc(b, ptr, num_bytes);
    out->soffset = rocke_b_const_i32(b, 0);
}

/* ===================================================================== *
 *  rocke_conv_build_ctx_init -- the build prologue (Python lines 787-1032).
 *
 *  Walks the Python prologue top-to-bottom, computing each local in source
 *  order and stashing it into ctx. Returns false (builder error set) on the
 *  spec.validate() / is_valid_spec reject paths or any builder ValueError.
 * ===================================================================== */
bool rocke_conv_build_ctx_init(rocke_conv_build_ctx_t* ctx,
                               rocke_ir_builder_t* b,
                               const rocke_implicit_gemm_conv_spec_t* spec,
                               const char* arch,
                               const rocke_conv_build_overrides_t* overrides)
{
    char reason[ROCKE_ERR_MSG_CAP];
    int mi, ni;
    int i;

    if(ctx == NULL || b == NULL || spec == NULL)
    {
        if(b != NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "conv_build_ctx_init: null ctx/spec");
        }
        return false;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->b = b;
    ctx->spec = spec;
    ctx->arch = (arch != NULL) ? arch : "gfx950";
    ctx->ov = overrides;
    ctx->p = &spec->problem; /* p = spec.problem */

    /* Group merging (Gm). The kernargs describe the TRUE problem -- the host
     * packs them from the tensors, which do not merge -- so every merged extent
     * the tile covers is derived in-kernel from the build-time degree. Merging
     * is depthwise-only, so the merged per-group channel run is exactly Gm and
     * folds to the constant c_gm; only the reduction extent (K_gemm*Gm) stays a
     * runtime product. At group_merge 1 none of it is emitted. */
    rocke_implicit_gemm_conv_spec_merged_problem(spec, &ctx->merged_problem);
    ctx->p_load = &ctx->merged_problem;
    ctx->group_merge = (spec->group_merge > 1) ? spec->group_merge : 1;
    ctx->group_merge_log2 = 0;
    for(int _gm = ctx->group_merge; _gm > 1; _gm >>= 1)
        ctx->group_merge_log2++;
    ctx->merged = ctx->group_merge > 1;
    ctx->grouped = ctx->p->groups > 1 || ctx->merged;

    /* ---- spec.validate() ---- (line 787) */
    if(!rocke_implicit_gemm_conv_spec_validate(spec, reason, sizeof(reason)))
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", reason);
        return false;
    }

    /* ---- ok, why = is_valid_spec(spec, arch=arch); raise on reject ----
     * (lines 788-790) */
    if(!rocke_implicit_gemm_conv_is_valid_spec(spec, ctx->arch, reason, sizeof(reason)))
    {
        rocke_i_set_err(
            b, ROCKE_ERR_VALUE, "invalid conv_igemm spec for %s: %s", ctx->arch, reason);
        return false;
    }
    /* The override hands the MFMA its A operand directly, bypassing the LDS
     * fragment read where the fp32 -> tf32 reinterpretation happens. */
    if(rocke_conv_data_is_tf32(spec->mma_dtype) && overrides != NULL
       && overrides->a_operand_override != NULL)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "mma_dtype='tf32' does not support a_operand_override: the override "
                        "supplies the A operand in its own type, not as a TF32 fragment");
        return false;
    }
    /* The merged A/B addressing lives in the split address form; the
     * descriptor-DAG path a caller-supplied (n, ho, wo) decode forces has no
     * slot for the merged channel decode or the diagonal mask. (3-D, the other
     * descriptor-DAG path, is rejected by rocke_conv_fwd_group_merge_available.) */
    if(ctx->merged && overrides != NULL && overrides->a_mhw_index_fn != NULL)
    {
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "group_merge is not implemented with an a_mhw_index_fn override: "
                        "it needs the 2-D split address form");
        return false;
    }
    /* Forward-conv-only: reject default epilogue when vec_c > 1 (auto-derived from kpg).
     * Python build_implicit_gemm_conv calls is_valid_spec which now checks:
     *   _eff_vec_c = vector_size_c if set else default_vector_sizes(cpg,kpg,dtype_d)[2]
     *   if _eff_vec_c > 1 and epilogue == "default": raise ValueError(...)
     * This gate is NOT part of rocke_implicit_gemm_conv_is_valid_spec because
     * wgrad calls that function with a dummy forward spec and uses a separate
     * explicit-only vec_c check (its own is_valid_spec mirrors the old Python). */
    if(spec->epilogue && strcmp(spec->epilogue, "default") == 0)
    {
        int _eff_vec_c;
        if(spec->has_vector_size_c)
        {
            _eff_vec_c = spec->vector_size_c;
        }
        else
        {
            /* Read the *merged* problem: under group_merge the store runs over
             * kpg*Gm consecutive output channels, so a depthwise spec that looks
             * scalar here (kpg == 1) really stores Gm-wide. Using spec->problem
             * would make this rule never fire on exactly the specs merging
             * exists for, and the validator would then disagree with the emitter
             * about which epilogue is legal. Identical at group_merge 1. */
            rocke_conv_problem_t _merged;
            rocke_implicit_gemm_conv_spec_merged_problem(spec, &_merged);
            int _K = rocke_conv_problem_kpg(&_merged);
            bool _is_fp32_d = (spec->dtype_d && strcmp(spec->dtype_d, "fp32") == 0);
            if(_is_fp32_d)
                _eff_vec_c = (_K % 4 == 0) ? 4 : (_K % 2 == 0) ? 2 : 1;
            else
                _eff_vec_c = (_K % 8 == 0) ? 8 : (_K % 4 == 0) ? 4 : (_K % 2 == 0) ? 2 : 1;
        }
        if(_eff_vec_c > 1)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "invalid conv_igemm spec for %s: default epilogue is not "
                            "supported with vector size c: %d",
                            ctx->arch,
                            _eff_vec_c);
            return false;
        }
    }

    /* ---- b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu ---- (792-795)
     * The builder `b` is already constructed with spec.kernel_name() by the
     * caller (the Python `b = IRBuilder(spec.kernel_name())`). */
    if(spec->has_waves_per_eu && b->kernel != NULL)
    {
        rocke_attr_set_int(b, &b->kernel->attrs, "waves_per_eu", spec->waves_per_eu);
    }
    if(spec->sched_strategy && b->kernel != NULL)
    {
        static const char* const strategies[6] = {"",
                                                  "max-ilp",
                                                  "max-memory-clause",
                                                  "iterative-ilp",
                                                  "iterative-minreg",
                                                  "iterative-maxocc"};
        rocke_attr_set_str(
            b, &b->kernel->attrs, "scheduler_strategy", strategies[spec->sched_strategy]);
    }
    if(spec->no_agpr && b->kernel != NULL)
        rocke_attr_set_str(b, &b->kernel->attrs, "agpr_alloc", "0,0");

    /* ---- params (A/B/D + extra_params + *_bytes) ---- (797-803) */
    {
        rocke_param_opts_t a_opts;
        rocke_param_opts_t bp_opts;
        rocke_param_opts_t d_opts;
        /* ir_dtype_a/b/d = _ir_dtype(spec.data.dtype_a/b/d) */
        const rocke_type_t* ir_a = rocke_conv_ir_dtype(b, spec->dtype_a);
        const rocke_type_t* ir_b = rocke_conv_ir_dtype(b, spec->dtype_b);
        const rocke_type_t* ir_d = rocke_conv_ir_dtype(b, spec->dtype_d);
        if(ir_a == NULL || ir_b == NULL || ir_d == NULL)
        {
            return false; /* rocke_conv_ir_dtype set the builder error */
        }
        ctx->ir_dtype_a = ir_a;
        ctx->ir_dtype_b = ir_b;

        memset(&a_opts, 0, sizeof(a_opts));
        a_opts.noalias = true;
        a_opts.noalias_set = true;
        a_opts.readonly = true;
        a_opts.readonly_set = true;
        a_opts.align = 16;
        a_opts.align_set = true;
        ctx->A = rocke_b_param(b, "A", rocke_ptr_type(b, ir_a, "global"), &a_opts);

        memset(&bp_opts, 0, sizeof(bp_opts));
        bp_opts.noalias = true;
        bp_opts.noalias_set = true;
        bp_opts.readonly = true;
        bp_opts.readonly_set = true;
        bp_opts.align = 16;
        bp_opts.align_set = true;
        ctx->Bp = rocke_b_param(b, "B", rocke_ptr_type(b, ir_b, "global"), &bp_opts);

        memset(&d_opts, 0, sizeof(d_opts));
        d_opts.noalias = true;
        d_opts.noalias_set = true;
        /* The atomic split binary atomic-adds into D (read-modify-write). */
        d_opts.writeonly = !rocke_conv_fwd_split_k_atomic(spec);
        d_opts.writeonly_set = true;
        d_opts.align = 16;
        d_opts.align_set = true;
        ctx->D = rocke_b_param(b, "D", rocke_ptr_type(b, ir_d, "global"), &d_opts);

        /* extra_context = extra_params(b) if extra_params is not None else None */
        if(overrides != NULL && overrides->extra_params != NULL)
        {
            ctx->extra_context = overrides->extra_params(b, overrides->user);
        }
        else
        {
            ctx->extra_context = NULL;
        }

        ctx->A_bytes = rocke_b_param(b, "A_bytes", rocke_i32(), NULL);
        ctx->B_bytes = rocke_b_param(b, "B_bytes", rocke_i32(), NULL);
        ctx->D_bytes = rocke_b_param(b, "D_bytes", rocke_i32(), NULL);
    }

    /* ---- AOT runtime problem-dimension params ----
     * Emitted from the ordered ABI list, exactly as the Python builder emits
     * from conv_fwd_problem_block(), so the kernel's parameter order and the
     * launch signature cannot drift apart. */
    {
        const bool is_3d = spec->problem.is_3d;
        const rocke_conv_param_slot_t slots[] = {
            {"p_N", &ctx->p_N},
            {"p_Hi", &ctx->p_Hi},
            {"p_Wi", &ctx->p_Wi},
            {"p_C", &ctx->p_C},
            {"p_K", &ctx->p_K},
            {"p_Y", &ctx->p_Y},
            {"p_X", &ctx->p_X},
            {"p_Z", &ctx->p_Z},
            {"p_Di", &ctx->p_Di},
            {"p_sH", &ctx->p_sH},
            {"p_sW", &ctx->p_sW},
            {"p_pH", &ctx->p_pH},
            {"p_pW", &ctx->p_pW},
            {"p_dH", &ctx->p_dH},
            {"p_dW", &ctx->p_dW},
            {"p_sD", &ctx->p_sD},
            {"p_pD", &ctx->p_pD},
            {"p_dD", &ctx->p_dD},
            {"p_groups", &ctx->p_groups},
            {"p_Ho", &ctx->p_Ho},
            {"p_Wo", &ctx->p_Wo},
            {"p_Do", &ctx->p_Do},
            {"p_cpg", &ctx->p_cpg},
            {"p_kpg", &ctx->p_kpg},
            {"p_K_gemm", &ctx->p_K_gemm},
            {"p_M", &ctx->p_M},
            {"p_A_stride_n", &ctx->p_A_stride_n},
            {"p_A_stride_di", &ctx->p_A_stride_di},
            {"p_A_stride_hi", &ctx->p_A_stride_hi},
            {"p_A_stride_wi", &ctx->p_A_stride_wi},
            {"p_B_stride_k", &ctx->p_B_stride_k},
            {"p_B_stride_z", &ctx->p_B_stride_z},
            {"p_B_stride_y", &ctx->p_B_stride_y},
            {"p_B_stride_x", &ctx->p_B_stride_x},
            {"p_D_stride_n", &ctx->p_D_stride_n},
            {"p_D_stride_do", &ctx->p_D_stride_do},
            {"p_D_stride_ho", &ctx->p_D_stride_ho},
            {"p_D_stride_wo", &ctx->p_D_stride_wo},
            {"p_magic_m_Do_mult", &ctx->p_magic_m_Do_mult},
            {"p_magic_m_Do_shift", &ctx->p_magic_m_Do_shift},
            {"p_magic_m_Ho_mult", &ctx->p_magic_m_Ho_mult},
            {"p_magic_m_Ho_shift", &ctx->p_magic_m_Ho_shift},
            {"p_magic_m_Wo_mult", &ctx->p_magic_m_Wo_mult},
            {"p_magic_m_Wo_shift", &ctx->p_magic_m_Wo_shift},
            {"p_magic_k_Y_mult", &ctx->p_magic_k_Y_mult},
            {"p_magic_k_Y_shift", &ctx->p_magic_k_Y_shift},
            {"p_magic_k_X_mult", &ctx->p_magic_k_X_mult},
            {"p_magic_k_X_shift", &ctx->p_magic_k_X_shift},
            {"p_magic_k_cpg_mult", &ctx->p_magic_k_cpg_mult},
            {"p_magic_k_cpg_shift", &ctx->p_magic_k_cpg_shift},
            {"p_num_pid_m", &ctx->p_num_pid_m},
            {"p_num_pid_n", &ctx->p_num_pid_n},
        };
        rocke_conv_arg_list_t block;
        ctx->params_is_3d = is_3d;
        rocke_conv_fwd_problem_block(is_3d, &block);
        if(!rocke_conv_emit_param_block(
               b, &block, NULL, NULL, slots, (int)(sizeof(slots) / sizeof(slots[0]))))
        {
            return false;
        }
        /* p_pH_neg / p_pW_neg are emitted inside the A-descriptor builder,
         * where Python emits them, so the SSA numbering lines up. */
        ctx->p_pH_neg = NULL;
        ctx->p_pW_neg = NULL;
    }

    /* ---- split-K kernargs (spec.split_k > 1) ----
     * Python: the fp32 workspace, then the slice width and degree -- the same
     * trailing pair wgrad takes -- emitted right after the problem block. The
     * cluster form also declares its (1, 1, S) launch shape. */
    ctx->fwd_asplit = rocke_conv_fwd_split_k_atomic(spec);
    if(ctx->fwd_asplit)
    {
        /* Split-K launch block, appended after the problem block (conv_abi). */
        ctx->fwd_p_ks = rocke_b_param(b, "ks", rocke_i32(), NULL);
        ctx->fwd_p_ks_count = rocke_b_param(b, "ks_count", rocke_i32(), NULL);
        if(spec->split_tail)
            ctx->fwd_p_full_tiles = rocke_b_param(b, "full_tiles", rocke_i32(), NULL);
        if(spec->split_flag_store || spec->split_zero_first)
        {
            rocke_param_opts_t fo;
            memset(&fo, 0, sizeof(fo));
            fo.noalias = true;
            fo.noalias_set = true;
            ctx->fwd_p_sk_flags
                = rocke_b_param(b, "sk_flags", rocke_ptr_type(b, rocke_i32(), "global"), &fo);
        }
        if(spec->split_det)
        {
            rocke_param_opts_t fo;
            memset(&fo, 0, sizeof(fo));
            fo.noalias = true;
            fo.noalias_set = true;
            ctx->fwd_p_sk_flags
                = rocke_b_param(b, "sk_flags", rocke_ptr_type(b, rocke_i32(), "global"), &fo);
            ctx->fwd_p_sk_partials
                = rocke_b_param(b, "sk_partials", rocke_ptr_type(b, rocke_f32(), "global"), &fo);
        }
    }
    ctx->fwd_split = spec->split_k > 1 && !ctx->fwd_asplit;
    if(ctx->fwd_split)
    {
        rocke_param_opts_t ws_opts;
        memset(&ws_opts, 0, sizeof(ws_opts));
        ws_opts.noalias = true;
        ws_opts.noalias_set = true;
        ws_opts.align = 16;
        ws_opts.align_set = true;
        ctx->fwd_p_ws
            = rocke_b_param(b, "ws_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &ws_opts);
        ctx->fwd_p_ws_bytes = rocke_b_param(b, "ws_bytes", rocke_i32(), NULL);
        ctx->fwd_p_ks = rocke_b_param(b, "ks", rocke_i32(), NULL);
        ctx->fwd_p_ks_count = rocke_b_param(b, "ks_count", rocke_i32(), NULL);
        if(spec->split_k_cluster && b->kernel != NULL)
        {
            const int64_t dims[3] = {1, 1, spec->split_k_cluster};
            rocke_attr_set_int_list(b, &b->kernel->attrs, "cluster_dims", dims, 3);
        }
    }

    if(ctx->fwd_asplit && spec->split_tail && spec->split_tail_compact)
    {
        /* Compact split_tail grid: decode the flat workgroup id into the
         * (x, y, z) the default launch would have given this (tile, slice),
         * and serve every later block_id_* from it. */
        rocke_value_t* w = rocke_b_block_id_x(b);
        rocke_value_t* g = rocke_b_block_id_z(b);
        rocke_value_t* tiles = rocke_b_mul(b, ctx->p_num_pid_m, ctx->p_num_pid_n);
        rocke_value_t* tl = rocke_b_sub(b, tiles, ctx->fwd_p_full_tiles);
        rocke_value_t* tail = rocke_b_smax(b, tl, rocke_b_const_i32(b, 1));
        rocke_value_t* rr = rocke_b_sub(b, w, ctx->fwd_p_full_tiles);
        rocke_value_t* r = rocke_b_smax(b, rr, rocke_b_const_i32(b, 0));
        rocke_value_t* is_full = rocke_b_cmp_lt(b, w, ctx->fwd_p_full_tiles);
        rocke_value_t* z0 = rocke_b_const_i32(b, 0);
        rocke_value_t* sl = rocke_b_select(b, is_full, z0, rocke_b_div(b, r, tail));
        rocke_value_t* rm = rocke_b_mod(b, r, tail);
        rocke_value_t* ft = rocke_b_add(b, ctx->fwd_p_full_tiles, rm);
        rocke_value_t* tile = rocke_b_select(b, is_full, w, ft);
        rocke_value_t* vx = rocke_b_to_sgpr_u32(b, rocke_b_mod(b, tile, ctx->p_num_pid_n));
        rocke_value_t* vy = rocke_b_to_sgpr_u32(b, rocke_b_div(b, tile, ctx->p_num_pid_n));
        rocke_value_t* gk = rocke_b_mul(b, g, ctx->fwd_p_ks_count);
        rocke_value_t* vz = rocke_b_to_sgpr_u32(b, rocke_b_add(b, gk, sl));
        b->block_id_override[0] = vx;
        b->block_id_override[1] = vy;
        b->block_id_override[2] = vz;
    }

    /* ---- resolve op + atom + frag widths ---- (811-815) */
    ctx->op = rocke_conv_resolve_op(b, spec, ctx->arch);
    if(ctx->op == NULL)
    {
        return false; /* rocke_conv_resolve_op set the builder error */
    }
    ctx->is_wmma = (ctx->op->family != NULL && strcmp(ctx->op->family, "wmma") == 0);
    /* atom = spec.atom if op.family == "mma" else None.
     *
     * Python: ``ImplicitGemmConvSpec.atom`` is
     *     mfma_atom(spec.data.mma_a, warp_tile_m, warp_tile_n, warp_tile_k)
     * keyed on the MMA dtype: a TF32 spec stores fp32 but issues an XF32 atom,
     * whose fragment lengths differ from the fp32 atom's
     * and ``build_implicit_gemm_conv`` keeps it only on the MFMA path
     * (``atom = spec.atom if op.family == "mma" else None``). ``rocke_mfma_atom``
     * returns a pointer into the same immutable static catalog the epilogues
     * use, so the lookup is byte-identical to ``spec.atom``. NULL stays correct
     * on the WMMA family. */
    ctx->atom = ctx->is_wmma
                    ? NULL
                    : rocke_mfma_atom(rocke_conv_data_mma_operand(spec->dtype_a, spec->mma_dtype),
                                      spec->warp_tile_m,
                                      spec->warp_tile_n,
                                      spec->warp_tile_k);

    ctx->a_per_lane = ctx->op->srcs[0].frag_len;
    ctx->b_per_lane = ctx->op->srcs[1].frag_len;
    /* LDS operand element type follows the *storage* dtype the tiles were
     * written in: bf16 -> BF16, fp32 -> F32; fp16 goes through the default f16
     * path. Equal to the MMA operand type except under TF32 compute, where the
     * fp32 fragment is reinterpreted after the read (_load_mma_operand). */
    ctx->smem_dtype = rocke_conv_smem_dtype_for(spec->dtype_a);
    ctx->is_tf32 = rocke_conv_data_is_tf32(spec->mma_dtype);
    /* Instruction-stream shape of one logical MMA step, for the compv3/compv4
     * scheduling hints. 1/1 for every non-TF32 atom so their hints are
     * unchanged; under TF32 an 8-wide fp32 fragment is two ds_read_b128 and a
     * BF16x3-emulated atom issues three physical MFMAs. */
    if(ctx->is_tf32)
    {
        ctx->ds_reads_per_frag
            = (ctx->a_per_lane + ROCKE_CONV_TF32_LDS_LOAD_MAX - 1) / ROCKE_CONV_TF32_LDS_LOAD_MAX;
        ctx->mfmas_per_mma = rocke_conv_mfma_issues_per_mma(ctx->op);
    }
    else
    {
        ctx->ds_reads_per_frag = 1;
        ctx->mfmas_per_mma = 1;
    }
    ctx->c_per_lane = ctx->op->dst.frag_len;

    /* ---- block tile dims ---- (817) */
    ctx->block_m = spec->tile_m;
    ctx->block_n = spec->tile_n;
    ctx->block_k = spec->tile_k;

    /* ---- block/warp/lane decomposition (WarpGrid.from_atom().bind()) ----
     * (826-841). Fill the compile-time geometry the epilogues read; the bound
     * SSA (tid/lane/warp_*_idx/block_*_off) is produced by inlining WarpGrid.bind
     * directly below in its byte-identical builder-call order (no standalone C
     * helper), including the max_workgroup_size kernel attr the bind emits. */
    ctx->grid.tile_m = ctx->block_m;
    ctx->grid.tile_n = ctx->block_n;
    ctx->grid.tile_k = ctx->block_k;
    ctx->grid.warp_m = spec->warp_m;
    ctx->grid.warp_n = spec->warp_n;
    ctx->grid.warp_k = 1;
    ctx->grid.warp_tile_m = spec->warp_tile_m;
    ctx->grid.warp_tile_n = spec->warp_tile_n;
    ctx->grid.warp_tile_k = spec->warp_tile_k;
    ctx->grid.wave_size = spec->wave_size;
    /* WarpGrid.from_atom(op, tile_*, warp_*, wave_size).bind(b,
     *     block_m_axis="y", block_n_axis="x")  (geometry.py WarpGrid.bind).
     * warp_k == 1 and block_k_axis is None for the conv body, so this is the
     * simple (no split-K) lane decomposition. Emitted in the byte-identical
     * builder-call order of WarpGrid.bind (geometry.py lines 222-278):
     *
     *   b.kernel.attrs["max_workgroup_size"] = block_size
     *   wave = const(wave_size); c_warps_n = const(warp_n)
     *   c_warps_n_warp_m = const(warp_n*warp_m)
     *   c_tile_m/n/k = const(tile_m/n/k)
     *   tid = thread_id_x(); lane = mod(tid, wave); warp_id = div(tid, wave)
     *   warp_m_idx = div(warp_id, c_warps_n); warp_n_idx = mod(...)
     *   warp_k_idx = const(0)
     *   block_m_off = mul(block_id_y(), c_tile_m)
     *   block_n_off = mul(block_id_x(), c_tile_n); block_k_off = const(0)
     */
    if(b->kernel != NULL)
    {
        /* Wavelet uses launch_block_size (math + load waves); others use block_size. */
        int mwgs = (spec->pipeline != NULL && strcmp(spec->pipeline, "wavelet") == 0)
                       ? rocke_implicit_gemm_conv_spec_launch_block_size(spec)
                       : rocke_warp_grid_block_size(&ctx->grid);
        rocke_attr_set_int(b, &b->kernel->attrs, "max_workgroup_size", mwgs);
    }

    rocke_value_t* wave = rocke_b_const_i32(b, spec->wave_size);
    rocke_value_t* c_warps_n = rocke_b_const_i32(b, spec->warp_n);
    /* c_warps_n_warp_m is emitted by bind even though warp_k == 1 leaves it
     * unused on the no-split-K path; keep the const for byte-identity. */
    rocke_value_t* c_warps_n_warp_m = rocke_b_const_i32(b, spec->warp_n * spec->warp_m);
    rocke_value_t* c_tile_m = rocke_b_const_i32(b, ctx->grid.tile_m);
    rocke_value_t* c_tile_n = rocke_b_const_i32(b, ctx->grid.tile_n);
    /* c_tile_k is emitted by bind; block_k_axis is None so it is unused. */
    rocke_value_t* c_tile_k = rocke_b_const_i32(b, ctx->grid.tile_k);
    (void)c_warps_n_warp_m;
    (void)c_tile_k;

    rocke_value_t* tid_v = rocke_b_thread_id_x(b);
    rocke_value_t* lane_v = rocke_b_mod(b, tid_v, wave);
    rocke_value_t* warp_id_v = rocke_b_div(b, tid_v, wave);

    /* warp_k == 1 path */
    rocke_value_t* warp_m_idx_v = rocke_b_div(b, warp_id_v, c_warps_n);
    rocke_value_t* warp_n_idx_v = rocke_b_mod(b, warp_id_v, c_warps_n);
    rocke_value_t* warp_k_idx_v = rocke_b_const_i32(b, 0);

    rocke_value_t* block_m_off_b = rocke_b_mul(b, rocke_b_block_id_y(b), c_tile_m);
    rocke_value_t* block_n_off_b = rocke_b_mul(b, rocke_b_block_id_x(b), c_tile_n);
    rocke_value_t* block_k_off_b = rocke_b_const_i32(b, 0);

    ctx->grid.tid = tid_v;
    ctx->grid.lane = lane_v;
    ctx->grid.warp_id = warp_id_v;
    ctx->grid.warp_m_idx = warp_m_idx_v;
    ctx->grid.warp_n_idx = warp_n_idx_v;
    ctx->grid.warp_k_idx = warp_k_idx_v;
    ctx->grid.block_m_off = block_m_off_b;
    ctx->grid.block_n_off = block_n_off_b;
    ctx->grid.block_k_off = block_k_off_b;

    ctx->tid = ctx->grid.tid; /* grid.tid        */
    ctx->lane = ctx->grid.lane; /* grid.lane       */
    ctx->warp_id = ctx->grid.warp_id; /* grid.warp_id    */
    ctx->warp_m_idx = ctx->grid.warp_m_idx; /* grid.warp_m_idx */
    ctx->warp_n_idx = ctx->grid.warp_n_idx; /* grid.warp_n_idx */

    /* ---- common geometry constants ---- (843-845) */
    ctx->c0 = rocke_b_const_i32(b, 0);
    ctx->c_block_k = rocke_b_const_i32(b, ctx->block_k);
    if(ctx->merged)
    {
        /* Gm and its power-of-two split constants, materialised once, exactly
         * where Python's `if merged:` block emits them. Gm is a power of two
         * (enforced by the gate), so splitting the merged reduction index into
         * its (filter position, merged group) parts is a shift and a mask. */
        ctx->c_gm = rocke_b_const_i32(b, ctx->group_merge);
        ctx->c_gm_mask = rocke_b_const_i32(b, ctx->group_merge - 1);
        ctx->c_gm_shift = rocke_b_const_i32(b, ctx->group_merge_log2);
        /* Merged: [Z*]Y*X*Gm. The kernargs describe the TRUE problem, so the
         * merged reduction is scaled in-kernel by the build-time degree. */
        ctx->c_K_gemm = rocke_b_mul(b, ctx->p_K_gemm, ctx->c_gm);
    }
    else
    {
        ctx->c_gm = ctx->c_gm_mask = ctx->c_gm_shift = NULL;
        /* AOT: c_K_gemm is the runtime param p_K_gemm (was const_i32(p.K_gemm)) */
        ctx->c_K_gemm = ctx->p_K_gemm;
    }

    /* ---- per-CTA tile origins (chiplet-swizzle aware) ---- (858-879) */
    if(spec->chiplet_swizzle)
    {
        /* AOT: use dynamic variant with runtime p_num_pid_m/n params.
         * Python: chiplet_aware_super_tile_dynamic(b, wgid_flat,
         *             num_pid_m=p_num_pid_m, num_pid_n=p_num_pid_n, ...) */
        rocke_value_t* bid_y = rocke_b_block_id_y(b);
        rocke_value_t* mul_y = rocke_b_mul(b, bid_y, ctx->p_num_pid_n);
        rocke_value_t* bid_x = rocke_b_block_id_x(b);
        rocke_value_t* wgid_flat = rocke_b_add(b, mul_y, bid_x);
        rocke_super_tile_swizzle_result_t swz
            = rocke_chiplet_aware_super_tile_dynamic(b,
                                                     wgid_flat,
                                                     ctx->p_num_pid_m,
                                                     ctx->p_num_pid_n,
                                                     spec->chiplet_wgm,
                                                     spec->chiplet_num_xcds,
                                                     spec->chiplet_chunk_size);
        ctx->block_m_off_v = rocke_b_mul(b, swz.row, rocke_b_const_i32(b, ctx->block_m));
        ctx->block_n_off_v = rocke_b_mul(b, swz.col, rocke_b_const_i32(b, ctx->block_n));
        /* grid = dc_replace(grid, block_m_off=..., block_n_off=...) so the
         * downstream loaders / epilogues pick up the remapped origins. */
        ctx->grid.block_m_off = ctx->block_m_off_v;
        ctx->grid.block_n_off = ctx->block_n_off_v;
    }
    else if((spec->split_streamk || spec->split_hybrid) && spec->split_k > 1)
    {
        /* Stream-K / hybrid: everything from here to the epilogue is emitted
         * inside the segment loop (closed after the epilogue). */
        rocke_value_t* c0 = ctx->c0;
        rocke_value_t* c1 = rocke_b_const_i32(b, 1);
        rocke_value_t* tiles = rocke_b_mul(b, ctx->p_num_pid_m, ctx->p_num_pid_n);
        rocke_value_t* kr = rocke_b_add(b, ctx->c_K_gemm, rocke_b_const_i32(b, ctx->block_k - 1));
        rocke_value_t* kt = rocke_b_div(b, kr, ctx->c_block_k);
        rocke_value_t* T = rocke_b_mul(b, tiles, kt);
        rocke_value_t* w = rocke_b_block_id_x(b);
        rocke_value_t* nseg;
        rocke_value_t *lo = NULL, *hi = NULL, *t0 = NULL;
        rocke_value_t *P = NULL, *np = NULL, *tp = NULL, *r0 = NULL;
        if(spec->split_hybrid)
        {
            rocke_value_t* S = rocke_b_div(b, ctx->fwd_p_ks_count, tiles);
            np = rocke_b_mul(b, S, tiles);
            rocke_value_t* H = rocke_b_sub(b, ctx->fwd_p_ks_count, np);
            rocke_value_t* hpos = rocke_b_cmp_lt(b, c0, H);
            rocke_value_t* hm1 = rocke_b_sub(b, H, c1);
            rocke_value_t* tq = rocke_b_add(b, tiles, hm1);
            rocke_value_t* hmx = rocke_b_smax(b, H, c1);
            rocke_value_t* q = rocke_b_select(b, hpos, rocke_b_div(b, tq, hmx), c0);
            rocke_value_t* E = rocke_b_const_i32(b, spec->split_hybrid);
            rocke_value_t* qk = rocke_b_mul(b, q, kt);
            rocke_value_t* qm1 = rocke_b_smax(b, rocke_b_sub(b, q, c1), c0);
            rocke_value_t* qe = rocke_b_mul(b, qm1, E);
            rocke_value_t* num = rocke_b_add(b, qk, qe);
            rocke_value_t* qs = rocke_b_mul(b, q, S);
            rocke_value_t* den = rocke_b_add(b, c1, qs);
            rocke_value_t* Pb = rocke_b_div(b, num, den);
            rocke_value_t* S1 = rocke_b_smax(b, S, c1);
            rocke_value_t* hpos2 = rocke_b_cmp_lt(b, c0, H);
            rocke_value_t* kts = rocke_b_div(b, kt, S1);
            rocke_value_t* pa = rocke_b_smin(b, Pb, kts);
            rocke_value_t* s1m = rocke_b_sub(b, S1, c1);
            rocke_value_t* kts1 = rocke_b_add(b, kt, s1m);
            rocke_value_t* pb = rocke_b_div(b, kts1, S1);
            P = rocke_b_to_sgpr_u32(b, rocke_b_select(b, hpos2, pa, pb));
            rocke_value_t* prim = rocke_b_cmp_lt(b, w, np);
            rocke_value_t* wl = w;
            if(spec->split_xcd_remap)
            {
                /* The aligned slices (slice-major) XCD-contiguously. */
                rocke_value_t* rm = rocke_chiplet_transform_chunked_runtime(
                    b, w, np, spec->split_xcd_remap, NULL);
                wl = rocke_b_select(b, prim, rm, w);
            }
            rocke_value_t* s_ = rocke_b_div(b, wl, tiles);
            tp = rocke_b_mod(b, wl, tiles);
            rocke_value_t* wn = rocke_b_sub(b, w, np);
            r0 = rocke_b_mul(b, wn, q);
            rocke_value_t* r1 = rocke_b_smin(b, rocke_b_add(b, r0, q), tiles);
            rocke_value_t* rd = rocke_b_smax(b, rocke_b_sub(b, r1, r0), c0);
            nseg = rocke_b_to_sgpr_u32(b, rocke_b_select(b, prim, c1, rd));
            ctx->shy_S = S;
            ctx->shy_H = H;
            ctx->shy_s = s_;
            ctx->shy_prim = prim;
        }
        else
        {
            /* floor(w * T / G) as w * (T / G) + w * (T % G) / G: w * T
             * overflows i32 on large problems, these terms do not (G < 2^15). */
            rocke_value_t* G = ctx->fwd_p_ks_count;
            rocke_value_t* q = rocke_b_div(b, T, G);
            rocke_value_t* r = rocke_b_mod(b, T, G);
            auto part = [&](rocke_value_t* w_) -> rocke_value_t* {
                rocke_value_t* wq = rocke_b_mul(b, w_, q);
                rocke_value_t* wr = rocke_b_div(b, rocke_b_mul(b, w_, r), G);
                return rocke_b_add(b, wq, wr);
            };
            lo = rocke_b_to_sgpr_u32(b, part(w));
            rocke_value_t* w1 = rocke_b_add(b, w, c1);
            hi = rocke_b_to_sgpr_u32(b, part(w1));
            t0 = rocke_b_div(b, lo, kt);
            rocke_value_t* t1 = rocke_b_div(b, rocke_b_sub(b, hi, c1), kt);
            rocke_value_t* lt = rocke_b_cmp_lt(b, lo, hi);
            rocke_value_t* cnt = rocke_b_add(b, rocke_b_sub(b, t1, t0), c1);
            nseg = rocke_b_select(b, lt, cnt, c0);
        }
        rocke_for_t lp = rocke_b_scf_for(b, c0, nseg, c1, "fsk_seg");
        /* Every segment rewrites the LDS it reads (a barrier ends the body). */
        rocke_attr_set_bool(b, &lp.op->attrs, "smem_iter_local", true);
        rocke_b_region_enter(b, lp.body);
        ctx->fsk_open = true;
        rocke_value_t* seg = lp.iv;
        if(spec->split_hybrid)
        {
            rocke_value_t* rs = rocke_b_add(b, r0, seg);
            ctx->fsk_tile = rocke_b_to_sgpr_u32(b, rocke_b_select(b, ctx->shy_prim, tp, rs));
            rocke_value_t* SP = rocke_b_mul(b, ctx->shy_S, P);
            rocke_value_t* sP = rocke_b_mul(b, ctx->shy_s, P);
            rocke_value_t* klo = rocke_b_select(b, ctx->shy_prim, sP, SP);
            ctx->fsk_k_lo = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, klo, ctx->c_block_k));
            rocke_value_t* s1 = rocke_b_add(b, ctx->shy_s, c1);
            rocke_value_t* s1P = rocke_b_mul(b, s1, P);
            rocke_value_t* mn = rocke_b_smin(b, s1P, kt);
            rocke_value_t* khi = rocke_b_select(b, ctx->shy_prim, mn, kt);
            ctx->fsk_k_hi = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, khi, ctx->c_block_k));
        }
        else
        {
            ctx->fsk_tile = rocke_b_to_sgpr_u32(b, rocke_b_add(b, t0, seg));
            rocke_value_t* base = rocke_b_mul(b, ctx->fsk_tile, kt);
            rocke_value_t* m1 = rocke_b_smax(b, lo, base);
            ctx->fsk_k_lo
                = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, rocke_b_sub(b, m1, base), ctx->c_block_k));
            rocke_value_t* bk = rocke_b_add(b, base, kt);
            rocke_value_t* m2 = rocke_b_smin(b, hi, bk);
            ctx->fsk_k_hi
                = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, rocke_b_sub(b, m2, base), ctx->c_block_k));
        }
        rocke_value_t* mt = rocke_b_div(b, ctx->fsk_tile, ctx->p_num_pid_n);
        ctx->block_m_off_v
            = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, mt, rocke_b_const_i32(b, ctx->block_m)));
        rocke_value_t* nt = rocke_b_mod(b, ctx->fsk_tile, ctx->p_num_pid_n);
        ctx->block_n_off_v
            = rocke_b_to_sgpr_u32(b, rocke_b_mul(b, nt, rocke_b_const_i32(b, ctx->block_n)));
        /* The thread's coordinates through an opaque per-segment copy, so the
         * per-thread values derived from them stay inside the segment loop. */
        rocke_inline_asm_opts_t ao;
        memset(&ao, 0, sizeof(ao));
        ao.sideeffect = true;
        ao.sideeffect_set = true;
        const rocke_type_t* i32t = rocke_i32();
        rocke_op_t* aop = rocke_b_inline_asm(b, "", "=v,0", &ctx->grid.tid, 1, &i32t, 1, &ao);
        rocke_value_t* tid = aop ? aop->results[0] : NULL;
        rocke_value_t* wave = rocke_b_const_i32(b, spec->wave_size);
        rocke_value_t* lane = rocke_b_mod(b, tid, wave);
        rocke_value_t* warp_id = rocke_b_div(b, tid, wave);
        rocke_value_t* wmi = rocke_b_div(b, warp_id, rocke_b_const_i32(b, spec->warp_n));
        rocke_value_t* wni = rocke_b_mod(b, warp_id, rocke_b_const_i32(b, spec->warp_n));
        ctx->grid.block_m_off = ctx->block_m_off_v;
        ctx->grid.block_n_off = ctx->block_n_off_v;
        ctx->grid.tid = tid;
        ctx->grid.lane = lane;
        ctx->grid.warp_id = warp_id;
        ctx->grid.warp_m_idx = wmi;
        ctx->grid.warp_n_idx = wni;
        ctx->tid = tid;
        ctx->lane = lane;
        ctx->warp_id = warp_id;
        ctx->warp_m_idx = wmi;
        ctx->warp_n_idx = wni;
    }
    else if(spec->split_xcd_remap && spec->split_k > 1)
    {
        /* The whole launch of one group, slice-major (hardware order: x, y,
         * then z = group * ks_count + slice), remapped XCD-contiguously. */
        rocke_value_t* tiles = rocke_b_mul(b, ctx->p_num_pid_m, ctx->p_num_pid_n);
        rocke_value_t* bz = rocke_b_block_id_z(b);
        rocke_value_t* zs = rocke_b_mod(b, bz, ctx->fwd_p_ks_count);
        rocke_value_t* zm = rocke_b_mul(b, zs, ctx->p_num_pid_m);
        rocke_value_t* zy = rocke_b_add(b, zm, rocke_b_block_id_y(b));
        rocke_value_t* zn = rocke_b_mul(b, zy, ctx->p_num_pid_n);
        rocke_value_t* hw = rocke_b_add(b, zn, rocke_b_block_id_x(b));
        rocke_value_t* nw = rocke_b_mul(b, tiles, ctx->fwd_p_ks_count);
        rocke_value_t* lg
            = rocke_chiplet_transform_chunked_runtime(b, hw, nw, spec->split_xcd_remap, NULL);
        ctx->fwd_skx_slice = rocke_b_div(b, lg, tiles);
        rocke_value_t* tile = rocke_b_sub(b, lg, rocke_b_mul(b, ctx->fwd_skx_slice, tiles));
        rocke_value_t* mt = rocke_b_div(b, tile, ctx->p_num_pid_n);
        ctx->block_m_off_v = rocke_b_mul(b, mt, rocke_b_const_i32(b, ctx->block_m));
        rocke_value_t* nt = rocke_b_mod(b, tile, ctx->p_num_pid_n);
        ctx->block_n_off_v = rocke_b_mul(b, nt, rocke_b_const_i32(b, ctx->block_n));
        ctx->grid.block_m_off = ctx->block_m_off_v;
        ctx->grid.block_n_off = ctx->block_n_off_v;
    }
    else if(spec->xcd_remap)
    {
        /* XCD-contiguous tile order (ImplicitGemmConvSpec.xcd_remap), with the
         * optional output-plane band order of the M tiles (m_band). */
        rocke_value_t* num_wgs = rocke_b_mul(b, ctx->p_num_pid_m, ctx->p_num_pid_n);
        rocke_value_t* bid_y = rocke_b_block_id_y(b);
        rocke_value_t* mul_y = rocke_b_mul(b, bid_y, ctx->p_num_pid_n);
        rocke_value_t* bid_x = rocke_b_block_id_x(b);
        rocke_value_t* wgid_flat = rocke_b_add(b, mul_y, bid_x);
        rocke_value_t* logical;
        if(spec->split_tail)
        {
            /* Remap the full tiles among themselves only; the split tail keeps
             * launch order. */
            rocke_value_t* is_f = rocke_b_cmp_lt(b, wgid_flat, ctx->fwd_p_full_tiles);
            rocke_value_t* rm = rocke_chiplet_transform_chunked_runtime(
                b, wgid_flat, ctx->fwd_p_full_tiles, spec->xcd_remap, NULL);
            logical = rocke_b_select(b, is_f, rm, wgid_flat);
        }
        else
            logical = rocke_chiplet_transform_chunked_runtime(
                b, wgid_flat, num_wgs, spec->xcd_remap, NULL);
        rocke_value_t* mt = rocke_b_div(b, logical, ctx->p_num_pid_n);
        if(spec->m_band && spec->split_tail)
        {
            /* Band order over the full tiles' whole M rows only. */
            rocke_value_t* is_f = rocke_b_cmp_lt(b, wgid_flat, ctx->fwd_p_full_tiles);
            rocke_value_t* nmt = rocke_b_div(b, ctx->fwd_p_full_tiles, ctx->p_num_pid_n);
            rocke_value_t* plane = rocke_b_mul(b, ctx->p_Ho, ctx->p_Wo);
            rocke_value_t* bo
                = rocke_conv_emit_m_band_order(b, mt, nmt, plane, ctx->block_m, NULL, spec->m_band);
            mt = rocke_b_select(b, is_f, bo, mt);
        }
        else if(spec->m_band)
        {
            rocke_value_t* plane = rocke_b_mul(b, ctx->p_Ho, ctx->p_Wo);
            mt = rocke_conv_emit_m_band_order(
                b, mt, ctx->p_num_pid_m, plane, ctx->block_m, NULL, spec->m_band);
        }
        ctx->block_m_off_v = rocke_b_mul(b, mt, rocke_b_const_i32(b, ctx->block_m));
        rocke_value_t* nt = rocke_b_mod(b, logical, ctx->p_num_pid_n);
        ctx->block_n_off_v = rocke_b_mul(b, nt, rocke_b_const_i32(b, ctx->block_n));
        ctx->grid.block_m_off = ctx->block_m_off_v;
        ctx->grid.block_n_off = ctx->block_n_off_v;
    }
    else
    {
        ctx->block_m_off_v = ctx->grid.block_m_off;
        ctx->block_n_off_v = ctx->grid.block_n_off;
    }

    /* ---- grouped conv: group index + absolute output-filter base ---- (818-831)
     * Python:
     *   grouped = p.groups > 1 or merged
     *   if grouped:
     *       group_idx = b.block_id_z()
     *       k_out_group_base = b.mul(group_idx, b.const_i32(p.kpg))
     *   else: group_idx = None; k_out_group_base = None
     * Both are NULL for groups == 1 (byte-identical ungrouped path).
     *
     * Merged: "group" is the merged group (gridDim.z runs 0..groups/Gm) and
     * the path stays engaged even at Gm == groups -- see ctx->grouped. */
    rocke_value_t* split_group_z = NULL;
    if(ctx->fwd_split)
    {
        /* Split-K: the group and the K slice share z: z = group * ks_count +
         * slice, as in wgrad. Slice s reduces [s*ks, (s+1)*ks); the host rounds
         * ks to whole K tiles, and the tail past K_gemm reads zero through the
         * descriptor bounds, so every slice runs the same bound computation. */
        rocke_value_t* z_id = rocke_b_block_id_z(b);
        if(ctx->grouped)
        {
            split_group_z = rocke_b_to_sgpr_u32(b, rocke_b_div(b, z_id, ctx->fwd_p_ks_count));
            rocke_value_t* g_ks = rocke_b_mul(b, split_group_z, ctx->fwd_p_ks_count);
            ctx->fwd_slice_id = rocke_b_sub(b, z_id, g_ks);
        }
        else
        {
            ctx->fwd_slice_id = z_id;
        }
        rocke_value_t* lo_mul = rocke_b_mul(b, ctx->fwd_slice_id, ctx->fwd_p_ks);
        ctx->kloop_k_lo = rocke_b_to_sgpr_u32(b, lo_mul);
        rocke_value_t* hi_add = rocke_b_add(b, ctx->kloop_k_lo, ctx->fwd_p_ks);
        ctx->kloop_k_hi = rocke_b_to_sgpr_u32(b, hi_add);
    }
    if(ctx->fwd_asplit)
    {
        /* gridDim.z = groups * ks_count: group = z / ks_count, slice = z % ks_count. */
        rocke_value_t* z = rocke_b_block_id_z(b);
        (void)z;
        rocke_value_t* slice = NULL;
        if(spec->split_streamk || spec->split_hybrid)
        {
            ctx->kloop_k_lo = ctx->fsk_k_lo;
            ctx->kloop_k_hi = ctx->fsk_k_hi;
        }
        else
        {
            slice = (spec->split_xcd_remap && ctx->fwd_skx_slice != NULL)
                        ? ctx->fwd_skx_slice
                        : rocke_b_mod(b, z, ctx->fwd_p_ks_count);
            ctx->kloop_k_lo = rocke_b_mul(b, slice, ctx->fwd_p_ks);
            ctx->kloop_k_hi = rocke_b_add(b, ctx->kloop_k_lo, ctx->fwd_p_ks);
        }
        ctx->fwd_slice_id = slice;
        if(spec->split_tail)
        {
            /* Launch-order tile index: the first full_tiles tiles run whole in
             * slice 0; slices > 0 of them exit. */
            rocke_value_t* by = rocke_b_block_id_y(b);
            rocke_value_t* wy = rocke_b_mul(b, by, ctx->p_num_pid_n);
            rocke_value_t* wg_lin = rocke_b_add(b, wy, rocke_b_block_id_x(b));
            ctx->fwd_is_full = rocke_b_cmp_lt(b, wg_lin, ctx->fwd_p_full_tiles);
            rocke_value_t* nz = rocke_b_cmp_ne(b, slice, ctx->c0);
            rocke_if_t ex = rocke_b_scf_if(b, rocke_b_land(b, ctx->fwd_is_full, nz));
            rocke_b_region_enter(b, ex.then_region);
            rocke_b_ret(b);
            rocke_b_region_leave(b);
            ctx->kloop_k_lo = rocke_b_select(b, ctx->fwd_is_full, ctx->c0, ctx->kloop_k_lo);
            ctx->kloop_k_hi = rocke_b_select(b, ctx->fwd_is_full, ctx->c_K_gemm, ctx->kloop_k_hi);
        }
    }
    if(ctx->grouped)
    {
        /* Python: group_idx = b.block_id_z(); k_out_group_base = b.mul(group_idx, b.const_i32(kpg))
         * Bind subexpressions in Python's left-to-right order to pin SSA ids.
         * Split-K: the group is the z quotient decoded above; the atomic split
         * divides z by ks_count. */
        if(ctx->fwd_asplit)
        {
            rocke_value_t* z = rocke_b_block_id_z(b);
            ctx->group_idx = rocke_b_div(b, z, ctx->fwd_p_ks_count);
        }
        else
            ctx->group_idx = ctx->fwd_split ? split_group_z : rocke_b_block_id_z(b);
        /* AOT: the runtime p_kpg param (was const_i32(p.kpg)). Merged: the
         * merged kpg, which is Gm exactly (depthwise only), so c_gm. */
        ctx->k_out_group_base
            = rocke_b_mul(b, ctx->group_idx, ctx->merged ? ctx->c_gm : ctx->p_kpg);
    }
    else
    {
        ctx->group_idx = NULL;
        ctx->k_out_group_base = NULL;
    }

    /* ---- LDS plan ---- (894-896). lds_layout = spec.effective_lds_layout():
     * sync path pads each K-row by +8 halves (when tile_k >= 16) to dodge LDS
     * bank conflicts; the async / packed path uses +0 (lane-contiguous LDS).
     * Ported via the LdsLayout accessor (spec_descriptors TU) so the derivation
     * + layout.validate() + (on the async path) validate_for_async() match
     * Python. On rejection set the builder's sticky error and bail. */
    {
        char lds_reason[ROCKE_ERR_MSG_CAP];
        /* spec.validate() (above) already ran effective_lds_layout +
         * validate_for_async, so these cannot fail here for a validated spec;
         * route the population through the accessor anyway (single source of
         * truth) and surface any error defensively. */
        if(!rocke_implicit_gemm_conv_spec_effective_lds_layout(
               spec, &ctx->lds_layout, lds_reason, sizeof(lds_reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", lds_reason);
            return false;
        }
        if(spec->async_dma
           && !rocke_conv_lds_layout_validate_for_async(
               &ctx->lds_layout, lds_reason, sizeof(lds_reason)))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", lds_reason);
            return false;
        }
    }

    /* smem_alloc A_smem / B_smem with storage_shape(rows) = (rows, row_stride) */
    {
        int a_shape[2];
        int b_shape[2];
        a_shape[0] = rocke_conv_xhalo_a_rows(spec);
        a_shape[1] = ctx->lds_layout.row_stride;
        b_shape[0] = rocke_conv_xhalo_b_rows(spec);
        b_shape[1] = ctx->lds_layout.row_stride;
        ctx->A_smem = rocke_b_smem_alloc(b, ctx->ir_dtype_a, a_shape, 2, "A_smem");
        ctx->B_smem = rocke_b_smem_alloc(b, ctx->ir_dtype_b, b_shape, 2, "B_smem");

        /* Only async_dma and unroll_k reach a K-loop that alternates buffers:
         * async_dma takes the SoftwarePipeline branch and unroll_k hand-rolls a
         * ping-pong.  "compv4" alone shares the plain single-buffer loop with
         * "mem"/"compv3" and differs only in scheduling hints, so allocating a
         * second A/B tile for it was dead and charged LDS the kernel never used.
         * dtl fills its two stages by DMA (its own two-stage loop).
         * Mirrors the Python double_buffer condition. */
        ctx->double_buffer
            = spec->async_dma || spec->unroll_k || spec->dtl || spec->reg_prefetch == 2;
        if(spec->pp_b_double)
        {
            /* rpf_pingpong: B alone in two buffers (A stays single). */
            ctx->A_smem2 = ctx->A_smem;
            ctx->B_smem2 = rocke_b_smem_alloc(b, ctx->ir_dtype_b, b_shape, 2, "B_smem2");
        }
        else if(ctx->double_buffer)
        {
            int a2_shape[2] = {ctx->block_m, ctx->lds_layout.row_stride};
            int b2_shape[2] = {ctx->block_n, ctx->lds_layout.row_stride};
            ctx->A_smem2 = rocke_b_smem_alloc(b, ctx->ir_dtype_a, a2_shape, 2, "A_smem2");
            ctx->B_smem2 = rocke_b_smem_alloc(b, ctx->ir_dtype_b, b2_shape, 2, "B_smem2");
        }
        else
        {
            ctx->A_smem2 = ctx->A_smem;
            ctx->B_smem2 = ctx->B_smem;
        }
    }

    /* ---- per-warp MFMA tile counts ---- (915-917) */
    ctx->mfmas_m = rocke_implicit_gemm_conv_spec_mfmas_per_warp_m(spec);
    ctx->mfmas_n = rocke_implicit_gemm_conv_spec_mfmas_per_warp_n(spec);
    ctx->k_atoms = rocke_implicit_gemm_conv_spec_k_atoms_per_tile_k(spec);

    /* ---- accumulators ---- (919-922).
     * acc_init = zero_vec_f32(op.srcs[2].frag_len); accs = [(acc_m{mi}_n{ni}, acc_init)
     * for mi in range(mfmas_m) for ni in range(mfmas_n)]. */
    ctx->acc_init = rocke_b_zero_vec_f32(b, ctx->op->srcs[2].frag_len);
    ctx->num_accs = ctx->mfmas_m * ctx->mfmas_n;
    if(ctx->num_accs < 0 || ctx->num_accs > ROCKE_CONV_MAX_ACCS)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "conv: too many accumulators (%d)", ctx->num_accs);
        return false;
    }
    i = 0;
    for(mi = 0; mi < ctx->mfmas_m; ++mi)
    {
        for(ni = 0; ni < ctx->mfmas_n; ++ni)
        {
            /* "acc_m{mi}_n{ni}" -- arena-stable name matching the Python
             * f-string exactly (no fresh-counter suffix). */
            char tmp[32];
            snprintf(tmp, sizeof(tmp), "acc_m%d_n%d", mi, ni);
            ctx->acc_names[i] = rocke_arena_strdup(&b->arena, tmp);
            ctx->acc_inits[i] = ctx->acc_init;
            ++i;
        }
    }

    /* ---- global -> LDS coalesced copy plan ---- (924-925) */
    ctx->threads = rocke_implicit_gemm_conv_spec_block_size(spec);
    /* Python _sync_load_vecs defaults: A from the merged channel run, B forced
     * scalar under merge. Equal to each other at group_merge 1. */
    ctx->load_vec = rocke_conv_default_load_vec(spec);
    ctx->load_vec_b = rocke_conv_default_load_vec_b(spec);

    /* ---- coordinate-transform descriptors ---- (935-936).
     * Pointwise fast path: Y=X=1, stride=1, pad=0 -> descriptors are NULL and
     * flat multiply+add arithmetic is used in a_descriptor/b_descriptor/epilogues.
     * A_desc decompose_m = (a_mhw_index_fn is None). */
    {
        ctx->is_pointwise = rocke_conv_problem_is_pointwise(ctx->p);
        ctx->c_wgK_pw = 0; /* forward conv: unused */
        ctx->c_wgN_pw = 0; /* forward conv: unused */
        /* forward conv: default rocke_conv_b_descriptor, unless merging, which
         * needs the k_gemm split and the diagonal mask. Merge rejects both
         * async_dma and pointwise, so in practice only the sync non-pointwise
         * leg sees the override -- but installing it here rather than at one
         * call site means both loader legs pick it up if either gate relaxes. */
        ctx->b_descriptor_fn = (ctx->group_merge > 1) ? rocke_conv_b_descriptor_merged : NULL;
        if(ctx->is_pointwise)
        {
            ctx->c_M_pw = rocke_conv_problem_m(ctx->p);
            ctx->c_C_pw = rocke_conv_problem_cpg(ctx->p);
            ctx->c_K_pw = rocke_conv_problem_kpg(ctx->p);
            ctx->A_desc = NULL;
            ctx->B_desc = NULL;
        }
        else
        {
            ctx->c_M_pw = 0;
            ctx->c_C_pw = 0;
            ctx->c_K_pw = 0;
            /* AOT: use dynamic descriptor builders with runtime SSA Values.
             * These mirror Python _make_a_descriptor_dynamic / _make_b_descriptor_dynamic. */
            bool decompose_m = !(overrides != NULL && overrides->a_mhw_index_fn != NULL);
            ctx->A_desc = (struct rocke_tensor_descriptor*)rocke_conv_make_a_descriptor_dynamic(
                b, ctx, decompose_m);
            ctx->B_desc
                = (struct rocke_tensor_descriptor*)rocke_conv_make_b_descriptor_dynamic(b, ctx);
        }
        ctx->D_desc = NULL; /* built below, before the K-loop */
    }

    /* ---- pointwise IR constants: AOT uses runtime params, not const_i32 ---- */
    if(ctx->is_pointwise)
    {
        /* Python: _c_C_ir = p_cpg, _c_K_ir = p_kpg, _c_M_ir = p_M, _always_valid = 1 */
        ctx->ir_c_C_pw = ctx->p_cpg;
        ctx->ir_c_K_pw = ctx->p_kpg;
        ctx->ir_c_M_pw = ctx->p_M;
        ctx->ir_always_valid = rocke_b_const_i32(b, 1);
        /* Python: _pw_a_chan_base = b.mul(group_idx, p_cpg) if grouped else None.
         * Grouped: A's pixel row is all C channels and the group's slab starts
         * at g*cpg. Merge rejects pointwise, so grouped means groups > 1. */
        ctx->ir_pw_a_chan_base = ctx->grouped ? rocke_b_mul(b, ctx->group_idx, ctx->p_cpg) : NULL;
    }
    else
    {
        ctx->ir_c_C_pw = ctx->ir_c_K_pw = ctx->ir_c_M_pw = ctx->ir_always_valid = NULL;
        ctx->ir_pw_a_chan_base = NULL;
    }

    /* ---- buffer resources (CK-Tile views over A/B/D) ---- (946-951) */
    rocke_conv_make_buffer_resource(b, ctx->A, ctx->A_bytes, &ctx->a_buf_rsrc);
    rocke_conv_make_buffer_resource(b, ctx->Bp, ctx->B_bytes, &ctx->b_buf_rsrc);
    rocke_conv_make_buffer_resource(b, ctx->D, ctx->D_bytes, &ctx->d_buf_rsrc);
    ctx->a_rsrc = ctx->a_buf_rsrc.rsrc;
    ctx->b_rsrc = ctx->b_buf_rsrc.rsrc;
    ctx->d_rsrc = ctx->d_buf_rsrc.rsrc;

    /* ---- input_cache_setup(b, spec, grid, a_rsrc) ---- (952-956) */
    if(overrides != NULL && overrides->input_cache_setup != NULL)
    {
        ctx->input_cache_context
            = overrides->input_cache_setup(b, spec, &ctx->grid, ctx->a_rsrc, overrides->user);
    }
    else
    {
        ctx->input_cache_context = NULL;
    }

    /* ---- mutable cell read by a_descriptor / b_descriptor ---- (984) */
    ctx->k_off_capture = NULL; /* Python: k_off_capture = [None] */

    /* ---- loaders (exactly one family populated) ---- (986-1027) */
    ctx->async_dma = spec->async_dma;
    ctx->have_async_loaders = false;
    ctx->have_sync_loaders = false;
    ctx->have_wavelet_loaders = false;

    if(ctx->async_dma)
    {
        /* contig_cols = cpg: the tile's col axis is the reduction index (y, x, c)
         * and only the inner c is stride-1, so a chunk wider than cpg -- or one
         * that does not divide it -- would straddle a filter position and fetch
         * the wrong elements with no diagnostic. Mirrors the Python call.
         * max_dwords = the arch's own buffer_load_lds width cap (CDNA3 moves
         * only a dword per lane; the b96/b128 forms are CDNA4). Over-wide is
         * not diagnosed -- the backend aborts the process -- so the cap is
         * applied here, exactly as async_tile_loaders(spec, arch) does. */
        const int cpg = rocke_conv_problem_cpg(&spec->problem);
        const int max_dwords
            = rocke_archtarget_async_lds_max_dwords(rocke_archtarget_from_gfx(ctx->arch));
        rocke_status_t sa = rocke_async_tile_loader_from_tile_typed(ctx->block_m,
                                                                    ctx->block_k,
                                                                    ctx->threads,
                                                                    spec->wave_size,
                                                                    ctx->ir_dtype_a,
                                                                    max_dwords,
                                                                    cpg,
                                                                    &ctx->a_loader);
        rocke_status_t sb = rocke_async_tile_loader_from_tile_typed(ctx->block_n,
                                                                    ctx->block_k,
                                                                    ctx->threads,
                                                                    spec->wave_size,
                                                                    ctx->ir_dtype_b,
                                                                    max_dwords,
                                                                    cpg,
                                                                    &ctx->b_loader);
        if(sa != ROCKE_OK || sb != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "conv: async tile loader from_tile failed");
            return false;
        }
        ctx->have_async_loaders = true;
    }
    else if(spec->pipeline != NULL && strcmp(spec->pipeline, "wavelet") == 0)
    {
        /* Wavelet loaders are sized to num_load_waves * wave_size threads
         * (load-wave-relative thread index is load_tid = tid - block_size). */
        int load_threads = spec->num_load_waves * spec->wave_size;
        int load_vec_a = spec->has_vector_size_a ? spec->vector_size_a : ctx->load_vec;
        int load_vec_b = spec->has_vector_size_b ? spec->vector_size_b : ctx->load_vec_b;
        rocke_status_t sa = rocke_coalesced_tile_loader_from_tile(
            ctx->block_m, ctx->block_k, load_threads, load_vec_a, true, &ctx->a_wavelet_loader);
        rocke_status_t sb = rocke_coalesced_tile_loader_from_tile(
            ctx->block_n, ctx->block_k, load_threads, load_vec_b, true, &ctx->b_wavelet_loader);
        if(sa != ROCKE_OK || sb != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "conv: wavelet tile loader from_tile failed");
            return false;
        }
        ctx->a_wavelet_loader.elem_dtype = ctx->ir_dtype_a;
        ctx->b_wavelet_loader.elem_dtype = ctx->ir_dtype_b;
        ctx->have_wavelet_loaders = true;

        /* Wavelet local state: load_tid, is_math, K_iters, epi_barriers. */
        ctx->wavelet_n_math_warps = spec->warp_m * spec->warp_n;
        ctx->wavelet_math_block_size = rocke_implicit_gemm_conv_spec_block_size(spec);
        ctx->wavelet_K_iters
            = (rocke_conv_problem_k_gemm(ctx->p) + ctx->block_k - 1) / ctx->block_k;
        /* epi_barriers = (no_alias ? 0 : war_barriers) + 1 (RAW), war_barriers=2 for wavelet.
         * This formula is the C++ mirror of CShuffleEpilogue.compute_barrier_count; both must
         * stay in sync.  war_barriers=2: one WAR before the cshuffle store (load waves overwrote
         * A/B LDS) and one WAR before the cshuffle re-read (math waves may still read C LDS). */
        if(spec->epilogue != NULL && strcmp(spec->epilogue, "cshuffle") == 0)
        {
            const int _war_barriers = 2; /* wavelet always uses war_barriers=2 */
            ctx->wavelet_epi_barriers = (spec->cshuffle_no_alias ? 0 : _war_barriers) + 1;
        }
        else
            ctx->wavelet_epi_barriers = 0;

        /* is_math / load_tid are emitted by the wavelet driver itself, not
         * here: Python computes them at the top of emit_wavelet_kloop_dynamic,
         * which runs *after* the D descriptor is built, so emitting them in
         * the prologue would shift every SSA id in between. */
        ctx->wavelet_is_math = NULL;
        ctx->wavelet_load_tid = NULL;
    }
    else
    {
        /* #8624 vector-sizes-as-args: per-operand load width override. Python:
         *   load_vec_a = spec.vector_size_a if not None else _auto_load_vec
         *   load_vec_b = spec.vector_size_b if not None else _auto_load_vec */
        int load_vec_a = spec->has_vector_size_a ? spec->vector_size_a : ctx->load_vec;
        int load_vec_b = spec->has_vector_size_b ? spec->vector_size_b : ctx->load_vec_b;
        rocke_status_t sa = rocke_coalesced_tile_loader_from_tile(
            ctx->block_m, ctx->block_k, ctx->threads, load_vec_a, true, &ctx->a_sync_loader);
        rocke_status_t sb = rocke_coalesced_tile_loader_from_tile(
            ctx->block_n, ctx->block_k, ctx->threads, load_vec_b, true, &ctx->b_sync_loader);
        if(sa != ROCKE_OK || sb != ROCKE_OK)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "conv: coalesced tile loader from_tile failed");
            return false;
        }
        /* CoalescedTileLoader(..., elem_dtype=ir_dtype_a / ir_dtype_b) */
        ctx->a_sync_loader.elem_dtype = ctx->ir_dtype_a;
        ctx->b_sync_loader.elem_dtype = ctx->ir_dtype_b;
        ctx->have_sync_loaders = true;
    }

    /* ---- A/B addressing split (Python: the `if split_ab:` block) ----
     * Loop-invariant constants the split descriptors read; every operand is
     * bound to a temporary in Python's left-to-right order. */
    ctx->split_ab = !ctx->is_pointwise && !(overrides != NULL && overrides->a_mhw_index_fn != NULL)
                    && !(spec->problem.is_3d && ctx->merged);
    ctx->split_neg_pD = NULL;
    ctx->split_zstep = NULL;
    if(ctx->split_ab && spec->problem.is_3d)
    {
        /* 3-D: the same row/k split with the depth axis added. A K tile moves
         * only the k part (one 24-bit decode of k into (z, y, x, c) per load
         * plus three stride steps); the (n, do, ho, wo) magic divisions and the
         * (di, hi, wi) origin are per loader row and hoisted. */
        ctx->split_neg_pD = rocke_b_sub(b, ctx->c0, ctx->p_pD);
        ctx->split_neg_pH = rocke_b_sub(b, ctx->c0, ctx->p_pH);
        ctx->split_neg_pW = rocke_b_sub(b, ctx->c0, ctx->p_pW);
        ctx->split_zstep = rocke_b_mul(b, ctx->p_dD, ctx->p_A_stride_di);
        ctx->split_ystep = rocke_b_mul(b, ctx->p_dH, ctx->p_A_stride_hi);
        ctx->split_xstep = rocke_b_mul(b, ctx->p_dW, ctx->p_A_stride_wi);
        ctx->split_group_base
            = ctx->group_idx != NULL ? rocke_b_mul(b, ctx->group_idx, ctx->p_cpg) : NULL;
    }
    else if(ctx->split_ab)
    {
        ctx->split_neg_pH = rocke_b_sub(b, ctx->c0, ctx->p_pH);
        ctx->split_neg_pW = rocke_b_sub(b, ctx->c0, ctx->p_pW);
        ctx->split_ystep = rocke_b_mul(b, ctx->p_dH, ctx->p_A_stride_hi);
        ctx->split_xstep = rocke_b_mul(b, ctx->p_dW, ctx->p_A_stride_wi);
        /* Merged: the A channel slab is the merged group's, Gm channels wide. */
        ctx->split_group_base
            = ctx->group_idx != NULL
                  ? rocke_b_mul(b, ctx->group_idx, ctx->merged ? ctx->c_gm : ctx->p_cpg)
                  : NULL;
    }
    /* Python: if spec.patch: patch_kgemm = Y * cpg (ungrouped split path only). */
    ctx->patch = spec->patch;
    ctx->patch_kgemm = NULL;
    if(ctx->patch)
    {
        if(!ctx->split_ab || ctx->group_idx != NULL)
        {
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "patch needs the ungrouped 2-D split addressing path");
            return false;
        }
        ctx->patch_kgemm = rocke_b_mul(b, ctx->p_Y, ctx->p_cpg);
    }

    /* ---- schedule policy + prologue ---- (1029-1032) */
    ctx->schedule
        = rocke_schedule_policy_for_pipeline(b, ctx->async_dma ? "async_dma" : spec->pipeline);
    rocke_schedule_policy_emit_prologue(&ctx->schedule, b);

    /* Python: if spec.dtl: the fragment checks, then
     * _dtl_mask = b.const_i32((min(_dtl_cpr, 8) - 1) << 3). */
    ctx->dtl = spec->dtl;
    ctx->dtl_cpr = 0;
    ctx->dtl_mask = NULL;
    if(ctx->dtl)
    {
        if(ctx->is_wmma || ctx->a_per_lane != 8 || ctx->b_per_lane != 8)
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "dtl needs MFMA fragments of one 16-byte chunk");
            return false;
        }
        if(overrides != NULL
           && (overrides->a_operand_override != NULL || overrides->a_load_override != NULL))
        {
            rocke_i_set_err(b, ROCKE_ERR_VALUE, "dtl does not take A load / operand overrides");
            return false;
        }
        ctx->dtl_cpr = ctx->block_k / 8;
        const int cpr8 = ctx->dtl_cpr < 8 ? ctx->dtl_cpr : 8;
        ctx->dtl_mask = rocke_b_const_i32(b, (cpr8 - 1) << 3);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return false;
    }
    return true;
}

/* ===================================================================== *
 *  rocke_build_implicit_gemm_conv -- the public build driver (730-1378).
 *
 *  Populates the shared ctx (the prologue), selects the one K-loop driver
 *  Python would, runs the epilogue phase, and returns b->kernel.
 * ===================================================================== */
rocke_kernel_def_t* rocke_build_implicit_gemm_conv(rocke_ir_builder_t* b,
                                                   const rocke_implicit_gemm_conv_spec_t* spec,
                                                   const char* arch,
                                                   const rocke_conv_build_overrides_t* overrides)
{
    rocke_conv_build_ctx_t ctx;

    if(b == NULL || spec == NULL)
    {
        return NULL;
    }

    /* The Python build_implicit_gemm_conv ALWAYS constructs its own
     * IRBuilder(spec.kernel_name()) (line 793), so the emitted kernel symbol is
     * the CONV spec's kernel_name regardless of any name the caller gave the
     * builder. The C entry reuses a caller-supplied builder, so name its kernel
     * here to stay byte-faithful: this is the lever that fixes wrapped callers
     * (e.g. deep_fused_conv_pool, which inits the builder with the deep-fusion
     * kernel_name() but must emit under the conv1 wrapped name). */
    if(b->kernel != NULL)
    {
        char name[256];
        if(rocke_implicit_gemm_conv_spec_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            return NULL;
        }
        b->kernel->name = rocke_arena_strdup(&b->arena, name);
        if(b->kernel->name == NULL)
        {
            rocke_i_set_err(b, ROCKE_ERR_OOM, "implicit_gemm_conv: OOM kernel name");
            return NULL;
        }
    }

    /* ---- build prologue (787-1032) ---- */
    if(!rocke_conv_build_ctx_init(&ctx, b, spec, arch, overrides))
    {
        return NULL;
    }

    /* ---- D descriptor (before the K-loop) ----
     *
     * Python builds the D descriptor and the d_addr closure ahead of the
     * K-loop so the wavelet driver, whose epilogue is emitted from inside the
     * math-wave region, shares the straight-line drivers' store code. The
     * descriptor's stride constant is therefore emitted before the loop, and
     * building it lazily in the epilogue would shift every SSA id in between.
     */
    if(ctx.is_pointwise)
    {
        /* Grouped, the pointwise d_addr reuses the loaders' k_out_group_base
         * (g*kpg) and strides rows by all K channels; ungrouped, K == kpg and
         * the row pitch stays p_kpg. */
        ctx.d_k_out_group_base = ctx.grouped ? ctx.k_out_group_base : NULL;
        ctx.ir_d_pitch_pw = ctx.grouped ? ctx.p_K : ctx.p_kpg;
    }
    else
    {
        ctx.D_desc = (struct rocke_tensor_descriptor*)rocke_conv_make_d_descriptor_dynamic(b, &ctx);
        /* Grouped conv: the per-warp N coord is within-group (n < kpg);
         * recover the absolute NHWK filter k_out = g*kpg + n.
         * Python binds block_id_z() before the multiply, so pin the order. */
        if(ctx.grouped)
        {
            /* Merged: g is the merged group and the merged kpg is Gm, so the
             * same expression yields k_out = merged_group*Gm + g_n. Split-K
             * reuses the decoded group (z also carries the slice). */
            if(ctx.fwd_asplit)
            {
                ctx.d_k_out_group_base = rocke_b_mul(b, ctx.group_idx, ctx.p_kpg);
            }
            else
            {
                rocke_value_t* bid_z = ctx.fwd_split ? ctx.group_idx : rocke_b_block_id_z(b);
                ctx.d_k_out_group_base = rocke_b_mul(b, bid_z, ctx.merged ? ctx.c_gm : ctx.p_kpg);
            }
        }
        else
        {
            ctx.d_k_out_group_base = NULL;
        }
        ctx.ir_d_pitch_pw = NULL;
        if(spec->out_nchw)
        {
            /* NCHW Y: the same (m -> n, ho, wo) decode, strides (K*Ho*Wo,
             * Wo, 1) and Ho*Wo per output channel. d_addr reads ctx.D_desc. */
            ctx.D_desc = (struct rocke_tensor_descriptor*)rocke_conv_make_d_nchw_descriptor_dynamic(
                b, &ctx);
            if(ctx.D_desc == NULL)
                return NULL;
        }
    }

    if(ctx.fwd_split)
    {
        /* Stage 1 stores into slab `slice` of the [ks_count][M][K] fp32
         * workspace. The slab is a packed N[D]HWK tensor like D, so D's
         * descriptor addresses it; the epilogue adds only the slab base, and
         * every store goes through the workspace resource. */
        rocke_value_t* slab = rocke_b_mul(b, ctx.p_M, ctx.p_K);
        ctx.fwd_slab_base = rocke_b_mul(b, ctx.fwd_slice_id, slab);
        rocke_conv_buffer_resource_t ws_rsrc;
        rocke_conv_make_buffer_resource(b, ctx.fwd_p_ws, ctx.fwd_p_ws_bytes, &ws_rsrc);
        ctx.d_rsrc = ws_rsrc.rsrc;
    }

    /* ---- K-loop driver selection (1276-1347) ----
     *
     * The driver is chosen by K-loop *structure*, not by pipeline name.
     * "mem", "compv3", "compv4", and "basic" all use the same scf.for_iter
     * shape (load->sync->mfma->sync per tile) and therefore share kloop_simple.
     * Their behavioural differences (scheduling hints) are encoded in
     * ctx->schedule, which is consulted inside emit_mfma_phase -- no K-loop
     * structural change is needed for those pipelines.
     *
     * A new driver is only justified when the K-loop itself has a different
     * shape that cannot be expressed inside kloop_simple:
     *
     *   unroll_k     -> kloop_unroll  (2x-unrolled ping-pong body over two
     *                                  LDS buffers)
     *   prefetch_global_regs -> kloop_prefetch_global_regs (kloop_simple
     *                                  with tile k+1 carried in VGPRs)
     *   dtl          -> kloop_dtl     (two DMA-filled LDS stages)
     *   else no async -> kloop_simple (scf.for_iter; mem/compv3/compv4/basic
     *                                  share this; pipeline string only
     *                                  affects schedule hints inside mfma)
     *   else (async)  -> kloop_async  (SoftwarePipeline.run_ping_pong over
     *                                  AsyncTileLoader; no scf.for_iter) */
    ctx.fwd_szf_idx = NULL;
    if(ctx.fwd_asplit && spec->split_zero_first)
        rocke_conv_emit_fwd_szf_zero(&ctx);
    if(spec->uniform_k_decode || spec->reg_prefetch)
    {
        /* The reg_prefetch K loops (Python _emit_fwd_kloops). */
        rocke_conv_emit_fwd_kloops(&ctx);
    }
    else if(spec->unroll_k)
    {
        rocke_conv_emit_kloop_unroll(&ctx);
    }
    else if(spec->pipeline != NULL && strcmp(spec->pipeline, "wavelet") == 0)
    {
        rocke_conv_emit_kloop_wavelet(&ctx);
    }
    else if(spec->prefetch_global_regs)
    {
        /* The register-prefetch form of kloop_simple, shared with wgrad;
         * validate() keeps async_dma / unroll_k / wavelet off it. An A load
         * override writes LDS itself, so it has no staged values to carry. */
        if(ctx.ov != NULL && ctx.ov->a_load_override != NULL)
        {
            rocke_i_set_err(b,
                            ROCKE_ERR_VALUE,
                            "prefetch_global_regs does not support an A load override: the "
                            "override writes LDS itself instead of returning staged values");
            return NULL;
        }
        rocke_conv_emit_kloop_prefetch_global_regs(&ctx);
    }
    else if(spec->dtl)
    {
        /* The patch GEMM's DMA-staged two-stage loop (Python elif spec.dtl). */
        rocke_conv_emit_kloop_dtl(&ctx);
    }
    else if(!ctx.async_dma)
    {
        rocke_conv_emit_kloop_simple(&ctx);
    }
    else
    {
        rocke_conv_emit_kloop_async(&ctx);
    }

    /* ---- epilogue (1349-1377): apply acc epilogue + dispatch the override /
     * cshuffle / wmma-direct / mfma-direct chain. Reads ctx.final_accs.
     * Skipped for wavelet: the kloop driver emits the epilogue inline inside
     * the math branch (it cannot be deferred outside the scf_if_else). ---- */
    if(!ctx.epilogue_already_emitted)
    {
        rocke_conv_emit_epilogue(&ctx);
    }
    if(ctx.fsk_open)
    {
        /* The next segment's prologue rewrites the LDS the epilogue staged C in. */
        rocke_b_sync(b);
        rocke_b_region_leave(b);
    }

    if(!rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    /* return b.kernel (line 1378) */
    return b->kernel;
}

/* Convenience: init `b` with spec.kernel_name(), then build (Python builds its
 * own IRBuilder(spec.kernel_name()) inside; the C public entry takes an
 * already-init'd builder, so the _new wrapper performs that init). */
rocke_kernel_def_t*
    rocke_build_implicit_gemm_conv_new(rocke_ir_builder_t* b,
                                       const rocke_implicit_gemm_conv_spec_t* spec,
                                       const char* arch,
                                       const rocke_conv_build_overrides_t* overrides)
{
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        char name[256];

        if(b == NULL || spec == NULL)
        {
            return NULL;
        }
        if(rocke_implicit_gemm_conv_spec_kernel_name(spec, name, sizeof(name)) != ROCKE_OK)
        {
            return NULL;
        }
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
        {
            return NULL;
        }
        return rocke_build_implicit_gemm_conv(b, spec, arch, overrides);
    });
}

/* ===================================================================== *
 *  LOWER-TO-LLVM GLUE
 *
 *  Convenience: build (stock body) -> lower to LLVM .ll text. Owns and frees
 *  its own IRBuilder. On ROCKE_OK *out_ll receives a malloc'd NUL-terminated
 *  string the caller frees with free(); on failure it is left NULL and (if
 *  err != NULL, cap err_cap) a diagnostic is written.
 * ===================================================================== */

/* Copy `msg` into the (err, err_cap) buffer, NUL-terminated and truncated to
 * fit. No-op if err is NULL or err_cap is 0. */
static void rocke_conv_set_err(char* err, size_t err_cap, const char* msg)
{
    size_t n;
    if(err == NULL || err_cap == 0)
    {
        return;
    }
    if(msg == NULL)
    {
        msg = "";
    }
    n = strlen(msg);
    if(n >= err_cap)
    {
        n = err_cap - 1;
    }
    memcpy(err, msg, n);
    err[n] = '\0';
}

rocke_status_t rocke_conv_implicit_gemm_lower_to_llvm(const rocke_implicit_gemm_conv_spec_t* spec,
                                                      const char* arch,
                                                      rocke_llvm_flavor_t flavor,
                                                      char** out_ll,
                                                      char* err,
                                                      size_t err_cap)
{
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel;
    rocke_status_t st;

    if(out_ll != NULL)
    {
        *out_ll = NULL;
    }
    if(spec == NULL || out_ll == NULL)
    {
        rocke_conv_set_err(err, err_cap, "lower_to_llvm: null spec/out");
        return ROCKE_ERR_VALUE;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }

    /* build -> the _new entry owns the builder init via spec.kernel_name().
     * Stock body: overrides == NULL (Python all-None default). */
    kernel = rocke_build_implicit_gemm_conv_new(&b, spec, arch, NULL);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        st = rocke_ir_builder_status(&b);
        rocke_conv_set_err(
            err, err_cap, (m != NULL && m[0] != '\0') ? m : "build_implicit_gemm_conv failed");
        rocke_ir_builder_free(&b);
        return (st == ROCKE_OK) ? ROCKE_ERR_VALUE : st;
    }

    st = rocke_lower_kernel_to_llvm_ex(kernel, flavor, arch, out_ll, err, err_cap);
    rocke_ir_builder_free(&b);
    return st;
}
