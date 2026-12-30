/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/abi.h -- the two compatibility contracts between a rocke engine and the
 * things that talk to it.
 *
 * These are NOT the same as rocke/rocke_build_id.h. Those stamps are provenance:
 * a content hash and a date, which change on every commit and every build. They
 * answer "were these artifacts built together". Comparing them for
 * compatibility would force a lockstep upgrade of the entire stack on any source
 * change, which is why they cannot serve as the contract and why these exist.
 *
 * There are two numbers here because two different things can be mismatched,
 * for different reasons, with different blast radii. Conflating them would mean
 * that adding a recipe instruction invalidates every hipDNN binary, and that
 * changing a struct invalidates every bundle on disk. Neither is true.
 *
 *   ROCKE_ABI_VERSION   BINARY. Does this header match this .so? Governs struct
 *                       layouts, enum values and function signatures -- the
 *                       things a C++ caller and the ctypes bindings
 *                       (rocke.core.native_engine, portable_ir/src/online.py)
 *                       hard-code at their own build time. A
 *                       mismatch here is memory-unsafe, not merely wrong, so
 *                       callers should check it once at load and refuse.
 *
 *   ROCKE_RECIPE_ABI    WIRE. Can this engine correctly read this CBOR artifact?
 *                       Governs the recipe/bundle/guard content vocabulary. A
 *                       bundle is a persisted artifact that outlives the engine
 *                       that wrote it and may be read by an engine older or
 *                       newer than the writer, so this is a data-format question
 *                       and is answered per artifact, not per process.
 *
 * -------------------------------------------------------------------- wire
 * The wire check is deliberately NOT "does the artifact's version equal mine".
 * Each artifact declares the OLDEST reader that can read it correctly:
 *
 *     "abi": {"min_reader": 1, "writer": 1, "engine": "...", "build_id": "..."}
 *
 * and a reader refuses exactly when `min_reader > ROCKE_RECIPE_ABI`. The
 * generator derives min_reader from what the artifact actually USES (see
 * python/rocke/portable_ir/src/abi.py), so a recipe built by a newer generator
 * that happens to use only old constructs still declares 1 and every engine
 * reads it. An equality check, or a plain monotonic format version, would
 * instead reject every newer bundle regardless of content -- turning a
 * generator upgrade into a fleet-wide flag day for artifacts that did not
 * change in any way that matters.
 *
 * `writer`, `engine` and `build_id` in that block are provenance for debugging
 * a bad artifact. They are never compared. Only `min_reader` decides anything.
 *
 * A MISSING abi block means level 1: every recipe recorded before this existed
 * stays readable, which is the same additive rule guards follow.
 *
 * ------------------------------------------------------------- when to bump
 * Bump ROCKE_ABI_VERSION when a C caller compiled against the old header would
 * be WRONG about memory: a struct gains/loses/reorders a field, an enumerator is
 * inserted rather than appended, a function's signature changes. Appending a new
 * function, or a new enumerator at the end, does not require a bump.
 *
 * Bump ROCKE_RECIPE_ABI when the engine learns a construct that an older engine
 * would MISREAD rather than reject -- and register the construct in abi.py so
 * that artifacts using it declare the higher min_reader. Note the asymmetry
 * worth understanding before reaching for a bump: the VM already fails loudly on
 * an unknown instruction op, an unknown opcode and an unknown intexpr node, so
 * adding one of those is self-policing and an old engine refuses it on its own.
 * The bump matters for changes an old engine would silently accept and get
 * wrong -- a changed default, a reinterpreted field, a relaxed invariant.
 *
 * LIMIT worth stating: this gate covers what the VM dispatches on. Attribute
 * VALUES are passed through to the IR builder uninterpreted, so their meaning is
 * the lowerer's contract, not the VM's, and a lowerer that silently ignores an
 * attribute it does not know is not something this version can catch.
 */
#ifndef ROCKE_ABI_H
#define ROCKE_ABI_H

#ifdef __cplusplus
extern "C" {
#endif

/* Binary ABI of the shared library: struct layout, enum values, signatures.
 * 2: rocke_memory_caps_t gained mid-struct fields; rocke_opcode gained
 *    mid-enum gfx1250 cluster/prefetch opcodes.
 * 3: rocke_mma_op_t gained emulation_recipe and emulation_physical_op_id at its
 *    end, which changes sizeof and with it the stride of every ops[] array a
 *    catalog hands out.
 * 4: rocke_memory_caps_t gained has_global_float_atomic_add at its end, which
 *    changes its size and with it the offset of rocke_arch_target_t.limits.
 * 5: rocke_tensor_view_t gained buffer (rocke_tv_buffer_resource_t) at its end,
 *    which changes its size and that of every struct embedding a view.
 * 6: rocke_attention_tiled_2d_spec_t (gfx942) and
 *    rocke_unified_attention_reduce_tiled_spec_t (gfx942, gfx950) gained
 *    emit_lse at their end, which changes their size.
 * 7: rocke_mma_op_t gained dst_dtype at its end (sizeof again), and the
 *    rocke_mma_catalog_enumerate / _has_shape / _select_largest_k /
 *    _op_for_shape signatures gained a trailing dst_dtype parameter.
 * 8: rocke_direct_fwd_wmma_spec_t gained strided_view, fold_n and poly_view
 *    at its end, which changes its size; rocke_direct_conv_problem_total_c /
 *    _total_k return long long (they returned int), which changes their
 *    signature.
 * 9: rocke_block_scale_gemm_spec_t lost per_input_row at its end, which
 *    changes its size.
 * 10: rocke_param_opts_t gained nocapture, nonnull and dereferenceable (each
 *     with a *_set flag) and the integer facts (rocke_int_facts_t) at its
 *     end, which changes its size.
 * 11: rocke_implicit_gemm_conv_wgrad_spec_t gained register_prefetch in its
 *     old tail padding: size unchanged, but an old caller leaves that byte
 *     unset.
 * 12: indexed matrix sources, independent destination, and source-owned scales
 *     replace the flat MMA fields and role enum. Indexed queries supplement the
 *     result-aware A/B/C queries; native consumers must rebuild. ABI11 libraries
 *     do not share this combined layout and must be refused.
 * 13: rocke_gemm_trait_spec_t gained the gfx1250 TDM and K-loop fields (tdm,
 *     tdm_depth, ab_load_elem_bytes and its _set flag, split_barrier,
 *     tdm_alternate_issuers, tdm_early_refill), which changes its size and the
 *     layout of every GEMM spec that embeds it.
 * 14: rocke_implicit_gemm_conv_spec_t, rocke_dgrad_conv_spec_t and
 *     rocke_implicit_gemm_conv_wgrad_spec_t gained mma_dtype (TF32 compute)
 *     mid-struct, and rocke_coalesced_tile_loader_t and
 *     rocke_async_tile_loader_t gained elem_dtype, which changes their layout
 *     and size.
 * 15: rocke_direct_conv_wgrad_spec_t gained image_per_block through
 *     uniform_wave at its end, which changes its size.
 * 16: rocke_implicit_gemm_conv_wgrad_spec_t gained prefetch_global_regs in
 *     its old tail padding: size unchanged, but an old caller leaves that byte
 *     unset.
 * 17: rocke_attention_tiled_2d_spec_t gained lse_head_major and
 *     rocke_unified_attention_3d_tiled_spec_t gained emit_lse, each a bool in
 *     its old tail padding: sizes unchanged, but an old caller leaves that byte
 *     unset.
 * 18: rocke_rdna_attn_params_t gained block_table_v mid-struct and k_ptr,
 *     v_ptr and live_rows at its end, which changes its size and field
 *     offsets; rocke_wmma_fmha_fwd_v2_spec_t gained dense_q and seqused_q in
 *     the padding after page_block_size (its size and offsets are unchanged).
 * 19: rocke_coalesced_tile_loader_t gained has_col_xor and col_xor[4] at its
 *     end (after elem_dtype), which changes its size.
 * 20: rocke_mx_gemm_spec_t lost per_input_row and now declares the
 *     workgroup tile (block_tile_m, block_tile_n) right after M, N, K, which
 *     changes its size and the offsets of its fields; rocke_mx_gemm_block_size
 *     returns long long (it returned int), which changes its signature.
 * 21: rocke_attention_tiled_2d_spec_t gained use_v_hbm_direct and
 *     use_k_hbm_direct after use_q_direct_global, which moves every later
 *     field. rocke_hip_arch_t lost has_wmma and family, which changes its size
 *     (it is returned by value from rocke_hip_arch_from_gfx);
 *     rocke_hip_waitcnt_family_t gained ROCKE_HIP_WAITCNT_NONE at its end.
 *     rocke_img2col_spec_t holds the conv family's rocke_conv_problem_t, whose
 *     groups field sits in the spec's old padding after problem: size and
 *     offsets unchanged, but an old caller leaves groups unset. The
 *     rocke_img2col_conv_problem_* functions are removed (the conv
 *     rocke_conv_problem_* ones replace them), and the tensor_view descriptor
 *     type and its functions are renamed rocke_tv_tensor_descriptor*. The
 *     standalone fused-MoE orchestrator header is removed, and with it
 *     rocke_fused_moe_forward_t and rocke_fused_moe_forward_init, _forward,
 *     _static, _dynamic and _workspace_specs; rocke_fused_moe_host_preshuffle_b
 *     and rocke_fused_moe_build_per_expert_problems; rocke_fmoe_dtype_t and
 *     rocke_fmoe_dtype_elem_bytes and _to_universal; and rocke_ws_dtype_t and
 *     rocke_ws_spec_t. It redefined rocke_fmoe_forward_spec_t and
 *     rocke_grouped_gemm_problem_t with other layouts; the fused-MoE instance's
 *     own entries in rocke/instance_fused_moe_e2e.h
 *     (rocke_build_fused_moe_forward, rocke_fused_moe_forward_free and
 *     rocke_fused_moe_forward_lower_to_llvm) stay. rocke_topk_softmax_spec_t lost
 *     cross_wave_argmax, which no lowering read, so its size changes.
 *     rocke_build_f64_mma_probe takes the target as a fourth argument
 *     (const char* arch, required), which changes its signature. The per-part
 *     XCD-count macros of rocke/helper_rocke.helpers.grid.h are replaced by
 *     ROCKE_NUM_XCDS_GFX942 and ROCKE_NUM_XCDS_GFX950.
 * 22: rocke_gfx950_attention_dense_spec_t gained scalar_dma_offset and
 *     scalar_mask_key at its end, which changes its size;
 *     rocke_unified_attention_reduce_tiled_spec_t gained use_scalar_reduce in
 *     its old tail padding: size unchanged, but an old caller leaves that byte
 *     unset.
 * 23: rocke_unified_attention_problem_t (renamed from rocke_unified_attn_problem_t)
 *     gained use_additive_bias, fp8_fnuz, target_ctas, causal_top_left,
 *     right_bound and emit_lse, which changes its size and field offsets;
 *     rocke_attention_tiled_2d_spec_t gained the kq_lds_pad, mask phase split,
 *     causal mask phase split, mask-band and use_additive_bias fields at its
 *     end, and the gfx942 / gfx950 rocke_unified_attention_3d_tiled_spec_t
 *     gained kv_layout, the mask-band fields and use_additive_bias, which
 *     changes their sizes; kv_layout selects the strided K/V layout, so
 *     rocke_build_unified_attention_3d_tiled_strided_gfx942 and
 *     rocke_build_unified_attention_3d_tiled_strided_gfx950 are gone;
 *     rocke_gfx942_attention_tiled_2d_supports_args_t
 *     gained use_d256_fast; the unified-attention selectors take an explicit
 *     arch argument, and rocke_unified_attn_set_resolved_arch is gone;
 *     rocke_gfx950_attention_dense_spec_t gained use_additive_bias and
 *     rocke_gfx950_dense_runtime_args_t holds 23 items (the 12 dense strides
 *     follow the shape kernargs), which changes their sizes, and
 *     rocke_attention_dense_check_kv_segments takes the additive bias.
 * 24: rocke_gfx950_dense_fields_t, rocke_gfx950_dense_runtime_arg_t and
 *     rocke_gfx950_dense_runtime_args_t are renamed to the corresponding
 *     rocke_attention_dense_* types; ROCKE_GFX950_DENSE_MAX_RUNTIME_FIELDS
 *     is renamed ROCKE_DENSE_MAX_RUNTIME_FIELDS. Clean cutover, no aliases.
 * 25: rocke_implicit_gemm_conv_spec_t gained prefetch_global_regs and patch in
 *     its old tail padding: size unchanged (336 bytes on x86-64), but an old
 *     caller leaves those bytes unset; rocke_direct_depthwise_spatial_spec_t
 *     gained block_h at its end, which changes its size (80 to 88 bytes on
 *     x86-64). rocke_dgrad_conv_spec_t gained prefetch_global_regs in its old tail
 *     padding, then lds_frag_window and stage_ab_sequential at its end, which
 *     changes its size. The direct wgrad specs gained their WIP knobs
 *     at their end: rocke_dw_wgrad_fold_spec_t out, rocke_dw_wgrad_lds_spec_t
 *     lane_ch and xcd_pair, rocke_dw_wgrad_mfma_spec_t xcd_pair and swz,
 *     rocke_direct_wgrad_tiled_spec_t pp_tight through l64,
 *     rocke_direct_wgrad_gather_spec_t grouped and
 *     rocke_direct_transpose_weights_dgrad_spec_t tiled, and
 *     rocke_direct_depthwise_dgrad_win_spec_t dense, lds_swz and xcd_tiles,
 *     which changes their size or fills their old tail padding. An old caller
 *     leaves the new fields unset. rocke_layernorm2d_spec_t gained wave_size
 *     and dynamic at its end (after save_mean_invstd, before name), which
 *     changes its size and the offset of name.
 *     rocke_direct_depthwise_spatial_spec_t gained dot2 and
 *     rocke_direct_depthwise_dgrad_stream_spec_t gained prune_zero_slots,
 *     has_waves_per_eu and waves_per_eu at their ends, which changes their
 *     sizes.
 * 26: rocke_implicit_gemm_conv_spec_t and rocke_dgrad_conv_spec_t gained dtl
 *     at their end: the offsets of the earlier fields are unchanged, but an
 *     old caller leaves the new one unset.
 * 27: rocke_direct_depthwise_dgrad_win_spec_t gained dma and wdma, and
 *     rocke_dw_wgrad_mfma_spec_t gained adir, at their ends (after xcd_tiles
 *     and swz), which changes their size or fills their old tail padding; an
 *     old caller leaves the new fields unset.
 * 28: rocke_fwd_flex_mfma_spec_t holds xcd as an int (0 off, 1 on, 2 or 3; it
 *     was a bool) and gained zl (int) after zf, which changes its size and the
 *     offsets of every later field.
 * 29: rocke_direct_dgrad_wmma_spec_t gained pingpong, pp_group, row_ring and
 *     tap_ring at its end, which changes its size.
 * 30: rocke_dw_wgrad_fold_spec_t gained cols, slices and unroll at its end
 *     (after out), which changes its size (24 -> 40 bytes on a 64-bit host)
 *     and the struct-return of rocke_dw_wgrad_fold_spec_default().
 * 31: rocke_direct_conv_wgrad_spec_t gained small_k after uniform_wave, in
 *     its old tail padding: size unchanged, but an old caller leaves that
 *     field unset.
 * 32: rocke_direct_wgrad_tiled_spec_t gained pp_sched at its end (after l64),
 *     which fills its old tail padding; an old caller leaves it unset.
 * 33: rocke_direct_nchw_fwd_spec_t gained smallk, chiplet_swizzle,
 *     swizzle_wgm, chiplet_chunk, num_xcds, commit_skew, load_spread, persist,
 *     num_cus and persist_ep (plus split_c and whole_halo) at its end, which
 *     changes its size.
 * 34: rocke_direct_depthwise_spec_t gained stride_skip (bool) and block_h (int)
 *     at its end, and rocke_direct_depthwise_spatial_spec_t gained dgrad (int)
 *     and row_tile (int) at its end (after dot2), which changes both sizes.
 * 35: rocke_direct_nchw_fwd_spec_t and rocke_direct_nchw_dgrad_spec_t gained
 *     w_tail, c_tail, c_mask, grouped and row_bands at their end, which
 *     changes their size; rocke_direct_nchw_wgrad_spec_t gained w_tail,
 *     c_tail, c_mask and grouped in its old tail padding (size unchanged, but
 *     an old caller leaves those bytes unset).
 * 36: rocke_direct_nchw_fwd_spec_t gained w_flip and w_kcyx,
 *     rocke_direct_nchw_dgrad_spec_t gained w_kcyx, and
 *     rocke_direct_nchw_dw_fwd_spec_t / rocke_direct_nchw_dw_dgrad_spec_t
 *     gained dot2 and mfma, at their ends, in their old tail padding: sizes
 *     unchanged, but an old caller leaves those bytes unset.
 * 37: rocke_direct_wgrad_tiled_spec_t gained seg_tail, kpad, cw, nhw_cap,
 *     nhw_floor, acc2, lds_acc, sflush, ndy, ndyw, q2t, sf_rot and sf_per at
 *     its end (after pp_sched), and rocke_implicit_gemm_conv_wgrad_spec_t
 *     gained ws_store at its end (after prefetch_global_regs), which changes
 *     their sizes.
 * 38: rocke_direct_nchw_wgrad_spec_t gained two_stage, pp, pp_pong and
 *     pp_depth at its end (after grouped), which changes its size; new
 *     entry points rocke_build_nchw_stem_phase_split / _gather and
 *     rocke_build_nchw_subsample / _scatter (and their _new / _kernel_name /
 *     _spec_default forms).
 * 39: rocke_fwd_flex_mfma_spec_t gained onchw, rb, cold_pf, spx, hcw and pf,
 *     rocke_fwd_rr_mfma_spec_t gained wt8, rocke_fwd_rr_wfmt_spec_t gained t8
 *     and rocke_fwd_smallc_mfma_spec_t gained patch, nt and quad, all at their
 *     ends, which changes their sizes; rocke_dgrad_smallc_mfma_spec_t is new.
 * 40: rocke_implicit_gemm_conv_spec_t and rocke_dgrad_conv_spec_t gained
 *     out_nchw at their end (after dtl), and rocke_cshuffle_epilogue_t gained
 *     m_major_vec and m_major_x at its end (after no_alias), which changes
 *     their sizes.
 * 41: rocke_direct_nchw_dgrad_spec_t gained tap_gemm, tg_ng and tg_kchunks at
 *     its end (after w_kcyx), which changes its size.
 * 42: rocke_ir_builder_t gained block_id_override[3] at its end;
 *     rocke_coalesced_tile_loader_t gained row_kpack, kp_line, no_loads,
 *     vec_lo and vec_hi at its end; rocke_cshuffle_epilogue_t gained
 *     atomic_pair_lanes through atomic_row_map_user at its end;
 *     rocke_implicit_gemm_conv_spec_t gained split_atomic mid-struct and,
 *     with rocke_dgrad_conv_spec_t and rocke_implicit_gemm_conv_wgrad_spec_t,
 *     the 3-D conv knob fields; rocke_wgrad_reduce_spec_t gained vec through
 *     slab_par at its end. Each change alters the struct's size, and the
 *     mid-struct field also the offsets of every field after it. */
#define ROCKE_ABI_VERSION 42

/* Wire ABI: the CBOR recipe/bundle/guard vocabulary this engine understands.
 * 2: list-tagged ("l") kernel attrs such as cluster_dims; level-1 engines drop them.
 * 3: the scf_if_else instruction (converging runtime if/else, scf.if_else);
 *    older engines reject it as an unknown instruction op.
 * 4: the workgroup_size kernel attr (the exact launch block size); an older
 *    lowerer ignores it and sizes the kernel for max_workgroup_size instead.
 *    And the integer facts on a param instruction (ge, gt, le, lt, eq,
 *    multiple_of); an older reader drops a param attr it does not know, so it
 *    would replay the kernel and plan a launch that checks none of them.
 * 5: bool-, float- and string-tagged ("b", "f", "s") kernel attrs such as
 *    lds_alias_scopes; older engines drop them, so the kernel loses its LDS
 *    alias scopes. And results on scf_if_else, which older engines reject. */
#define ROCKE_RECIPE_ABI 5

/* The values the LOADED library was compiled with. A caller compares these
 * against the ROCKE_* macros it was itself compiled with; they differ exactly
 * when the header and the binary come from different builds.
 *
 * rocke_abi_version() is the one that matters for a ctypes or dlopen caller,
 * because every argument it passes is described by the old header. Check it
 * before the first real call. */
int rocke_abi_version(void);
int rocke_recipe_abi_level(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ROCKE_ABI_H */
