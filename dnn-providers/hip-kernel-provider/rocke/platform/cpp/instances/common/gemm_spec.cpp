// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_gemm_spec.c -- C99 port of the SPEC + VALIDITY surface of
 * rocke/instances/common/gemm_universal.py.
 *
 * This translation unit owns the "host-side, IR-free" half of the universal
 * GEMM instance builder:
 *
 *   Python (gemm_universal.py)             C99 (this file)
 *   ------------------------------------   --------------------------------------
 *   UniversalGemmSpec defaults             rocke_gemm_universal_spec_default()
 *   __post_init__ / _init_block_size()     rocke_gemm_universal_spec_finalize()
 *   UniversalGemmSpec.kernel_name()        rocke_gemm_universal_kernel_name()
 *   is_valid_spec(spec, arch)              rocke_gemm_universal_is_valid_spec()
 *   TileSpec.mfmas_per_warp_m / _n         rocke_gemm_tile_mfmas_per_warp_m / _n
 *   TileSpec.k_atoms_per_tile_k            rocke_gemm_tile_k_atoms_per_tile_k
 *   _dtype_ir                              rocke_gemm_dtype_ir
 *   _mma_family                            (file-static helper)
 *   _acc_dtype / _elem_bytes               (file-static helpers)
 *   _resolve_mma_op / _storage_dtype       (file-static helpers)
 *   _ab_lds_plan / _mfma_atom_widths       (file-static helpers)
 *
 * Everything here is a pure value producer: NONE of it calls the IR builder
 * (rocke_b_*). The validity gate's reason strings + the kernel name are formatted
 * byte-identically to Python so a sweep driver sees the same accept/reject and
 * the same kernel identifier.
 *
 * The IR-emitting half (build_universal_gemm + every phase closure) lives in the
 * sibling TUs that bind to rocke/instance_gemm_internal.h.
 */

#include "rocke/instance_gemm_internal.h" /* ROCKE_GEMM_TDM_MAX_DEPTH, helpers */
#include "rocke/instance_gemm_universal.h"

#include <stdio.h>
#include <string.h>

#include "rocke/arch_num_cus.h"
#include "rocke/arch_target_internal.h" /* rocke_ati_gemm_caps */
#include "rocke/dtypes.h" /* rocke_dtype_info                   */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_*, rocke_mmaop_* */
#include "rocke/helper_rocke.helpers.io.h" /* rocke_io_ir_type               */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, ...  */
#include "rocke/instance_gemm_internal.h" /* rocke_gemm_ab_db_decision */
#include "rocke/instance_gemm_mn_operand.h"

#include <string>

#include "gemm_dispatch_internal.h" /* the dispatcher spec mirror (uses_mn_dtl) */
#include "gemm_universal_rules.h"

/* Reproduce str(KeyError(_build_target message)) for an unknown gfx target:
 *
 *   Python _build_target: raise KeyError(
 *     f"unknown gfx target {gfx!r}; known: {sorted(specs)}. "
 *     f"Add a row to {_DATA_FILE.name}.")
 *   is_valid_spec: except KeyError as e: return False, str(e)
 *
 * str(KeyError(msg)) == repr(msg); the message contains single quotes, so
 * Python wraps it in DOUBLE quotes. sorted(specs) renders as a Python list
 * literal: ['gfx...', 'gfx...'] (single-quoted tokens, ", " separated).
 * rocke_known_arches() is tuple(sorted(_load_specs())) -- the same set in the same
 * order. Matches the vetted fmha_arch.cpp reproduction. */
static void rocke_gemm__set_unknown_arch_reason(char* out, size_t out_cap, const char* gfx)
{
    int count = 0;
    const char* const* arches;
    int i;
    size_t pos = 0;
    int wrote;

    if(out == NULL || out_cap == 0)
    {
        return;
    }

    arches = rocke_known_arches(&count);

    wrote = snprintf(out + pos, out_cap - pos, "\"unknown gfx target '%s'; known: [", gfx);
    if(wrote < 0)
    {
        out[0] = '\0';
        return;
    }
    pos += (size_t)wrote;
    if(pos >= out_cap)
    {
        out[out_cap - 1] = '\0';
        return;
    }

    for(i = 0; i < count; ++i)
    {
        wrote = snprintf(out + pos, out_cap - pos, "%s'%s'", (i == 0) ? "" : ", ", arches[i]);
        if(wrote < 0)
        {
            out[out_cap - 1] = '\0';
            return;
        }
        pos += (size_t)wrote;
        if(pos >= out_cap)
        {
            out[out_cap - 1] = '\0';
            return;
        }
    }

    snprintf(out + pos, out_cap - pos, "]. Add a row to arch_specs.json.\"");
}

/* ===================================================================== *
 *  TileSpec computed properties.
 *
 *  Each mirrors a Python @property whose `divmod` raises ValueError on a
 *  non-zero remainder. The C contract (instance_gemm_universal.h) is: return
 *  -1 on that divisibility failure so the caller treats the spec as invalid.
 * ===================================================================== */

/* Python acc_agpr_regs(spec): per-lane f32 accumulator registers of one wave
 * (wave64 MFMA) = mfmas_m * mfmas_n * warp_tile_m * warp_tile_n / 64. */
int rocke_gemm_acc_agpr_regs(const rocke_gemm_universal_spec_t* spec)
{
    const rocke_gemm_tile_spec_t* t = &spec->tile;
    int c_per = (t->warp_tile_m * t->warp_tile_n) / 64;
    return rocke_gemm_tile_mfmas_per_warp_m(t) * rocke_gemm_tile_mfmas_per_warp_n(t) * c_per;
}

bool rocke_gemm_universal_streamk_workspace_bytes(const rocke_gemm_universal_spec_t* spec,
                                                  long long* flags_bytes,
                                                  long long* partials_bytes)
{
    long long fb = 0, pb = 0;
    bool ok = true;
    if(spec != NULL && spec->trait.streamk)
    {
        const rocke_gemm_tile_spec_t* t = &spec->tile;
        if(t->warp_k != 1)
        {
            ok = false;
        }
        else
        {
            long long pool = spec->trait.persistent_ctas;
            long long waves = (long long)t->warp_m * t->warp_n * t->warp_k;
            fb = (4 * pool * waves + 255) / 256 * 256;
            pb = pool * t->tile_m * t->tile_n * 4;
        }
    }
    if(flags_bytes != NULL)
        *flags_bytes = fb;
    if(partials_bytes != NULL)
        *partials_bytes = pb;
    return ok;
}

int rocke_gemm_tile_mfmas_per_warp_m(const rocke_gemm_tile_spec_t* t)
{
    int denom;
    if(t == NULL)
    {
        return -1;
    }
    denom = t->warp_m * t->warp_tile_m;
    if(denom == 0 || (t->tile_m % denom) != 0)
    {
        return -1; /* Python: raise ValueError */
    }
    return t->tile_m / denom;
}

int rocke_gemm_tile_mfmas_per_warp_n(const rocke_gemm_tile_spec_t* t)
{
    int denom;
    if(t == NULL)
    {
        return -1;
    }
    denom = t->warp_n * t->warp_tile_n;
    if(denom == 0 || (t->tile_n % denom) != 0)
    {
        return -1;
    }
    return t->tile_n / denom;
}

int rocke_gemm_tile_k_atoms_per_tile_k(const rocke_gemm_tile_spec_t* t)
{
    if(t == NULL)
    {
        return -1;
    }
    if(t->warp_tile_k == 0 || (t->tile_k % t->warp_tile_k) != 0)
    {
        return -1;
    }
    return t->tile_k / t->warp_tile_k;
}

/* ===================================================================== *
 *  Spec defaults + finalize.
 *
 *  rocke_gemm_universal_spec_default() returns a struct with every field set to
 *  the Python dataclass default (TileSpec defaults too, except the four
 *  required tile/warp dims which have no Python default -- left 0 for the caller
 *  to fill). rocke_gemm_universal_spec_finalize() runs
 *  WarpTileBlockSizeMixin._init_block_size().
 * ===================================================================== */

rocke_gemm_universal_spec_t rocke_gemm_universal_spec_default(void)
{
    rocke_gemm_universal_spec_t s;
    memset(&s, 0, sizeof(s));

    s.name = NULL; /* caller must set (Python: required field, no default) */

    /* TileSpec defaults: tile_m/n/k + warp_m/n have no Python default (required);
     * the rest carry the dataclass defaults. */
    s.tile.tile_m = 0;
    s.tile.tile_n = 0;
    s.tile.tile_k = 0;
    s.tile.warp_m = 0;
    s.tile.warp_n = 0;
    s.tile.warp_k = 1; /* default 1  */
    s.tile.warp_tile_m = 32; /* default 32 */
    s.tile.warp_tile_n = 32; /* default 32 */
    s.tile.warp_tile_k = 16; /* default 16 */

    /* TraitSpec defaults. */
    s.trait.pipeline = "compv4"; /* default "compv4"    */
    s.trait.scheduler = "intrawave"; /* default "intrawave" */
    s.trait.epilogue = "cshuffle"; /* default "cshuffle"  */
    s.trait.pad_m = false;
    s.trait.pad_n = false;
    s.trait.pad_k = false;
    s.trait.persistent = false;
    s.trait.chiplet_swizzle = false;
    s.trait.chiplet_wgm = 8; /* default 8  */
    s.trait.chiplet_num_xcds = 8; /* default 8  */
    s.trait.chiplet_chunk_size = 64; /* default 64 */
    s.trait.waves_per_eu_set = false; /* Python None */
    s.trait.waves_per_eu = 0;
    s.trait.preshuffle_b = false;
    s.trait.direct_to_lds = false;
    s.trait.dtl_cache_a = 0; /* CACHE_ALL    */
    s.trait.dtl_cache_b = 2; /* CACHE_STREAM */
    s.trait.dtl_prefetch = false;
    s.trait.active_tile_skip = false;
    s.trait.lds_k_pad = 0;
    s.trait.tdm = false;
    s.trait.tdm_depth = 1;
    s.trait.lds_swizzle = false;
    s.trait.emit_sched_hints_set = false; /* Python None (arch-resolved) */
    s.trait.emit_sched_hints = false;
    s.trait.split_k = 1; /* default 1 (single-K-pass body) */
    s.trait.cshuffle_no_alias = false; /* default: alias cshuffle C onto A/B */
    s.trait.ab_load_elem_bytes_set = false; /* Python None (dtype-resolved) */
    s.trait.ab_load_elem_bytes = 0;
    s.trait.split_barrier = false;
    s.trait.tdm_alternate_issuers = false;
    s.trait.tdm_early_refill = false;
    s.trait.ab_double_buffer_set = false; /* Python None (automatic rule) */
    s.trait.ab_double_buffer = false;
    s.trait.interwave_setprio = false; /* default off */
    s.trait.dtl_stages = 0; /* DTL ring levers: all default off */
    s.trait.dtl_issue_spread = false;
    s.trait.dtl_frag_prefetch = false;
    s.trait.dtl_stream_barrier = false;
    s.trait.mfma_swap_ab = false;
    s.trait.iglp_opt_set = false; /* Python None */
    s.trait.iglp_opt = 0;
    s.trait.persistent_ctas = 0;
    s.trait.acc_agpr = false; /* AGPR / interleave levers: default off */
    s.trait.mfma_interleave = false;
    s.trait.acc_agpr_pin = false;
    s.trait.ilv_dtl_every = 0;
    s.trait.ilv_barrier_after = 0;
    s.trait.ilv_merge = false;
    s.trait.lds_swizzle_r = -1;
    s.trait.dtl_hoist = false;
    s.trait.streamk = false; /* persistent / stream-K / pad levers: default off */
    s.trait.dtl_tight_rsrc = false;
    s.trait.pad_fast_tile = false;
    s.trait.ilv_early_release = 0; /* early-release interleave: default off */
    s.trait.ilv_release_at = 0;
    s.trait.ilv_acquire_at = 0;
    s.trait.acc_out_vgpr = false;
    s.trait.ilv_read_span = 0;
    s.trait.ilv_dtl_span = 0;
    s.trait.lds_row_interleave = false; /* row interleave / 64-bit origins: off */
    s.trait.rilv_pad = 16; /* Python default */
    s.trait.rilv_vec_epilogue = false;
    s.trait.rve_store_nt = false;
    s.trait.dtl_soff0 = false;
    s.trait.wide_addr = false;
    s.trait.mn_pad_set = false; /* MN-contiguous operands: Python mn_pad 32 */
    s.trait.mn_pad = 32;
    s.trait.mn_chunk = 0;
    s.trait.mn_ld_any = false;
    s.trait.hb_sched = false; /* the hb_sched slot schedule and its levers: off */
    s.trait.hb_rel_slot = -1;
    s.trait.hb_acq_slot = -1;
    s.trait.hb_read_every = 1;
    s.trait.hb_dtl_every = 0;
    s.trait.hb_acq_b_slot = -1;
    s.trait.hb_split_rel = false;
    s.trait.hb_rel_gap = 4;
    s.trait.kloop_unroll = 1;
    s.trait.dtl_addr_spread = false;
    s.trait.hb_dtl_delay = 0;
    s.trait.hb_skew = 0;
    s.trait.hb_skew_dtl = 0;
    s.trait.hb_tile_lgkm0 = 0;
    s.trait.das_anchor = false;
    s.trait.das_late = false;
    s.trait.mfma_serpentine = false;
    s.trait.mfma_order = 0;
    s.trait.rve_pad = 0;
    s.trait.dtl_tight_ragged_only = false;
    s.trait.vgpr_prefetch = 0; /* register-staged prefetch body: off */
    s.trait.vgpr_prefetch_depth = 1;
    s.trait.vp_unroll = 0;
    s.trait.vp_late_reads = 0;
    s.trait.vp_release_atoms = 1;
    s.trait.vp_tail_pack = 0;
    s.trait.vp_pair_reads = 0;
    s.trait.vp_mfma_first = 0;
    s.trait.split_k_aligned = false;
    s.trait.split_k_serial = 0;
    s.trait.lds_swizzle_l = -1; /* the geometry rule */
    s._prologue = NULL; /* no fused operand prologue */
    s._gett = NULL; /* no tensor GETT hooks */

    /* DataSpec defaults. */
    s.data.dtype_a = "fp16"; /* default "fp16" */
    s.data.dtype_b = "fp16"; /* default "fp16" */
    s.data.dtype_c = "fp16"; /* default "fp16" */
    s.data.dtype_acc = "fp32"; /* default "fp32" */
    s.data.layout = "RCR"; /* default "RCR"  */

    s.wave_size = 64; /* default 64 */
    s.block_size = 0; /* derived at finalize() */
    s.batched = false;

    return s;
}

void rocke_gemm_universal_spec_finalize(rocke_gemm_universal_spec_t* spec)
{
    if(spec == NULL)
    {
        return;
    }
    /* WarpTileBlockSizeMixin._init_block_size(): only derive when still the
     * 0 sentinel (idempotent). */
    spec->block_size = rocke_warp_tile_init_block_size(
        spec->block_size, spec->tile.warp_m, spec->tile.warp_n, spec->tile.warp_k, spec->wave_size);
}

/* ===================================================================== *
 *  kernel_name().
 *
 *  Python:
 *      kernel_name_join(
 *          self.name,
 *          self.data.dtype_a,
 *          f"t{tile_m}x{tile_n}x{tile_k}",
 *          f"w{warp_m}x{warp_n}x{warp_k}",
 *          f"wt{wt_m}x{wt_n}x{wt_k}",
 *          f"{pipeline}_{scheduler}_{epilogue}",
 *          flags={"pad": any(pad_*), "pers": persistent, "bat": batched,
 *                 "preb": preshuffle_b, "dtl": direct_to_lds,
 *                 "pref": dtl_prefetch, "actt": active_tile_skip,
 *                 f"spk{split_k}": split_k > 1, "noalc": cshuffle_no_alias,
 *                 f"abeb{ab_load_elem_bytes}": set, f"tdm{tdm_depth}": tdm,
 *                 "spb": split_barrier, "alti": tdm_alternate_issuers,
 *                 "erf": tdm_early_refill})
 *
 *  Flag iteration order matters (CPython 3.7+ dict insertion order); we pass the
 *  same fixed order to rocke_kernel_name_join.
 * ===================================================================== */

rocke_status_t rocke_gemm_universal_kernel_name(const rocke_gemm_universal_spec_t* spec,
                                                char* out,
                                                size_t out_cap)
{
    char part_t[64];
    char part_w[64];
    char part_wt[64];
    char part_pipe[128];
    char part_spk[32];
    char part_chip[64];
    char part_dtlc[32];
    char part_stg[32];
    char part_iglp[32];
    char part_pc[32];
    char part_de[32];
    char part_ba[32];
    char part_swr[32];
    char part_er[32];
    char part_rl[32];
    char part_aq[32];
    char part_rs[32];
    char part_ds[32];
    char part_rp[32];
    char part_lay[32];
    char part_mnp[32];
    char part_mnc[32];
    char part_hr[32];
    char part_hq[32];
    char part_he[32];
    char part_hd[32];
    char part_hqb[32];
    char part_hg[32];
    char part_rvp[32];
    char part_ku[32];
    char part_hdd[32];
    char part_hsk[32];
    char part_htl[32];
    char part_hsd[32];
    char part_mo[32];
    char part_vp[32];
    char part_vpd[32];
    char part_vpu[32];
    char part_vpl[32];
    char part_vpr[32];
    char part_vtp[32];
    char part_vpp[32];
    char part_vmf[32];
    char part_sks[32];
    char part_swl[32];
    const char* parts[5];
    char part_abeb[32];
    char part_tdm[32];
    char part_c[32];
    const char* flag_names[86];
    int flag_on[86];
    const rocke_gemm_tile_spec_t* t;
    const rocke_gemm_trait_spec_t* tr;

    if(spec == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }
    t = &spec->tile;
    tr = &spec->trait;

    snprintf(part_t, sizeof(part_t), "t%dx%dx%d", t->tile_m, t->tile_n, t->tile_k);
    snprintf(part_w, sizeof(part_w), "w%dx%dx%d", t->warp_m, t->warp_n, t->warp_k);
    snprintf(
        part_wt, sizeof(part_wt), "wt%dx%dx%d", t->warp_tile_m, t->warp_tile_n, t->warp_tile_k);
    snprintf(part_pipe, sizeof(part_pipe), "%s_%s_%s", tr->pipeline, tr->scheduler, tr->epilogue);

    /* parts after the prefix (in Python positional order). */
    parts[0] = spec->data.dtype_a;
    parts[1] = part_t;
    parts[2] = part_w;
    parts[3] = part_wt;
    parts[4] = part_pipe;

    /* flags map, in Python insertion order. */
    flag_names[0] = "pad";
    flag_names[1] = "pers";
    flag_names[2] = "bat";
    flag_names[3] = "preb";
    flag_names[4] = "dtl";
    flag_names[5] = "pref";
    flag_names[6] = "actt";
    /* Python flag key f"spk{tr.split_k}" (dynamic name; on when split_k > 1). */
    snprintf(part_spk, sizeof(part_spk), "spk%d", tr->split_k);
    flag_names[7] = part_spk;
    flag_names[8] = "noalc";
    /* Python flag key f"abeb{tr.ab_load_elem_bytes}" (dynamic name; only on
     * when the width is overridden, so the resolved default leaves every
     * existing kernel name untouched). */
    snprintf(part_abeb, sizeof(part_abeb), "abeb%d", tr->ab_load_elem_bytes);
    flag_names[9] = part_abeb;
    /* The gfx1250 TDM K-loop knobs, each named only when on, so every kernel
     * without them keeps its name. Python flag key f"tdm{tr.tdm_depth}" carries
     * the TDM depth. */
    snprintf(part_tdm, sizeof(part_tdm), "tdm%d", tr->tdm_depth);
    flag_names[10] = part_tdm;
    flag_names[11] = "spb";
    flag_names[12] = "alti";
    flag_names[13] = "erf";
    /* Python flag key f"c{dtype_c}": the C dtype, named only when it differs
     * from A's (the fp8/bf8 path), so every other kernel keeps its name. */
    snprintf(part_c, sizeof(part_c), "c%s", spec->data.dtype_c ? spec->data.dtype_c : "");
    flag_names[14] = part_c;
    flag_names[15] = "abdb";
    flag_names[16] = "absb";
    /* Levers that change the body but used to share one symbol; encoded only
     * when they take effect (Python: "swz", f"chip{wgm}x{xcds}c{chunk}",
     * f"ca{a}cb{b}" (DTL with non-default cache hints), "iwp"). */
    flag_names[17] = "swz";
    snprintf(part_chip,
             sizeof(part_chip),
             "chip%dx%dc%d",
             tr->chiplet_wgm,
             tr->chiplet_num_xcds,
             tr->chiplet_chunk_size);
    flag_names[18] = part_chip;
    snprintf(part_dtlc, sizeof(part_dtlc), "ca%dcb%d", tr->dtl_cache_a, tr->dtl_cache_b);
    flag_names[19] = part_dtlc;
    flag_names[20] = "iwp";
    /* DTL ring levers (Python: f"stg{n}", "isp", "frp", "sbar", "sab",
     * f"iglp{n}", f"pc{n}"), encoded only when on. */
    snprintf(part_stg, sizeof(part_stg), "stg%d", tr->dtl_stages);
    flag_names[21] = part_stg;
    flag_names[22] = "isp";
    flag_names[23] = "frp";
    flag_names[24] = "sbar";
    flag_names[25] = "sab";
    snprintf(part_iglp, sizeof(part_iglp), "iglp%d", tr->iglp_opt);
    flag_names[26] = part_iglp;
    snprintf(part_pc, sizeof(part_pc), "pc%d", tr->persistent_ctas);
    flag_names[27] = part_pc;
    flag_names[28] = "agpr"; /* AGPR / interleave */
    flag_names[29] = "ilv";
    flag_names[30] = "apin";
    snprintf(part_de, sizeof(part_de), "de%d", tr->ilv_dtl_every);
    flag_names[31] = part_de;
    snprintf(part_ba, sizeof(part_ba), "ba%d", tr->ilv_barrier_after);
    flag_names[32] = part_ba;
    flag_names[33] = "mrg";
    snprintf(part_swr, sizeof(part_swr), "swr%d", tr->lds_swizzle_r);
    flag_names[34] = part_swr;
    flag_names[35] = "dh";
    flag_names[36] = "sk"; /* stream-K */
    flag_names[37] = "trs";
    flag_names[38] = "pft";
    flag_names[39] = "tro"; /* dtl_tight_ragged_only */
    /* early-release interleave */
    snprintf(part_er, sizeof(part_er), "er%d", tr->ilv_early_release);
    flag_names[40] = part_er;
    snprintf(part_rl, sizeof(part_rl), "rl%d", tr->ilv_release_at);
    flag_names[41] = part_rl;
    snprintf(part_aq, sizeof(part_aq), "aq%d", tr->ilv_acquire_at);
    flag_names[42] = part_aq;
    flag_names[43] = "aov";
    snprintf(part_rs, sizeof(part_rs), "rs%d", tr->ilv_read_span);
    flag_names[44] = part_rs;
    snprintf(part_ds, sizeof(part_ds), "ds%d", tr->ilv_dtl_span);
    flag_names[45] = part_ds;
    /* row interleave, the hb_sched slot schedule, the vector epilogue and the
     * DTL origin / issue levers in the Python order (the Python-engine-only
     * flags between them are never on here) */
    flag_names[46] = "rilv";
    snprintf(part_rp, sizeof(part_rp), "rp%d", tr->rilv_pad);
    flag_names[47] = part_rp;
    flag_names[48] = "hbs";
    snprintf(part_hr, sizeof(part_hr), "hr%d", tr->hb_rel_slot);
    flag_names[49] = part_hr;
    snprintf(part_hq, sizeof(part_hq), "hq%d", tr->hb_acq_slot);
    flag_names[50] = part_hq;
    snprintf(part_he, sizeof(part_he), "he%d", tr->hb_read_every);
    flag_names[51] = part_he;
    snprintf(part_hd, sizeof(part_hd), "hd%d", tr->hb_dtl_every);
    flag_names[52] = part_hd;
    snprintf(part_hqb, sizeof(part_hqb), "hqb%d", tr->hb_acq_b_slot);
    flag_names[53] = part_hqb;
    flag_names[54] = "hsr";
    snprintf(part_hg, sizeof(part_hg), "hg%d", tr->hb_rel_gap);
    flag_names[55] = part_hg;
    flag_names[56] = "rve";
    snprintf(part_rvp, sizeof(part_rvp), "rvp%d", tr->rve_pad);
    flag_names[57] = part_rvp;
    flag_names[58] = "rvnt";
    flag_names[59] = "so0";
    snprintf(part_ku, sizeof(part_ku), "ku%d", tr->kloop_unroll);
    flag_names[60] = part_ku;
    flag_names[61] = "das";
    snprintf(part_hdd, sizeof(part_hdd), "hdd%d", tr->hb_dtl_delay);
    flag_names[62] = part_hdd;
    snprintf(part_hsk, sizeof(part_hsk), "hsk%d", tr->hb_skew);
    flag_names[63] = part_hsk;
    snprintf(part_htl, sizeof(part_htl), "htl%d", tr->hb_tile_lgkm0);
    flag_names[64] = part_htl;
    flag_names[65] = "w64";
    snprintf(part_hsd, sizeof(part_hsd), "hsd%d", tr->hb_skew_dtl);
    flag_names[66] = part_hsd;
    flag_names[67] = "dsa";
    flag_names[68] = "dsl";
    /* the register-staged prefetch body (Python f"vp{n}", f"vpd{n}", f"vpu{n}",
     * f"vpl{n}", f"vpr{n}", f"vtp{n}", f"vpp{n}", f"vmf{n}") */
    snprintf(part_vp, sizeof(part_vp), "vp%d", tr->vgpr_prefetch);
    flag_names[69] = part_vp;
    snprintf(part_vpd, sizeof(part_vpd), "vpd%d", tr->vgpr_prefetch_depth);
    flag_names[70] = part_vpd;
    snprintf(part_vpu, sizeof(part_vpu), "vpu%d", tr->vp_unroll);
    flag_names[71] = part_vpu;
    snprintf(part_vpl, sizeof(part_vpl), "vpl%d", tr->vp_late_reads);
    flag_names[72] = part_vpl;
    snprintf(part_vpr, sizeof(part_vpr), "vpr%d", tr->vp_release_atoms);
    flag_names[73] = part_vpr;
    snprintf(part_vtp, sizeof(part_vtp), "vtp%d", tr->vp_tail_pack);
    flag_names[74] = part_vtp;
    snprintf(part_vpp, sizeof(part_vpp), "vpp%d", tr->vp_pair_reads);
    flag_names[75] = part_vpp;
    snprintf(part_vmf, sizeof(part_vmf), "vmf%d", tr->vp_mfma_first);
    flag_names[76] = part_vmf;
    /* lds_swizzle_l (Python f"swl{L}" when L >= 0) */
    snprintf(part_swl, sizeof(part_swl), "swl%d", tr->lds_swizzle_l);
    flag_names[77] = part_swl;
    flag_names[78] = "msp";
    snprintf(part_mo, sizeof(part_mo), "mo%d", tr->mfma_order);
    flag_names[79] = part_mo;
    /* split-K slices of whole tiles / the in-launch reduction ("ska",
     * f"sks{n}") */
    flag_names[80] = "ska";
    snprintf(part_sks, sizeof(part_sks), "sks%d", tr->split_k_serial);
    flag_names[81] = part_sks;
    /* native NN / TN / TT (MN-contiguous operands): Python f"L{layout}",
     * f"mnp{mn_pad}", f"mnc{mn_chunk}", "mnla" (f"mnv{mn_vec}" is a Python-engine
     * lever, never on here) */
    snprintf(part_lay, sizeof(part_lay), "L%s", spec->data.layout);
    flag_names[82] = part_lay;
    snprintf(part_mnp, sizeof(part_mnp), "mnp%d", tr->mn_pad_set ? tr->mn_pad : 32);
    flag_names[83] = part_mnp;
    snprintf(part_mnc, sizeof(part_mnc), "mnc%d", tr->mn_chunk);
    flag_names[84] = part_mnc;
    flag_names[85] = "mnla";

    flag_on[0] = (tr->pad_m || tr->pad_n || tr->pad_k) ? 1 : 0;
    flag_on[1] = tr->persistent ? 1 : 0;
    flag_on[2] = spec->batched ? 1 : 0;
    flag_on[3] = tr->preshuffle_b ? 1 : 0;
    flag_on[4] = tr->direct_to_lds ? 1 : 0;
    flag_on[5] = tr->dtl_prefetch ? 1 : 0;
    flag_on[6] = tr->active_tile_skip ? 1 : 0;
    flag_on[7] = (tr->split_k > 1) ? 1 : 0;
    flag_on[8] = tr->cshuffle_no_alias ? 1 : 0;
    flag_on[9] = tr->ab_load_elem_bytes_set ? 1 : 0;
    flag_on[10] = tr->tdm ? 1 : 0;
    flag_on[11] = tr->split_barrier ? 1 : 0;
    flag_on[12] = tr->tdm_alternate_issuers ? 1 : 0;
    flag_on[13] = tr->tdm_early_refill ? 1 : 0;
    flag_on[14] = (spec->data.dtype_c != NULL && spec->data.dtype_a != NULL
                   && strcmp(spec->data.dtype_c, spec->data.dtype_a) != 0)
                      ? 1
                      : 0;

    /* Python: "abdb": ab_double_buffer is True, "absb": ab_double_buffer is False */
    flag_on[15] = (tr->ab_double_buffer_set && tr->ab_double_buffer) ? 1 : 0;
    flag_on[16] = (tr->ab_double_buffer_set && !tr->ab_double_buffer) ? 1 : 0;
    flag_on[17] = tr->lds_swizzle ? 1 : 0;
    flag_on[18] = tr->chiplet_swizzle ? 1 : 0;
    flag_on[19] = (tr->direct_to_lds && !(tr->dtl_cache_a == 0 && tr->dtl_cache_b == 2)) ? 1 : 0;
    flag_on[20] = tr->interwave_setprio ? 1 : 0;
    flag_on[21] = (tr->dtl_stages >= 2) ? 1 : 0;
    flag_on[22] = tr->dtl_issue_spread ? 1 : 0;
    flag_on[23] = tr->dtl_frag_prefetch ? 1 : 0;
    flag_on[24] = tr->dtl_stream_barrier ? 1 : 0;
    flag_on[25] = tr->mfma_swap_ab ? 1 : 0;
    flag_on[26] = tr->iglp_opt_set ? 1 : 0;
    flag_on[27] = (tr->persistent_ctas > 0) ? 1 : 0;
    flag_on[28] = tr->acc_agpr ? 1 : 0;
    flag_on[29] = tr->mfma_interleave ? 1 : 0;
    flag_on[30] = tr->acc_agpr_pin ? 1 : 0;
    flag_on[31] = (tr->ilv_dtl_every > 0) ? 1 : 0;
    flag_on[32] = (tr->ilv_barrier_after > 0) ? 1 : 0;
    flag_on[33] = tr->ilv_merge ? 1 : 0;
    flag_on[34] = (tr->lds_swizzle_r >= 0) ? 1 : 0;
    flag_on[35] = tr->dtl_hoist ? 1 : 0;
    flag_on[36] = tr->streamk ? 1 : 0;
    flag_on[37] = tr->dtl_tight_rsrc ? 1 : 0;
    flag_on[38] = tr->pad_fast_tile ? 1 : 0;
    flag_on[39] = tr->dtl_tight_ragged_only ? 1 : 0;
    flag_on[40] = (tr->ilv_early_release > 0) ? 1 : 0;
    flag_on[41] = (tr->ilv_release_at > 0) ? 1 : 0;
    flag_on[42] = (tr->ilv_acquire_at > 0) ? 1 : 0;
    flag_on[43] = tr->acc_out_vgpr ? 1 : 0;
    flag_on[44] = (tr->ilv_read_span > 0) ? 1 : 0;
    flag_on[45] = (tr->ilv_dtl_span > 0) ? 1 : 0;
    flag_on[46] = tr->lds_row_interleave ? 1 : 0;
    flag_on[47] = (tr->lds_row_interleave && tr->rilv_pad != 16) ? 1 : 0;
    flag_on[48] = tr->hb_sched ? 1 : 0;
    flag_on[49] = (tr->hb_sched && tr->hb_rel_slot >= 0) ? 1 : 0;
    flag_on[50] = (tr->hb_sched && tr->hb_acq_slot >= 0) ? 1 : 0;
    flag_on[51] = (tr->hb_sched && tr->hb_read_every != 1) ? 1 : 0;
    flag_on[52] = (tr->hb_sched && tr->hb_dtl_every > 0) ? 1 : 0;
    flag_on[53] = (tr->hb_sched && tr->hb_acq_b_slot >= 0) ? 1 : 0;
    flag_on[54] = (tr->hb_sched && tr->hb_split_rel) ? 1 : 0;
    flag_on[55] = (tr->hb_sched && tr->hb_rel_gap != 4) ? 1 : 0;
    flag_on[56] = tr->rilv_vec_epilogue ? 1 : 0;
    flag_on[57] = (tr->rve_pad > 0) ? 1 : 0;
    flag_on[58] = tr->rve_store_nt ? 1 : 0;
    flag_on[59] = tr->dtl_soff0 ? 1 : 0;
    flag_on[60] = (tr->kloop_unroll != 1) ? 1 : 0;
    flag_on[61] = tr->dtl_addr_spread ? 1 : 0;
    flag_on[62] = (tr->hb_dtl_delay > 0) ? 1 : 0;
    flag_on[63] = (tr->hb_skew > 0) ? 1 : 0;
    flag_on[64] = (tr->hb_tile_lgkm0 > 0) ? 1 : 0;
    flag_on[65] = tr->wide_addr ? 1 : 0;
    flag_on[66] = (tr->hb_skew_dtl > 0) ? 1 : 0;
    flag_on[67] = tr->das_anchor ? 1 : 0;
    flag_on[68] = tr->das_late ? 1 : 0;
    flag_on[69] = (tr->vgpr_prefetch > 0) ? 1 : 0;
    flag_on[70] = (tr->vgpr_prefetch_depth != 1) ? 1 : 0;
    flag_on[71] = (tr->vp_unroll > 0) ? 1 : 0;
    flag_on[72] = (tr->vp_late_reads > 0) ? 1 : 0;
    flag_on[73] = (tr->vp_release_atoms != 1) ? 1 : 0;
    flag_on[74] = (tr->vp_tail_pack > 0) ? 1 : 0;
    flag_on[75] = (tr->vp_pair_reads > 0) ? 1 : 0;
    flag_on[76] = (tr->vp_mfma_first > 0) ? 1 : 0;
    flag_on[77] = (tr->lds_swizzle_l >= 0) ? 1 : 0;
    flag_on[78] = tr->mfma_serpentine ? 1 : 0;
    flag_on[79] = (tr->mfma_order > 0) ? 1 : 0;
    flag_on[80] = tr->split_k_aligned ? 1 : 0;
    flag_on[81] = (tr->split_k_serial > 0) ? 1 : 0;
    {
        bool rcr = strcmp(spec->data.layout, "RCR") == 0;
        flag_on[82] = !rcr ? 1 : 0;
        flag_on[83] = (!rcr && (tr->mn_pad_set ? tr->mn_pad : 32) != 32) ? 1 : 0;
        flag_on[84] = (!rcr && tr->mn_chunk > 0) ? 1 : 0;
        flag_on[85] = tr->mn_ld_any ? 1 : 0;
    }

    return rocke_kernel_name_join(
        spec->name, parts, 5, flag_names, flag_on, 86, out, out_cap, NULL);
}

/* ===================================================================== *
 *  Module-level pure helpers (file-static; mirror the Python file-scope
 *  helpers of the same name). None of these emit IR.
 * ===================================================================== */

/* _FP8_AB_DTYPES: A/B storage dtypes that are 8-bit floats. These are the one
 * case where the GEMM's A/B storage dtype differs from its C storage dtype (see
 * ck_gemm_storage_dtype), and the one case where an element is narrower than
 * the 2 bytes the LDS plan historically hardcoded. */
bool rocke_gemm_is_fp8_ab(const char* name)
{
    return name != NULL && (strcmp(name, "fp8e4m3") == 0 || strcmp(name, "bf8e5m2") == 0);
}

/* _dtype_ir(name): resolve a GEMM storage dtype string to its IR scalar type.
 * A/B/C are homogeneous f16 or bf16 with f32 accumulation, or fp64 with fp64
 * accumulation, except on the gfx1250 fp8/bf8 WMMA path where A/B are 8-bit
 * floats and C stays 16-bit.
 *
 * The 8-bit cases are resolved here rather than in io_ir_type, whose contract is
 * deliberately f16/bf16-only: the small ops that share it promote to f32 on
 * read, which is not what a packed fp8 MMA operand wants.
 *
 * Returns NULL for an unsupported dtype (Python ValueError path), for the
 * caller to turn into a structured reject or a builder error. Shared by the
 * validator, the emitter and the epilogue (declared in
 * instance_gemm_internal.h). */
const rocke_type_t* rocke_gemm_dtype_ir(const char* name)
{
    if(name != NULL && strcmp(name, "fp64") == 0)
    {
        return rocke_f64();
    }
    if(rocke_gemm_is_fp8_ab(name))
    {
        return (strcmp(name, "fp8e4m3") == 0) ? rocke_fp8e4m3() : rocke_bf8e5m2();
    }
    return rocke_io_ir_type(name);
}

/* _acc_dtype(spec): catalog accumulator dtype (validated in _storage_dtype). */
static const char* ck_gemm_acc_dtype(const rocke_gemm_universal_spec_t* spec)
{
    return (strcmp(spec->data.dtype_a, "fp64") == 0) ? "fp64" : "fp32";
}

/* _mma_family(arch): "wmma" for the RDNA wave32 targets, "mma" (MFMA) for CDNA.
 * Python: "wmma" if ArchTarget.from_gfx(arch).wave_size == 32 else "mma".
 * `target` may be passed pre-resolved to avoid a second from_gfx lookup. */
static const char* ck_gemm_mma_family(const rocke_archtarget_t* target)
{
    if(target == NULL)
    {
        return "mma";
    }
    return (target->wave_size == 32) ? "wmma" : "mma";
}

/* _validate_storage(spec): validate the spec's storage dtypes and return the
 * A/B IR type, writing the C IR type to `c_ty_out` when it is non-NULL.
 *
 * f16/bf16 (f32 acc) and fp64 (fp64 acc) GEMMs are homogeneous A/B/C -- the
 * long-standing contract, and the reason the two returned types are the same
 * object for every pre-fp8 spec.
 *
 * The gfx1250 fp8/bf8 WMMA path is the single exception: A and B are 8-bit
 * floats while C is 16-bit. There is no fp8 accumulator -- the WMMA atom
 * accumulates into <8 x float> whatever the operand dtype is -- and writing C
 * back as fp8 would need an output quantisation scale this spec has no field
 * for, so C stays a 16-bit float and the epilogue's f32 -> C cast is unchanged.
 *
 * On a validation failure returns NULL and (when `reason`/`reason_cap` are
 * non-NULL) writes the Python ValueError text. */
/* Mirrors Python _tdm_padding_for_tile: one tile row as the interval and the
 * lds_k_pad gap as the pad, encoded by the core rocke_encode_tdm_padding. */
rocke_status_t rocke_gemm_tdm_padding_for_tile(int64_t elem_bytes,
                                               int64_t row_elems,
                                               int64_t pad_elems,
                                               int* out_pad_enable,
                                               int* out_pad_interval,
                                               int* out_pad_amount,
                                               char* reason,
                                               size_t reason_cap)
{
    int interval = 0;
    int amount = 0;
    int enable = 0;
    if(pad_elems != 0)
    {
        if(!rocke_encode_tdm_padding(elem_bytes * row_elems,
                                     elem_bytes * pad_elems,
                                     &interval,
                                     &amount,
                                     reason,
                                     reason_cap))
            return ROCKE_ERR_VALUE;
        enable = 1;
    }
    if(out_pad_enable != NULL)
        *out_pad_enable = enable;
    if(out_pad_interval != NULL)
        *out_pad_interval = interval;
    if(out_pad_amount != NULL)
        *out_pad_amount = amount;
    return ROCKE_OK;
}

/* The single home of the GEMM storage-dtype rule (declared in
 * instance_gemm_internal.h): ck_gemm_storage_dtype below, the emitter's
 * storage dtype (gemm_universal.cpp) and the epilogue's C dtype
 * (gemm_epilogue.cpp) all call it. */
bool rocke_gemm_check_storage(const rocke_gemm_universal_spec_t* spec,
                              char* reason,
                              size_t reason_cap)
{
    const rocke_gemm_data_spec_t* d = &spec->data;

    if(d->dtype_a == NULL || d->dtype_b == NULL || d->dtype_c == NULL || d->dtype_acc == NULL
       || d->layout == NULL)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "UniversalGemmSpec has an unset dtype or layout");
        }
        return false;
    }
    if(rocke_gemm_is_fp8_ab(d->dtype_a) || rocke_gemm_is_fp8_ab(d->dtype_b))
    {
        if(strcmp(d->dtype_a, d->dtype_b) != 0)
        {
            if(reason != NULL && reason_cap > 0)
            {
                snprintf(reason,
                         reason_cap,
                         "UniversalGemmSpec fp8/bf8 GEMM requires matching A/B dtypes; "
                         "got A=%s, B=%s",
                         d->dtype_a,
                         d->dtype_b);
            }
            return false;
        }
        if(strcmp(d->dtype_c, "f16") != 0 && strcmp(d->dtype_c, "fp16") != 0
           && strcmp(d->dtype_c, "bf16") != 0)
        {
            if(reason != NULL && reason_cap > 0)
            {
                snprintf(reason,
                         reason_cap,
                         "UniversalGemmSpec fp8/bf8 GEMM requires an f16/bf16 C dtype "
                         "(there is no fp8 accumulator), got C=%s",
                         d->dtype_c);
            }
            return false;
        }
    }
    else if(strcmp(d->dtype_a, d->dtype_b) != 0 || strcmp(d->dtype_a, d->dtype_c) != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "UniversalGemmSpec currently requires homogeneous A/B/C dtypes; "
                     "got A=%s, B=%s, C=%s",
                     d->dtype_a,
                     d->dtype_b,
                     d->dtype_c);
        }
        return false;
    }
    if(strcmp(d->dtype_a, "fp64") == 0)
    {
        if(strcmp(d->dtype_acc, "fp64") != 0 && strcmp(d->dtype_acc, "f64") != 0)
        {
            if(reason != NULL && reason_cap > 0)
            {
                snprintf(reason,
                         reason_cap,
                         "UniversalGemmSpec only supports fp64 accumulation for fp64, got '%s'",
                         d->dtype_acc);
            }
            return false;
        }
    }
    else if(strcmp(d->dtype_acc, "fp32") != 0 && strcmp(d->dtype_acc, "f32") != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            /* Python: f"...got {d.dtype_acc!r}" -> single-quoted repr. */
            snprintf(reason,
                     reason_cap,
                     "UniversalGemmSpec only supports fp32 accumulation, got '%s'",
                     d->dtype_acc);
        }
        return false;
    }
    if(strcmp(d->layout, "RCR") != 0 && strcmp(d->layout, "RRR") != 0
       && strcmp(d->layout, "CRR") != 0 && strcmp(d->layout, "CCR") != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "UniversalGemmSpec supports layouts ('RCR', 'RRR', 'CRR', 'CCR'), got '%s'",
                     d->layout);
        }
        return false;
    }

    return true;
}

static const rocke_type_t* ck_gemm_storage_dtype(const rocke_gemm_universal_spec_t* spec,
                                                 const rocke_type_t** c_ty_out,
                                                 char* reason,
                                                 size_t reason_cap)
{
    const rocke_gemm_data_spec_t* d;
    const rocke_type_t* ty;
    const rocke_type_t* c_ty;

    d = &spec->data;
    if(!rocke_gemm_check_storage(spec, reason, reason_cap))
    {
        return NULL;
    }

    ty = rocke_gemm_dtype_ir(d->dtype_a);
    if(ty == NULL)
    {
        if(reason != NULL && reason_cap > 0)
        {
            /* io_ir_type ValueError surface (unsupported A dtype). */
            snprintf(reason,
                     reason_cap,
                     "unsupported I/O dtype '%s'; expected f16/fp16/bf16",
                     d->dtype_a);
        }
        return NULL;
    }
    c_ty = rocke_gemm_dtype_ir(d->dtype_c);
    if(c_ty == NULL)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "unsupported I/O dtype '%s'; expected f16/fp16/bf16",
                     d->dtype_c);
        }
        return NULL;
    }
    if(c_ty_out != NULL)
    {
        *c_ty_out = c_ty;
    }
    return ty;
}

/* _resolve_mma_op(spec, arch): resolve the MmaOp for spec on the target via
 * target.mma.op_for_shape(family, a, a, acc, wt_m, wt_n, wt_k). Returns NULL if
 * the target has no atom for the spec's warp-tile shape + dtype. */
static const rocke_mmaop_t* ck_gemm_resolve_mma_op(const rocke_gemm_universal_spec_t* spec,
                                                   const rocke_archtarget_t* target)
{
    const rocke_gemm_tile_spec_t* t;
    const char* a_name;

    if(target == NULL)
    {
        return NULL;
    }
    t = &spec->tile;
    a_name = spec->data.dtype_a; /* A/B storage dtype (validated in storage_dtype) */
    return rocke_archtarget_op_for_shape(target,
                                         ck_gemm_mma_family(target),
                                         a_name,
                                         a_name,
                                         ck_gemm_acc_dtype(spec),
                                         t->warp_tile_m,
                                         t->warp_tile_n,
                                         t->warp_tile_k,
                                         nullptr);
}

/* ab_double_buffer_decision(tile, pipeline, epilogue, direct_to_lds,
 * ab_double_buffer, lds_cap, lds_k_pad, elem bytes). None
 * (ab_double_buffer_set==false) is the automatic rule: compv4, direct epilogue,
 * not DTL, and the doubled padded AB, (tile_m + tile_n) * (tile_k + lds_k_pad) *
 * elem_bytes, still fits 2 WG/CU. When set: forced (compv4 non-DTL only). */
bool rocke_gemm_ab_db_decision(const rocke_gemm_universal_spec_t* spec,
                               const rocke_archtarget_t* target)
{
    const rocke_gemm_tile_spec_t* t = &spec->tile;
    long ab_single;
    long lds_cap;

    if(spec->trait.pipeline == NULL || strcmp(spec->trait.pipeline, "compv4") != 0
       || spec->trait.direct_to_lds)
    {
        return false;
    }
    if(spec->trait.ab_double_buffer_set)
    {
        return spec->trait.ab_double_buffer;
    }
    ab_single = ((long)t->tile_m + t->tile_n) * ((long)t->tile_k + spec->trait.lds_k_pad)
                * rocke_gemm_elem_bytes(spec);
    lds_cap = (target != NULL) ? (long)target->lds_capacity_bytes : 0;
    return (spec->trait.epilogue != NULL && strcmp(spec->trait.epilogue, "cshuffle") != 0)
           && ((2 * ab_single) * 2 <= lds_cap);
}

/* _ilog2_exact(x): log2 of a positive power of two, else -1 (Python None). */
static int ck_gemm_ilog2_exact(int x)
{
    int n = 0;
    if(x <= 0 || (x & (x - 1)) != 0)
    {
        return -1;
    }
    while((x >> n) > 1)
    {
        ++n;
    }
    return n;
}

/* lds_swizzle_params(a_per_lane, b_per_lane, block_k, swz_vec) -> (R, W, L).
 * Pure and env-free (the gate never reads the environment; the build ctx
 * applies the CK_SWZ_* debug overrides on top). The granule is the fragment
 * widened to the LDS store vector swz_vec; one slot (W = 0) is the identity. */
void rocke_gemm_lds_swizzle_params(
    int a_per_lane, int b_per_lane, int block_k, int swz_vec, int* out_r, int* out_w, int* out_l)
{
    int elem = (a_per_lane == b_per_lane) ? (a_per_lane > swz_vec ? a_per_lane : swz_vec) : 0;
    int slots = (elem && (block_k % elem == 0)) ? (block_k / elem) : 0;
    int auto_l = ck_gemm_ilog2_exact(elem);
    int auto_w = ck_gemm_ilog2_exact(slots);
    int r = 3;
    int w = 1;
    int l = 4;
    if(auto_l >= 0 && auto_w >= 0)
    {
        r = 0;
        w = auto_w;
        l = auto_l;
    }
    if(out_r != NULL)
    {
        *out_r = r;
    }
    if(out_w != NULL)
    {
        *out_w = w;
    }
    if(out_l != NULL)
    {
        *out_l = l;
    }
}

/* _lds_swizzle_vec(spec, load_vec): the LDS store vector the lds_swizzle
 * granule must cover -- load_vec with lds_swizzle, except on the register-staged
 * prefetch body (vgpr_prefetch without DTL), which splits each loaded vector into
 * XOR-group-sized LDS writes and keeps the fragment granule; 0 otherwise. */
int rocke_gemm_lds_swizzle_vec(const rocke_gemm_universal_spec_t* spec, int load_vec)
{
    if(!spec->trait.lds_swizzle || (spec->trait.vgpr_prefetch && !spec->trait.direct_to_lds))
    {
        return 0;
    }
    return load_vec;
}

/* _spec_swizzle_params(spec, a, b): lds_swizzle_params with the trait overrides
 * (lds_swizzle_r; lds_swizzle_l, which also sets W = log2(tile_k >> L)); env-free */
void rocke_gemm_spec_swizzle_params(const rocke_gemm_universal_spec_t* spec,
                                    int a_per_lane,
                                    int b_per_lane,
                                    int* out_r,
                                    int* out_w,
                                    int* out_l)
{
    int r = 0, w = 0, l = 0;
    int swl = spec->trait.lds_swizzle_l;
    /* _choose_load_vec(spec); 0 when there is no legal load vector (the gate
     * rejects the spec elsewhere) */
    int load_vec = rocke_gemm_choose_load_vec(spec);
    rocke_gemm_lds_swizzle_params(a_per_lane,
                                  b_per_lane,
                                  spec->tile.tile_k,
                                  rocke_gemm_lds_swizzle_vec(spec, load_vec > 0 ? load_vec : 0),
                                  &r,
                                  &w,
                                  &l);
    if(spec->trait.lds_swizzle_r >= 0)
        r = spec->trait.lds_swizzle_r;
    if(swl >= 0)
    {
        l = swl;
        w = ck_gemm_ilog2_exact(spec->tile.tile_k >> l);
        if(w < 0)
            w = 0;
    }
    if(out_r != NULL)
        *out_r = r;
    if(out_w != NULL)
        *out_w = w;
    if(out_l != NULL)
        *out_l = l;
}

/* _ab_lds_plan(spec, arch) -> (ab_single, db, two_buf). Pure ints/bools. */
static void ck_gemm_ab_lds_plan(const rocke_gemm_universal_spec_t* spec,
                                const rocke_archtarget_t* target,
                                int* out_ab_single,
                                bool* out_db,
                                bool* out_two_buf)
{
    const rocke_gemm_tile_spec_t* t = &spec->tile;
    int ab_single;
    int lds_pad;
    bool db;

    /* The LDS row is tile_k + lds_k_pad elements wide, not tile_k: the pad is
     * physically allocated on every row, which is how it breaks bank conflicts.
     * Charging only tile_k under-reserves by (lds_k_pad / tile_k) of the whole
     * AB region -- invisible at tdm_depth 1-2, but at depth >= 3 it is enough to
     * admit specs that then fail in the backend rather than being rejected
     * here. DirectToLDS allocates no pad. Mirrors _ab_lds_plan in
     * gemm_universal.py. */
    lds_pad = spec->trait.direct_to_lds ? 0 : spec->trait.lds_k_pad;
    ab_single = (t->tile_m + t->tile_n) * (t->tile_k + lds_pad) * rocke_gemm_elem_bytes(spec);
    db = rocke_gemm_ab_db_decision(spec, target);

    if(out_ab_single != NULL)
    {
        *out_ab_single = ab_single;
    }
    if(out_db != NULL)
    {
        *out_db = db;
    }
    if(out_two_buf != NULL)
    {
        *out_two_buf = (spec->trait.dtl_prefetch ? true : false) || db
                       || rocke_gemm_tdm_pipelined(&spec->trait);
    }
}

/* _mfma_atom_widths(spec) -> (a_per_lane, b_per_lane, c_per_lane). MFMA-only
 * per-lane widths derived straight from the wave64 geometry. Kept for parity
 * with the Python module surface (the contract-driven body uses the op-sourced
 * _atom_frag_lengths, a peer). */
[[maybe_unused]] static void ck_gemm_mfma_atom_widths(const rocke_gemm_universal_spec_t* spec,
                                                      int* out_a,
                                                      int* out_b,
                                                      int* out_c)
{
    const rocke_gemm_tile_spec_t* t = &spec->tile;
    int waves = spec->wave_size;

    if(waves == 0)
    {
        if(out_a)
            *out_a = 0;
        if(out_b)
            *out_b = 0;
        if(out_c)
            *out_c = 0;
        return;
    }
    if(out_a)
    {
        *out_a = (t->warp_tile_m * t->warp_tile_k) / waves;
    }
    if(out_b)
    {
        *out_b = (t->warp_tile_k * t->warp_tile_n) / waves;
    }
    if(out_c)
    {
        *out_c = (t->warp_tile_m * t->warp_tile_n) / waves;
    }
}

/* The gemm capability flags a reject message can name. */
typedef enum rocke_gemm_cap_flag
{
    ROCKE_GEMM_CAP_FP8_AB,
    ROCKE_GEMM_CAP_WMMA_CSHUFFLE,
} rocke_gemm_cap_flag_t;

/* The arches whose gemm capabilities set `flag`, ", "-joined in registry order
 * (the same order as Python known_arches()), or "none": for a reject message to
 * say where the rejected feature is admitted. Mirrors Python _gemm_arches_with. */
static const char* rocke_gemm_arches_with(rocke_gemm_cap_flag_t flag, char* out, size_t cap)
{
    size_t used = 0;
    out[0] = '\0';
    for(int i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_ati_arch_row_t* row = &rocke_ati_arch_registry[i];
        const rocke_ati_gemm_caps_t* caps = rocke_ati_gemm_caps(row->target);
        const bool set = (flag == ROCKE_GEMM_CAP_FP8_AB) ? caps->fp8_ab : caps->wmma_cshuffle;
        if(!set)
            continue;
        const int n = snprintf(out + used, cap - used, "%s%s", used ? ", " : "", row->gfx);
        if(n < 0 || (size_t)n >= cap - used)
            break;
        used += (size_t)n;
    }
    if(used == 0)
        snprintf(out, cap, "none");
    return out;
}

/* ===================================================================== *
 *  is_valid_spec(spec, arch) -> (ok, reason).
 *
 *  A faithful, ordered port of the Python predicate: each rejection writes the
 *  same single-line reason. `arch` NULL => "gfx950". On accept writes "ok".
 * ===================================================================== */

/* Per-arch CU counts: rocke.helpers.split_k num_cus (rocke_arch_num_cus), the
 * table Python streamk_resident_ctas reads; the stream-K residency verdicts of
 * both engines are compared at the boundary P in
 * test_gemm_persistent_streamk.py. */
static int ck_gemm_arch_num_cus(const char* arch)
{
    return rocke_arch_num_cus(arch);
}

/* _hb_k_atoms(spec): K atoms of one K tile as the MFMA stream issues them (an
 * operand prologue with an f32 pair view packs two 16-bit K atoms into one) */
int rocke_gemm_hb_k_atoms(const rocke_gemm_universal_spec_t* spec)
{
    int ka = spec->tile.tile_k / spec->tile.warp_tile_k;
    if(spec->_prologue != NULL)
    {
        int km = rocke_gemm_prologue_kmul(spec->_prologue);
        if(km > 1)
            ka /= km;
    }
    return ka < 1 ? 1 : ka;
}

/* hb_last_read_slot(spec): the MFMA index (within a K tile) of the last
 * intra-tile fragment read (-1 with a single K atom) */
int rocke_gemm_hb_last_read_slot(const rocke_gemm_universal_spec_t* spec)
{
    int mm = rocke_gemm_tile_mfmas_per_warp_m(&spec->tile);
    int mn = rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
    int n = mm * mn;
    int ka = rocke_gemm_hb_k_atoms(spec);
    if(ka < 2)
        return -1;
    int nrd = mm + mn;
    int every = spec->trait.hb_read_every > 1 ? spec->trait.hb_read_every : 1;
    int x = (nrd - 1) * every;
    return (ka - 2) * n + (n - 1 < x ? n - 1 : x);
}

/* hb_slots(spec): the (release, acquire) MFMA slot of a K tile (auto-resolved) */
void rocke_gemm_hb_slots(const rocke_gemm_universal_spec_t* spec, int* rel, int* acq)
{
    int n = rocke_gemm_tile_mfmas_per_warp_m(&spec->tile)
            * rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
    int ka = rocke_gemm_hb_k_atoms(spec);
    int ntot = ka * n;
    const rocke_gemm_trait_spec_t* tr = &spec->trait;
    int gap = tr->hb_rel_gap > 1 ? tr->hb_rel_gap : 1;
    int r = rocke_gemm_hb_last_read_slot(spec) + gap;
    *rel = tr->hb_rel_slot >= 0 ? tr->hb_rel_slot : (ntot - 1 < r ? ntot - 1 : r);
    int a = (ka - 1) * n + 3;
    *acq = tr->hb_acq_slot >= 0 ? tr->hb_acq_slot : (ntot - 1 < a ? ntot - 1 : a);
}

/* mfma_order_perm(mo, mfmas_m, mfmas_n): the accumulator index issued at each
 * MFMA slot of a K atom, for even (`even`) and odd (`odd`) K atoms */
void rocke_gemm_mfma_order_perm(int mo, int mfmas_m, int mfmas_n, int* even, int* odd)
{
    int n = mfmas_m * mfmas_n;
    int k = 0;
    if(mo == 1 || mo == 2)
    {
        for(int mi = 0; mi < mfmas_m; ++mi)
            for(int ni = 0; ni < mfmas_n; ++ni)
                even[k++] = mi * mfmas_n + (mi % 2 == 0 ? ni : mfmas_n - 1 - ni);
    }
    else if(mo == 3)
    {
        for(int ni = 0; ni < mfmas_n; ++ni)
            for(int mi = 0; mi < mfmas_m; ++mi)
                even[k++] = (ni % 2 == 0 ? mi : mfmas_m - 1 - mi) * mfmas_n + ni;
    }
    else
    {
        for(int i = 0; i < n; ++i)
            even[i] = i;
    }
    for(int i = 0; i < n; ++i)
        odd[i] = mo == 2 ? even[n - 1 - i] : even[i];
}

/* v in (2, 4, 8, 16, 32, 64): the StaggerU tile counts */
static bool ck_gemm_pow2_2_64(int64_t v)
{
    return v == 2 || v == 4 || v == 8 || v == 16 || v == 32 || v == 64;
}

/* rocke_gemm_universal_rules -- is_valid_spec(spec, arch): the one C++ home of
 * the universal GEMM validity rules (gemm_universal_rules.h). The rules run in
 * the Python predicate's order with its reason text. `px` is the Python-only
 * trait of ext->full, or the TraitSpec defaults when there is none: every rule
 * of a Python-engine-only lever reads it, and holds trivially at the defaults
 * on the C++ engine's own path. */
bool rocke_gemm_universal_rules(const rocke_gemm_universal_spec_t* spec,
                                const char* arch,
                                const rocke_gemm_rules_ext_t* ext,
                                char* reason,
                                size_t reason_cap)
{
    static const rocke::gemm_dispatch::Trait k_py_defaults;
    const rocke::gemm_dispatch::UGemm* full = ext != NULL ? ext->full : NULL;
    const rocke::gemm_dispatch::Trait& px = full != NULL ? full->trait : k_py_defaults;
    const rocke_archtarget_t* target;
    const rocke_gemm_tile_spec_t* t;
    const char* family;
    const char* a_name;
    const char* acc_name;
    int atom_m, atom_n, atom_k;
    int expected_bs;
    int ab_single;
    bool ab_dbl;
    int ab_bytes;
    int c_bytes;
    int bytes_lds;
    bool lds_aliased;
    int threads;
    int a_total;
    int b_total;

#define CK_GEMM_REJECT(...)                            \
    do                                                 \
    {                                                  \
        if(reason != NULL && reason_cap > 0)           \
        {                                              \
            snprintf(reason, reason_cap, __VA_ARGS__); \
        }                                              \
        return false;                                  \
    } while(0)

    if(spec == NULL)
    {
        CK_GEMM_REJECT("spec is NULL");
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    /* the GETT side channel: the engine spec's hooks, or the dispatcher's flag */
    const bool has_gett = spec->_gett != NULL || (ext != NULL && ext->gett);
    const bool a_sub_perm = ext != NULL && ext->a_sub_perm;
    const bool px_asm = !px.asm_loop.empty();
    const bool layout_rcr = spec->data.layout != NULL && strcmp(spec->data.layout, "RCR") == 0;

    /* try: target = ArchTarget.from_gfx(arch) except KeyError as e: return False, str(e) */
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        /* Python str(KeyError) is the full "unknown gfx target {arch!r}; known:
         * [...]. Add a row to arch_specs.json." message, reproduced verbatim from
         * rocke_known_arches() (== sorted(specs)). */
        rocke_gemm__set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }

    t = &spec->tile;

    /* _storage_dtype(spec): validates the storage dtypes / fp32 acc / RCR. */
    if(ck_gemm_storage_dtype(spec, NULL, reason, reason_cap) == NULL)
    {
        /* reason already written by ck_gemm_storage_dtype. */
        return false;
    }

    /* The fp8/bf8 A/B path (8-bit A/B, 16-bit C) is admitted only where it has
     * been built and verified (gemm.fp8_ab). gfx942 / gfx950 carry fp8 MFMA
     * atoms and gfx1201 an fp8 WMMA atom, so the catalog check below would admit
     * them, but nothing there is verified: gfx942 reads FNUZ encodings, and the
     * DirectToLDS path assumes 2-byte elements. */
    const rocke_ati_gemm_caps_t* gemm_caps = rocke_ati_gemm_caps(target);
    if((rocke_gemm_is_fp8_ab(spec->data.dtype_a) || rocke_gemm_is_fp8_ab(spec->data.dtype_b))
       && !gemm_caps->fp8_ab)
    {
        char supported[128];
        CK_GEMM_REJECT("fp8/bf8 A/B GEMM is not supported on %s (supported on: %s)",
                       arch,
                       rocke_gemm_arches_with(ROCKE_GEMM_CAP_FP8_AB, supported, sizeof(supported)));
    }
    /* Bodies whose epilogue has no fused-epilogue hook: split-K / stream-K
     * write f32 partial sums, and the other side channels own the epilogue
     * themselves (Python's _mono hook has no C++ side channel). */
    if(spec->_fused_epilogue != NULL)
    {
        if(spec->trait.persistent_ctas > 0)
        {
            CK_GEMM_REJECT("persistent_ctas does not support a fused epilogue");
        }
        if(spec->trait.mfma_swap_ab)
        {
            CK_GEMM_REJECT("mfma_swap_ab does not support a fused epilogue");
        }
        if(spec->trait.split_k > 1)
        {
            CK_GEMM_REJECT("split_k does not support a fused epilogue");
        }
        if(spec->trait.streamk)
        {
            CK_GEMM_REJECT("streamk does not support a fused epilogue");
        }
        if(has_gett)
        {
            CK_GEMM_REJECT("the GETT epilogue does not support a fused epilogue");
        }
        if(spec->_prologue != NULL && spec->_prologue->out_f32)
        {
            CK_GEMM_REJECT("prologue out_f32 does not support a fused epilogue");
        }
    }
    /* MMA atom must be in the target's catalog for this dtype combo. */
    family = ck_gemm_mma_family(target);
    a_name = spec->data.dtype_a;
    acc_name = ck_gemm_acc_dtype(spec);
    atom_m = t->warp_tile_m;
    atom_n = t->warp_tile_n;
    atom_k = t->warp_tile_k;

    if(!rocke_archtarget_supports_dtype_combo(target, a_name, a_name, acc_name, family))
    {
        CK_GEMM_REJECT("unsupported GEMM dtype '%s' on %s", a_name, arch);
    }
    if(!rocke_mma_catalog_has_shape(
           &target->mma, family, a_name, a_name, acc_name, atom_m, atom_n, atom_k))
    {
        /* Python: f"unsupported {a_name} warp_tile {atom} on {arch}" -- {atom}
         * is a tuple repr "(m, n, k)". */
        CK_GEMM_REJECT(
            "unsupported %s warp_tile (%d, %d, %d) on %s", a_name, atom_m, atom_n, atom_k, arch);
    }

    /* The catalog can list an atom whose operand lane maps are not verified
     * yet (such as the 16x16x128 bf8 row): the build would then fail on the
     * missing map, so reject it here with one reason in both engines. */
    {
        const rocke_mmaop_t* op = ck_gemm_resolve_mma_op(spec, target);
        if(op == NULL || op->srcs[0].layout == NULL || op->srcs[1].layout == NULL)
        {
            CK_GEMM_REJECT("no verified A/B lane map for %s warp_tile (%d, %d, %d) on %s",
                           a_name,
                           atom_m,
                           atom_n,
                           atom_k,
                           arch);
        }
    }

    /* spec wave size must match the target's. */
    if(spec->wave_size != target->wave_size)
    {
        CK_GEMM_REJECT(
            "spec wave_size %d != %s wave_size %d", spec->wave_size, arch, target->wave_size);
    }

    /* TDM emits tensor_load_to_lds / s_wait_tensorcnt, which exist only on
     * targets carrying the mover. Gated here, *ahead* of the per-family checks,
     * so an MFMA target cannot admit the knob and hand the lowerer an opcode it
     * has no instruction for -- it previously sat inside the WMMA block, which
     * MFMA targets never enter. */
    if(spec->trait.tdm && !target->memory.has_tdm)
    {
        CK_GEMM_REJECT("tdm requires the Tensor Data Mover, which %s lacks", arch);
    }

    /* WMMA coverage is narrower than CDNA's MFMA matrix: the arch's
     * gemm.wmma_atoms (16x16x16 on gfx11/gfx12 RDNA; 16x16x32 f16/bf16,
     * 16x16x64 fp8/bf8 and dense 16x16x128 fp8, via the f8f6f4 opcode, on
     * gfx1250), all through the simple 'mem' pipeline. */
    if(strcmp(family, "wmma") == 0)
    {
        bool atom_ok = false;
        for(int i = 0; i < gemm_caps->num_wmma_atoms; ++i)
        {
            const int* a = gemm_caps->wmma_atoms[i];
            atom_ok = atom_ok || (a[0] == atom_m && a[1] == atom_n && a[2] == atom_k);
        }
        if(!atom_ok)
        {
            /* Python: ", ".join(f"{m}x{n}x{k}" for ... in sorted(supported_atoms)),
             * and the table is kept sorted. */
            char supported[128] = "";
            size_t used = 0;
            for(int i = 0; i < gemm_caps->num_wmma_atoms && used < sizeof(supported); ++i)
            {
                const int* a = gemm_caps->wmma_atoms[i];
                int n = snprintf(supported + used,
                                 sizeof(supported) - used,
                                 "%s%dx%dx%d",
                                 i ? ", " : "",
                                 a[0],
                                 a[1],
                                 a[2]);
                used += n > 0 ? (size_t)n : 0;
            }
            CK_GEMM_REJECT("WMMA path supports only %s (got (%d, %d, %d)) on %s",
                           supported,
                           atom_m,
                           atom_n,
                           atom_k,
                           arch);
        }
        /* 'mem' only: the C++ engine does not emit the wmma_v1 schedule
         * (Python's SchedulePolicy for 'wmma_v1'), so it rejects it rather than
         * build a different kernel under the same name. */
        if(strcmp(spec->trait.pipeline, "mem") != 0)
        {
            CK_GEMM_REJECT("WMMA path supports only the 'mem' pipeline (got '%s') on %s",
                           spec->trait.pipeline,
                           arch);
        }
        /* The cshuffle epilogue is admitted only where gemm.wmma_cshuffle is
         * set (gfx1250). The emitter is arch-neutral (its scatter is driven by
         * the op's dst_layout() map); what the other WMMA targets lack is
         * coverage, not capability. Set the flag for gfx1151 / gfx1201 once
         * they have gate configs of their own. */
        if(strcmp(spec->trait.epilogue, "default") != 0 && !gemm_caps->wmma_cshuffle)
        {
            char supported[128];
            CK_GEMM_REJECT(
                "WMMA path does not support the '%s' epilogue on %s (supported on: %s)",
                spec->trait.epilogue,
                arch,
                rocke_gemm_arches_with(ROCKE_GEMM_CAP_WMMA_CSHUFFLE, supported, sizeof(supported)));
        }
        /* The Python loop walks (flag, label) in this fixed order and rejects on
         * the first set flag. */
        if(spec->trait.preshuffle_b)
        {
            CK_GEMM_REJECT("WMMA path does not support preshuffle_b on %s", arch);
        }
        if(spec->trait.direct_to_lds)
        {
            CK_GEMM_REJECT("WMMA path does not support direct_to_lds on %s", arch);
        }
        if(spec->trait.dtl_prefetch)
        {
            CK_GEMM_REJECT("WMMA path does not support dtl_prefetch on %s", arch);
        }
        if(spec->trait.active_tile_skip)
        {
            CK_GEMM_REJECT("WMMA path does not support active_tile_skip on %s", arch);
        }
        if(spec->trait.chiplet_swizzle)
        {
            CK_GEMM_REJECT("WMMA path does not support chiplet_swizzle on %s", arch);
        }
        /* lds_swizzle is rejected for the whole family, not only the load paths
         * that structurally cannot express it. It XORs the LDS column on the
         * store side, and the inverse is applied on the MFMA read path but not
         * the WMMA one, so where it emits at all it writes one address and
         * reads another: fast, plausible, numerically wrong. Under TDM it emits
         * nothing instead. It is bit-exact on the CDNA MFMA path, hence family
         * scope rather than a global gate. Every WMMA target is affected:
         * gfx1151 returns wrong outputs with it too. */
        if(spec->trait.lds_swizzle)
        {
            CK_GEMM_REJECT("WMMA path does not support lds_swizzle on %s", arch);
        }
    }

    /* An element width for the A/B load-vector picker: one of the element
     * sizes. TDM loads whole tiles and never consults it, so there it would
     * only rename the kernel (abeb{N}). */
    if(spec->trait.ab_load_elem_bytes_set)
    {
        int abeb = spec->trait.ab_load_elem_bytes;
        if(abeb != 1 && abeb != 2 && abeb != 4 && abeb != 8)
        {
            CK_GEMM_REJECT("ab_load_elem_bytes must be 1, 2, 4 or 8 (got %d)", abeb);
        }
        if(spec->trait.tdm)
        {
            CK_GEMM_REJECT("ab_load_elem_bytes has no effect with tdm");
        }
    }

    if(spec->trait.tdm)
    {
        if(spec->trait.direct_to_lds)
        {
            CK_GEMM_REJECT("tdm and direct_to_lds are alternative load paths");
        }
        {
            int row_bytes = t->tile_k * rocke_gemm_elem_bytes(spec);
            if(spec->trait.lds_k_pad)
            {
                char why[256] = {0};
                if(rocke_gemm_tdm_padding_for_tile(rocke_gemm_elem_bytes(spec),
                                                   t->tile_k,
                                                   spec->trait.lds_k_pad,
                                                   NULL,
                                                   NULL,
                                                   NULL,
                                                   why,
                                                   sizeof(why))
                   != ROCKE_OK)
                {
                    CK_GEMM_REJECT("tdm cannot encode lds_k_pad: %s", why);
                }
            }
            else if((row_bytes % 4) != 0 || row_bytes < 8)
            {
                CK_GEMM_REJECT("tdm needs a dword-multiple tile row (got %dB)", row_bytes);
            }
        }
        if(spec->trait.tdm_depth < 1 || spec->trait.tdm_depth > ROCKE_GEMM_TDM_MAX_DEPTH)
        {
            CK_GEMM_REJECT("tdm_depth must be in 1..%d (got %d)",
                           ROCKE_GEMM_TDM_MAX_DEPTH,
                           spec->trait.tdm_depth);
        }
    }
    if(spec->trait.tdm_depth != 1 && !spec->trait.tdm)
    {
        CK_GEMM_REJECT("tdm_depth is only meaningful with tdm=True");
    }
    /* The signal is raised from inside the WMMA phase of the TDM ping-pong
     * (depth 2) or ring (depth >= 3) loop. Any other loop shape would wait on
     * a barrier nothing signals, which hangs the GPU rather than failing,
     * hence the narrow gate. */
    if(spec->trait.split_barrier)
    {
        if(strcmp(family, "wmma") != 0 || strcmp(spec->trait.pipeline, "mem") != 0)
        {
            CK_GEMM_REJECT("split_barrier needs the WMMA 'mem' pipeline");
        }
        if(!spec->trait.tdm || spec->trait.tdm_depth < 2)
        {
            CK_GEMM_REJECT("split_barrier needs tdm=True with tdm_depth >= 2");
        }
        if(spec->trait.split_k != 1)
        {
            CK_GEMM_REJECT("split_barrier does not support split_k");
        }
    }

    /* The issuer of a half is chosen per fill, which only keeps one fill per
     * issuer outstanding (and so every TENSORcnt wait exact) in the ping-pong. */
    if(spec->trait.tdm_alternate_issuers)
    {
        if(!spec->trait.tdm || spec->trait.tdm_depth != 2)
        {
            CK_GEMM_REJECT("tdm_alternate_issuers needs tdm=True with tdm_depth == 2");
        }
        if(spec->block_size / spec->wave_size < 4)
        {
            CK_GEMM_REJECT("tdm_alternate_issuers needs at least four waves");
        }
    }

    /* The early refill pairs every wait with the split-barrier signal and
     * relies on the alternating issuers to keep one fill per issuer
     * outstanding. */
    if(spec->trait.tdm_early_refill)
    {
        if(!(spec->trait.split_barrier && spec->trait.tdm_alternate_issuers))
        {
            CK_GEMM_REJECT("tdm_early_refill needs split_barrier and tdm_alternate_issuers");
        }
        if(spec->trait.tdm_depth != 2)
        {
            CK_GEMM_REJECT("tdm_early_refill needs tdm_depth == 2");
        }
    }

    /* fp64 is limited to the 16x16x4 MFMA atom, the mem / compv3 / compv4
     * pipelines, DirectToLDS without pad_k and the matmul-only default /
     * cshuffle epilogues. */
    if(strcmp(a_name, "fp64") == 0)
    {
        if(!(atom_m == 16 && atom_n == 16 && atom_k == 4))
        {
            CK_GEMM_REJECT("fp64 GEMM supports only warp_tile (16, 16, 4) (got (%d, %d, %d)) on %s",
                           atom_m,
                           atom_n,
                           atom_k,
                           arch);
        }
        if(strcmp(spec->trait.pipeline, "mem") != 0 && strcmp(spec->trait.pipeline, "compv3") != 0
           && strcmp(spec->trait.pipeline, "compv4") != 0)
        {
            CK_GEMM_REJECT("fp64 GEMM supports only the 'mem', 'compv3' and 'compv4' pipelines "
                           "(got '%s') on %s",
                           spec->trait.pipeline,
                           arch);
        }
        if(spec->trait.split_k > 1)
        {
            CK_GEMM_REJECT("fp64 GEMM does not support split_k > 1 on %s", arch);
        }
        if(spec->_fused_epilogue != NULL)
        {
            CK_GEMM_REJECT("fp64 GEMM does not support fused epilogues on %s", arch);
        }
        if(spec->trait.direct_to_lds && spec->trait.pad_k)
        {
            CK_GEMM_REJECT("fp64 GEMM does not support direct_to_lds with pad_k on %s", arch);
        }
    }

    /* DirectToLDS: the emitter bakes a fixed per-lane chunk width into the
     * kernel at build time, capped at the arch's own buffer_load_lds width
     * (ArchTarget.async_lds_max_dwords). Asking for a wider one than the arch
     * has is not a build-time error -- the AMDGPU backend aborts the whole
     * process -- so an arch with too little width to satisfy tile_k, or none
     * at all, must be rejected here. */
    if(spec->trait.direct_to_lds)
    {
        int dtl_max_dwords = rocke_archtarget_async_lds_max_dwords(target);
        int dtl_halves;
        if(dtl_max_dwords < 1)
        {
            CK_GEMM_REJECT("direct_to_lds: %s has no DRAM->LDS DMA instruction", arch);
        }
        dtl_halves = (dtl_max_dwords > 4 ? 4 : dtl_max_dwords) * 4 / rocke_gemm_elem_bytes(spec);
        if(dtl_halves != 0 && (t->tile_k % dtl_halves) != 0)
        {
            CK_GEMM_REJECT("direct_to_lds requires tile_k %% %d == 0 (got %d) with "
                           "%d dword(s)/lane on %s",
                           dtl_halves,
                           t->tile_k,
                           dtl_max_dwords,
                           arch);
        }
    }

    /* Geometry divisibility (a zero divisor is Python's ZeroDivisionError;
     * refused here rather than dividing by it). */
    if(t->warp_m * t->warp_tile_m == 0 || t->warp_n * t->warp_tile_n == 0 || t->warp_tile_k == 0)
    {
        CK_GEMM_REJECT("integer modulo by zero");
    }
    if((t->tile_m % (t->warp_m * t->warp_tile_m)) != 0)
    {
        CK_GEMM_REJECT("tile_m not divisible by warp_m * warp_tile_m");
    }
    if((t->tile_n % (t->warp_n * t->warp_tile_n)) != 0)
    {
        CK_GEMM_REJECT("tile_n not divisible by warp_n * warp_tile_n");
    }
    if((t->tile_k % t->warp_tile_k) != 0)
    {
        CK_GEMM_REJECT("tile_k not divisible by warp_tile_k");
    }

    /* block_size = warp_m * warp_n * wave_size. */
    expected_bs = t->warp_m * t->warp_n * spec->wave_size;
    if(expected_bs != spec->block_size)
    {
        CK_GEMM_REJECT(
            "block_size %d != warp_m*warp_n*wave_size = %d", spec->block_size, expected_bs);
    }

    /* Trait values (persistent: accepted, a no-op rename; scheduler: a known
     * value, both emit the intrawave body; interwave_setprio: MFMA-only;
     * ab_double_buffer: compv4 VGPR-staged body only). */
    if(spec->trait.scheduler == NULL
       || (strcmp(spec->trait.scheduler, "intrawave") != 0
           && strcmp(spec->trait.scheduler, "interwave") != 0))
    {
        if(spec->trait.scheduler == NULL)
        {
            CK_GEMM_REJECT("unknown scheduler None");
        }
        CK_GEMM_REJECT("unknown scheduler '%s'", spec->trait.scheduler);
    }
    if(spec->trait.interwave_setprio && strcmp(family, "mma") != 0)
    {
        CK_GEMM_REJECT("interwave_setprio is MFMA-only (got family '%s' on %s)", family, arch);
    }
    if(spec->trait.ab_double_buffer_set
       && (strcmp(spec->trait.pipeline, "compv4") != 0 || spec->trait.direct_to_lds))
    {
        CK_GEMM_REJECT("ab_double_buffer applies only to the compv4 VGPR-staged pipeline "
                       "(pipeline='%s', direct_to_lds=%s); DTL uses dtl_prefetch",
                       spec->trait.pipeline,
                       spec->trait.direct_to_lds ? "True" : "False");
    }

    /* DTL ring levers: each is implemented by one body only, so asking
     * for it anywhere else is rejected rather than silently ignored (same order
     * and reasons as the Python predicate). */
    {
        const rocke_gemm_trait_spec_t* tr = &spec->trait;
        if(!(tr->dtl_stages == 0 || tr->dtl_stages == 2 || tr->dtl_stages == 3
             || tr->dtl_stages == 4))
        {
            CK_GEMM_REJECT("dtl_stages must be 0, 2, 3 or 4 (got %d)", tr->dtl_stages);
        }
        if(tr->dtl_stages != 0
           && !(strcmp(family, "mma") == 0 && tr->direct_to_lds && tr->dtl_prefetch))
        {
            CK_GEMM_REJECT("dtl_stages requires the MFMA direct_to_lds + dtl_prefetch body");
        }
        if(tr->dtl_issue_spread && tr->dtl_stages < 2)
        {
            CK_GEMM_REJECT("dtl_issue_spread requires dtl_stages >= 2");
        }
        if(tr->dtl_frag_prefetch && tr->dtl_stages < 2)
        {
            CK_GEMM_REJECT("dtl_frag_prefetch requires dtl_stages >= 2");
        }
        if(tr->dtl_stream_barrier && tr->dtl_stages < 2)
        {
            CK_GEMM_REJECT("dtl_stream_barrier requires dtl_stages >= 2");
        }
        if(tr->iglp_opt_set && tr->dtl_stages < 2)
        {
            CK_GEMM_REJECT("iglp_opt requires dtl_stages >= 2");
        }
        if(tr->persistent_ctas != 0)
        {
            if(tr->persistent_ctas < 0)
            {
                CK_GEMM_REJECT("persistent_ctas must be >= 0 (got %d)", tr->persistent_ctas);
            }
            if(tr->dtl_stages < 2)
            {
                CK_GEMM_REJECT("persistent_ctas requires dtl_stages >= 2");
            }
            if(strcmp(tr->epilogue, "default") != 0 || spec->batched || tr->split_k > 1
               || tr->active_tile_skip)
            {
                CK_GEMM_REJECT("persistent_ctas requires the default epilogue, a non-batched "
                               "body and split_k == 1");
            }
            if(tr->chiplet_swizzle
               && tr->persistent_ctas % (tr->chiplet_num_xcds > 1 ? tr->chiplet_num_xcds : 1))
            {
                CK_GEMM_REJECT("persistent_ctas %d with chiplet_swizzle must be a multiple of "
                               "chiplet_num_xcds %d (else the tiles of a workgroup leave the XCD "
                               "the swizzle assigned them to)",
                               tr->persistent_ctas,
                               tr->chiplet_num_xcds);
            }
        }
        if(tr->streamk && tr->persistent_ctas <= 0)
        {
            CK_GEMM_REJECT("streamk requires persistent_ctas > 0 (the stream-K pool)");
        }
        if(tr->streamk && spec->tile.warp_k != 1)
        {
            CK_GEMM_REJECT("streamk requires warp_k == 1 (got %d): the partial-tile "
                           "slot is sized tile_m x tile_n",
                           spec->tile.warp_k);
        }
        if(px.sk_xcd_local && !(tr->streamk && tr->chiplet_swizzle))
        {
            CK_GEMM_REJECT("sk_xcd_local requires streamk and chiplet_swizzle (the XCD-major "
                           "rank order assumes workgroup w on XCD w mod chiplet_num_xcds)");
        }
        if(tr->dtl_tight_rsrc && (tr->dtl_stages < 2 || spec->batched))
        {
            CK_GEMM_REJECT("dtl_tight_rsrc requires dtl_stages >= 2 and a non-batched body");
        }
        if(tr->pad_fast_tile
           && (!(tr->pad_m || tr->pad_n) || strcmp(tr->epilogue, "default") != 0 || tr->split_k > 1
               || tr->mfma_swap_ab))
        {
            CK_GEMM_REJECT("pad_fast_tile requires pad_m or pad_n, the default epilogue, "
                           "split_k == 1 and no mfma_swap_ab");
        }
        if(tr->iglp_opt_set && (tr->iglp_opt < 0 || tr->iglp_opt > 3))
        {
            CK_GEMM_REJECT("iglp_opt must be 0..3 (got %d)", tr->iglp_opt);
        }
        /* Python _AGPR_ARCHS / _ILV_ARCHS / _SWR_DH_ARCHS: each AGPR / interleave lever is
         * admitted only where its bodies passed GPU numerics. */
        bool gfx942_or_950 = strcmp(arch, "gfx942") == 0 || strcmp(arch, "gfx950") == 0;
        if(tr->acc_agpr && !(strcmp(family, "mma") == 0 && gfx942_or_950))
        {
            CK_GEMM_REJECT("acc_agpr needs MFMA accumulators in AGPRs and is admitted on "
                           "gfx942 / gfx950 only (GPU numerics); got family '%s' on %s",
                           family,
                           arch);
        }
        if(tr->mfma_interleave && !gfx942_or_950)
        {
            CK_GEMM_REJECT("mfma_interleave is admitted on gfx942 / gfx950 only (GPU numerics); "
                           "got %s",
                           arch);
        }
        if((tr->lds_swizzle_r != -1 || tr->dtl_hoist) && !gfx942_or_950)
        {
            CK_GEMM_REJECT("lds_swizzle_r / dtl_hoist are admitted on gfx942 / gfx950 only (GPU "
                           "numerics); got %s",
                           arch);
        }
        if(tr->ilv_dtl_every != 0 && (tr->ilv_dtl_every < 0 || !tr->mfma_interleave))
        {
            CK_GEMM_REJECT("ilv_dtl_every must be >= 0 and requires mfma_interleave (got %d)",
                           tr->ilv_dtl_every);
        }
        if(tr->ilv_barrier_after != 0)
        {
            int n_atom = rocke_gemm_tile_mfmas_per_warp_m(&spec->tile)
                         * rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
            if(!tr->mfma_interleave
               || !(0 < tr->ilv_barrier_after && tr->ilv_barrier_after < n_atom))
            {
                CK_GEMM_REJECT("ilv_barrier_after requires mfma_interleave and 0 < k < the MFMAs "
                               "of one K atom (%d); got %d",
                               n_atom,
                               tr->ilv_barrier_after);
            }
        }
        if(tr->ilv_merge && (!tr->mfma_interleave || tr->ilv_dtl_every != 0))
        {
            CK_GEMM_REJECT("ilv_merge requires mfma_interleave and excludes ilv_dtl_every");
        }
        {
            int n_atom = rocke_gemm_tile_mfmas_per_warp_m(&spec->tile)
                         * rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
            int k_atoms = spec->tile.tile_k / spec->tile.warp_tile_k;
            if((tr->ilv_early_release != 0 || tr->ilv_read_span != 0 || tr->ilv_dtl_span != 0
                || tr->acc_out_vgpr)
               && strcmp(arch, "gfx950") != 0)
            {
                CK_GEMM_REJECT(
                    "ilv_early_release / ilv_read_span / ilv_dtl_span / acc_out_vgpr are "
                    "admitted on gfx950 only (GPU numerics); got %s",
                    arch);
            }
            if(tr->ilv_early_release != 0 && (!tr->mfma_interleave || k_atoms < 2))
            {
                CK_GEMM_REJECT("ilv_early_release requires mfma_interleave and >= 2 K atoms per "
                               "tile (got %d)",
                               k_atoms);
            }
            if(tr->ilv_early_release < 0 || tr->ilv_early_release > 3
               || (tr->ilv_early_release >= 2 && tr->ilv_barrier_after != 0))
            {
                CK_GEMM_REJECT("ilv_early_release must be 0..3; modes 2 / 3 exclude "
                               "ilv_barrier_after (got %d)",
                               tr->ilv_early_release);
            }
            if(tr->ilv_release_at != 0
               && (tr->ilv_early_release < 2
                   || !(0 < tr->ilv_release_at && tr->ilv_release_at < n_atom)))
            {
                CK_GEMM_REJECT("ilv_release_at requires ilv_early_release 2 / 3 and 0 < k < the "
                               "MFMAs of one K atom (%d); got %d",
                               n_atom,
                               tr->ilv_release_at);
            }
            if(tr->ilv_acquire_at != 0
               && (tr->ilv_early_release == 0
                   || !(tr->ilv_barrier_after < tr->ilv_acquire_at && tr->ilv_acquire_at < n_atom)))
            {
                CK_GEMM_REJECT("ilv_acquire_at requires ilv_early_release and ilv_barrier_after < "
                               "k < the MFMAs of one K atom (%d); got %d",
                               n_atom,
                               tr->ilv_acquire_at);
            }
        }
        if(tr->lds_swizzle_r != -1
           && !(tr->lds_swizzle && 0 <= tr->lds_swizzle_r && tr->lds_swizzle_r <= 4))
        {
            CK_GEMM_REJECT("lds_swizzle_r must be -1 (auto) or 0..4 with lds_swizzle (got %d)",
                           tr->lds_swizzle_r);
        }
        {
            /* lds_swizzle_l (-1: the geometry rule) */
            int swl = tr->lds_swizzle_l;
            if(swl != -1
               && !(tr->lds_swizzle && tr->vgpr_prefetch && 1 <= swl && swl <= 4
                    && t->tile_k % (1 << swl) == 0 && ck_gemm_ilog2_exact(t->tile_k >> swl) >= 1))
            {
                CK_GEMM_REJECT("lds_swizzle_l must be -1 (auto) or 1..4 with lds_swizzle on the "
                               "vgpr_prefetch body, tile_k / 2^L a power of two >= 2 (got %d)",
                               swl);
            }
        }
        if(tr->dtl_hoist && tr->dtl_stages < 2)
        {
            CK_GEMM_REJECT("dtl_hoist requires dtl_stages >= 2");
        }
        /* the register-staged prefetch body and its main-loop levers (the
         * MN-contiguous vp_mn_* levers are Python-engine-only: the C++ engine
         * refuses an MN-contiguous layout on this body) */
        {
            int vpf = tr->vgpr_prefetch;
            int vpd = tr->vgpr_prefetch_depth;
            int vrel = tr->vp_release_atoms;
            int k_atoms = rocke_gemm_tile_k_atoms_per_tile_k(&spec->tile);
            /* K atoms as the MFMA stream issues them (an f32 pair-view prologue
             * packs two 16-bit atoms into one) */
            int hb_ka = rocke_gemm_hb_k_atoms(spec);
            if(vpd != 1 && !vpf)
            {
                CK_GEMM_REJECT("vgpr_prefetch_depth requires vgpr_prefetch");
            }
            if(tr->vp_unroll && (tr->vp_unroll != 1 || vpf < 3))
            {
                CK_GEMM_REJECT("vp_unroll must be 0 / 1 and requires vgpr_prefetch 3 / 4");
            }
            if(tr->vp_late_reads && (tr->vp_late_reads != 1 || vpf != 4 || vpd != 1))
            {
                CK_GEMM_REJECT(
                    "vp_late_reads must be 0 / 1 and requires vgpr_prefetch 4 with depth 1");
            }
            if(vrel != 1 && (vpf != 4 || tr->vp_late_reads || !(1 <= vrel && vrel < hb_ka)))
            {
                CK_GEMM_REJECT("vp_release_atoms must be 1 .. K atoms per tile - 1 and requires "
                               "vgpr_prefetch 4 without vp_late_reads");
            }
            if(tr->vp_tail_pack && (!(tr->vp_tail_pack >= 1 && tr->vp_tail_pack <= 3) || vpf != 4))
            {
                CK_GEMM_REJECT("vp_tail_pack must be 0 .. 3 and requires vgpr_prefetch 4");
            }
            if(tr->vp_mfma_first
               && (!(tr->vp_mfma_first == 1 || tr->vp_mfma_first == 2) || !(vpf == 3 || vpf == 4)))
            {
                CK_GEMM_REJECT("vp_mfma_first must be 0 / 1 / 2 and requires vgpr_prefetch 3 / 4");
            }
            if(tr->vp_pair_reads
               && (!(tr->vp_pair_reads == 1 || tr->vp_pair_reads == 2) || vpf != 4 || vpd != 1
                   || tr->vp_late_reads || tr->vp_tail_pack == 2
                   || strcmp(spec->data.layout, "RCR") != 0))
            {
                CK_GEMM_REJECT("vp_pair_reads must be 0 / 1 / 2 and requires vgpr_prefetch 4 with "
                               "depth 1, the RCR layout, no vp_late_reads and vp_tail_pack 0 / 1 "
                               "/ 3");
            }
            if((px.vp_mn_kv || px.vp_mn_order || px.vp_mn_worder || px.vp_mn_pipe || px.vp_mn_wrap)
               && (!vpf || layout_rcr))
            {
                CK_GEMM_REJECT("vp_mn_kv / vp_mn_order / vp_mn_worder / vp_mn_pipe / vp_mn_wrap "
                               "require vgpr_prefetch and an MN-contiguous operand (layout RRR / "
                               "CRR / CCR)");
            }
            if(spec->_prologue != NULL && spec->_prologue->split_mode != NULL
               && strcmp(spec->_prologue->split_mode, "rne") != 0
               && strcmp(spec->data.dtype_a, "bf16") != 0)
            {
                CK_GEMM_REJECT("prologue split_mode trunc / rnef needs a bf16 compute type");
            }
            if(vpf)
            {
                if(!(vpf >= 1 && vpf <= 4))
                {
                    CK_GEMM_REJECT("vgpr_prefetch must be 0..4 (got %d)", vpf);
                }
                if(!(vpd >= 1 && vpd <= 3))
                {
                    CK_GEMM_REJECT("vgpr_prefetch_depth must be 1..3 (got %d)", vpd);
                }
                if(vpd > 1 && tr->acc_agpr)
                {
                    CK_GEMM_REJECT("vgpr_prefetch_depth > 1 with AGPR accumulators (acc_agpr): "
                                   "spill-heavy, wrong results measured");
                }
                if(tr->lds_swizzle && strcmp(family, "mma") == 0)
                {
                    const rocke_mmaop_t* vop = ck_gemm_resolve_mma_op(spec, target);
                    int vr = 0, vw = 0, vl = 0;
                    rocke_gemm_spec_swizzle_params(spec,
                                                   vop != NULL ? vop->srcs[0].frag_len : 0,
                                                   vop != NULL ? vop->srcs[1].frag_len : 0,
                                                   &vr,
                                                   &vw,
                                                   &vl);
                    if(t->tile_m % (1 << (vr + vw)) || t->tile_n % (1 << (vr + vw)))
                    {
                        CK_GEMM_REJECT("vgpr_prefetch with lds_swizzle: tile_m / tile_n must be "
                                       "multiples of the swizzle row period 2^(R+W) = %d (the XOR "
                                       "key is taken on the parity-free row)",
                                       1 << (vr + vw));
                    }
                    {
                        int fa = vop != NULL ? vop->srcs[0].frag_len : 0;
                        int fb = vop != NULL ? vop->srcs[1].frag_len : 0;
                        if(tr->lds_swizzle_l >= 0 && (1 << vl) < (fa > fb ? fa : fb))
                        {
                            /* the fragment reads without a prologue are one ds_read of a
                             * whole fragment at one swizzled column */
                            CK_GEMM_REJECT("lds_swizzle_l: the XOR group 2^L = %d halves must hold "
                                           "a whole MFMA fragment (%d halves)",
                                           1 << vl,
                                           fa);
                        }
                    }
                }
                if(spec->_prologue != NULL && spec->_prologue->stage != NULL
                   && strcmp(spec->_prologue->stage, "lds") != 0)
                {
                    /* stage="vgpr" converts in the DTL ring's staging only */
                    CK_GEMM_REJECT("vgpr_prefetch: prologue stage='vgpr' unsupported");
                }
                if(spec->_prologue != NULL && k_atoms % rocke_gemm_prologue_kmul(spec->_prologue))
                {
                    CK_GEMM_REJECT("vgpr_prefetch with an f32 operand prologue: tile_k must hold "
                                   "whole f32 K atoms (an even number of 16-bit K atoms)");
                }
                if(vpf >= 3 && (hb_ka < 2 || tr->acc_agpr_pin))
                {
                    CK_GEMM_REJECT("vgpr_prefetch 3 / 4 need >= 2 K atoms per tile and exclude "
                                   "acc_agpr_pin");
                }
                if(!(strcmp(family, "mma") == 0 && strcmp(tr->pipeline, "compv4") == 0
                     && !tr->direct_to_lds))
                {
                    CK_GEMM_REJECT("vgpr_prefetch requires the MFMA compv4 VGPR-staged body (no "
                                   "direct_to_lds)");
                }
                if(vpf == 4)
                {
                    if(!(tr->ab_double_buffer_set && !tr->ab_double_buffer)
                       || strcmp(tr->epilogue, "default") != 0)
                    {
                        CK_GEMM_REJECT("vgpr_prefetch 4 is the single-LDS-buffer body: it needs "
                                       "ab_double_buffer=False and the default epilogue");
                    }
                }
                else
                {
                    bool vdb = false;
                    ck_gemm_ab_lds_plan(spec, target, NULL, &vdb, NULL);
                    if(!vdb)
                    {
                        CK_GEMM_REJECT("vgpr_prefetch 1 / 2 / 3 require the AB LDS double buffer "
                                       "(ab_double_buffer)");
                    }
                }
                if(tr->preshuffle_b || tr->active_tile_skip || tr->lds_k_pad)
                {
                    CK_GEMM_REJECT(
                        "vgpr_prefetch excludes preshuffle_b, active_tile_skip and lds_k_pad");
                }
                if(spec->batched
                   && (tr->split_k > 1 || tr->split_k_serial
                       || strcmp(spec->data.layout, "RCR") != 0))
                {
                    /* grid z is the batch; the batch offsets ride in the buffer bases */
                    CK_GEMM_REJECT("vgpr_prefetch batched: the RCR layout without split-K (grid "
                                   "z is the batch)");
                }
                if(tr->pad_k && tr->split_k > 1 && !tr->split_k_aligned)
                {
                    CK_GEMM_REJECT("vgpr_prefetch with pad_k and split-K needs split_k_aligned");
                }
                {
                    int lv = rocke_gemm_choose_load_vec(spec);
                    if(!(lv == 2 || lv == 4 || lv == 8))
                    {
                        CK_GEMM_REJECT("vgpr_prefetch needs 4 / 8 / 16-byte global loads per "
                                       "lane (load_vec %d)",
                                       lv);
                    }
                }
                if(full == NULL && !layout_rcr)
                {
                    /* the MN-contiguous operand loader (vp_mn_*) is Python-only:
                     * the C++ engine cannot build it (the dispatcher's mirror
                     * keeps Python's verdict) */
                    CK_GEMM_REJECT("vgpr_prefetch with an MN-contiguous operand (layout %s): "
                                   "implemented by the Python engine only",
                                   spec->data.layout);
                }
            }
        }
        if(tr->ilv_read_span != 0
           && (!tr->mfma_interleave || !(0 < tr->ilv_read_span && tr->ilv_read_span <= 100)
               || tr->ilv_dtl_every != 0))
        {
            CK_GEMM_REJECT("ilv_read_span requires mfma_interleave (without ilv_dtl_every) and "
                           "0 < pct <= 100; got %d",
                           tr->ilv_read_span);
        }
        if(tr->ilv_dtl_span != 0
           && (!tr->mfma_interleave || !(0 < tr->ilv_dtl_span && tr->ilv_dtl_span <= 100)
               || tr->ilv_dtl_every != 0))
        {
            CK_GEMM_REJECT("ilv_dtl_span requires mfma_interleave (without ilv_dtl_every) and "
                           "0 < pct <= 100; got %d",
                           tr->ilv_dtl_span);
        }
        if(tr->acc_out_vgpr && !tr->acc_agpr)
        {
            CK_GEMM_REJECT("acc_out_vgpr requires acc_agpr");
        }
        /* row interleave, its vector epilogue and the DTL origin levers (same
         * reasons as the Python predicate, in its order) */
        if(tr->lds_row_interleave)
        {
            int mm = rocke_gemm_tile_mfmas_per_warp_m(&spec->tile);
            int mn = rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
            if(strcmp(arch, "gfx950") != 0 || tr->dtl_stages < 2 || tr->lds_swizzle)
            {
                CK_GEMM_REJECT("lds_row_interleave requires gfx950 (16-byte DTL), dtl_stages >= 2 "
                               "and lds_swizzle off (the interleave replaces the XOR swizzle)");
            }
            if(!(strcmp(spec->data.dtype_a, "fp16") == 0 || strcmp(spec->data.dtype_a, "bf16") == 0)
               || strcmp(spec->data.dtype_b, spec->data.dtype_a) != 0 || t->tile_k != 64
               || t->warp_tile_m != 16 || t->warp_tile_n != 16 || t->warp_tile_k != 32 || mm % 8
               || mn % 8 || spec->wave_size != 64)
            {
                CK_GEMM_REJECT("lds_row_interleave requires 16-bit A/B, tile_k 64 (128-byte LDS "
                               "rows), the 16x16x32 atom, wave64 and mfmas_m / mfmas_n multiples "
                               "of 8 (got %s/%s, tile_k %d, atom %dx%dx%d, mfmas %dx%d)",
                               spec->data.dtype_a,
                               spec->data.dtype_b,
                               t->tile_k,
                               t->warp_tile_m,
                               t->warp_tile_n,
                               t->warp_tile_k,
                               mm,
                               mn);
            }
        }
        if(tr->rilv_vec_epilogue
           && !(tr->lds_row_interleave && strcmp(tr->epilogue, "default") == 0 && !tr->mfma_swap_ab
                && (tr->rve_pad || !(tr->pad_m || tr->pad_n)) && tr->split_k == 1))
        {
            CK_GEMM_REJECT("rilv_vec_epilogue requires lds_row_interleave, the default epilogue, "
                           "no mfma_swap_ab, split_k == 1 and no pad_m / pad_n unless rve_pad");
        }
        if(tr->rve_pad < 0 || tr->rve_pad > 2)
        {
            CK_GEMM_REJECT("rve_pad must be 0, 1 or 2 (got %d)", tr->rve_pad);
        }
        if(tr->rve_pad
           && !(tr->rilv_vec_epilogue && (tr->pad_m || tr->pad_n) && tr->dtl_tight_rsrc))
        {
            CK_GEMM_REJECT("rve_pad requires rilv_vec_epilogue, pad_m or pad_n and dtl_tight_rsrc "
                           "(exact DTL bounds for the rows past M / N)");
        }
        if(tr->rve_pad == 1 && tr->pad_n && rocke_gemm_tile_mfmas_per_warp_n(&spec->tile) != 8)
        {
            /* the epilogue guards a lane's columns col0 .. col0 + 7 with one
             * column check (N % 8 == 0): a wider lane would store past N */
            CK_GEMM_REJECT("rve_pad 1 with pad_n guards 8 columns per lane: it requires "
                           "mfmas_per_warp_n == 8 (got %d)",
                           rocke_gemm_tile_mfmas_per_warp_n(&spec->tile));
        }
        if(tr->rve_pad == 2 && spec->batched)
        {
            CK_GEMM_REJECT("rve_pad 2 (buffer stores over C) requires a non-batched body");
        }
        if(tr->rve_store_nt && !tr->rilv_vec_epilogue)
        {
            CK_GEMM_REJECT("rve_store_nt requires rilv_vec_epilogue");
        }
        if(px.dtl_rsrc_word3
           && !(tr->direct_to_lds && tr->dtl_stages >= 2 && 0 < px.dtl_rsrc_word3
                && px.dtl_rsrc_word3 < (int64_t(1) << 32)))
        {
            CK_GEMM_REJECT("dtl_rsrc_word3 requires direct_to_lds with dtl_stages >= 2 and a u32 "
                           "value (got %lld)",
                           (long long)px.dtl_rsrc_word3);
        }
        if(tr->dtl_addr_spread && !(tr->hb_sched && tr->dtl_hoist))
        {
            CK_GEMM_REJECT("dtl_addr_spread requires hb_sched and dtl_hoist");
        }
        if(px.k_stagger_rc
           && !(ck_gemm_pow2_2_64(px.k_stagger_rc) && tr->direct_to_lds && tr->dtl_stages >= 2
                && !px.pingpong && !tr->streamk && !px_asm && tr->split_k == 1))
        {
            CK_GEMM_REJECT("k_stagger_rc requires a power of two 2..64, direct_to_lds, dtl_stages "
                           ">= 2, split_k 1 and no pingpong / streamk / asm_loop (got %lld)",
                           (long long)px.k_stagger_rc);
        }
        if(tr->dtl_tight_ragged_only
           && !(tr->dtl_tight_rsrc && tr->dtl_hoist && (tr->pad_m || tr->pad_n)))
        {
            CK_GEMM_REJECT(
                "dtl_tight_ragged_only requires dtl_tight_rsrc, dtl_hoist and pad_m / pad_n");
        }
        if(tr->hb_skew
           && !((tr->hb_skew == 1 || tr->hb_skew == 2) && tr->hb_sched && !px_asm && !px.pingpong))
        {
            CK_GEMM_REJECT("hb_skew requires 1 or 2 with hb_sched, no asm_loop / pingpong (got %d)",
                           tr->hb_skew);
        }
        if(tr->hb_tile_lgkm0
           && !(tr->hb_tile_lgkm0 == 1 && tr->hb_sched && tr->dtl_frag_prefetch
                && tr->mfma_interleave && !px_asm && !px.pingpong))
        {
            CK_GEMM_REJECT("hb_tile_lgkm0 requires 1 with hb_sched + dtl_frag_prefetch + "
                           "mfma_interleave, no asm_loop / pingpong (got %d)",
                           tr->hb_tile_lgkm0);
        }
        if(px.k_stagger
           && !(ck_gemm_pow2_2_64(px.k_stagger) && tr->direct_to_lds && tr->dtl_stages >= 2
                && !tr->dtl_tight_rsrc && !tr->streamk && tr->split_k == 1 && !tr->pad_k
                && !px.pingpong))
        {
            CK_GEMM_REJECT("k_stagger requires 2..64 (power of two) with direct_to_lds, "
                           "dtl_stages >= 2, no dtl_tight_rsrc / streamk / split_k / pad_k / "
                           "pingpong (got %lld)",
                           (long long)px.k_stagger);
        }
        if(px.dtl_clamp_k
           && !(tr->dtl_soff0 && tr->dtl_hoist && !tr->dtl_tight_rsrc && !tr->persistent_ctas
                && !tr->streamk && tr->split_k == 1 && !tr->pad_k && !px.pingpong
                && strcmp(tr->epilogue, "cshuffle") != 0))
        {
            CK_GEMM_REJECT("dtl_clamp_k requires dtl_soff0 + dtl_hoist, a non-persistent grid, "
                           "no dtl_tight_rsrc / streamk / split_k / pad_k / pingpong / cshuffle");
        }
        if(px.k_stagger_map && !(px.k_stagger && px.k_stagger_map == 1))
        {
            CK_GEMM_REJECT("k_stagger_map requires k_stagger and 1");
        }
        if(px.k_stagger_tiles
           && !(px.k_stagger && 0 < px.k_stagger_tiles && px.k_stagger_tiles <= 16))
        {
            CK_GEMM_REJECT("k_stagger_tiles requires k_stagger and 1..16");
        }
        if(tr->das_late && !(tr->dtl_addr_spread && tr->hb_sched))
        {
            CK_GEMM_REJECT("das_late requires dtl_addr_spread (hb_sched)");
        }
        if(tr->das_anchor && !tr->dtl_addr_spread)
        {
            CK_GEMM_REJECT("das_anchor requires dtl_addr_spread");
        }
        if(tr->hb_skew_dtl && !(tr->hb_skew && 0 < tr->hb_skew_dtl && tr->hb_skew_dtl <= 8))
        {
            CK_GEMM_REJECT("hb_skew_dtl requires hb_skew and 1..8 slots (got %d)", tr->hb_skew_dtl);
        }
        if(px.dtl_base_fold
           && !(tr->dtl_soff0 && tr->dtl_hoist && !tr->dtl_tight_rsrc && !tr->persistent_ctas
                && !tr->streamk))
        {
            CK_GEMM_REJECT("dtl_base_fold requires dtl_soff0 + dtl_hoist, no dtl_tight_rsrc and a "
                           "non-persistent grid");
        }
        if(tr->wide_addr && tr->vgpr_prefetch)
        {
            /* the register-staged body: 64-bit operand bases at the batch + tile
             * origin and a 64-bit C base at the batch + first tile row */
            if(tr->direct_to_lds || strcmp(tr->epilogue, "default") != 0 || tr->rilv_vec_epilogue
               || tr->split_k > 1 || tr->split_k_serial || tr->persistent_ctas || tr->streamk
               || !layout_rcr || has_gett
               || (spec->_prologue != NULL && spec->_prologue->epi != NULL
                   && spec->_prologue->epi[0] != 0))
            {
                CK_GEMM_REJECT("wide_addr on the vgpr_prefetch body requires the default (scatter) "
                               "epilogue without split-K / persistent / stream-K, the RCR layout, "
                               "no GETT / rich-epilogue hook and no prologue epi");
            }
        }
        else if(tr->wide_addr
                && !(tr->direct_to_lds && tr->dtl_hoist && (tr->dtl_soff0 || tr->dtl_tight_rsrc)
                     && tr->rilv_vec_epilogue && !px.dtl_base_fold && !tr->persistent_ctas
                     && !tr->streamk && tr->split_k <= 1 && !tr->split_k_serial && !px.pingpong
                     && !px_asm && !px.dtl_k_tail && layout_rcr && !spec->batched && !has_gett))
        {
            CK_GEMM_REJECT("wide_addr requires the direct-to-LDS ring with dtl_hoist and "
                           "dtl_soff0 or dtl_tight_rsrc, the row-interleave vector epilogue, a "
                           "non-persistent grid without split-K / stream-K / pingpong / asm_loop "
                           "/ dtl_k_tail / dtl_base_fold / batching, the RCR layout and no "
                           "tensor GETT / rich-epilogue hook");
        }
        if((px.stagger_u || px.stagger_u_stride != 1 || px.stagger_u_map)
           && !(ck_gemm_pow2_2_64(px.stagger_u) && 1 <= px.stagger_u_stride
                && px.stagger_u_stride <= 64 && 0 <= px.stagger_u_map && px.stagger_u_map <= 2
                && (px.stagger_u_map != 2 || tr->chiplet_swizzle) && tr->direct_to_lds
                && tr->dtl_stages >= 2 && !tr->persistent_ctas && !tr->streamk && !px.pingpong
                && tr->split_k == 1))
        {
            CK_GEMM_REJECT("stagger_u requires a power of two 2..64 (stride 1..64 tiles, map 0..2; "
                           "map 2 needs chiplet_swizzle) with direct_to_lds and dtl_stages >= 2, "
                           "no persistent_ctas / streamk / pingpong / split-K (got %lld/%lld/%lld)",
                           (long long)px.stagger_u,
                           (long long)px.stagger_u_stride,
                           (long long)px.stagger_u_map);
        }
        if((px.k_stagger ? 1 : 0) + (px.stagger_u ? 1 : 0) + (px.k_stagger_rc ? 1 : 0) > 1)
        {
            CK_GEMM_REJECT("k_stagger, stagger_u and k_stagger_rc are alternative StaggerU forms "
                           "(at most one)");
        }
        if(px.stagger_u && px.dtl_clamp_k)
        {
            CK_GEMM_REJECT("stagger_u does not combine with dtl_clamp_k");
        }
        if(tr->mfma_serpentine && !(tr->hb_sched || px.sia_sched || tr->mfma_interleave))
        {
            CK_GEMM_REJECT("mfma_serpentine requires hb_sched / asm_loop / sia_sched / "
                           "mfma_interleave");
        }
        if(tr->mfma_order
           && !((tr->mfma_order == 2 || tr->mfma_order == 3)
                && (tr->hb_sched || px.sia_sched || tr->mfma_interleave)
                && (tr->mfma_order != 2 || tr->hb_sched || px.sia_sched) && !px_asm
                && !tr->mfma_serpentine))
        {
            CK_GEMM_REJECT("mfma_order requires 2 or 3 (order 1 is mfma_serpentine) with "
                           "hb_sched / sia_sched / mfma_interleave (2: hb_sched / sia_sched "
                           "only), no asm_loop and no mfma_serpentine (got %d)",
                           tr->mfma_order);
        }
        if(tr->hb_dtl_delay && !(tr->hb_sched && 0 < tr->hb_dtl_delay && tr->hb_dtl_delay <= 16))
        {
            CK_GEMM_REJECT("hb_dtl_delay requires hb_sched and 1..16 slots (got %d)",
                           tr->hb_dtl_delay);
        }
        /* STREAMK_KLOOP_UNROLL is on: stream-K bodies may unroll too */
        if(tr->kloop_unroll != 1
           && !((tr->kloop_unroll == 2 || tr->kloop_unroll == 4) && tr->direct_to_lds
                && tr->dtl_stages >= 2 && !px.pingpong))
        {
            CK_GEMM_REJECT("kloop_unroll requires 2 or 4 with direct_to_lds, dtl_stages >= 2, "
                           "no pingpong / streamk (got %d)",
                           tr->kloop_unroll);
        }
        if(tr->dtl_soff0
           && !(tr->direct_to_lds && tr->dtl_stages >= 2 && tr->dtl_hoist && !tr->dtl_tight_rsrc
                && !px.pingpong))
        {
            CK_GEMM_REJECT("dtl_soff0 requires direct_to_lds, dtl_stages >= 2 and dtl_hoist, "
                           "without dtl_tight_rsrc / pingpong");
        }
        if(tr->rilv_pad != 16
           && !(tr->lds_row_interleave
                && (tr->rilv_pad == 32 || tr->rilv_pad == 48 || tr->rilv_pad == 64)))
        {
            CK_GEMM_REJECT("rilv_pad requires lds_row_interleave and one of 16, 32, 48, 64 bytes "
                           "(got %d)",
                           tr->rilv_pad);
        }
        if(tr->hb_sched)
        {
            int ntot = rocke_gemm_hb_k_atoms(spec) * rocke_gemm_tile_mfmas_per_warp_m(&spec->tile)
                       * rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
            int rel = 0, acq = 0;
            if(!(tr->dtl_frag_prefetch && tr->mfma_interleave))
            {
                CK_GEMM_REJECT("hb_sched requires dtl_frag_prefetch and mfma_interleave");
            }
            if(tr->ilv_merge || tr->ilv_barrier_after || tr->ilv_dtl_every || tr->iglp_opt_set)
            {
                CK_GEMM_REJECT("hb_sched is its own MFMA-slot schedule: it excludes ilv_merge, "
                               "ilv_barrier_after, ilv_dtl_every and iglp_opt");
            }
            if(tr->hb_split_rel && (tr->hb_rel_slot >= 0 || rocke_gemm_hb_k_atoms(spec) < 2))
            {
                CK_GEMM_REJECT("hb_split_rel places both releases itself (hb_rel_slot must stay "
                               "-1) and needs >= 2 K atoms per tile");
            }
            if(tr->hb_rel_gap < 1)
            {
                CK_GEMM_REJECT("hb_rel_gap must be >= 1 (got %d)", tr->hb_rel_gap);
            }
            rocke_gemm_hb_slots(spec, &rel, &acq);
            if(tr->hb_acq_b_slot >= 0 && !(acq < tr->hb_acq_b_slot && tr->hb_acq_b_slot < ntot))
            {
                CK_GEMM_REJECT("hb_acq_b_slot %d must lie after the A acquire (%d) and below %d",
                               tr->hb_acq_b_slot,
                               acq,
                               ntot);
            }
            if(!(-1 <= tr->hb_rel_slot && tr->hb_rel_slot < ntot && -1 <= tr->hb_acq_slot
                 && tr->hb_acq_slot < ntot))
            {
                CK_GEMM_REJECT("hb_rel_slot / hb_acq_slot must be -1 (auto) or an MFMA index < %d "
                               "(got %d / %d)",
                               ntot,
                               tr->hb_rel_slot,
                               tr->hb_acq_slot);
            }
            if(tr->hb_read_every < 1 || tr->hb_dtl_every < 0)
            {
                CK_GEMM_REJECT("hb_read_every must be >= 1 and hb_dtl_every >= 0 (got %d / %d)",
                               tr->hb_read_every,
                               tr->hb_dtl_every);
            }
            int last_rd = rocke_gemm_hb_last_read_slot(spec);
            if(0 <= tr->hb_rel_slot && tr->hb_rel_slot <= last_rd)
            {
                CK_GEMM_REJECT("hb_rel_slot %d must come after the last intra-tile fragment read "
                               "(MFMA %d): the release frees the stage",
                               tr->hb_rel_slot,
                               last_rd);
            }
        }
        else if(tr->hb_rel_slot != -1 || tr->hb_acq_slot != -1 || tr->hb_read_every != 1
                || tr->hb_dtl_every != 0 || tr->hb_acq_b_slot != -1 || tr->hb_split_rel
                || tr->hb_rel_gap != 4)
        {
            CK_GEMM_REJECT(
                "hb_rel_slot / hb_acq_slot / hb_read_every / hb_dtl_every require hb_sched");
        }
        if(px.sia_sched)
        {
            int sia_mn = rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
            if(!(tr->dtl_frag_prefetch && tr->mfma_interleave && tr->lds_row_interleave))
            {
                CK_GEMM_REJECT("sia_sched requires dtl_frag_prefetch, mfma_interleave and "
                               "lds_row_interleave");
            }
            if(tr->ilv_merge || tr->ilv_barrier_after || tr->ilv_dtl_every || tr->iglp_opt_set
               || tr->ilv_read_span || tr->ilv_dtl_span || tr->mfma_swap_ab || tr->streamk)
            {
                CK_GEMM_REJECT("sia_sched is its own MFMA-slot schedule: it excludes ilv_merge, "
                               "ilv_barrier_after, ilv_dtl_every, ilv_read_span, ilv_dtl_span, "
                               "iglp_opt, mfma_swap_ab and streamk");
            }
            if(rocke_gemm_tile_k_atoms_per_tile_k(&spec->tile) != 2)
            {
                CK_GEMM_REJECT("sia_sched needs exactly 2 K atoms per tile");
            }
            if(px.sia_read_every < 1 || px.sia_rel_gap < 1
               || px.sia_acq_gap < (px.sia_merge_sync ? -sia_mn : 0) || px.sia_dtl_stride < 1)
            {
                CK_GEMM_REJECT("sia_read_every / sia_rel_gap / sia_dtl_stride must be >= 1 and "
                               "sia_acq_gap >= 0 (>= -mfmas_n with sia_merge_sync)");
            }
            if((px.sia_use_order || px.sia_merge_sync)
               && (px.sia_split_rel || px.sia_split_acq || px.sia_tensile))
            {
                CK_GEMM_REJECT("sia_use_order / sia_merge_sync need one release and one acquire "
                               "(no sia_split_rel / sia_split_acq / sia_tensile)");
            }
            std::string w = rocke::gemm_dispatch::detail::rules_sia_table_error(*full);
            if(!w.empty())
            {
                CK_GEMM_REJECT("sia_sched: %s", w.c_str());
            }
        }
        else if(px.sia_b_first || px.sia_plr || px.sia_single_lgkm || px.sia_split_rel
                || px.sia_split_acq || px.sia_dtl_spread || px.sia_read_every != 2
                || px.sia_rel_gap != 4 || px.sia_acq_gap != 3 || px.sia_dtl_stride != 3
                || px.sia_tensile || px.sia_use_order || px.sia_merge_sync)
        {
            CK_GEMM_REJECT("sia_* sub-levers require sia_sched");
        }
        if(px.fr0_loop_order && (px_asm || !(tr->dtl_frag_prefetch && tr->mfma_interleave)))
        {
            CK_GEMM_REJECT("fr0_loop_order requires dtl_frag_prefetch + mfma_interleave and no "
                           "asm_loop (asm_loop orders the first fragments itself)");
        }
        if(!(px.asm_loop.empty() || px.asm_loop == "tensile" || px.asm_loop == "custom"
             || px.asm_loop == "hbr" || px.asm_loop == "table"))
        {
            char rep[256];
            rocke_py_str_repr(px.asm_loop.c_str(), rep, sizeof rep);
            CK_GEMM_REJECT("asm_loop must be one of ('', 'tensile', 'custom', 'hbr', 'table') "
                           "(got %s)",
                           rep);
        }
        if(!px_asm
           && (!px.asm_loop_table.empty() || px.asm_loop_prio || px.asm_loop_skew
               || px.asm_loop_rawrd))
        {
            CK_GEMM_REJECT("asm_loop_table / asm_loop_prio / asm_loop_skew require asm_loop");
        }
        if(px_asm)
        {
            if(!px.asm_loop_table.empty() && px.asm_loop != "table")
            {
                CK_GEMM_REJECT("asm_loop_table requires asm_loop='table'");
            }
            if(!(tr->hb_sched && tr->lds_row_interleave && tr->dtl_stages == 2))
            {
                CK_GEMM_REJECT("asm_loop requires hb_sched, lds_row_interleave and dtl_stages 2");
            }
            if(tr->hb_rel_slot != -1 || tr->hb_acq_slot != -1 || tr->hb_read_every != 1
               || tr->hb_dtl_every != 0 || tr->hb_acq_b_slot != -1 || tr->hb_split_rel
               || tr->hb_rel_gap != 4)
            {
                CK_GEMM_REJECT("asm_loop places every event itself (no hb_* slot knob)");
            }
            if(!(t->tile_m == 256 && t->tile_n == 256 && t->tile_k == 64)
               || !(t->warp_m == 2 && t->warp_n == 2 && t->warp_k == 1)
               || !(t->warp_tile_m == 16 && t->warp_tile_n == 16 && t->warp_tile_k == 32))
            {
                CK_GEMM_REJECT("asm_loop tables are written for the 256x256x64 tile, 2x2x1 waves "
                               "and 16x16x32 atoms (8 x 8 atoms, 2 K atoms, 8 + 8 DTL per tile)");
            }
            if(tr->streamk || tr->interwave_setprio)
            {
                CK_GEMM_REJECT("asm_loop excludes streamk and interwave_setprio");
            }
            if(!(0 <= px.asm_loop_prio && px.asm_loop_prio <= 3))
            {
                CK_GEMM_REJECT("asm_loop_prio must be 0..3 (got %lld)",
                               (long long)px.asm_loop_prio);
            }
            std::string w = rocke::gemm_dispatch::detail::rules_asm_table_error(px);
            if(!w.empty())
            {
                CK_GEMM_REJECT("asm_loop table: %s", w.c_str());
            }
            if(!(px.asm_loop_skew == 0 || px.asm_loop_skew == 1 || px.asm_loop_skew == 2))
            {
                CK_GEMM_REJECT("asm_loop_skew must be 0, 1 or 2 (got %lld)",
                               (long long)px.asm_loop_skew);
            }
            if(px.asm_loop_skew)
            {
                w = rocke::gemm_dispatch::detail::rules_asm_skew_error(px);
                if(!w.empty())
                {
                    CK_GEMM_REJECT("asm_loop_skew: %s", w.c_str());
                }
            }
        }
        if(px.pp_wait_late && !px.pingpong)
        {
            CK_GEMM_REJECT("pp_wait_late requires pingpong");
        }
        if(px.pp_spread_lo
           && !(px.pingpong == 6 && 0 < px.pp_spread_lo
                && px.pp_spread_lo < (int64_t)rocke_gemm_tile_mfmas_per_warp_m(&spec->tile)
                                         * rocke_gemm_tile_mfmas_per_warp_n(&spec->tile)
                                         * rocke_gemm_tile_k_atoms_per_tile_k(&spec->tile)))
        {
            CK_GEMM_REJECT("pp_spread_lo requires pingpong 6 and 0 < k < the MFMAs of one K tile "
                           "(got %lld)",
                           (long long)px.pp_spread_lo);
        }
        if(px.pp_mix_reads && (px.pp_mix_reads < 0 || px.pingpong < 4))
        {
            CK_GEMM_REJECT("pp_mix_reads must be >= 0 and requires pingpong 4 / 5 / 6");
        }
        if(px.pingpong)
        {
            int nw = t->warp_m * t->warp_n * t->warp_k;
            if(!(px.pingpong >= 1 && px.pingpong <= 7))
            {
                CK_GEMM_REJECT("pingpong must be 0..7 (got %lld)", (long long)px.pingpong);
            }
            if(px.pingpong == 7 && (tr->dtl_hoist || tr->dtl_tight_rsrc))
            {
                CK_GEMM_REJECT(
                    "pingpong 7 builds its own DMA resources (no dtl_hoist / dtl_tight_rsrc)");
            }
            if(px.pingpong == 6 || px.pingpong == 7)
            {
                int eb = (strcmp(spec->data.dtype_a, "fp16") == 0
                          || strcmp(spec->data.dtype_a, "bf16") == 0)
                             ? 2
                             : 4;
                int l6 = (2 * t->tile_m + 3 * t->tile_n) * t->tile_k * eb;
                if(l6 > 163840)
                {
                    CK_GEMM_REJECT("pingpong 6 / 7 need 2 A + 3 B stages = %d B of LDS > 163840",
                                   l6);
                }
            }
            if(px.pingpong >= 4 && tr->dtl_stages != 2)
            {
                CK_GEMM_REJECT("pingpong 4 / 5 / 6 requires dtl_stages == 2");
            }
            if(px.pingpong < 4 && tr->dtl_stages < 3)
            {
                CK_GEMM_REJECT("pingpong 1..3 requires dtl_stages >= 3");
            }
            if(px.pingpong >= 4 && px.pp_wait_late)
            {
                CK_GEMM_REJECT("pingpong 4 / 5 place their own waits (exclude pp_wait_late)");
            }
            if(px.pingpong >= 4
               && (strcmp(tr->epilogue, "default") != 0 || tr->split_k > 1 || spec->batched))
            {
                CK_GEMM_REJECT("pingpong 4 emits one K loop + epilogue per wave group: it needs "
                               "the default epilogue (a cshuffle C tile per copy would not fit the "
                               "LDS), split_k == 1 and a non-batched body");
            }
            if(t->warp_k != 1 || nw < 2 || nw % 2)
            {
                CK_GEMM_REJECT("pingpong requires warp_k == 1 and an even wave count");
            }
            if(tr->dtl_frag_prefetch || tr->dtl_stream_barrier || tr->dtl_issue_spread
               || tr->mfma_interleave || tr->iglp_opt_set
               || (tr->persistent_ctas && px.pingpong < 4) || tr->streamk)
            {
                CK_GEMM_REJECT("pingpong is its own staged order: it excludes dtl_frag_prefetch, "
                               "dtl_stream_barrier, dtl_issue_spread, mfma_interleave, iglp_opt "
                               "and streamk (persistent_ctas: pingpong 4 / 5 only)");
            }
        }
        /* the K-tile schedule families are separate bodies; at most one of
         * them per kernel */
        {
            const char* fam_names[6] = {"ilv_early_release",
                                        "ilv_early_free",
                                        "ilv_split_wait",
                                        "hb_sched",
                                        "sia_sched",
                                        "pingpong"};
            bool fam_on[6] = {tr->ilv_early_release != 0,
                              px.ilv_early_free != 0,
                              px.ilv_split_wait != 0,
                              tr->hb_sched,
                              px.sia_sched,
                              px.pingpong != 0};
            char fams[160] = "";
            int n_fam = 0;
            for(int i = 0; i < 6; ++i)
            {
                if(!fam_on[i])
                    continue;
                size_t used = strlen(fams);
                snprintf(fams + used, sizeof fams - used, "%s%s", n_fam ? ", " : "", fam_names[i]);
                ++n_fam;
            }
            if(n_fam > 1)
            {
                CK_GEMM_REJECT("at most one K-tile schedule family per kernel (got %s)", fams);
            }
        }
        if(tr->hb_sched && (tr->ilv_read_span || tr->ilv_dtl_span))
        {
            CK_GEMM_REJECT(
                "hb_sched places its own reads / DTL issues (no ilv_read_span / ilv_dtl_span)");
        }
        if(px.pingpong && tr->lds_row_interleave)
        {
            CK_GEMM_REJECT("pingpong builds its own DTL lane layout (no lds_row_interleave)");
        }
        if(tr->acc_agpr_pin && !tr->acc_agpr)
        {
            CK_GEMM_REJECT("acc_agpr_pin requires acc_agpr");
        }
        if(tr->mfma_interleave && !tr->dtl_frag_prefetch)
        {
            CK_GEMM_REJECT("mfma_interleave requires dtl_frag_prefetch (dtl_stages >= 2)");
        }
        {
            /* MFMAs per K atom (the geometry rules above make the divisions exact) */
            int64_t ilv_n = (int64_t)rocke_gemm_tile_mfmas_per_warp_m(&spec->tile)
                            * rocke_gemm_tile_mfmas_per_warp_n(&spec->tile);
            if(px.ilv_split_wait)
            {
                if(!tr->mfma_interleave || px.ilv_early_free)
                {
                    CK_GEMM_REJECT(
                        "ilv_split_wait requires mfma_interleave without ilv_early_free");
                }
                if(!(tr->ilv_barrier_after < px.ilv_split_wait && px.ilv_split_wait < ilv_n))
                {
                    CK_GEMM_REJECT("ilv_split_wait must be in (ilv_barrier_after, MFMAs per K atom "
                                   "= %lld) (got %lld)",
                                   (long long)ilv_n,
                                   (long long)px.ilv_split_wait);
                }
            }
            if(px.ilv_ef_spread && !px.ilv_early_free)
            {
                CK_GEMM_REJECT("ilv_ef_spread requires ilv_early_free");
            }
            if(px.ilv_early_free)
            {
                if(!tr->mfma_interleave || rocke_gemm_tile_k_atoms_per_tile_k(&spec->tile) < 2)
                {
                    CK_GEMM_REJECT(
                        "ilv_early_free requires mfma_interleave and >= 2 K atoms per tile");
                }
                if(!(4 <= px.ilv_early_free && px.ilv_early_free < ilv_n))
                {
                    CK_GEMM_REJECT("ilv_early_free must be in [4, MFMAs per K atom = %lld) (got "
                                   "%lld)",
                                   (long long)ilv_n,
                                   (long long)px.ilv_early_free);
                }
            }
        }
        if(tr->mfma_interleave && tr->dtl_issue_spread)
        {
            CK_GEMM_REJECT("mfma_interleave already spreads the DTL issues; it excludes "
                           "dtl_issue_spread");
        }
        if(tr->acc_agpr && (spec->wave_size != 64 || rocke_gemm_acc_agpr_regs(spec) > 256))
        {
            CK_GEMM_REJECT("acc_agpr needs wave64 and <= 256 accumulator registers per lane "
                           "(got %d)",
                           rocke_gemm_acc_agpr_regs(spec));
        }
        if(tr->mfma_swap_ab)
        {
            if(strcmp(family, "mma") != 0)
            {
                CK_GEMM_REJECT("mfma_swap_ab is MFMA-only (got family '%s' on %s)", family, arch);
            }
            if(strcmp(tr->epilogue, "default") != 0 || tr->pad_n || tr->split_k > 1)
            {
                CK_GEMM_REJECT("mfma_swap_ab requires the default (direct) epilogue without "
                               "pad_n or split-K");
            }
            if(t->warp_tile_m != t->warp_tile_n)
            {
                CK_GEMM_REJECT("mfma_swap_ab requires warp_tile_m == warp_tile_n");
            }
        }
        if(px.sab_vec16)
        {
            /* _sab_vec16_error */
            bool a_mn = false, b_mn = false;
            if(!tr->mfma_swap_ab)
            {
                CK_GEMM_REJECT("sab_vec16 requires mfma_swap_ab");
            }
            if(strcmp(arch, "gfx950") != 0)
            {
                CK_GEMM_REJECT("sab_vec16 needs v_permlane32_swap (gfx950)");
            }
            if(spec->wave_size != 64)
            {
                CK_GEMM_REJECT("sab_vec16 needs wave64");
            }
            if(!(t->warp_tile_m == 16 && t->warp_tile_n == 16))
            {
                CK_GEMM_REJECT("sab_vec16 is built for 16x16 atoms");
            }
            if(rocke_gemm_tile_mfmas_per_warp_m(&spec->tile) % 2)
            {
                CK_GEMM_REJECT("sab_vec16 pairs M atoms: mfmas_per_warp_m must be even");
            }
            if(strcmp(spec->data.dtype_c, "fp16") != 0 && strcmp(spec->data.dtype_c, "bf16") != 0)
            {
                CK_GEMM_REJECT("sab_vec16 stores 16-bit C");
            }
            if(spec->batched)
            {
                CK_GEMM_REJECT("sab_vec16 is built for the non-batched body");
            }
            rocke_gemm_mn_layout_letters(spec->data.layout, &a_mn, &b_mn);
            if(!(b_mn && rocke::gemm_dispatch::detail::uses_mn_dtl(*full)))
            {
                CK_GEMM_REJECT("sab_vec16 permutes the transpose reads of an N-contiguous B on the "
                               "DTL ring (layout RRR / CRR)");
            }
        }
        if(px.sab_store_nt && !px.sab_vec16)
        {
            CK_GEMM_REJECT("sab_store_nt requires sab_vec16");
        }
    }

    /* LDS write-granularity rules (lever-combination sweep): every DTL pass must be
     * full, and the lds_swizzle XOR group (2^L halves) must be at least as wide as
     * the LDS write chunk (DTL chunk, or the VGPR path's load_vec). */
    if(strcmp(family, "mma") == 0)
    {
        int dtl_max = rocke_archtarget_async_lds_max_dwords(target);
        /* the DTL chunk in elements (at least 1: an fp64 element spans
         * several 1-dword gfx942 chunks) */
        int dtl_chunk_bytes = (dtl_max > 4 ? 4 : dtl_max) * 4;
        int dtl_h = dtl_chunk_bytes / rocke_gemm_elem_bytes(spec);
        if(dtl_h < 1)
        {
            dtl_h = 1;
        }
        if(spec->trait.direct_to_lds)
        {
            const char* nm[2] = {"A", "B"};
            int rows[2] = {t->tile_m, t->tile_n};
            int i;
            for(i = 0; i < 2; ++i)
            {
                int chunks = (rows[i] * t->tile_k * rocke_gemm_elem_bytes(spec)) / dtl_chunk_bytes;
                if((chunks % spec->block_size) != 0)
                {
                    CK_GEMM_REJECT("direct_to_lds: the %s tile has %d %d-half chunks, not a "
                                   "multiple of block_size %d (a partial DMA pass writes past "
                                   "the LDS tile)",
                                   nm[i],
                                   chunks,
                                   dtl_h,
                                   spec->block_size);
                }
            }
        }
        if(spec->trait.lds_swizzle)
        {
            const rocke_mmaop_t* op = ck_gemm_resolve_mma_op(spec, target);
            int swz_l = 0;
            rocke_gemm_spec_swizzle_params(spec,
                                           op != NULL ? op->srcs[0].frag_len : 0,
                                           op != NULL ? op->srcs[1].frag_len : 0,
                                           NULL,
                                           NULL,
                                           &swz_l);
            int chunk;
            if(spec->trait.direct_to_lds)
            {
                chunk = dtl_h;
            }
            else
            {
                chunk = rocke_gemm_choose_load_vec(spec);
                if(chunk <= 0)
                {
                    CK_GEMM_REJECT("no usable load_vec for tile_m=%d tile_n=%d tile_k=%d "
                                   "block_size=%d elem_bytes=2",
                                   t->tile_m,
                                   t->tile_n,
                                   t->tile_k,
                                   spec->block_size);
                }
            }
            if(spec->trait.vgpr_prefetch && !spec->trait.direct_to_lds && swz_l >= 1
               && chunk % (1 << swz_l) == 0)
            {
                /* vgpr_prefetch splits each loaded vector into XOR-group-sized
                 * LDS writes (one ds_write per group): a narrower group is fine */
                chunk = 1 << swz_l;
            }
            if(swz_l < 0 || ((1 << swz_l) % chunk) != 0)
            {
                CK_GEMM_REJECT("lds_swizzle: XOR group of %d halves is narrower than the %d-half "
                               "LDS write chunk (atom (%d, %d, %d)); the swizzle would split a "
                               "chunk",
                               1 << (swz_l > 0 ? swz_l : 0),
                               chunk,
                               atom_m,
                               atom_n,
                               atom_k);
            }
        }
    }

    /* LDS budget: universal_lds_bytes(...). AB rows padded by lds_k_pad (non-DTL),
     * doubled when ping-ponged; the cshuffle C tile aliases A/B (max) unless
     * cshuffle_no_alias (sum). */
    ck_gemm_ab_lds_plan(spec, target, &ab_single, NULL, &ab_dbl);
    {
        int ring = rocke_gemm_tdm_ring_depth(&spec->trait);
        ab_bytes = ab_single * (ring ? ring : (ab_dbl ? 2 : 1));
        /* alias-scoped DTL ring: one A + one B allocation per stage */
        if(spec->trait.direct_to_lds && spec->trait.dtl_prefetch && spec->trait.dtl_stages >= 2)
        {
            ab_bytes = ab_single * spec->trait.dtl_stages;
        }
    }
    c_bytes = (strcmp(spec->trait.epilogue, "cshuffle") == 0)
                  ? (t->tile_m * t->tile_n * rocke_gemm_dtype_bytes(spec->data.dtype_c))
                  : 0;
    /* The cshuffle C staging tile is aliased onto the A/B pool, so peak usage is
     * max(AB, C) rather than AB + C: the smem-pool packer sorts allocations by
     * live-interval start, so A lands at offset 0 and the C tile -- live only
     * after the last A/B read -- reuses it. Charging the sum over-counted by a
     * whole C tile and rejected specs the emitter builds and runs fine.
     * Counted as max only where the arch data sets gemm.cshuffle_lds_aliased,
     * which it does once the aliased GEMM has run on that arch; the other
     * targets keep the sum.
     * cshuffle_no_alias (C marked exclusive) and persistent (the grid-stride
     * tile loop makes A/B and C interfere) really are additive. */
    lds_aliased = c_bytes != 0 && rocke_ati_gemm_caps(target)->cshuffle_lds_aliased
                  && !spec->trait.cshuffle_no_alias && !spec->trait.persistent;
#define CK_GEMM_LDS_POOL(ab, c) (lds_aliased ? ((ab) > (c) ? (ab) : (c)) : (ab) + (c))
    bytes_lds = CK_GEMM_LDS_POOL(ab_bytes, c_bytes);
    if(!px.sched_strategy.empty())
    {
        char why[512];
        if(rocke_scheduler_strategy_reason(px.sched_strategy.c_str(), why, sizeof why))
        {
            CK_GEMM_REJECT("%s", why);
        }
    }
    if(px.kc_row_guard && spec->trait.direct_to_lds)
    {
        CK_GEMM_REJECT("kc_row_guard is a VGPR-staged loader lever (no direct_to_lds)");
    }
    if(full != NULL)
    {
        /* mn_layout_error(spec, arch) over the full spec (the VGPR-staged MN
         * loader included) */
        std::string mn_err
            = rocke::gemm_dispatch::detail::rules_mn_layout_error(*full, arch, a_sub_perm);
        if(!mn_err.empty())
        {
            CK_GEMM_REJECT("%s", mn_err.c_str());
        }
    }
    else
    {
        /* mn_layout_error(spec, arch) */
        char mn_reason[512] = {0};
        if(rocke_gemm_mn_layout_error(spec, arch, mn_reason, sizeof mn_reason))
        {
            CK_GEMM_REJECT("%s", mn_reason);
        }
    }
    if(!layout_rcr)
    {
        /* the 1 KiB-block pad of the MN-contiguous operand stages */
        ab_bytes
            += full != NULL
                   ? (int)rocke::gemm_dispatch::detail::rules_mn_lds_extra_bytes(*full, a_sub_perm)
                   : rocke_gemm_mn_lds_extra_bytes(spec);
        bytes_lds = CK_GEMM_LDS_POOL(ab_bytes, c_bytes);
    }
    if(spec->trait.lds_row_interleave)
    {
        /* rilv_pad bytes of padding per 8 LDS rows, per operand and stage (an
         * MN-contiguous operand's stages are gemm_mn_operand blocks, counted
         * above) */
        int rpad = spec->trait.rilv_pad;
        bool a_mn = false, b_mn = false;
        rocke_gemm_mn_layout_letters(spec->data.layout, &a_mn, &b_mn);
        ab_bytes += (((a_mn ? 0 : t->tile_m) + (b_mn ? 0 : t->tile_n)) / 8) * rpad
                    * spec->trait.dtl_stages;
        bytes_lds = CK_GEMM_LDS_POOL(ab_bytes, c_bytes);
    }
#undef CK_GEMM_LDS_POOL
    if(!rocke_archtarget_fits_lds(target, (long)bytes_lds))
    {
        CK_GEMM_REJECT("LDS budget %d > %d cap (AB=%d, C=%d) on %s",
                       bytes_lds,
                       target->lds_capacity_bytes,
                       ab_bytes,
                       c_bytes,
                       arch);
    }

    /* Stream-K co-residency (streamk_resident_ctas): an owner spins on
     * higher-index workgroups of the pool, so all P must be resident at once.
     * per_cu = min(LDS cap / bytes, max(1, 4 * wpe / waves)): one wave per SIMD
     * at the 512-register worst case, or waves_per_eu waves when the hint is set
     * (STREAMK_RESIDENCY_WPE: the backend meets the hint's register budget). */
    if(spec->trait.streamk)
    {
        int sk_waves = t->warp_m * t->warp_n * t->warp_k;
        int sk_per_lds = target->lds_capacity_bytes / (bytes_lds > 1 ? bytes_lds : 1);
        int sk_wpe = 1;
        if(spec->trait.waves_per_eu_set && spec->trait.waves_per_eu > sk_wpe)
        {
            sk_wpe = spec->trait.waves_per_eu;
        }
        int sk_per_reg = (4 * sk_wpe) / (sk_waves > 1 ? sk_waves : 1);
        int sk_per_cu;
        int sk_cus
            = ext != NULL && ext->num_cus > 0 ? (int)ext->num_cus : ck_gemm_arch_num_cus(arch);
        if(sk_per_reg < 1)
        {
            sk_per_reg = 1;
        }
        sk_per_cu = sk_per_lds < sk_per_reg ? sk_per_lds : sk_per_reg;
        if(spec->trait.persistent_ctas > sk_cus * sk_per_cu)
        {
            CK_GEMM_REJECT("streamk needs all persistent_ctas = %d workgroups co-resident, but "
                           "at most %d fit on %s (%d CUs x %d per CU: LDS %d of %d B, %d waves "
                           "at the 512-register worst case)",
                           spec->trait.persistent_ctas,
                           sk_cus * sk_per_cu,
                           arch,
                           sk_cus,
                           sk_per_cu,
                           bytes_lds,
                           target->lds_capacity_bytes,
                           sk_waves);
        }
    }

    /* Per-WG thread cap. */
    if(spec->block_size > rocke_archtarget_max_threads_per_block(target))
    {
        CK_GEMM_REJECT("block_size %d > %d (hardware cap) on %s",
                       spec->block_size,
                       rocke_archtarget_max_threads_per_block(target),
                       arch);
    }

    /* Global -> LDS vectorised load divisibility: >= 1 element/thread/phase. */
    threads = spec->block_size;
    a_total = t->tile_m * t->tile_k;
    b_total = t->tile_n * t->tile_k;
    if(a_total < threads || b_total < threads)
    {
        CK_GEMM_REJECT("block too small for one element/thread/phase");
    }

    /* Split-K (over the production body): only static invariants are checked
     * here -- split_k >= 1, and the atomic-add epilogue is MFMA (CDNA) only.
     * The K % split_k and ks % tile_k divisibility are the caller's
     * responsibility (K is a runtime arg in the universal body). */
    {
        int sk = spec->trait.split_k;
        if(sk < 1)
        {
            CK_GEMM_REJECT("split_k must be >= 1 (got %d)", sk);
        }
        if(sk > 1 && strcmp(family, "mma") != 0)
        {
            CK_GEMM_REJECT("split_k > 1 is CDNA-only (got family '%s' on %s)", family, arch);
        }
        /* coverage / correctness levers: split-K slices of whole tiles and the
         * in-launch reduction (Python SPLIT_K_ALIGNED_DTL / SPLIT_K_SERIAL_DTL are
         * on, SPLIT_K_SERIAL_FENCED_VALID off) */
        const rocke_gemm_trait_spec_t* tr = &spec->trait;
        /* the builder raises on this combination (it would be admitted, then
         * fail to build) */
        if(tr->dtl_prefetch && !tr->direct_to_lds)
        {
            CK_GEMM_REJECT("dtl_prefetch requires direct_to_lds");
        }
        if(px.pad_row_clamp && (!(tr->pad_m || tr->pad_n) || tr->direct_to_lds || tr->preshuffle_b))
        {
            CK_GEMM_REJECT("pad_row_clamp requires pad_m or pad_n on the global-load body (no "
                           "direct_to_lds / preshuffle_b)");
        }
        if(px.pad_k_fast && (!tr->pad_k || tr->direct_to_lds))
        {
            CK_GEMM_REJECT("pad_k_fast requires pad_k on the global-load body");
        }
        bool ska_ring = tr->direct_to_lds && !tr->pad_k && !px.dtl_k_tail && !px.pingpong && !px_asm
                        && !tr->persistent_ctas;
        if(tr->split_k_aligned
           && (sk < 2 || !((tr->pad_k && !tr->direct_to_lds) || ska_ring) || tr->streamk
               || tr->preshuffle_b))
        {
            CK_GEMM_REJECT("split_k_aligned requires split_k > 1 and pad_k on the global-load "
                           "body, or a direct_to_lds ring without pad_k / dtl_k_tail / ping-pong "
                           "/ asm loop / persistent CTAs (no streamk / preshuffle_b)");
        }
        if(!(tr->split_k_serial >= 0 && tr->split_k_serial <= 3))
        {
            CK_GEMM_REJECT("split_k_serial must be 0, 1, 2 or 3 (got %d)", tr->split_k_serial);
        }
        bool sks_ring = tr->direct_to_lds && !px.pingpong && !px_asm;
        if(tr->split_k_serial == 1)
        {
            CK_GEMM_REJECT("split_k_serial 1 (fenced partials) returned wrong results: use 2");
        }
        if(tr->split_k_serial
           && (sk < 2 || !(tr->vgpr_prefetch || sks_ring) || strcmp(tr->epilogue, "default") != 0
               || tr->streamk || tr->persistent_ctas || spec->batched || t->warp_k != 1))
        {
            CK_GEMM_REJECT("split_k_serial requires split_k > 1 on the vgpr_prefetch body or a "
                           "direct_to_lds ring without ping-pong / asm loop, with the default "
                           "epilogue (no streamk / persistent_ctas / batched; warp_k 1)");
        }
        if(!(px.dtl_k_tail >= 0 && px.dtl_k_tail <= 2))
        {
            CK_GEMM_REJECT("dtl_k_tail must be 0, 1 or 2 (got %lld)", (long long)px.dtl_k_tail);
        }
        if(px.dtl_k_tail == 2 && px.pingpong)
        {
            CK_GEMM_REJECT("dtl_k_tail 2 (peeled tail tile) has no ping-pong form");
        }
        if(px.dtl_k_tail
           && (!tr->direct_to_lds || tr->dtl_stages < 2 || px.pingpong == 7 || px_asm || tr->streamk
               || sk > 1 || px.dtl_clamp_k || spec->batched || px.k_stagger || px.k_stagger_rc
               || px.stagger_u))
        {
            CK_GEMM_REJECT("dtl_k_tail requires direct_to_lds with dtl_stages >= 2 (no pingpong "
                           "7 / asm_loop / streamk / split_k / dtl_clamp_k / batched / K stagger)");
        }
    }

    if(reason != NULL && reason_cap > 0)
    {
        snprintf(reason, reason_cap, "ok");
    }
    return true;

#undef CK_GEMM_REJECT
}

bool rocke_gemm_universal_is_valid_spec(const rocke_gemm_universal_spec_t* spec,
                                        const char* arch,
                                        char* reason,
                                        size_t reason_cap)
{
    return rocke_gemm_universal_rules(spec, arch, NULL, reason, reason_cap);
}

/* ck_gemm_mfma_atom_widths is a pure parity surface mirroring the Python
 * module's file-scope _mfma_atom_widths; it is kept defined for source parity and
 * marked [[maybe_unused]]. ck_gemm_resolve_mma_op is used by the lds_swizzle
 * write-granularity rule of the validity gate above. */
