// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * instance_conv_implicit_gemm_conv_spec_descriptors.c -- C99 port of the SPEC
 * value-type + epilogue helpers + arch-aware validity gate + the user-visible
 * coordinate-transform-DAG descriptor builders of
 * rocke/instances/common/conv_implicit_gemm.py (lines 142-629).
 *
 * SCOPE (this TU): the IR-free / transform-DAG surface. NO kernel-body IR.
 *
 *   Python (conv_implicit_gemm.py)             C99 (this file)
 *   ----------------------------------------   ----------------------------------
 *   ConvAccumulatorEpilogue (142-181)          rocke_conv_acc_epilogue_default /
 *     .is_identity() / .tag()                    _is_identity / _tag
 *   ImplicitGemmConvSpec (183-376)             rocke_implicit_gemm_conv_spec_default
 *     .block_size / .k_atoms_per_tile_k          + the @property accessors
 *     .mfmas_per_warp_m / _n
 *     .kernel_name() / .validate()               _kernel_name / _validate
 *   is_valid_spec(spec, arch) (383-466)        rocke_implicit_gemm_conv_is_valid_spec
 *   _conv_mma_family(arch) (469-472)           rocke_conv_mma_family
 *   _resolve_conv_op(spec, arch) (475-501)     rocke_conv_resolve_op
 *   make_a_descriptor (509-576)                rocke_conv_make_a_descriptor
 *   make_b_descriptor (579-613)                rocke_conv_make_b_descriptor
 *   make_d_descriptor (616-629)                rocke_conv_make_d_descriptor
 *
 * The descriptor builders emit the byte-identical builder-call sequence the
 * Python TensorDescriptor.naive(...).transform(...) chain produces. The pure
 * value/string helpers reproduce the Python return values bit-for-bit (the
 * reason / kernel-name strings never enter the IR but a sweep driver sees the
 * same accept/reject + identifier).
 *
 * effective_lds_layout() IS ported here (LdsLayout peer): the three accessors
 * rocke_conv_lds_layout_validate / _validate_for_async /
 * rocke_implicit_gemm_conv_spec_effective_lds_layout reproduce
 * rocke/helpers/layouts.py + ImplicitGemmConvSpec.effective_lds_layout, and
 * spec.validate() drives them in Python order (so async + lds_k_pad!=0 rejects
 * with the validate_for_async message). The lds_layout override branch is the
 * only piece still a peer port (no C constructor for the opaque field).
 */

#include "rocke/instance_conv_fwd_split_k_reduce.h"
#include "rocke/instance_conv_implicit_gemm.h"
#include "rocke/instance_conv_implicit_gemm_internal.h"

#include <stdio.h>
#include <string.h>

#include "rocke/arena.h"
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_*, has_shape, op_for_shape */
#include "rocke/helper_rocke.helpers.atoms.h" /* rocke_mfma_atom */
#include "rocke/helper_rocke.helpers.epilogues.h" /* ROCKE_CSHUFFLE_M_MAJOR_LDS_PAD */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, rocke_choose_load_vec */
#include "rocke/helper_rocke.helpers.transforms.h" /* descriptor DAG + transforms */
#include "rocke/ir_internal.h" /* rocke_i_set_err */

/* Reproduce str(KeyError(_build_target message)) for an unknown gfx target:
 *
 *   Python _build_target: raise KeyError(
 *     f"unknown gfx target {gfx!r}; known: {sorted(specs)}. "
 *     f"Add a row to {_DATA_FILE.name}.")
 *   is_valid_spec: except KeyError as e: return False, str(e)
 *
 * str(KeyError(msg)) == repr(msg); the single quotes in the message make Python
 * wrap it in DOUBLE quotes. sorted(specs) renders as ['gfx...', 'gfx...'].
 * rocke_known_arches() == tuple(sorted(_load_specs())). Mirrors fmha_arch.cpp. */
static void rocke_cspec__set_unknown_arch_reason(char* out, size_t out_cap, const char* gfx)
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
 *  ConvAccumulatorEpilogue   (Python lines 142-181)
 * ===================================================================== */

rocke_conv_acc_epilogue_t rocke_conv_acc_epilogue_default(void)
{
    rocke_conv_acc_epilogue_t e;
    memset(&e, 0, sizeof(e));
    /* @dataclass defaults:
     *   bias=0.0, scale=1.0, relu=False, clamp_min=None, clamp_max=None */
    e.bias = 0.0;
    e.scale = 1.0;
    e.relu = false;
    e.has_clamp_min = false;
    e.clamp_min = 0.0;
    e.has_clamp_max = false;
    e.clamp_max = 0.0;
    return e;
}

bool rocke_conv_acc_epilogue_is_identity(const rocke_conv_acc_epilogue_t* epi)
{
    if(epi == NULL)
    {
        return true;
    }
    /* return (bias == 0.0 and scale == 1.0 and not relu
     *         and clamp_min is None and clamp_max is None) */
    return (epi->bias == 0.0 && epi->scale == 1.0 && !epi->relu && !epi->has_clamp_min
            && !epi->has_clamp_max);
}

/* Format a double using Python's "%g" repr (the f"{x:g}" used by tag()).
 * The C "%g" conversion matches Python's general format for these values. */
static void rocke_conv_g(char* out, size_t cap, double v)
{
    snprintf(out, cap, "%g", v);
}

rocke_status_t
    rocke_conv_acc_epilogue_tag(const rocke_conv_acc_epilogue_t* epi, char* out, size_t out_cap)
{
    /* pieces: List[str] = []
     * if bias != 0.0: pieces.append(f"bias{bias:g}")
     * if scale != 1.0: pieces.append(f"scale{scale:g}")
     * if relu: pieces.append("relu")
     * if clamp_min is not None or clamp_max is not None:
     *     lo = "-inf" if clamp_min is None else f"{clamp_min:g}"
     *     hi = "inf"  if clamp_max is None else f"{clamp_max:g}"
     *     pieces.append(f"clamp{lo}to{hi}")
     * return "epi_" + "_".join(pieces)  (or "" when identity) */
    char body[256];
    char piece[112]; /* fits "clamp" + 2x 48-byte float reprs + "to" + NUL */
    char numbuf[48];
    size_t blen = 0;
    int wrote_any = 0;

    if(epi == NULL || out == NULL || out_cap == 0)
    {
        return ROCKE_ERR_VALUE;
    }

    if(rocke_conv_acc_epilogue_is_identity(epi))
    {
        if(out_cap < 1)
        {
            return ROCKE_ERR_VALUE;
        }
        out[0] = '\0';
        return ROCKE_OK;
    }

    body[0] = '\0';

#define ROCKE_TAG_APPEND(s)               \
    do                                    \
    {                                     \
        size_t _l = strlen(s);            \
        if(wrote_any)                     \
        {                                 \
            if(blen + 1 >= sizeof(body))  \
                return ROCKE_ERR_VALUE;   \
            body[blen++] = '_';           \
            body[blen] = '\0';            \
        }                                 \
        if(blen + _l >= sizeof(body))     \
            return ROCKE_ERR_VALUE;       \
        memcpy(body + blen, (s), _l + 1); \
        blen += _l;                       \
        wrote_any = 1;                    \
    } while(0)

    if(epi->bias != 0.0)
    {
        rocke_conv_g(numbuf, sizeof(numbuf), epi->bias);
        snprintf(piece, sizeof(piece), "bias%s", numbuf);
        ROCKE_TAG_APPEND(piece);
    }
    if(epi->scale != 1.0)
    {
        rocke_conv_g(numbuf, sizeof(numbuf), epi->scale);
        snprintf(piece, sizeof(piece), "scale%s", numbuf);
        ROCKE_TAG_APPEND(piece);
    }
    if(epi->relu)
    {
        ROCKE_TAG_APPEND("relu");
    }
    if(epi->has_clamp_min || epi->has_clamp_max)
    {
        char lo[48];
        char hi[48];
        if(!epi->has_clamp_min)
        {
            snprintf(lo, sizeof(lo), "-inf");
        }
        else
        {
            rocke_conv_g(lo, sizeof(lo), epi->clamp_min);
        }
        if(!epi->has_clamp_max)
        {
            snprintf(hi, sizeof(hi), "inf");
        }
        else
        {
            rocke_conv_g(hi, sizeof(hi), epi->clamp_max);
        }
        /* piece must hold "clamp" + lo + "to" + hi + NUL; lo/hi are sized 48 so
         * the worst case is 5+47+2+47+1 = 102 -- guaranteed to fit (no codegen
         * truncation). */
        snprintf(piece, sizeof(piece), "clamp%sto%s", lo, hi);
        ROCKE_TAG_APPEND(piece);
    }

#undef ROCKE_TAG_APPEND

    /* "epi_" + body */
    if(snprintf(out, out_cap, "epi_%s", body) < 0 || strlen("epi_") + blen >= out_cap)
    {
        return ROCKE_ERR_VALUE;
    }
    return ROCKE_OK;
}

/* ===================================================================== *
 *  ImplicitGemmConvSpec   (Python lines 183-376)
 * ===================================================================== */

rocke_implicit_gemm_conv_spec_t rocke_implicit_gemm_conv_spec_default(void)
{
    rocke_implicit_gemm_conv_spec_t s;
    memset(&s, 0, sizeof(s));

    /* problem has no Python default (required) -> zero-init via ConvProblem
     * defaulted optional fields; caller must set the required dims. */
    s.problem = rocke_conv_problem_default(0, 0, 0, 0, 0, 0, 0);

    s.name = "conv_igemm";

    s.tile_m = 64;
    s.tile_n = 64;
    s.tile_k = 64;

    s.warp_m = 2;
    s.warp_n = 2;

    s.warp_tile_m = 32;
    s.warp_tile_n = 32;
    s.warp_tile_k = 16;

    s.wave_size = 64;

    s.pipeline = "mem";
    s.epilogue = "default";
    s.async_dma = false;
    s.unroll_k = false;

    s.has_lds_k_pad = false;
    s.lds_k_pad = 0;
    s.lds_layout = NULL;

    s.chiplet_swizzle = false;
    s.chiplet_wgm = 8;
    s.chiplet_num_xcds = 8;
    s.chiplet_chunk_size = 64;

    s.has_waves_per_eu = false;
    s.waves_per_eu = 0;

    s.k0_k1_split = false;
    s.groups = 1;
    s.group_merge = 1; /* inert: every merged-aware site reduces to the unmerged form */
    s.split_k = 1; /* inert: the plain (unsplit) forward binary */
    s.split_k_cluster = 0;
    s.cshuffle_m_chunks = 1;

    /* #8624 vector-sizes-as-args: default None => auto-select. */
    s.has_vector_size_a = false;
    s.vector_size_a = 0;
    s.has_vector_size_b = false;
    s.vector_size_b = 0;
    s.has_vector_size_c = false;
    s.vector_size_c = 0;

    /* #8624 ConvDataSpec defaults. */
    s.dtype_a = "fp16";
    s.dtype_b = "fp16";
    s.dtype_d = "fp16";
    s.dtype_acc = "fp32";
    s.mma_dtype = NULL;

    s.acc_epilogue = rocke_conv_acc_epilogue_default();
    s.cshuffle_no_alias = false; /* default: alias cshuffle C onto A/B */
    s.prefetch_global_regs = false; /* default: the plain synchronous K loop */
    s.patch = false; /* default: the generic (y, x, c) addressing */
    s.dtl = false; /* default: the register-staged K loops */
    s.out_nchw = 0; /* default: NHWC Y */

    s.num_load_waves = 2; /* wavelet pipeline: default 2 load waves */
    return s;
}

int rocke_implicit_gemm_conv_spec_block_size(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* warp_m * warp_n * wave_size */
    return s->warp_m * s->warp_n * s->wave_size;
}

int rocke_implicit_gemm_conv_spec_launch_block_size(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* wavelet: block_size + num_load_waves * wave_size; else block_size */
    int block_size = rocke_implicit_gemm_conv_spec_block_size(s);
    if(s->pipeline != NULL && strcmp(s->pipeline, "wavelet") == 0)
        return block_size + s->num_load_waves * s->wave_size;
    return block_size;
}

int rocke_implicit_gemm_conv_spec_k_atoms_per_tile_k(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* tile_k // warp_tile_k. Python integer division; guard div-by-zero. */
    if(s->warp_tile_k == 0)
    {
        return -1;
    }
    return s->tile_k / s->warp_tile_k;
}

int rocke_implicit_gemm_conv_spec_mfmas_per_warp_m(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* tile_m // (warp_m * warp_tile_m) */
    int denom = s->warp_m * s->warp_tile_m;
    if(denom == 0)
    {
        return -1;
    }
    return s->tile_m / denom;
}

int rocke_implicit_gemm_conv_spec_mfmas_per_warp_n(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* tile_n // (warp_n * warp_tile_n) */
    int denom = s->warp_n * s->warp_tile_n;
    if(denom == 0)
    {
        return -1;
    }
    return s->tile_n / denom;
}

rocke_status_t rocke_implicit_gemm_conv_spec_kernel_name(const rocke_implicit_gemm_conv_spec_t* s,
                                                         char* out,
                                                         size_t out_cap)
{
    /* return kernel_name_join(
     *     self.name,
     *     p.short(),
     *     f"t{tile_m}x{tile_n}x{tile_k}",
     *     f"w{warp_m}x{warp_n}",
     *     f"a{warp_tile_m}x{warp_tile_n}x{warp_tile_k}",
     *     f"{pipeline}_{epilogue}",
     *     self.acc_epilogue.tag(),
     *     flags={"async": self.async_dma, "noalc": self.cshuffle_no_alias,
     *            "unroll": self.unroll_k,
     *            "pgr": self.prefetch_global_regs,
     *            "patch": self.patch,
     *            "dtl": self.dtl,
     *            f"gm{group_merge}": group_merge > 1,
     *            "splitk": split_k > 1,
     *            f"skc{split_k_cluster}": split_k_cluster > 0,
     *            "tf32": self.data.is_tf32,
     *            f"onchw{out_nchw}": out_nchw > 0}) */
    char short_buf[128];
    char t_buf[48];
    char w_buf[32];
    char a_buf[48];
    char pe_buf[64];
    char tag_buf[256];
    const char* parts[6];
    const char* flag_names[64];
    int flag_on[64];
    rocke_status_t st;

    if(s == NULL || out == NULL)
    {
        return ROCKE_ERR_VALUE;
    }

    st = rocke_conv_problem_short(&s->problem, short_buf, sizeof(short_buf), NULL);
    if(st != ROCKE_OK)
    {
        return st;
    }
    snprintf(t_buf, sizeof(t_buf), "t%dx%dx%d", s->tile_m, s->tile_n, s->tile_k);
    snprintf(w_buf, sizeof(w_buf), "w%dx%d", s->warp_m, s->warp_n);
    snprintf(a_buf, sizeof(a_buf), "a%dx%dx%d", s->warp_tile_m, s->warp_tile_n, s->warp_tile_k);
    snprintf(pe_buf,
             sizeof(pe_buf),
             "%s_%s",
             s->pipeline ? s->pipeline : "",
             s->epilogue ? s->epilogue : "");

    st = rocke_conv_acc_epilogue_tag(&s->acc_epilogue, tag_buf, sizeof(tag_buf));
    if(st != ROCKE_OK)
    {
        return st;
    }

    parts[0] = short_buf;
    parts[1] = t_buf;
    parts[2] = w_buf;
    parts[3] = a_buf;
    parts[4] = pe_buf;
    parts[5] = tag_buf; /* "" when identity -> skipped by kernel_name_join */

    /* The flags in the Python dict's order (kernel_name_join keeps it). The
     * knobs the C port does not carry yet stay off; the flag table lists them
     * anyway so a knob ported later only fills in its value. */
    enum
    {
        NF = 64
    };
    char fbuf[NF][24];
    int nf = 0;
#define ROCKE_FLAG(on_, ...)                               \
    do                                                     \
    {                                                      \
        snprintf(fbuf[nf], sizeof(fbuf[nf]), __VA_ARGS__); \
        flag_names[nf] = fbuf[nf];                         \
        flag_on[nf] = (on_) ? 1 : 0;                       \
        ++nf;                                              \
    } while(0)
    ROCKE_FLAG(s->async_dma, "async");
    ROCKE_FLAG(s->cshuffle_no_alias, "noalc");
    /* unroll_k: a different K-loop body under the same name otherwise. */
    ROCKE_FLAG(s->unroll_k, "unroll");
    /* prefetch_global_regs: a different K-loop body; only tagged when set. */
    ROCKE_FLAG(s->prefetch_global_regs, "pgr");
    /* patch: different A/B addressing; only tagged when set. */
    ROCKE_FLAG(s->patch, "patch");
    /* dtl: the DMA-staged K loop of the patch GEMM; only tagged when set. */
    ROCKE_FLAG(s->dtl, "dtl");
    ROCKE_FLAG(s->uniform_k_decode, "ukd");
    ROCKE_FLAG(s->reg_prefetch > 0, "rpf%d", s->reg_prefetch);
    ROCKE_FLAG(s->xcd_remap > 0, "xcd%d", s->xcd_remap);
    ROCKE_FLAG(s->lds_xor, "lxor");
    /* (pfr: Python-only, off.) */
    ROCKE_FLAG(s->split_tail, "spt");
    ROCKE_FLAG(s->split_addr_k_decode, "sakd");
    /* (adir: Python-only, off.) */
    ROCKE_FLAG(s->uk_tap_fast, "tapf");
    ROCKE_FLAG(s->uk_chunk_group > 0, "cg%d", s->uk_chunk_group);
    ROCKE_FLAG(s->lds_ahead, "lah");
    ROCKE_FLAG(s->defer_mfma > 0, "dfr%d", s->defer_mfma);
    ROCKE_FLAG(s->vmem_interleave > 0, "vmi%d", s->vmem_interleave);
    ROCKE_FLAG(s->lds_kpack_read, "kprd");
    ROCKE_FLAG(s->rpf_lds_barrier, "lbar");
    ROCKE_FLAG(s->rpf_fetch_late, "flate");
    ROCKE_FLAG(s->uk_xhalo > 0, "uxh%d", s->uk_xhalo);
    /* (xdpp: Python-only, off.) */
    ROCKE_FLAG(s->rpf_setprio > 0, "prio%d", s->rpf_setprio);
    ROCKE_FLAG(s->rpf_pingpong > 0, "pp%d", s->rpf_pingpong);
    ROCKE_FLAG(s->pp_pre_mfma > 0, "ppm%d", s->pp_pre_mfma);
    ROCKE_FLAG(s->pp_b_double, "ppbd");
    ROCKE_FLAG(s->lds_xor_rowkey, "lxrk");
    {
        const int mch = s->cshuffle_m_chunks > 1 ? s->cshuffle_m_chunks : 1;
        ROCKE_FLAG(mch > 1, "mch%d", mch);
    }
    ROCKE_FLAG(s->xh_wait_smem, "xws");
    ROCKE_FLAG(s->split_atomic_agent, "saa");
    ROCKE_FLAG(s->split_atomic_pairs, "sapl");
    ROCKE_FLAG(s->split_atomic_fast, "sapf");
    ROCKE_FLAG(s->epi_store_fast, "esf");
    ROCKE_FLAG(s->split_xcd_remap > 0, "skx%d", s->split_xcd_remap);
    ROCKE_FLAG(s->split_streamk, "fsk");
    ROCKE_FLAG(s->split_flag_store, "sfs");
    ROCKE_FLAG(s->split_zero_first, "szf");
    /* (xsub, ppfd: Python-only knobs, off.) */
    ROCKE_FLAG(s->fb_skip_empty, "fbse");
    ROCKE_FLAG(s->pp_end_guard, "ppeg");
    ROCKE_FLAG(s->epi_lds_barriers, "elb");
    ROCKE_FLAG(s->split_hybrid > 0, "shy%d", s->split_hybrid);
    ROCKE_FLAG(s->sched_strategy > 0, "mss%d", s->sched_strategy);
    ROCKE_FLAG(s->split_tail_compact, "stc");
    ROCKE_FLAG(s->split_det > 0, "sdet%d", s->split_det);
    ROCKE_FLAG(s->pp_split_fetch > 0, "psf%d", s->pp_split_fetch);
    ROCKE_FLAG(s->no_agpr, "nag");
    ROCKE_FLAG(s->m_band > 0, "mb%d", s->m_band);
    ROCKE_FLAG(s->xh_stride_m, "xsm");
    ROCKE_FLAG(s->fxh_dma > 0, "fxd%d", s->fxh_dma);
    ROCKE_FLAG(s->xh_yring > 0, "xyr%d", s->xh_yring);
    ROCKE_FLAG(s->xh_pad, "xpd");
    ROCKE_FLAG(s->epi_quad_xpose > 0, "eqx%d", s->epi_quad_xpose);
    ROCKE_FLAG(s->uk_nopad, "nopad");
    ROCKE_FLAG(s->defer_mfma_per_write > 0, "dpw%d", s->defer_mfma_per_write);
    /* The occupancy target changes the register allocation. */
    ROCKE_FLAG(s->has_waves_per_eu, "wpe%d", s->waves_per_eu);
    /* Gm changes the emitted body, so it must reach the symbol: without it two
     * degrees collide on one name and the compile cache hands the second the
     * first's binary. Off at group_merge 1, so the default name is unchanged. */
    ROCKE_FLAG(s->group_merge > 1, "gm%d", s->group_merge);
    /* The split-K binary has its own ABI and epilogue; the degree is a kernarg,
     * so only the variant reaches the name. The cluster form bakes its degree. */
    ROCKE_FLAG(s->split_k > 1, "splitk");
    /* The atomic split of a 2-D problem (a 3-D split is always atomic, so its
     * name is unchanged). */
    ROCKE_FLAG(s->split_atomic, "satom");
    ROCKE_FLAG(s->split_k_cluster > 0, "skc%d", s->split_k_cluster);
    /* TF32 compute keeps fp32 storage, so nothing else in the name tells it
     * from an fp32 kernel with the same atom shape. Last, and only when set,
     * so every existing name is unchanged. */
    ROCKE_FLAG(rocke_conv_data_is_tf32(s->mma_dtype), "tf32");
    /* NCHW output: a different epilogue under the same name otherwise. */
    ROCKE_FLAG(s->out_nchw > 0, "onchw%d", s->out_nchw);
#undef ROCKE_FLAG

    return rocke_kernel_name_join(
        s->name, parts, 6, flag_names, flag_on, (size_t)nf, out, out_cap, NULL);
}

/* ---- group merging (Gm) -------------------------------------------------- *
 *
 * `problem.M` / `.N_gemm` / `.K_gemm` stay the TRUE per-group dims: they size
 * the tensors, which do not merge. The grid_* accessors below are the dims the
 * *tile* covers. At group_merge == 1 the two are equal, which is what keeps the
 * default path byte-identical.
 *
 * Mirrors Python ImplicitGemmConvSpec.merged_problem / grid_M / grid_N_gemm /
 * grid_K_gemm / grid_groups (conv_implicit_gemm.py:312-350).
 * ------------------------------------------------------------------------- */

void rocke_implicit_gemm_conv_spec_merged_problem(const rocke_implicit_gemm_conv_spec_t* s,
                                                  rocke_conv_problem_t* out)
{
    if(s == NULL || out == NULL)
    {
        return;
    }
    *out = s->problem;
    if(s->group_merge <= 1)
    {
        return;
    }
    /* cpg/kpg are derived as C/groups and K/groups, so dividing the group count
     * multiplies both -- and nothing else moves. That is the whole trick: every
     * consumer that asks the problem how wide a channel run is then sees Gm
     * instead of 1. */
    out->groups = s->problem.groups / s->group_merge;
}

int rocke_implicit_gemm_conv_spec_grid_m(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* GEMM-M the tile covers: N*Ho*Wo, unchanged by merging. */
    rocke_conv_problem_t merged;
    rocke_implicit_gemm_conv_spec_merged_problem(s, &merged);
    return rocke_conv_problem_m(&merged);
}

int rocke_implicit_gemm_conv_spec_grid_n_gemm(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* GEMM-N the tile covers: kpg*Gm (== Gm on depthwise). */
    rocke_conv_problem_t merged;
    rocke_implicit_gemm_conv_spec_merged_problem(s, &merged);
    return rocke_conv_problem_n_gemm(&merged);
}

int rocke_implicit_gemm_conv_spec_grid_k_gemm(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* GEMM-K the tile reduces over: [Z*]Y*X*cpg*Gm. */
    rocke_conv_problem_t merged;
    rocke_implicit_gemm_conv_spec_merged_problem(s, &merged);
    return rocke_conv_problem_k_gemm(&merged);
}

int rocke_implicit_gemm_conv_spec_grid_groups(const rocke_implicit_gemm_conv_spec_t* s)
{
    /* Conv groups actually launched; gridDim.z is grid_groups. */
    int gm = s->group_merge > 1 ? s->group_merge : 1;
    return s->problem.groups / gm;
}

/* Mirrors Python fwd_split_k_cluster_problem_reason: the cluster fold walks
 * 4-channel quads bounded by their first channel, so K and kpg must be
 * multiples of 4. Checked on the build problem and on every launched one. */
bool rocke_conv_fwd_split_k_cluster_problem_ok(const rocke_conv_problem_t* p,
                                               char* reason,
                                               size_t reason_cap)
{
    const int groups = p->groups > 1 ? p->groups : 1;
    const int kpg = p->K / groups;
    if(p->K % 4 != 0 || kpg % 4 != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "split_k_cluster folds 4-channel quads: K (%d) and the "
                     "per-group channels (%d) must be multiples of 4",
                     p->K,
                     kpg);
        }
        return false;
    }
    return true;
}

/* ---- split-K forward admission ------------------------------------------ *
 *
 * Mirrors Python fwd_split_k_reason: the split-K body is the plain K loop
 * (WMMA mem / wavelet; MFMA mem / compv3 / compv4) run over one slice, with an
 * fp32 store into the workspace slab. The paths that drive the K loop
 * differently, remap the grid, merge groups, or take the pointwise fast path
 * are not wired for it. */
bool rocke_conv_fwd_split_k_available(const rocke_implicit_gemm_conv_spec_t* s,
                                      const char* family,
                                      const char* arch,
                                      char* reason,
                                      size_t reason_cap)
{

    if(s->split_k < 1)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "split_k must be >= 1 (got %d)", s->split_k);
    }
    /* MFMA pipelines whose K loop is the single scf.for the slice bounds
     * drive (Python _FWD_SPLIT_K_MFMA_PIPELINES). A NULL pipeline is rejected
     * like Python's pipeline=None, not read as "mem": the spec default already
     * supplies "mem", so NULL only comes from a caller that cleared it. */
    if(family == NULL || strcmp(family, "wmma") != 0)
    {
        const char* pl = s->pipeline;
        if(pl == NULL
           || (strcmp(pl, "mem") != 0 && strcmp(pl, "compv3") != 0 && strcmp(pl, "compv4") != 0))
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split-K forward on MFMA runs the plain K loop only "
                            "(mem, compv3, compv4; got %s)",
                            pl != NULL ? pl : "None");
        }
    }
    /* The two-stage form folds the slabs through Stage 2 on every family, and
     * the cluster form folds them in Stage 1 with the same cast, so ask Stage
     * 2's own validator for the output dtype: fp32 (plain or under mma_dtype
     * "tf32") stays unsplit. Python: fwd_split_k_reduce_reason. */
    if(s->split_k > 1)
    {
        rocke_fwd_split_k_reduce_spec_t r = rocke_fwd_split_k_reduce_spec_default();
        char why[256] = {0};
        r.dtype_d = s->dtype_d;
        if(!rocke_fwd_split_k_reduce_is_valid_spec(&r, why, sizeof(why)))
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split-K forward %s: %s",
                            s->split_k_cluster ? "folds through the cluster"
                                               : "reduces through Stage 2",
                            why);
        }
    }
    if(!rocke_conv_acc_epilogue_is_identity(&s->acc_epilogue))
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "split-K forward supports only the identity acc_epilogue: the "
                        "partial sums are reduced after the per-slice accumulation");
    }
    {
        const struct
        {
            bool on;
            const char* label;
        } flags[] = {
            {s->async_dma, "async_dma"},
            {s->unroll_k, "unroll_k"},
            {s->chiplet_swizzle, "chiplet_swizzle"},
            {s->group_merge > 1, "group_merge"},
            {rocke_conv_problem_is_pointwise(&s->problem), "the pointwise fast path"},
            {s->problem.is_3d, "3-D convolution"},
        };
        for(size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i)
        {
            if(flags[i].on)
            {
                ROCKE_SPEC_FAIL(
                    reason, reason_cap, "split-K forward does not support %s", flags[i].label);
            }
        }
    }
    if(s->epilogue != NULL && strcmp(s->epilogue, "default") == 0 && s->has_vector_size_c
       && s->vector_size_c > 1)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "split-K forward with the default epilogue stores scalars "
                        "(vector_size_c must be 1)");
    }
    if(s->split_k_cluster)
    {
        if(s->split_k < 2)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "split_k_cluster needs the split-K binary (split_k > 1)");
        }
        if(s->split_k_cluster < 2 || s->split_k_cluster > 15)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "split_k_cluster must be 2..15 (got %d)", s->split_k_cluster);
        }
        if(s->pipeline == NULL || strcmp(s->pipeline, "mem") != 0)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "split_k_cluster is wired for the mem pipeline only");
        }
        if(s->tile_n % 4)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "split_k_cluster folds 4-channel quads (tile_n %% 4 == 0)");
        }
        if(arch != NULL)
        {
            const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
            if(target != NULL && !target->memory.has_cluster_launch)
            {
                ROCKE_SPEC_FAIL(reason,
                                reason_cap,
                                "split_k_cluster needs workgroup-cluster launch, which %s lacks",
                                target->gfx);
            }
        }
        if(!rocke_conv_fwd_split_k_cluster_problem_ok(&s->problem, reason, reason_cap))
        {
            return false;
        }
    }
    return true;
}

bool rocke_conv_fwd_group_merge_available(const rocke_implicit_gemm_conv_spec_t* s,
                                          const char* arch,
                                          char* reason,
                                          size_t reason_cap)
{
    static const int kDegrees[] = {2, 4, 8, 16, 32, 64};
    int gm;
    int cpg;
    int kpg;
    size_t i;
    bool degree_ok = false;

    (void)arch; /* accepted for signature parity with the Python gate */

    if(s == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    }

    gm = s->group_merge;
    if(gm == 1)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason, reason_cap, "ok");
        }
        return true;
    }

    for(i = 0; i < sizeof(kDegrees) / sizeof(kDegrees[0]); ++i)
    {
        if(kDegrees[i] == gm)
        {
            degree_ok = true;
            break;
        }
    }
    if(!degree_ok)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge must be 1 or one of (2, 4, 8, 16, 32, 64); got %d",
                        gm);
    }

    if(s->problem.groups % gm != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge %d does not divide groups %d: a workgroup would own a "
                        "partial group",
                        gm,
                        s->problem.groups);
    }

    cpg = rocke_conv_problem_cpg(&s->problem);
    kpg = rocke_conv_problem_kpg(&s->problem);
    if(cpg != 1 || kpg != 1)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge is implemented for depthwise only (cpg == kpg == 1); got "
                        "cpg=%d kpg=%d. Wider groups need the merged group index to ride "
                        "alongside a real channel index on both N and K, which is not covered, "
                        "so it is gated off.",
                        cpg,
                        kpg);
    }

    /* No wave-size term: the merge lives in the A/B addressing, the diagonal
     * mask on the B load and the epilogue's N bound, none of which depend on
     * the MMA family, so MFMA (wave64) and WMMA (wave32) build it alike. */

    if(s->async_dma)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge is incompatible with async_dma=True: AsyncTileLoader takes "
                        "no load_vec and its predicate is chunk-granular (>= 1 dword), so it "
                        "cannot express the per-element diagonal mask the merged B load needs");
    }

    if(s->has_vector_size_b && s->vector_size_b != 1)
    {
        /* The builder forces B scalar under merge (the merged B tile is 1/Gm
         * dense and the mask is per-element). Rejecting here rather than
         * silently overriding keeps the spec an honest description of the
         * emitted kernel -- a spec that says vec_b=8 and emits vec_b=1 makes
         * every sweep row and every ISA review a lie. */
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge forces a scalar B load; got vector_size_b=%d. Leave it "
                        "unset (or 1).",
                        s->vector_size_b);
    }

    /* The merged A load and D store both run over exactly Gm consecutive NHWC
     * channels -- a build-time extent, so an explicit width can be checked
     * here rather than per problem. A width that does not divide Gm straddles
     * the merged run: the A load crosses into the next filter tap and the
     * store fails the epilogue's whole-vector bound and is dropped. */
    if(s->has_vector_size_a && gm % s->vector_size_a != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "vector_size_a=%d does not divide group_merge %d: the merged channel "
                        "run is Gm wide",
                        s->vector_size_a,
                        gm);
    }
    if(s->has_vector_size_c && gm % s->vector_size_c != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "vector_size_c=%d does not divide group_merge %d: the merged channel "
                        "run is Gm wide",
                        s->vector_size_c,
                        gm);
    }

    if(rocke_conv_problem_is_pointwise(&s->problem))
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge is not implemented for the pointwise (1x1) fast path: it "
                        "builds its bounds predicate from scratch and has no slot for the "
                        "diagonal term");
    }

    if(s->problem.is_3d)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "group_merge is not implemented for 3-D convolution: the merged "
                        "addressing lives in the 2-D split address form, and the 3-D "
                        "descriptor path has no slot for the merged channel decode or the "
                        "diagonal mask");
    }

    /* The merged GEMM-N must fit one tile, or a tile would straddle group pairs
     * the diagonal mask cannot separate. Mirrors CK's GemmN <= NPerBlock gate. */
    if(rocke_implicit_gemm_conv_spec_grid_n_gemm(s) > s->tile_n)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "merged GEMM-N %d (kpg*%d) exceeds tile_n %d",
                        rocke_implicit_gemm_conv_spec_grid_n_gemm(s),
                        gm,
                        s->tile_n);
    }
    if(reason != NULL && reason_cap > 0)
    {
        snprintf(reason, reason_cap, "ok");
    }
    return true;
}

/* ===================================================================== *
 *  _fwd_tf32_reason(spec, arch=None)
 *
 *      why = spec.data.mma_dtype_reason()
 *      if why: return why
 *      if not spec.data.is_tf32: return ""
 *      return _tf32_mfma_reason(spec, arch)
 *
 *  The atom, register and LDS-stride rules are the ones every direction
 *  shares; without an arch the atom is checked against every arch's catalog.
 * ===================================================================== */
bool rocke_conv_fwd_tf32_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                const char* arch,
                                char* reason,
                                size_t reason_cap)
{
    if(rocke_conv_mma_dtype_reason(
           s->dtype_a, s->dtype_b, s->dtype_d, s->mma_dtype, reason, reason_cap))
    {
        return true;
    }
    if(!rocke_conv_data_is_tf32(s->mma_dtype))
    {
        return false;
    }
    rocke_conv_tf32_spec_view_t v;
    memset(&v, 0, sizeof(v));
    v.dtype_a = s->dtype_a;
    v.dtype_b = s->dtype_b;
    v.dtype_d = s->dtype_d;
    v.mma_dtype = s->mma_dtype;
    v.wave_size = s->wave_size;
    v.tile_m = s->tile_m;
    v.tile_n = s->tile_n;
    v.warp_m = s->warp_m;
    v.warp_n = s->warp_n;
    v.warp_tile_m = s->warp_tile_m;
    v.warp_tile_n = s->warp_tile_n;
    v.warp_tile_k = s->warp_tile_k;
    /* effective_lds_layout(): its row stride, or the ValueError it raises. */
    char layout_err[256];
    rocke_conv_lds_layout_t layout;
    layout_err[0] = '\0';
    if(rocke_implicit_gemm_conv_spec_effective_lds_layout(
           s, &layout, layout_err, sizeof(layout_err)))
    {
        v.lds_row_stride = layout.row_stride;
    }
    else
    {
        v.lds_layout_error = layout_err;
    }
    return rocke_conv_tf32_mfma_reason(&v, arch, reason, reason_cap);
}

/* ===================================================================== *
 *  LdsLayout port   (rocke/helpers/layouts.py lines 66-203)
 *
 *  The conv body / spec validation reach only the policies the spec's
 *  effective_lds_layout() derives (padded_k / packed_async), all swizzle=None.
 *  These three functions reproduce LdsLayout.validate(), validate_for_async()
 *  and ImplicitGemmConvSpec.effective_lds_layout() byte-faithfully (the reason
 *  strings match the Python ValueError text verbatim).
 * ===================================================================== */

bool rocke_conv_lds_layout_validate(const rocke_conv_lds_layout_t* l,
                                    char* reason,
                                    size_t reason_cap)
{
    /* LdsLayout.validate():
     *   if logical_cols <= 0: raise ValueError("logical_cols must be positive")
     *   if k_pad < 0:         raise ValueError("k_pad must be >= 0")
     *   if swizzle not in (None,"xor","cyclic"): raise ValueError(...)
     *   if swizzle=="xor" and not swizzle_stages: raise ValueError(...)
     * The C layout carries no swizzle_stages (only the reachable swizzle=None
     * policy is derived); the swizzle-name check still mirrors Python. */
    if(l == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "lds layout is NULL");
    }
    if(l->logical_cols <= 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "logical_cols must be positive");
    }
    if(l->k_pad < 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "k_pad must be >= 0");
    }
    if(l->swizzle != NULL && strcmp(l->swizzle, "xor") != 0 && strcmp(l->swizzle, "cyclic") != 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "unsupported LDS swizzle %s", l->swizzle);
    }
    return true;
}

bool rocke_conv_lds_layout_validate_for_async(const rocke_conv_lds_layout_t* l,
                                              char* reason,
                                              size_t reason_cap)
{
    /* LdsLayout.validate_for_async():
     *   if k_pad != 0:        raise ValueError("async LDS layout must be packed: ...")
     *   if swizzle is not None: raise ValueError("async LDS layout cannot use ...") */
    if(l == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "lds layout is NULL");
    }
    if(l->k_pad != 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "async LDS layout must be packed: k_pad must be 0");
    }
    if(l->swizzle != NULL)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "async LDS layout cannot use arbitrary per-lane swizzle; "
                        "express swizzle in consumer read math instead");
    }
    return true;
}

bool rocke_implicit_gemm_conv_spec_effective_lds_layout(const rocke_implicit_gemm_conv_spec_t* s,
                                                        rocke_conv_lds_layout_t* out,
                                                        char* reason,
                                                        size_t reason_cap)
{
    rocke_conv_lds_layout_t l;

    if(s == NULL || out == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec or out is NULL");
    }

    /* effective_lds_layout():
     *   if self.lds_layout is not None:  layout = self.lds_layout
     *   elif self.lds_k_pad is not None: layout = padded_k(tile_k, lds_k_pad)
     *   elif self.async_dma:             layout = packed_async(tile_k)
     *   else: layout = padded_k(tile_k, 8 if tile_k >= 16 else 0)
     *   layout.validate(); return layout
     *
     * The lds_layout override (Python `self.lds_layout is not None`) has no C
     * constructor (the field is an opaque void* peer port); reject explicitly so
     * a caller that somehow sets it is not silently mis-handled. */
    memset(&l, 0, sizeof(l));
    l.swizzle = NULL;

    if(s->lds_layout != NULL)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "spec.lds_layout override is not supported in the C port "
                        "(LdsLayout peer port owns it)");
    }
    else if(s->lds_xor)
    {
        /* lds_xor: LdsLayout.padded_k(tile_k, 0) -- the swizzle replaces the pad. */
        l.logical_cols = s->tile_k;
        l.k_pad = 0;
        l.requires_packed_async = false;
    }
    else if(s->has_lds_k_pad)
    {
        /* LdsLayout.padded_k(logical_cols=tile_k, k_pad=lds_k_pad) */
        l.logical_cols = s->tile_k;
        l.k_pad = s->lds_k_pad;
        l.requires_packed_async = false;
    }
    else if(s->async_dma || s->dtl)
    {
        /* LdsLayout.packed_async(logical_cols=tile_k) -> k_pad=0 (async_dma,
         * or dtl: its DMA writes whole packed 16-byte chunks) */
        l.logical_cols = s->tile_k;
        l.k_pad = 0;
        l.requires_packed_async = true;
    }
    else
    {
        /* LdsLayout.padded_k(tile_k, 8 if tile_k >= 16 else 0) */
        l.logical_cols = s->tile_k;
        l.k_pad = (s->tile_k >= 16) ? 8 : 0;
        l.requires_packed_async = false;
    }
    l.row_stride = l.logical_cols + l.k_pad;

    if(!rocke_conv_lds_layout_validate(&l, reason, reason_cap))
    {
        return false;
    }

    *out = l;
    return true;
}
/* ===================================================================== *
 *  _fwd_prefetch_global_regs_conflict(spec)
 *
 *  Why spec.prefetch_global_regs cannot be honoured. The flag rewrites the
 *  plain single-buffer synchronous K loop; the async_dma ping-pong, the
 *  unroll_k double-buffered loop and the wavelet load/math split are separate
 *  bodies that never reach it. The loop carries every global load of the next
 *  tile as a loop value, staged in ROCKE_CTL_MAX_VECS_PER_THREAD slots per
 *  operand. Shared by validate and is_valid_spec, as in Python. Returns true
 *  (and fills reason) on a conflict.
 * ===================================================================== */
/* Python is_fwd_patch_problem: a width-folded patch embedding (2-D,
 * ungrouped, not pointwise, X == 1, no padding or dilation, sH >= Y). */
bool rocke_conv_is_fwd_patch_problem(const rocke_conv_problem_t* p)
{
    return !p->is_3d && p->groups == 1 && !rocke_conv_problem_is_pointwise(p) && p->X == 1
           && p->pH == 0 && p->pW == 0 && p->dH == 1 && p->dW == 1 && p->sH >= p->Y;
}

/* Python _fwd_patch_conflict: true (reason filled) when spec->patch cannot be
 * honoured. */
bool rocke_conv_fwd_patch_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                 char* reason,
                                 size_t reason_cap)
{
    const char* why = NULL;
    if(!s->patch)
        return false;
    if(s->group_merge > 1)
        why = "patch serves ungrouped problems only (group_merge > 1)";
    else if(s->split_k > 1 || s->split_k_cluster)
        why = "patch is not built with split-K";
    else if(s->pipeline && strcmp(s->pipeline, "wavelet") == 0)
        why = "patch is not supported with pipeline='wavelet'";
    else if(!rocke_conv_is_fwd_patch_problem(&s->problem))
        why = "patch serves width-folded patch embeddings only (2-D, ungrouped, "
              "X == 1, no padding or dilation, sH >= Y)";
    if(why == NULL)
        return false;
    if(reason && reason_cap)
        snprintf(reason, reason_cap, "%s", why);
    return true;
}

/* Python dtl_arch_reason. Reasons verbatim. */
bool rocke_conv_dtl_arch_reason(const char* arch, char* reason, size_t reason_cap)
{
    if(arch == NULL)
        return false;
    const rocke_archtarget_t* target = rocke_archtarget_from_gfx(arch);
    if(target == NULL || rocke_archtarget_async_lds_max_dwords(target) >= 4)
        return false;
    if(reason && reason_cap)
        snprintf(reason,
                 reason_cap,
                 "dtl: %s has no 16-byte DRAM->LDS DMA (the dtl K loop is "
                 "buffer_load_dwordx4 ... lds)",
                 arch);
    return true;
}

/* Python _fwd_dtl_conflict: true (reason filled) when spec->dtl cannot be
 * honoured (on ``arch``, if non-NULL). Reasons verbatim. */
bool rocke_conv_fwd_dtl_reason(const rocke_implicit_gemm_conv_spec_t* s,
                               const char* arch,
                               char* reason,
                               size_t reason_cap)
{
    const char* why = NULL;
    if(!s->dtl)
        return false;
    const bool wavelet = s->pipeline && strcmp(s->pipeline, "wavelet") == 0;
    const bool b16
        = s->dtype_a && (strcmp(s->dtype_a, "fp16") == 0 || strcmp(s->dtype_a, "bf16") == 0);
    const int cpr = s->tile_k / 8;
    if(!s->patch)
        why = "dtl is built on the patch GEMM only";
    else if(s->async_dma || s->unroll_k || s->prefetch_global_regs)
        why = "dtl has its own K loop (no async_dma / unroll_k / pgr)";
    else if(s->split_k > 1 || wavelet || s->wave_size != 64)
        why = "dtl: no split-K, no wavelet, wave64 only";
    else if(!b16 || (s->has_lds_k_pad && s->lds_k_pad != 0))
        why = "dtl: 16-bit operands, packed LDS tiles";
    else if(s->lds_layout != NULL)
        why = "dtl: the DMA writes packed rows, so an explicit lds_layout is refused";
    else if(s->problem.C % 8)
        why = "dtl: C must be divisible by 8 (a 16-byte chunk may not cross a filter row)";
    /* Any power-of-two chunks per row works: the swizzle XORs the chunk with
     * r & (min(cpr, 8) - 1), so with cpr < 8 a slot still stays in its row. */
    else if(s->tile_k % 8 || (cpr & (cpr - 1)))
        why = "dtl: tile_k / 8 must be a power of two";
    else
    {
        const int threads = rocke_implicit_gemm_conv_spec_block_size(s);
        const int rows[2] = {s->tile_m, s->tile_n};
        for(int i = 0; i < 2 && why == NULL; ++i)
            if((rows[i] * cpr) % threads)
                why = "dtl: a tile must be whole passes of 16-byte chunks";
    }
    if(why == NULL)
        return rocke_conv_dtl_arch_reason(arch, reason, reason_cap);
    if(reason && reason_cap)
        snprintf(reason, reason_cap, "%s", why);
    return true;
}

/* Python _fwd_out_nchw_reason(spec, arch): true (reason filled, verbatim)
 * when spec->out_nchw cannot be built. */
bool rocke_conv_fwd_out_nchw_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                    const char* family,
                                    char* reason,
                                    size_t reason_cap)
{
    const int v = s->out_nchw;
    const char* why = NULL;
    if(!(v == 1 || v == 2 || v == 4 || v == 8))
    {
        rocke_spec_set_reasonf(reason, reason_cap, "out_nchw must be 1, 2, 4 or 8 (got %d)", v);
        return true;
    }
    if(s->epilogue == NULL || strcmp(s->epilogue, "cshuffle") != 0)
        why = "out_nchw needs the cshuffle epilogue";
    else if(s->split_k > 1 || s->split_k_cluster)
        why = "out_nchw: the split-K binary stores fp32 slabs";
    else if(s->patch || (s->pipeline && strcmp(s->pipeline, "wavelet") == 0)
            || rocke_conv_problem_is_pointwise(&s->problem))
        why = "out_nchw: patch / wavelet / pointwise kernels are not supported";
    else if(s->dtype_d == NULL
            || (strcmp(s->dtype_d, "fp16") != 0 && strcmp(s->dtype_d, "bf16") != 0))
        why = "out_nchw needs a 16-bit output";
    else if(family != NULL && strcmp(family, "mma") != 0)
        why = "out_nchw is MFMA-only";
    else if(rocke_conv_problem_is_3d(&s->problem))
        why = "out_nchw: 2-D only";
    if(why == NULL)
        return false;
    rocke_spec_set_reasonf(reason, reason_cap, "%s", why);
    return true;
}

bool rocke_conv_fwd_prefetch_global_regs_reason(const rocke_implicit_gemm_conv_spec_t* s,
                                                char* reason,
                                                size_t reason_cap)
{
    if(!s->prefetch_global_regs)
        return false;
    if(s->async_dma)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "prefetch_global_regs is not supported with async_dma: the direct "
                     "global->LDS ping-pong has its own K loop");
        return true;
    }
    if(s->unroll_k)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "prefetch_global_regs is not supported with unroll_k: the "
                     "double-buffered K loop has its own prefetch");
        return true;
    }
    if(s->pipeline && strcmp(s->pipeline, "wavelet") == 0)
    {
        if(reason && reason_cap)
            snprintf(reason,
                     reason_cap,
                     "prefetch_global_regs is not supported with pipeline='wavelet': the "
                     "load waves have their own K loop");
        return true;
    }
    /* _sync_load_vecs(spec); no usable width at all -> is_valid_spec reports it. */
    if(rocke_conv_default_load_vec(s) <= 0)
        return false;
    {
        const int threads = rocke_implicit_gemm_conv_spec_block_size(s);
        const int vecs[2]
            = {s->has_vector_size_a ? s->vector_size_a : rocke_conv_default_load_vec(s),
               s->has_vector_size_b ? s->vector_size_b : rocke_conv_default_load_vec_b(s)};
        const int rows[2] = {s->tile_m, s->tile_n};
        for(int i = 0; i < 2; ++i)
        {
            if(vecs[i] < 1 || threads < 1)
                continue;
            const int n = rows[i] * s->tile_k / (vecs[i] * threads);
            if(n > ROCKE_CTL_MAX_VECS_PER_THREAD)
            {
                if(reason && reason_cap)
                    snprintf(reason,
                             reason_cap,
                             "prefetch_global_regs carries at most %d global loads per thread per "
                             "operand; the %s tile needs %d (use a wider vector or a smaller "
                             "tile)",
                             ROCKE_CTL_MAX_VECS_PER_THREAD,
                             i == 0 ? "A" : "B",
                             n);
                return true;
            }
        }
    }
    return false;
}

/* fwd_split_k_atomic(spec). */
bool rocke_conv_fwd_split_k_atomic(const rocke_implicit_gemm_conv_spec_t* s)
{
    return s->split_k > 1 && s->wave_size == 64 && (s->problem.is_3d || s->split_atomic);
}

/* Python _fxd_wave_rows / _xhalo_a_rows / _xhalo_b_rows: the A / B LDS rows
 * of the (x-halo) forward tile. */
int rocke_conv_fxd_wave_rows(const rocke_implicit_gemm_conv_spec_t* s)
{
    const int r = s->tile_m / s->warp_m + 3 - 1;
    return (r + 3) / 4 * 4;
}

int rocke_conv_fwd_split_det_slab_m_chunks(const rocke_implicit_gemm_conv_spec_t* s)
{
    const int mfm = rocke_implicit_gemm_conv_spec_mfmas_per_warp_m(s);
    int mch = s->cshuffle_m_chunks > 1 ? s->cshuffle_m_chunks : 1;
    while((s->tile_m * s->tile_n * 4) / mch > 32 * 1024 && mfm % (mch * 2) == 0)
        mch *= 2;
    return mch;
}

int rocke_conv_xhalo_a_rows(const rocke_implicit_gemm_conv_spec_t* s)
{
    if(s->uk_xhalo && s->xh_stride_m && s->fxh_dma >= 1000)
        return s->warp_m * rocke_conv_fxd_wave_rows(s) + (s->xh_yring ? 4 : 0);
    if(s->uk_xhalo && s->xh_stride_m)
        return (s->tile_m + s->uk_xhalo + 1 + 3) / 4 * 4;
    return s->uk_xhalo ? s->tile_m + s->uk_xhalo + 1 : s->tile_m;
}

int rocke_conv_xhalo_b_rows(const rocke_implicit_gemm_conv_spec_t* s)
{
    if(!s->uk_xhalo)
        return s->tile_n;
    const int rows = 3 * s->tile_n;
    const int vb = s->has_vector_size_b ? s->vector_size_b : rocke_conv_default_load_vec_b(s);
    const int bs = rocke_implicit_gemm_conv_spec_block_size(s);
    return rows + (((rows * (s->tile_k / vb)) % bs) ? 1 : 0);
}

/* Python _fwd_workspace_split_conflict: the K-loop, tile-order and epilogue
 * knobs the two-stage workspace split-K forward (split_k > 1 that is not
 * rocke_conv_fwd_split_k_atomic, or the cluster form) does not take -- it runs
 * the plain K loop over its slice and stores fp32 slabs, while these knobs
 * drive their own loops and stores over the atomic split's slice bounds. The
 * Python-only knobs (prefetch_regs, xh_dpp, a_direct, xh_subtile,
 * pp_fetch_deep) are refused by the binding before they reach this engine. */
static bool conv_fwd_workspace_split_ok(const rocke_implicit_gemm_conv_spec_t* s,
                                        char* reason,
                                        size_t reason_cap)
{
    if(s->split_k <= 1 || (rocke_conv_fwd_split_k_atomic(s) && !s->split_k_cluster))
        return true;
    const bool knobs
        = s->xcd_remap || s->m_band || s->reg_prefetch || s->lds_xor || s->lds_kpack_read
          || s->lds_xor_rowkey || s->uniform_k_decode || s->uk_tap_fast || s->uk_nopad
          || s->uk_chunk_group || s->fb_skip_empty || s->vmem_interleave || s->epi_store_fast
          || s->lds_ahead || s->defer_mfma || s->defer_mfma_per_write || s->rpf_setprio
          || s->rpf_pingpong || s->pp_pre_mfma || s->pp_b_double || s->pp_split_fetch
          || s->pp_end_guard || s->split_addr_k_decode || s->epi_lds_barriers || s->uk_xhalo
          || s->xh_wait_smem || s->epi_quad_xpose || s->xh_stride_m || s->fxh_dma || s->xh_yring
          || s->xh_pad || s->rpf_lds_barrier || s->rpf_fetch_late || s->cshuffle_m_chunks != 1;
    if(knobs)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "knobs of the atomic split-K forward; the two-stage workspace split runs "
                        "the plain K loop");
    return true;
}

/* The split_atomic rule at the head of Python fwd_split_k_conflict: it selects
 * the atomic form for a 2-D wave64 split only. */
bool rocke_conv_fwd_split_atomic_ok(const rocke_implicit_gemm_conv_spec_t* s,
                                    char* reason,
                                    size_t reason_cap)
{
    if(s->split_atomic
       && (s->split_k < 2 || s->wave_size != 64 || s->problem.is_3d || s->split_k_cluster))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "split_atomic selects the wave64 MFMA atomic split-K for a 2-D "
                        "problem: it needs split_k > 1, wave_size 64 and no split_k_cluster "
                        "(a 3-D split is always atomic)");
    return true;
}

/* fwd_split_k_conflict(spec), wave64 MFMA atomic split (split_k > 1). */
bool rocke_conv_fwd_asplit_conflict_ok(const rocke_implicit_gemm_conv_spec_t* s,
                                       char* reason,
                                       size_t reason_cap)
{
    const bool knobs = s->split_tail || s->split_atomic_pairs || s->split_atomic_agent
                       || s->split_atomic_fast || s->split_flag_store || s->split_zero_first
                       || s->split_tail_compact || s->split_det || s->split_xcd_remap
                       || s->split_streamk || s->split_hybrid;
    /* epi_store_fast acts on the unsplit store too: judged at every split_k. */
    if(s->epi_store_fast
       && (s->epilogue == NULL || strcmp(s->epilogue, "cshuffle") != 0 || s->cshuffle_m_chunks > 1
           || s->dtype_d == NULL || strcmp(s->dtype_d, "bf16") != 0 || s->wave_size != 64))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "epi_store_fast: the unchunked bf16 wave64 cshuffle store only");
    if(s->split_k == 1)
    {
        if(s->split_det || s->split_xcd_remap || s->split_streamk || s->split_hybrid
           || s->split_flag_store || s->split_zero_first)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_xcd_remap / split_streamk / split_flag_store need the split-K "
                            "binary");
        if(s->split_atomic_pairs || s->split_atomic_agent || s->split_atomic_fast)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_atomic_agent/split_atomic_pairs need the split-K binary "
                            "(split_k > 1)");
        if(s->split_tail || s->split_tail_compact)
            ROCKE_SPEC_FAIL(
                reason,
                reason_cap,
                "split_tail / split_tail_compact need the split-K binary (split_k > 1)");
        return true;
    }
    if(s->split_tail_compact && !s->split_tail)
        ROCKE_SPEC_FAIL(reason, reason_cap, "split_tail_compact is a split_tail launch");
    if(s->split_atomic_fast && (!s->split_atomic_pairs || s->cshuffle_m_chunks > 1))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "split_atomic_fast is the unchunked split_atomic_pairs store");
    if(s->split_k == -1 || !rocke_conv_fwd_split_k_atomic(s)
       || (s->pipeline != NULL && strcmp(s->pipeline, "wavelet") == 0))
    {
        if(knobs)
            ROCKE_SPEC_FAIL(reason, reason_cap, "knobs of the wave64 MFMA atomic split-K forward");
        /* not the atomic split: fwd_split_k_reason's, without the atomic knobs */
        return conv_fwd_workspace_split_ok(s, reason, reason_cap);
    }
    {
        const char* d = s->dtype_d ? s->dtype_d : "fp16";
        if(s->split_det
           && (s->split_streamk || s->split_flag_store || s->split_zero_first
               || strcmp(d, "bf16") != 0 || s->split_det < 1 || s->split_det > 3))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_det: plain / split_tail / split_hybrid grids, bf16 D, no other "
                            "split store");
        if(s->split_det == 3 && s->split_tail)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_det: plain / split_tail / split_hybrid grids, bf16 D, no other "
                            "split store");
        /* Modes 1/2: the owner (slice ks_count - 1) spins on the other
         * slices, which only the plain grid dispatches before it. */
        if((s->split_det == 1 || s->split_det == 2) && s->split_xcd_remap && !s->split_hybrid)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_det 1/2: the owner waits on the other slices, so it must be "
                            "dispatched last (no split_xcd_remap; split_det 3 or split_hybrid)");
        if((s->split_flag_store || s->split_zero_first)
           && (s->split_streamk || s->split_hybrid || s->split_xcd_remap
               || (s->split_flag_store && s->split_zero_first)))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_flag_store / split_zero_first: the plain split grid (slice = "
                            "z), one of them");
        if(s->split_hybrid && (s->split_streamk || s->split_hybrid < 0))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_hybrid: one segment scheme (not with split_streamk), E >= 0");
        if((s->split_streamk || s->split_hybrid)
           && (s->split_tail || s->xcd_remap || s->chiplet_swizzle
               || (s->split_xcd_remap && !s->split_hybrid)))
            ROCKE_SPEC_FAIL(reason, reason_cap, "split_streamk: no split tail, no tile remap");
        if(s->split_xcd_remap && (s->split_tail || s->xcd_remap || s->chiplet_swizzle))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_xcd_remap replaces xcd_remap / chiplet_swizzle and keeps no "
                            "split tail");
        if(s->split_atomic_pairs && strcmp(d, "bf16") != 0)
            ROCKE_SPEC_FAIL(reason, reason_cap, "split_atomic_pairs is the bf16 atomic store only");
        if(s->split_tail && s->chiplet_swizzle)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "split_tail keeps the tail in launch order; use xcd_remap, not "
                            "chiplet_swizzle");
    }
    if(s->split_k < 1)
        ROCKE_SPEC_FAIL(reason, reason_cap, "split_k must be >= 1 (got %d)", s->split_k);
    if(s->epilogue == NULL || strcmp(s->epilogue, "cshuffle") != 0)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "fwd split_k > 1 needs the cshuffle epilogue (atomic store)");
    if(s->unroll_k || s->async_dma)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "fwd split_k > 1 needs the single-tile K loop (no unroll_k / async_dma)");
    if(s->group_merge > 1)
        ROCKE_SPEC_FAIL(reason, reason_cap, "fwd split_k > 1 does not support group_merge");
    if(rocke_conv_problem_is_pointwise(&s->problem))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "fwd split_k > 1 does not support the pointwise fast path");
    const char* dd = s->dtype_d ? s->dtype_d : "fp16";
    if(strcmp(dd, "fp32") != 0 && strcmp(dd, "bf16") != 0 && strcmp(dd, "fp16") != 0)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "fwd split_k > 1 needs dtype_d fp32/bf16/fp16 (got %s)", dd);
    if(strcmp(dd, "fp32") != 0 && rocke_conv_problem_kpg(&s->problem) % 2)
        ROCKE_SPEC_FAIL(reason, reason_cap, "fwd split_k > 1 with a 16-bit D needs even kpg");
    if(!rocke_conv_acc_epilogue_is_identity(&s->acc_epilogue))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "fwd split_k > 1 does not support an accumulator epilogue");
    return true;
}

/* _fwd_kloop_conflict(spec) for the knobs the C port carries: false (with the
 * reason) when Python's would return a non-empty string. Shared by validate
 * and is_valid_spec, as in Python. */
bool rocke_conv_fwd_kloop_conflict_ok(const rocke_implicit_gemm_conv_spec_t* s,
                                      char* reason,
                                      size_t reason_cap)
{
    if(s->xcd_remap < 0)
        ROCKE_SPEC_FAIL(reason, reason_cap, "xcd_remap must be >= 0");
    /* _fwd_kloop_sched_conflict */
    if(s->uk_nopad && !s->uniform_k_decode)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "uk_nopad drops the bounds checks of the uniform_k_decode loop only");
    if(s->uk_nopad && s->uk_xhalo)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "uk_nopad is a uniform_k_decode loop variant; the x-halo loop has its own");
    if(s->lds_ahead || s->defer_mfma || s->vmem_interleave || s->defer_mfma_per_write)
    {
        if(s->wave_size != 64 || (s->pipeline && strcmp(s->pipeline, "wavelet") == 0)
           || s->async_dma)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "lds_ahead/defer_mfma/vmem_interleave schedule the sync wave64 "
                            "MFMA K loop");
        if(s->lds_ahead && !s->reg_prefetch)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "lds_ahead is implemented in the reg_prefetch / prefetch_regs "
                            "loops only");
        if(s->defer_mfma < 0 || s->vmem_interleave < 0)
            ROCKE_SPEC_FAIL(reason, reason_cap, "defer_mfma and vmem_interleave must be >= 0");
        if(s->defer_mfma_per_write
           && (s->defer_mfma_per_write < 0 || !s->defer_mfma || s->uk_xhalo))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "defer_mfma_per_write shapes the rpf1 loop's defer_mfma store phase");
        if(s->defer_mfma)
        {
            if(s->reg_prefetch != 1)
                ROCKE_SPEC_FAIL(reason,
                                reason_cap,
                                "defer_mfma is implemented in the reg_prefetch=1 loop only");
            const int kk_ = s->tile_k / s->warp_tile_k;
            if(s->defer_mfma > kk_ || (s->defer_mfma == kk_ && !s->uk_xhalo))
                ROCKE_SPEC_FAIL(reason,
                                reason_cap,
                                "defer_mfma must leave at least one kk step before the barrier");
        }
    }
    if(s->vmem_interleave)
    {
        if(!(s->reg_prefetch == 1 || s->reg_prefetch == 2))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "vmem_interleave is implemented in the reg_prefetch and "
                            "single-buffer prefetch_regs loops only");
        const bool hints
            = s->pipeline != NULL
              && (strcmp(s->pipeline, "compv3") == 0 || strcmp(s->pipeline, "compv4") == 0);
        if(!(hints || s->uk_xhalo || s->rpf_pingpong))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "vmem_interleave needs a hint-emitting pipeline (compv3/compv4)");
    }
    if(s->xcd_remap && s->chiplet_swizzle)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "xcd_remap and chiplet_swizzle both remap the grid; set one");
    if(s->m_band < 0 || (s->m_band && !s->xcd_remap))
        ROCKE_SPEC_FAIL(reason, reason_cap, "m_band needs xcd_remap");
    const bool kloops = s->uniform_k_decode || s->reg_prefetch != 0;
    if(s->lds_xor)
    {
        if(!kloops)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "lds_xor is implemented in the uniform_k_decode / reg_prefetch "
                            "and single-buffer prefetch_regs loops only");
        if(s->tile_k < 32 || s->lds_layout != NULL || (s->has_lds_k_pad && s->lds_k_pad))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "lds_xor needs tile_k >= 32 and the default (unpadded) LDS layout");
    }
    if(s->uk_tap_fast && !(s->uniform_k_decode && s->problem.is_3d))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "uk_tap_fast reorders the 3-D uniform_k_decode loop only");
    if(s->uk_chunk_group)
    {
        const int g = s->uk_chunk_group;
        if(!s->uk_tap_fast)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "uk_chunk_group groups the chunks of the uk_tap_fast order only");
        if(g < 2 || (g & (g - 1)))
            ROCKE_SPEC_FAIL(reason, reason_cap, "uk_chunk_group must be a power of two >= 2");
        if(s->split_k > 1 && !(s->uk_nopad && s->rpf_pingpong))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "uk_chunk_group with split_k: the uk_nopad rpf_pingpong loops only");
        if(s->split_k > 1 && s->split_streamk)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "uk_chunk_group with split_k: not with stream-K / x-halo");
    }
    if(s->rpf_setprio && (!(s->reg_prefetch == 1 || s->reg_prefetch == 2) || s->rpf_setprio > 3))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "rpf_setprio (1..3) is implemented in the reg_prefetch and "
                        "single-buffer prefetch_regs loops");
    if(s->rpf_pingpong)
    {
        const int nw = s->warp_m * s->warp_n;
        /* 2 / 3 issued the [mem A] barrier without waiting for the
         * outstanding LDS reads: not built. */
        if(s->rpf_pingpong != 1 && s->rpf_pingpong != 4 && s->rpf_pingpong != 5)
            ROCKE_SPEC_FAIL(reason, reason_cap, "rpf_pingpong must be 0, 1, 4 or 5");
        if((s->rpf_pingpong == 5) != (s->vmem_interleave != 0))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "rpf_pingpong=5 places its loads one per vmem_interleave MFMAs "
                            "(and only it)");
        const int half_mf = (s->tile_k / s->warp_tile_k) * (s->tile_m / s->warp_m / s->warp_tile_m)
                            * (s->tile_n / s->warp_n / s->warp_tile_n) / 2;
        if(s->pp_pre_mfma > half_mf)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "pp_pre_mfma must not exceed a compute phase's MFMAs");
        if(s->rpf_pingpong >= 4 && !s->lds_xor)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "rpf_pingpong>=4 carries the staged tile in the lds_xor store form");
        if(!(s->uniform_k_decode && s->reg_prefetch == 1))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "rpf_pingpong is implemented in the uniform_k_decode + "
                            "reg_prefetch=1 loop only");
        if(nw != 8)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "rpf_pingpong pairs the two waves of each SIMD: it needs 8 waves");
        if(s->lds_ahead || s->defer_mfma || s->rpf_fetch_late || s->rpf_lds_barrier
           || (s->uk_xhalo && s->rpf_pingpong < 4))
            ROCKE_SPEC_FAIL(
                reason,
                reason_cap,
                "rpf_pingpong has its own schedule (no lah/dfr/vmi/flate/lbar/adir/uxh)");
    }
    if(s->pp_b_double)
    {
        const int kk = s->warp_tile_k ? s->tile_k / s->warp_tile_k : 1;
        const bool ok
            = s->rpf_pingpong
              && ((s->lds_kpack_read && (kk / 2) % 2 == 0) || (!s->lds_kpack_read && kk % 2 == 0));
        if(!ok)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "pp_b_double: the plain rpf_pingpong loop with k-packed reads and an "
                            "even number of kk pairs per half");
    }
    {
        const int mc = s->cshuffle_m_chunks;
        if(mc != 1)
        {
            const int mpw = s->tile_m / s->warp_m / s->warp_tile_m;
            if(mc < 1 || s->epilogue == NULL || strcmp(s->epilogue, "cshuffle") != 0
               || s->dtype_d == NULL || strcmp(s->dtype_d, "bf16") != 0 || s->wave_size != 64
               || (s->pipeline && strcmp(s->pipeline, "wavelet") == 0) || mpw % mc)
                ROCKE_SPEC_FAIL(reason,
                                reason_cap,
                                "cshuffle_m_chunks needs the bf16 wave64 MFMA cshuffle epilogue "
                                "and must divide the MFMAs per warp along M");
            if(s->split_k > 1 && s->warp_n > 2 && !s->split_atomic_pairs)
                ROCKE_SPEC_FAIL(reason,
                                reason_cap,
                                "cshuffle_m_chunks with split_k is verified for warp_n <= 2 only");
        }
    }
    if(s->epi_lds_barriers && (s->epilogue == NULL || strcmp(s->epilogue, "cshuffle") != 0))
        ROCKE_SPEC_FAIL(reason, reason_cap, "epi_lds_barriers shapes the cshuffle epilogue");
    if(s->pp_pre_mfma && !s->rpf_pingpong)
        ROCKE_SPEC_FAIL(reason, reason_cap, "pp_pre_mfma shapes the rpf_pingpong loop");
    if(s->pp_end_guard && !(s->rpf_pingpong && !s->uk_xhalo))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "pp_end_guard masks the plain rpf_pingpong loop's prefetch past its end");
    if(s->pp_split_fetch
       && !(s->pp_split_fetch >= 1 && s->pp_split_fetch <= 10 && s->rpf_pingpong == 5))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "pp_split_fetch (1-10) shapes the plain rpf_pingpong 5 loop");
    if(s->pp_split_fetch >= 5 && s->pp_split_fetch <= 9)
        ROCKE_SPEC_FAIL(reason, reason_cap, "pp_split_fetch 5-9 are not ported to the C engine");
    if(s->rpf_fetch_late && (s->reg_prefetch != 1 || s->vmem_interleave))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "rpf_fetch_late is implemented in the reg_prefetch=1 loop without "
                        "vmem_interleave");
    if(s->rpf_lds_barrier && (s->reg_prefetch != 1 || s->defer_mfma))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "rpf_lds_barrier is implemented in the reg_prefetch=1 loop only "
                        "(defer_mfma and a_direct already use LDS-only barriers)");
    if(s->rpf_fetch_late && s->uk_xhalo)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "uk_xhalo does not combine with a_direct or rpf_fetch_late");
    if(s->sched_strategy < 0 || s->sched_strategy > 5)
        ROCKE_SPEC_FAIL(reason, reason_cap, "sched_strategy must be 0..5");
    if(s->pp_pre_mfma < 0)
        ROCKE_SPEC_FAIL(reason, reason_cap, "pp_pre_mfma must be >= 0");
    if(s->uk_xhalo && s->split_k > 1)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "uk_xhalo does not combine with split_k (the slices run the uk loop)");
    if(s->uk_xhalo)
    {
        if(s->uk_xhalo < 0 || s->uk_xhalo % 4)
            ROCKE_SPEC_FAIL(reason, reason_cap, "uk_xhalo must be a positive multiple of 4");
        if(!(s->uniform_k_decode && s->reg_prefetch == 1 && s->lds_xor && s->problem.is_3d))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "uk_xhalo is implemented in the 3-D uniform_k_decode + "
                            "reg_prefetch=1 lds_xor loop only");
        /* C port: the wave-private DMA staging form only (Python-only otherwise). */
        const bool plain_ok = s->fxh_dma == 0 && !s->xh_yring;
        if((s->fxh_dma < 1000 && !plain_ok) || s->rpf_pingpong || s->xh_yring / 10 == 2)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "uk_xhalo: the C port carries the plain loop (no xh_yring) and the "
                            "fxh_dma >= 1000 loop only");
    }
    if(s->rpf_pingpong && s->uk_xhalo && s->rpf_pingpong < 4)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "rpf_pingpong has its own schedule (no lah/dfr/vmi/flate/lbar/adir/uxh)");
    if(s->xh_wait_smem && !s->uk_xhalo)
        ROCKE_SPEC_FAIL(reason, reason_cap, "xh_wait_smem shapes the uk_xhalo loop");
    {
        const char* dd = s->dtype_d ? s->dtype_d : "fp16";
        if(s->epi_quad_xpose
           && !(s->epilogue && strcmp(s->epilogue, "cshuffle") == 0 && s->split_k <= 1
                && s->wave_size == 64 && !(s->pipeline && strcmp(s->pipeline, "wavelet") == 0)
                && s->warp_tile_m == 16 && s->warp_tile_n == 16
                && (strcmp(dd, "bf16") == 0 || strcmp(dd, "fp16") == 0)))
            ROCKE_SPEC_FAIL(
                reason,
                reason_cap,
                "epi_quad_xpose replaces the unsplit wave64 cshuffle store of the 16x16 "
                "MFMA atom (bf16/f16 output)");
        if(s->epi_quad_xpose < 0 || s->epi_quad_xpose > 4
           || (s->epi_quad_xpose >= 2
               && ((s->tile_n / s->warp_n) % 32 || !s->uniform_k_decode || s->reg_prefetch != 1
                   || s->rpf_pingpong)))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "epi_quad_xpose is 1..4 (2-4: the uniform_k_decode reg_prefetch=1 "
                            "loops, an even number of N atoms per wave)");
    }
    if(s->xh_stride_m)
    {
        const int mpw = s->tile_m / s->warp_m / s->warp_tile_m;
        if(!(s->uk_xhalo && s->uk_xhalo % 4 == 0
             && (s->epi_quad_xpose == 3 || s->epi_quad_xpose == 4) && !s->rpf_pingpong && mpw >= 2))
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "xh_stride_m needs uk_xhalo (a multiple of 4), epi_quad_xpose 3/4, "
                            "mfmas_per_warp_m >= 2 and no xh_dpp / rpf_pingpong");
    }
    /* (13-15 and >= 3000 would decode as other values' schedules.) */
    if(s->fxh_dma < 0 || (s->fxh_dma >= 13 && s->fxh_dma <= 15) || s->fxh_dma >= 3000)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "fxh_dma is 1-12, 16-999, 1000 + n or 2000 + n (n < 1000)");
    if((s->fxh_dma
        && !(s->xh_stride_m && s->lds_kpack_read && s->lds_xor && s->tile_k == 32 && !s->defer_mfma
             && !s->vmem_interleave && s->split_k <= 1)))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "fxh_dma needs xh_stride_m, lds_kpack_read, lds_xor, tile_k 32 and no "
                        "defer_mfma / vmem_interleave / split_k");
    if(s->fxh_dma >= 1000 && !(s->xh_wait_smem && s->warp_n == 1))
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "fxh_dma >= 1000 (wave-private A) needs xh_wait_smem and warp_n 1");
    if(s->xh_yring
       && !((s->xh_yring % 10 == 2 || s->xh_yring % 10 == 4) && s->xh_yring / 10 <= 2
            && s->fxh_dma >= 1000 && s->uk_tap_fast && !s->uk_chunk_group
            && s->warp_m % (s->xh_yring % 10) == 0))
        ROCKE_SPEC_FAIL(
            reason,
            reason_cap,
            "xh_yring (2 or 4 rows, + 10: early reload, + 20: also early ring rows) "
            "needs fxh_dma >= 1000, uk_tap_fast without chunk groups, warp_m %% rows == 0");
    if(s->xh_pad && !(s->uk_xhalo && s->fxh_dma >= 1000))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "xh_pad masks the wave-private x-halo DMA loop (fxh_dma >= 1000) only");
    if(s->lds_xor_rowkey && !(s->lds_xor && s->lds_kpack_read && s->tile_k == 32))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "lds_xor_rowkey re-keys the k-packed lds_xor swizzle of tile_k 32 only");
    if(s->lds_kpack_read)
    {
        if(!kloops)
            ROCKE_SPEC_FAIL(
                reason,
                reason_cap,
                "lds_kpack_read is implemented in the uniform_k_decode / reg_prefetch loops only");
        if(s->warp_tile_k == 0 || (s->tile_k / s->warp_tile_k) % 2)
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "lds_kpack_read needs an even number of kk steps per tile");
        /* One 16-byte read covers two kk steps of 4 k values per lane. */
        const char* da = s->dtype_a ? s->dtype_a : "fp16";
        if(s->mma_dtype != NULL || (strcmp(da, "bf16") != 0 && strcmp(da, "fp16") != 0)
           || s->warp_tile_m * s->warp_tile_k != 256)
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "lds_kpack_read needs a 16-bit MFMA atom of 4 k values per lane "
                            "(16x16x16 / 32x32x8)");
    }
    if(s->fb_skip_empty && !s->uniform_k_decode)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "fb_skip_empty guards the uniform_k_decode kernels' fallback loop");
    if(s->reg_prefetch < 0 || s->reg_prefetch > 2)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "reg_prefetch must be 0, 1 or 2, got %d", s->reg_prefetch);
    if(s->split_addr_k_decode
       && (!s->problem.is_3d || rocke_conv_problem_is_pointwise(&s->problem) || s->group_merge > 1))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "split_addr_k_decode is built on the 3-D split-addressing path "
                        "(no pointwise, no group_merge)");
    if(s->split_addr_k_decode && rocke_conv_problem_cpg(&s->problem) % s->tile_k)
        ROCKE_SPEC_FAIL(reason, reason_cap, "split_addr_k_decode needs cpg %% tile_k == 0");
    if(!kloops)
        return true;
    if(s->split_addr_k_decode)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "uniform_k_decode/reg_prefetch do not combine with prefetch_regs "
                        "or split_addr_k_decode; set one K-loop family");
    if(s->async_dma)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "uniform_k_decode/reg_prefetch rewrite the synchronous K loop; "
                        "async_dma has its own");
    if((s->pipeline != NULL && strcmp(s->pipeline, "wavelet") == 0) || s->wave_size != 64)
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "uniform_k_decode/reg_prefetch are wave64 MFMA K loops");
    if(s->unroll_k)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "reg_prefetch/uniform_k_decode replace the unroll_k loop; set one of them");
    if(s->group_merge > 1)
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "uniform_k_decode/reg_prefetch are not implemented with group_merge");
    if(s->uniform_k_decode && rocke_conv_problem_is_pointwise(&s->problem))
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "uniform_k_decode: the pointwise fast path has no filter tap to decode");
    return true;
}

bool rocke_implicit_gemm_conv_spec_validate(const rocke_implicit_gemm_conv_spec_t* s,
                                            char* reason,
                                            size_t reason_cap)
{
    int block_size;

    if(s == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    }

    /* spec.groups vs problem.groups consistency (Python PR #10064):
     *   if spec.groups != 1 and spec.groups != problem.groups: raise ValueError(...) */
    if(s->groups != 1 && s->groups != s->problem.groups)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "spec.groups=%d contradicts problem.groups=%d; "
                        "set them consistently (problem.groups is authoritative)",
                        s->groups,
                        s->problem.groups);
    }

    /* if tile_m % (warp_m * warp_tile_m) != 0: raise ValueError(...) */
    if((s->warp_m * s->warp_tile_m) == 0 || (s->tile_m % (s->warp_m * s->warp_tile_m)) != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "tile_m %d not divisible by warp_m * warp_tile_m (%d * %d)",
                        s->tile_m,
                        s->warp_m,
                        s->warp_tile_m);
    }
    /* if tile_n % (warp_n * warp_tile_n) != 0: raise ValueError(...) */
    if((s->warp_n * s->warp_tile_n) == 0 || (s->tile_n % (s->warp_n * s->warp_tile_n)) != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "tile_n %d not divisible by warp_n * warp_tile_n (%d * %d)",
                        s->tile_n,
                        s->warp_n,
                        s->warp_tile_n);
    }
    /* if tile_k % warp_tile_k != 0: raise ValueError(...) */
    if(s->warp_tile_k == 0 || (s->tile_k % s->warp_tile_k) != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "tile_k %d not divisible by warp_tile_k %d",
                        s->tile_k,
                        s->warp_tile_k);
    }
    /* if block_size > 1024: raise ValueError(...) */
    block_size = rocke_implicit_gemm_conv_spec_block_size(s);
    if(block_size > 1024)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "block_size %d > 1024", block_size);
    }
    /* _tf32_why = _fwd_tf32_reason(self); if _tf32_why: raise ValueError(_tf32_why) */
    if(rocke_conv_fwd_tf32_reason(s, NULL, reason, reason_cap))
    {
        return false;
    }
    /* _pgr_why = _fwd_prefetch_global_regs_conflict(self) */
    if(rocke_conv_fwd_prefetch_global_regs_reason(s, reason, reason_cap))
    {
        return false;
    }
    /* _patch_why = _fwd_patch_conflict(self) */
    if(rocke_conv_fwd_patch_reason(s, reason, reason_cap))
    {
        return false;
    }
    /* _dtl_why = _fwd_dtl_conflict(self) */
    if(rocke_conv_fwd_dtl_reason(s, NULL, reason, reason_cap))
    {
        return false;
    }

    /* layout = self.effective_lds_layout()   (runs layout.validate())
     * if async_dma: layout.validate_for_async()
     * Ported faithfully: effective_lds_layout derives the policy + validates it
     * (e.g. lds_k_pad < 0 -> "k_pad must be >= 0"), then the async-only assert
     * runs BEFORE the lds_k_pad guard below -- matching Python's ordering so an
     * async spec with lds_k_pad != 0 rejects with the validate_for_async message
     * ("async LDS layout must be packed: k_pad must be 0"), not the guard's. */
    {
        rocke_conv_lds_layout_t layout;
        if(!rocke_implicit_gemm_conv_spec_effective_lds_layout(s, &layout, reason, reason_cap))
        {
            return false;
        }
        if(s->async_dma && !rocke_conv_lds_layout_validate_for_async(&layout, reason, reason_cap))
        {
            return false;
        }
    }

    /* if async_dma and lds_k_pad not in (None, 0): raise ValueError(...) */
    if(s->async_dma && s->has_lds_k_pad && s->lds_k_pad != 0)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "async_dma requires lds_k_pad to be 0/None because "
                        "raw_ptr_buffer_load_lds writes a packed lane-contiguous tile");
    }

    /* if clamp_min is not None and clamp_max is not None and clamp_min > clamp_max:
     *     raise ValueError(...) */
    if(s->acc_epilogue.has_clamp_min && s->acc_epilogue.has_clamp_max
       && s->acc_epilogue.clamp_min > s->acc_epilogue.clamp_max)
    {
        char lo[48];
        char hi[48];
        rocke_conv_g(lo, sizeof(lo), s->acc_epilogue.clamp_min);
        rocke_conv_g(hi, sizeof(hi), s->acc_epilogue.clamp_max);
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "acc_epilogue clamp_min must be <= clamp_max (got %s > %s)",
                        lo,
                        hi);
    }

    /* Last, matching Python's ordering. The SAME gate also backs
     * rocke_implicit_gemm_conv_is_valid_spec -- two copies of a merge gate is
     * exactly how the dispatcher came to hand the builder a spec the builder
     * then rejected, so both delegate here. */
    if(!rocke_conv_fwd_group_merge_available(s, NULL, reason, reason_cap))
    {
        return false;
    }
    if(!rocke_conv_fwd_kloop_conflict_ok(s, reason, reason_cap))
    {
        return false;
    }
    if(!rocke_conv_fwd_split_atomic_ok(s, reason, reason_cap))
    {
        return false;
    }
    if(!rocke_conv_fwd_asplit_conflict_ok(s, reason, reason_cap))
    {
        return false;
    }

    return true;
}

/* ===================================================================== *
 *  is_valid_spec(spec, arch)   (Python lines 383-466)
 * ===================================================================== */

bool rocke_implicit_gemm_conv_is_valid_spec(const rocke_implicit_gemm_conv_spec_t* s,
                                            const char* arch,
                                            char* reason,
                                            size_t reason_cap)
{
    const rocke_archtarget_t* target;
    const rocke_arch_mma_catalog_t* mma;
    const char* family;
    int block_size;
    int mtpb;

    if(s == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "spec is NULL");
    }
    /* A NULL pipeline / epilogue (Python None) is a malformed spec, not a
     * request for the "mem" / "default" defaults: refused before any rule
     * reads them, as Python is_valid_spec does. */
    if(s->pipeline == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "pipeline must be set (got None)");
    }
    if(s->epilogue == NULL)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "epilogue must be set (got None)");
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }

    /* try: target = ArchTarget.from_gfx(arch) except KeyError as e: return False, str(e) */
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        /* Full Python str(KeyError) text, reproduced verbatim. */
        rocke_cspec__set_unknown_arch_reason(reason, reason_cap, arch);
        return false;
    }

    /* The TF32 gate validate() applies arch-free, here on the arch. */
    if(rocke_conv_fwd_tf32_reason(s, arch, reason, reason_cap))
    {
        return false;
    }

    /* Geometry divisibility (mirrors spec.validate). */
    if((s->warp_m * s->warp_tile_m) == 0 || (s->tile_m % (s->warp_m * s->warp_tile_m)) != 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "tile_m not divisible by warp_m * warp_tile_m");
    }
    if((s->warp_n * s->warp_tile_n) == 0 || (s->tile_n % (s->warp_n * s->warp_tile_n)) != 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "tile_n not divisible by warp_n * warp_tile_n");
    }
    if(s->warp_tile_k == 0 || (s->tile_k % s->warp_tile_k) != 0)
    {
        ROCKE_SPEC_FAIL(reason, reason_cap, "tile_k not divisible by warp_tile_k");
    }
    block_size = rocke_implicit_gemm_conv_spec_block_size(s);
    mtpb = rocke_archtarget_max_threads_per_block(target);
    if(block_size > mtpb)
    {
        ROCKE_SPEC_FAIL(
            reason, reason_cap, "block_size %d > %d (hardware cap) on %s", block_size, mtpb, arch);
    }
    /* Explicit vector widths fit one 16-byte per-lane access (Python:
     * vector_width_reason in is_valid_spec). */
    if(!rocke_conv_vector_width_ok(
           "a", s->has_vector_size_a, s->vector_size_a, s->dtype_a, reason, reason_cap)
       || !rocke_conv_vector_width_ok(
           "b", s->has_vector_size_b, s->vector_size_b, s->dtype_b, reason, reason_cap)
       || !rocke_conv_vector_width_ok(
           "c", s->has_vector_size_c, s->vector_size_c, s->dtype_d, reason, reason_cap))
    {
        return false;
    }

    /* The SAME gate that backs rocke_implicit_gemm_conv_spec_validate. Both
     * delegate here so the dispatcher cannot admit a spec the builder rejects.
     * Positioned to match Python is_valid_spec: after the block-size cap,
     * before the wave-size/catalog checks. */
    if(!rocke_conv_fwd_group_merge_available(s, arch, reason, reason_cap))
    {
        return false;
    }
    if(!rocke_conv_fwd_kloop_conflict_ok(s, reason, reason_cap))
    {
        return false;
    }

    /* family = "wmma" if target.wave_size == 32 else "mma" */
    family = (target->wave_size == 32) ? "wmma" : "mma";
    /* if spec.wave_size != target.wave_size: return False, ... */
    if(s->wave_size != target->wave_size)
    {
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "spec wave_size %d != %s wave_size %d",
                        s->wave_size,
                        arch,
                        target->wave_size);
    }

    /* MMA atom must be in the target's catalog for the requested dtype. The
     * catalog is asked for the MMA dtype, which differs from the storage dtype
     * only under TF32 compute (whose atom the gate above already checked). */
    {
        char a_scratch[32], b_scratch[32];
        const char* mma_a = rocke_conv_data_mma_operand(s->dtype_a, s->mma_dtype);
        const char* mma_b = rocke_conv_data_mma_operand(s->dtype_b, s->mma_dtype);
        const char* a_norm = rocke_normalize_dtype(mma_a, a_scratch, sizeof(a_scratch));
        const char* b_norm = rocke_normalize_dtype(mma_b, b_scratch, sizeof(b_scratch));
        mma = rocke_archtarget_mma(target);
        if(!rocke_mma_catalog_has_shape(
               mma, family, a_norm, b_norm, "fp32", s->warp_tile_m, s->warp_tile_n, s->warp_tile_k))
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "unsupported %s warp_tile (%d, %d, %d) on %s",
                            mma_a ? mma_a : "f16",
                            s->warp_tile_m,
                            s->warp_tile_n,
                            s->warp_tile_k,
                            arch);
        }
    }

    /* LDS budget: A/B staging (×2 for double-buffer) + optional cshuffle C.
     * Mirrors Python implicit_gemm_lds_bytes / is_valid_spec:
     *   _ab_dtype_bytes = 4 if dtype_a == "fp32" else 2
     *   _a_shape = effective_lds_layout().storage_shape(tile_m) = (tile_m, row_stride)
     *   _b_shape = effective_lds_layout().storage_shape(tile_n) = (tile_n, row_stride)
     *   _ab_bytes = (a_rows*a_cols + b_rows*b_cols) * _ab_dtype_bytes
     *   _double   = async_dma or unroll_k or dtl  (the builders' double_buffer; compv4
     *               alone runs the single-buffer loop and allocates one A/B tile)
     *   _ab_lds   = _ab_bytes * (2 if _double else 1)
     *   _c_lds    = tile_m * tile_n * _c_dtype_bytes  (if epilogue == "cshuffle")
     *   _total_lds = (ab_lds + c_lds) if cshuffle_no_alias else max(ab_lds, c_lds)
     *               (aliased default overlaps C onto A/B -> max; no-alias gives C
     *                its own bytes -> sum). Mirrors Python is_valid_spec. */
    {
        rocke_conv_lds_layout_t lds_layout;
        char lds_reason[256];
        int ab_dtype_bytes;
        int ab_bytes;
        int ab_lds;
        int c_lds;
        int total_lds;
        int double_buf;
        bool is_cshuffle;

        if(!rocke_implicit_gemm_conv_spec_effective_lds_layout(
               s, &lds_layout, lds_reason, sizeof(lds_reason)))
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "%s", lds_reason);
        }

        ab_dtype_bytes = (s->dtype_a && strcmp(s->dtype_a, "fp32") == 0) ? 4 : 2;
        /* storage_shape(rows) = (rows, row_stride) */
        ab_bytes = (rocke_conv_xhalo_a_rows(s) * lds_layout.row_stride
                    + rocke_conv_xhalo_b_rows(s) * lds_layout.row_stride)
                   * ab_dtype_bytes;

        /* Only async_dma, unroll_k, dtl (two DMA stages) and reg_prefetch=2 alternate between two
         * LDS buffers; "compv4" alone shares the single-buffer body (Python
         * _lds_budget). */
        double_buf = (s->async_dma || s->unroll_k || s->dtl || s->reg_prefetch == 2) ? 1 : 0;
        ab_lds = ab_bytes * (double_buf ? 2 : 1);
        if(s->pp_b_double)
            ab_lds += rocke_conv_xhalo_b_rows(s) * lds_layout.row_stride * ab_dtype_bytes;

        is_cshuffle = (s->epilogue && strcmp(s->epilogue, "cshuffle") == 0);
        {
            /* The two-stage split-K binary stages its fp32 partial tile,
             * whatever dtype_d is; the atomic split stages at dtype_d. */
            int c_dtype_bytes = ((s->dtype_d && strcmp(s->dtype_d, "fp32") == 0)
                                 || (s->split_k > 1 && !rocke_conv_fwd_split_k_atomic(s)))
                                    ? 4
                                    : 2;
            const int mch = s->cshuffle_m_chunks > 1 ? s->cshuffle_m_chunks : 1;
            c_lds = is_cshuffle ? (s->tile_m / mch * s->tile_n * c_dtype_bytes) : 0;
            /* split_det 3 stages its f32 partial tile through the same LDS. */
            if(s->split_det == 3 && rocke_conv_fwd_split_k_atomic(s) && is_cshuffle)
            {
                const int det_lds
                    = s->tile_m / rocke_conv_fwd_split_det_slab_m_chunks(s) * s->tile_n * 4;
                if(det_lds > c_lds)
                    c_lds = det_lds;
            }
            /* out_nchw: the transposed staging tile, tile_n rows of
             * tile_m + pad elements. */
            if(s->out_nchw && is_cshuffle)
                c_lds = s->tile_n * (s->tile_m + ROCKE_CSHUFFLE_M_MAJOR_LDS_PAD) * c_dtype_bytes;
        }
        {
            /* wavelet keeps A/B live across the whole scf_if_else, so the LDS
             * packer cannot alias C onto A/B even when cshuffle_no_alias=False. */
            int no_alias
                = s->cshuffle_no_alias || (s->pipeline && strcmp(s->pipeline, "wavelet") == 0);
            total_lds = no_alias ? (ab_lds + c_lds) : ((ab_lds > c_lds) ? ab_lds : c_lds);
        }

        if(!rocke_archtarget_fits_lds(target, (long)total_lds))
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "LDS budget %d bytes (A/B=%s%d, C=%d) > %d cap on %s",
                            total_lds,
                            double_buf ? "x2 " : "",
                            ab_bytes,
                            c_lds,
                            target->lds_capacity_bytes,
                            arch);
        }
    }

    /* _pgr_why = _fwd_prefetch_global_regs_conflict(spec), ahead of the WMMA gates. */
    if(rocke_conv_fwd_prefetch_global_regs_reason(s, reason, reason_cap))
    {
        return false;
    }
    /* _patch_why = _fwd_patch_conflict(spec) */
    if(rocke_conv_fwd_patch_reason(s, reason, reason_cap))
    {
        return false;
    }
    /* _dtl_why = _fwd_dtl_conflict(spec, arch) */
    if(rocke_conv_fwd_dtl_reason(s, arch, reason, reason_cap))
    {
        return false;
    }

    /* WMMA (RDNA wave32) narrow-subset gates. */
    if(strcmp(family, "wmma") == 0)
    {
        /* gfx11/gfx12 use 16x16x16; gfx1250 uses 16x16x32 (fp16/bf16) or 16x16x4 (fp32) */
        int is_16x16x4 = (s->warp_tile_m == 16 && s->warp_tile_n == 16 && s->warp_tile_k == 4);
        int is_16x16x16 = (s->warp_tile_m == 16 && s->warp_tile_n == 16 && s->warp_tile_k == 16);
        int is_16x16x32 = (s->warp_tile_m == 16 && s->warp_tile_n == 16 && s->warp_tile_k == 32);
        if(!is_16x16x4 && !is_16x16x16 && !is_16x16x32)
        {
            ROCKE_SPEC_FAIL(
                reason,
                reason_cap,
                "WMMA conv supports only 16x16x4, 16x16x16, or 16x16x32 (got (%d, %d, %d)) on %s",
                s->warp_tile_m,
                s->warp_tile_n,
                s->warp_tile_k,
                arch);
        }
        if(!(s->pipeline
             && (strcmp(s->pipeline, "mem") == 0 || strcmp(s->pipeline, "wavelet") == 0)))
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "WMMA conv supports only 'mem' or 'wavelet' pipeline (got '%s') on %s",
                            s->pipeline ? s->pipeline : "",
                            arch);
        }
        if(s->pipeline && strcmp(s->pipeline, "wavelet") == 0 && s->async_dma)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "pipeline='wavelet' is incompatible with async_dma=True on %s",
                            arch);
        }
        if(s->pipeline && strcmp(s->pipeline, "wavelet") == 0 && s->num_load_waves < 1)
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "pipeline='wavelet' requires num_load_waves >= 1");
        }
        if(!(s->epilogue
             && (strcmp(s->epilogue, "default") == 0 || strcmp(s->epilogue, "cshuffle") == 0)))
        {
            ROCKE_SPEC_FAIL(
                reason,
                reason_cap,
                "WMMA conv supports only 'default' or 'cshuffle' epilogue (got '%s') on %s",
                s->epilogue ? s->epilogue : "",
                arch);
        }
        if(s->async_dma)
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "WMMA conv does not support async_dma on %s", arch);
        }
        if(s->unroll_k)
        {
            ROCKE_SPEC_FAIL(reason, reason_cap, "WMMA conv does not support unroll_k on %s", arch);
        }
        if(s->chiplet_swizzle)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "WMMA conv does not support chiplet_swizzle on %s", arch);
        }
        if(s->prefetch_global_regs)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "WMMA conv does not support prefetch_global_regs on %s", arch);
        }
        /* grouped conv IS supported on WMMA: the grid-per-group index +
         * group-aware descriptor/epilogue are family-neutral (Python PR #10064). */
    }

    if(!rocke_conv_fwd_split_atomic_ok(s, reason, reason_cap))
        return false;
    /* The unsplit spec too: its split-K knobs are refused here, as validate
     * refuses them, not left for the build to find. */
    if(s->split_k == 1 && !s->split_k_cluster
       && !rocke_conv_fwd_asplit_conflict_ok(s, reason, reason_cap))
        return false;
    if(s->split_k != 1 || s->split_k_cluster)
    {
        if(rocke_conv_fwd_split_k_atomic(s) && !s->split_k_cluster)
        {
            /* The atomic split-K forward: the slices add into D (no
             * workspace); fwd_split_k_conflict judges it. */
            if(!rocke_conv_fwd_asplit_conflict_ok(s, reason, reason_cap))
                return false;
        }
        else if(!rocke_conv_fwd_split_k_available(s, family, arch, reason, reason_cap)
                || !conv_fwd_workspace_split_ok(s, reason, reason_cap))
        {
            return false;
        }
    }

    /* if spec.out_nchw: why = _fwd_out_nchw_reason(spec, arch) */
    if(s->out_nchw && rocke_conv_fwd_out_nchw_reason(s, family, reason, reason_cap))
    {
        return false;
    }

    /* The tile loaders (Python: the async_tile_loaders / _sync_load_vecs block
     * at the end of is_valid_spec). An explicit vector width, or the async
     * chunk width the tile admits, has to split the tile evenly over the
     * block's threads. The wavelet loaders pick their own width. */
    if(s->async_dma)
    {
        /* max_dwords is the arch's own buffer_load_lds width cap: CDNA3 moves
         * only a dword per lane, the b96/b128 forms arrived with CDNA4. An
         * over-wide one is not a compile error -- the backend aborts the
         * process -- so this gate and the builder's must agree. */
        const int cpg = rocke_conv_problem_cpg(&s->problem);
        const int max_dwords = rocke_archtarget_async_lds_max_dwords(target);
        rocke_async_tile_loader_t al;
        if(max_dwords < 1)
        {
            ROCKE_SPEC_FAIL(
                reason, reason_cap, "async_dma: %s has no DRAM->LDS DMA instruction", arch);
        }
        /* async_tile_loaders(spec, arch): elem_dtype=_ir_dtype(dtype_a / dtype_b),
         * whose ValueError (an unsupported dtype) the except also catches. */
        const rocke_type_t* ea = rocke_conv_ir_dtype_lookup(s->dtype_a);
        const rocke_type_t* eb = rocke_conv_ir_dtype_lookup(s->dtype_b);
        if(ea == NULL || eb == NULL
           || rocke_async_tile_loader_from_tile_typed(
                  s->tile_m, s->tile_k, block_size, s->wave_size, ea, max_dwords, cpg, &al)
                  != ROCKE_OK
           || rocke_async_tile_loader_from_tile_typed(
                  s->tile_n, s->tile_k, block_size, s->wave_size, eb, max_dwords, cpg, &al)
                  != ROCKE_OK)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "async_dma: no usable chunk width for the A/B tiles with "
                            "block_size %d and at most %d dword(s) per lane on %s",
                            block_size,
                            max_dwords,
                            arch);
        }
    }
    else if(!(s->pipeline && strcmp(s->pipeline, "wavelet") == 0))
    {
        const int def_vec = rocke_conv_default_load_vec(s);
        if(def_vec <= 0)
        {
            ROCKE_SPEC_FAIL(reason,
                            reason_cap,
                            "no usable load width for tile %dx%dx%d with block_size %d",
                            s->tile_m,
                            s->tile_n,
                            s->tile_k,
                            block_size);
        }
        const int vec_a = s->has_vector_size_a ? s->vector_size_a : def_vec;
        const int vec_b
            = s->has_vector_size_b ? s->vector_size_b : rocke_conv_default_load_vec_b(s);
        if(!rocke_conv_coalesced_load_ok(
               "A", s->tile_m, s->tile_k, block_size, vec_a, reason, reason_cap)
           || !rocke_conv_coalesced_load_ok(
               "B", s->tile_n, s->tile_k, block_size, vec_b, reason, reason_cap))
        {
            return false;
        }
    }

    if(reason != NULL && reason_cap > 0)
    {
        snprintf(reason, reason_cap, "ok");
    }
    return true;
}

/* ===================================================================== *
 *  _conv_mma_family(arch)   (Python lines 469-472)
 * ===================================================================== */

const char* rocke_conv_mma_family(const char* arch)
{
    /* return "wmma" if ArchTarget.from_gfx(arch).wave_size == 32 else "mma" */
    const rocke_archtarget_t* target;
    if(arch == NULL)
    {
        arch = "gfx950";
    }
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        /* Python would raise KeyError before the wave-size compare; there is no
         * builder here, so fall back to the wave64 default family. */
        return "mma";
    }
    return (target->wave_size == 32) ? "wmma" : "mma";
}

/* ===================================================================== *
 *  _resolve_conv_op(spec, arch)   (Python lines 475-501)
 * ===================================================================== */

const rocke_mmaop_t* rocke_conv_resolve_op(rocke_ir_builder_t* b,
                                           const rocke_implicit_gemm_conv_spec_t* spec,
                                           const char* arch)
{
    const rocke_archtarget_t* target;
    const rocke_mmaop_t* op;

    if(b != NULL && !rocke_ir_builder_ok(b))
    {
        return NULL;
    }
    if(arch == NULL)
    {
        arch = "gfx950";
    }

    /* target = ArchTarget.from_gfx(arch) */
    target = rocke_archtarget_from_gfx(arch);
    if(target == NULL)
    {
        /* Python raises KeyError; surface a builder error. */
        if(b != NULL && b->status == ROCKE_OK)
        {
            b->status = ROCKE_ERR_KEY;
            snprintf(b->err, ROCKE_ERR_MSG_CAP, "unknown gfx target '%s'", arch);
        }
        return NULL;
    }

    /* op = target.mma.op_for_shape(family=_conv_mma_family(arch),
     *                              a=spec.data.mma_a, b=spec.data.mma_b, c="fp32",
     *                              m=warp_tile_m, n=warp_tile_n, k=warp_tile_k) */
    {
        char a_scratch[32], b_scratch[32];
        const char* a_norm
            = rocke_normalize_dtype(rocke_conv_data_mma_operand(spec->dtype_a, spec->mma_dtype),
                                    a_scratch,
                                    sizeof(a_scratch));
        const char* b_norm
            = rocke_normalize_dtype(rocke_conv_data_mma_operand(spec->dtype_b, spec->mma_dtype),
                                    b_scratch,
                                    sizeof(b_scratch));
        op = rocke_archtarget_op_for_shape(target,
                                           rocke_conv_mma_family(arch),
                                           a_norm,
                                           b_norm,
                                           "fp32",
                                           spec->warp_tile_m,
                                           spec->warp_tile_n,
                                           spec->warp_tile_k,
                                           nullptr);
    }
    if(op == NULL)
    {
        /* raise ValueError(f"no MMA atom for conv warp_tile (...) on {arch}") */
        if(b != NULL && b->status == ROCKE_OK)
        {
            b->status = ROCKE_ERR_VALUE;
            snprintf(b->err,
                     ROCKE_ERR_MSG_CAP,
                     "no MMA atom for conv warp_tile (%d,%d,%d) on %s",
                     spec->warp_tile_m,
                     spec->warp_tile_n,
                     spec->warp_tile_k,
                     arch);
        }
        return NULL;
    }
    return op;
}

/* ===================================================================== *
 *  Descriptor builders   (Python lines 509-629)
 * ===================================================================== */

struct rocke_tensor_descriptor* rocke_conv_make_a_descriptor(rocke_ir_builder_t* b,
                                                             const rocke_conv_problem_t* p,
                                                             bool decompose_m)
{
    /* 2-D DAG (groups == 1):
     *   if decompose_m: unmerge_magic('m'->[n,ho,wo],[N,Ho,Wo])
     *   embed(['ho','y']->'hi'), embed(['wo','x']->'wi'),
     *   unmerge_magic('k'->[y,x,c],[Y,X,C]), pad('y'), pad('x')
     *   naive('A_nhwc', [N,Hi,Wi,C])
     *
     * 2-D DAG (groups > 1): _a_channel_decode adds embed(['group','c_in_group']->'c')
     *   unmerge_magic('k'->[y,x,c_in_group],[Y,X,cpg]),
     *   embed(['group','c_in_group']->'c', strides=[cpg,1], lo=0, hi=C)
     *
     * 3-D: same with the extra depth unmerge/embed prepended and pad('z') added.
     *
     * Matches Python _a_channel_decode() + make_a_descriptor() exactly. The max
     * transform count is 9 (3-D grouped: unmerge_m + embed_do + embed_ho + embed_wo
     * + unmerge_k + embed_c + pad_z + pad_y + pad_x). */
    int Ho, Wo, Do;
    int cpg;
    int lengths[5];
    const char* coords[5];
    const char* into_m[4];
    const char* up_do[2];
    const char* up_ho[2];
    const char* up_wo[2];
    const char* into_k[4];
    const char* up_grp[2];
    int dims_m[4];
    int strides_do[2];
    int strides_ho[2];
    int strides_wo[2];
    int dims_k[4];
    int strides_grp[2];
    const rocke_transform_t* xforms[9];
    int n_x = 0;
    rocke_tensor_descriptor_t* desc;
    bool is3d;
    bool grouped;

    if(b == NULL || !rocke_ir_builder_ok(b) || p == NULL)
    {
        return NULL;
    }

    is3d = p->is_3d;
    grouped = (p->groups > 1);
    cpg = rocke_conv_problem_cpg(p);
    Ho = rocke_conv_problem_ho(p);
    Wo = rocke_conv_problem_wo(p);
    Do = rocke_conv_problem_do(p);

    if(is3d)
    {
        if(decompose_m)
        {
            into_m[0] = "n";
            into_m[1] = "do";
            into_m[2] = "ho";
            into_m[3] = "wo";
            dims_m[0] = p->N;
            dims_m[1] = Do;
            dims_m[2] = Ho;
            dims_m[3] = Wo;
            xforms[n_x] = rocke_unmerge_magic(b, "m", into_m, 4, dims_m);
            if(xforms[n_x] == NULL)
            {
                return NULL;
            }
            n_x++;
        }
        /* embed(['do','z'] -> 'di', strides=[sD,dD], offset=-pD, lo=0, hi=Di) */
        up_do[0] = "do";
        up_do[1] = "z";
        strides_do[0] = p->sD;
        strides_do[1] = p->dD;
        xforms[n_x] = rocke_embed_bounded(b, up_do, 2, "di", strides_do, -p->pD, 0, p->Di);
        if(xforms[n_x] == NULL)
        {
            return NULL;
        }
        n_x++;
    }
    else if(decompose_m)
    {
        into_m[0] = "n";
        into_m[1] = "ho";
        into_m[2] = "wo";
        dims_m[0] = p->N;
        dims_m[1] = Ho;
        dims_m[2] = Wo;
        xforms[n_x] = rocke_unmerge_magic(b, "m", into_m, 3, dims_m);
        if(xforms[n_x] == NULL)
        {
            return NULL;
        }
        n_x++;
    }

    /* embed(['ho','y'] -> 'hi', strides=[sH,dH], offset=-pH, lo=0, hi=Hi) */
    up_ho[0] = "ho";
    up_ho[1] = "y";
    strides_ho[0] = p->sH;
    strides_ho[1] = p->dH;
    xforms[n_x] = rocke_embed_bounded(b, up_ho, 2, "hi", strides_ho, -p->pH, 0, p->Hi);
    if(xforms[n_x] == NULL)
    {
        return NULL;
    }
    n_x++;

    /* embed(['wo','x'] -> 'wi', strides=[sW,dW], offset=-pW, lo=0, hi=Wi) */
    up_wo[0] = "wo";
    up_wo[1] = "x";
    strides_wo[0] = p->sW;
    strides_wo[1] = p->dW;
    xforms[n_x] = rocke_embed_bounded(b, up_wo, 2, "wi", strides_wo, -p->pW, 0, p->Wi);
    if(xforms[n_x] == NULL)
    {
        return NULL;
    }
    n_x++;

    /* _a_channel_decode: unmerge_magic('k' -> [z,]y,x,[c_in_group|c], dims=[Z,]Y,X,[cpg|C])
     * For grouped conv the last dim is cpg; for groups==1 it is C (byte-identical). */
    if(is3d)
    {
        into_k[0] = "z";
        into_k[1] = "y";
        into_k[2] = "x";
        into_k[3] = grouped ? "c_in_group" : "c";
        dims_k[0] = p->Z;
        dims_k[1] = p->Y;
        dims_k[2] = p->X;
        dims_k[3] = cpg;
        xforms[n_x] = rocke_unmerge_magic(b, "k", into_k, 4, dims_k);
    }
    else
    {
        into_k[0] = "y";
        into_k[1] = "x";
        into_k[2] = grouped ? "c_in_group" : "c";
        dims_k[0] = p->Y;
        dims_k[1] = p->X;
        dims_k[2] = cpg;
        xforms[n_x] = rocke_unmerge_magic(b, "k", into_k, 3, dims_k);
    }
    if(xforms[n_x] == NULL)
    {
        return NULL;
    }
    n_x++;

    /* _a_channel_decode grouped path: embed(['group','c_in_group']->'c',
     * strides=[cpg,1], offset=0, lo=0, hi=C). Absent for groups==1. */
    if(grouped)
    {
        up_grp[0] = "group";
        up_grp[1] = "c_in_group";
        strides_grp[0] = cpg;
        strides_grp[1] = 1;
        xforms[n_x] = rocke_embed_bounded(b, up_grp, 2, "c", strides_grp, 0, 0, p->C);
        if(xforms[n_x] == NULL)
        {
            return NULL;
        }
        n_x++;
    }

    if(is3d)
    {
        /* pad('z', lo=0, hi=Z) */
        xforms[n_x] = rocke_pad(b, "z", 0, p->Z);
        if(xforms[n_x] == NULL)
        {
            return NULL;
        }
        n_x++;
    }

    /* pad('y', lo=0, hi=Y) */
    xforms[n_x] = rocke_pad(b, "y", 0, p->Y);
    if(xforms[n_x] == NULL)
    {
        return NULL;
    }
    n_x++;

    /* pad('x', lo=0, hi=X) */
    xforms[n_x] = rocke_pad(b, "x", 0, p->X);
    if(xforms[n_x] == NULL)
    {
        return NULL;
    }
    n_x++;

    if(is3d)
    {
        lengths[0] = p->N;
        lengths[1] = p->Di;
        lengths[2] = p->Hi;
        lengths[3] = p->Wi;
        lengths[4] = p->C;
        coords[0] = "n";
        coords[1] = "di";
        coords[2] = "hi";
        coords[3] = "wi";
        coords[4] = "c";
        desc = rocke_tensor_descriptor_naive(b, "A_ndhwc", lengths, 5, NULL, coords, 5);
    }
    else
    {
        lengths[0] = p->N;
        lengths[1] = p->Hi;
        lengths[2] = p->Wi;
        lengths[3] = p->C;
        coords[0] = "n";
        coords[1] = "hi";
        coords[2] = "wi";
        coords[3] = "c";
        desc = rocke_tensor_descriptor_naive(b, "A_nhwc", lengths, 4, NULL, coords, 4);
    }
    if(desc == NULL)
    {
        return NULL;
    }
    return rocke_tensor_descriptor_transform(b, desc, xforms, n_x);
}

struct rocke_tensor_descriptor* rocke_conv_make_b_descriptor(rocke_ir_builder_t* b,
                                                             const rocke_conv_problem_t* p)
{
    /* 2-D: naive('B_kyxc', [K,Y,X,cpg], coords=['k_out','y','x','c']).transform(
     *        unmerge_magic('k_gemm'->[y,x,c],[Y,X,cpg]), pad('y'), pad('x'))
     * 3-D: naive('B_kzyxc', [K,Z,Y,X,cpg], ...).transform(
     *        unmerge_magic('k_gemm'->[z,y,x,c],[Z,Y,X,cpg]), pad('z'),pad('y'),pad('x'))
     *
     * Weight is stored per-group: the channel extent is cpg = C/groups (== C when
     * groups==1 -> byte-identical). The absolute output filter k_out = g*kpg + n
     * is threaded in by the caller (b_descriptor folds the group base). */
    int cpg = rocke_conv_problem_cpg(p);
    int lengths[5];
    const char* coords[5];
    const char* into_k[4];
    int dims_k[4];
    const rocke_transform_t* xforms[4];
    int n_x = 0;
    rocke_tensor_descriptor_t* desc;

    if(b == NULL || !rocke_ir_builder_ok(b) || p == NULL)
    {
        return NULL;
    }

    if(p->is_3d)
    {
        into_k[0] = "z";
        into_k[1] = "y";
        into_k[2] = "x";
        into_k[3] = "c";
        dims_k[0] = p->Z;
        dims_k[1] = p->Y;
        dims_k[2] = p->X;
        dims_k[3] = cpg;
        xforms[n_x] = rocke_unmerge_magic(b, "k_gemm", into_k, 4, dims_k);
        if(xforms[n_x] == NULL)
        {
            return NULL;
        }
        n_x++;
        xforms[n_x] = rocke_pad(b, "z", 0, p->Z);
        if(xforms[n_x] == NULL)
        {
            return NULL;
        }
        n_x++;
    }
    else
    {
        into_k[0] = "y";
        into_k[1] = "x";
        into_k[2] = "c";
        dims_k[0] = p->Y;
        dims_k[1] = p->X;
        dims_k[2] = cpg;
        xforms[n_x] = rocke_unmerge_magic(b, "k_gemm", into_k, 3, dims_k);
        if(xforms[n_x] == NULL)
        {
            return NULL;
        }
        n_x++;
    }
    xforms[n_x] = rocke_pad(b, "y", 0, p->Y);
    if(xforms[n_x] == NULL)
    {
        return NULL;
    }
    n_x++;
    xforms[n_x] = rocke_pad(b, "x", 0, p->X);
    if(xforms[n_x] == NULL)
    {
        return NULL;
    }
    n_x++;

    if(p->is_3d)
    {
        lengths[0] = p->K;
        lengths[1] = p->Z;
        lengths[2] = p->Y;
        lengths[3] = p->X;
        lengths[4] = cpg;
        coords[0] = "k_out";
        coords[1] = "z";
        coords[2] = "y";
        coords[3] = "x";
        coords[4] = "c";
        desc = rocke_tensor_descriptor_naive(b, "B_kzyxc", lengths, 5, NULL, coords, 5);
    }
    else
    {
        lengths[0] = p->K;
        lengths[1] = p->Y;
        lengths[2] = p->X;
        lengths[3] = cpg;
        coords[0] = "k_out";
        coords[1] = "y";
        coords[2] = "x";
        coords[3] = "c";
        desc = rocke_tensor_descriptor_naive(b, "B_kyxc", lengths, 4, NULL, coords, 4);
    }
    if(desc == NULL)
    {
        return NULL;
    }
    return rocke_tensor_descriptor_transform(b, desc, xforms, n_x);
}

struct rocke_tensor_descriptor* rocke_conv_make_d_descriptor(rocke_ir_builder_t* b,
                                                             const rocke_conv_problem_t* p)
{
    /* 2-D: naive('D_nhwk', [N,Ho,Wo,K], coords=['n','ho','wo','k_out']).transform(
     *        unmerge_magic('m'->[n,ho,wo],[N,Ho,Wo]))
     * 3-D: naive('D_ndhwk', [N,Do,Ho,Wo,K], coords=['n','do','ho','wo','k_out']).transform(
     *        unmerge_magic('m'->[n,do,ho,wo],[N,Do,Ho,Wo])) */
    int Ho, Wo, Do;
    int lengths[5];
    const char* coords[5];
    const char* into_m[4];
    int dims_m[4];
    const rocke_transform_t* xforms[1];
    rocke_tensor_descriptor_t* desc;

    if(b == NULL || !rocke_ir_builder_ok(b) || p == NULL)
    {
        return NULL;
    }

    Ho = rocke_conv_problem_ho(p);
    Wo = rocke_conv_problem_wo(p);
    Do = rocke_conv_problem_do(p);

    if(p->is_3d)
    {
        into_m[0] = "n";
        into_m[1] = "do";
        into_m[2] = "ho";
        into_m[3] = "wo";
        dims_m[0] = p->N;
        dims_m[1] = Do;
        dims_m[2] = Ho;
        dims_m[3] = Wo;
        xforms[0] = rocke_unmerge_magic(b, "m", into_m, 4, dims_m);
        if(xforms[0] == NULL)
        {
            return NULL;
        }
        lengths[0] = p->N;
        lengths[1] = Do;
        lengths[2] = Ho;
        lengths[3] = Wo;
        lengths[4] = p->K;
        coords[0] = "n";
        coords[1] = "do";
        coords[2] = "ho";
        coords[3] = "wo";
        coords[4] = "k_out";
        desc = rocke_tensor_descriptor_naive(b, "D_ndhwk", lengths, 5, NULL, coords, 5);
    }
    else
    {
        into_m[0] = "n";
        into_m[1] = "ho";
        into_m[2] = "wo";
        dims_m[0] = p->N;
        dims_m[1] = Ho;
        dims_m[2] = Wo;
        xforms[0] = rocke_unmerge_magic(b, "m", into_m, 3, dims_m);
        if(xforms[0] == NULL)
        {
            return NULL;
        }
        lengths[0] = p->N;
        lengths[1] = Ho;
        lengths[2] = Wo;
        lengths[3] = p->K;
        coords[0] = "n";
        coords[1] = "ho";
        coords[2] = "wo";
        coords[3] = "k_out";
        desc = rocke_tensor_descriptor_naive(b, "D_nhwk", lengths, 4, NULL, coords, 4);
    }
    if(desc == NULL)
    {
        return NULL;
    }
    return rocke_tensor_descriptor_transform(b, desc, xforms, 1);
}

/* ====================================================================== *
 * AOT runtime dynamic descriptor builders                                  *
 * Mirrors Python _make_a/b/d_descriptor_dynamic from                       *
 * kernels.common._conv_implicit_gemm_common                                *
 * ====================================================================== */

#include "rocke/instance_conv_implicit_gemm_internal.h"
/* rocke_conv_build_ctx_t has all the runtime param Values (p_N, p_Hi, ...) */

struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_a_descriptor_dynamic_opts(rocke_ir_builder_t* b,
                                              rocke_conv_build_ctx_t* ctx,
                                              bool decompose_m,
                                              const rocke_conv_dyn_desc_opts_t* opts)
{
    /* Mirrors Python _make_a_descriptor_dynamic:
     *   DynamicTensorDescriptor.create("A_nhwc",
     *       coord_names=["n","hi","wi","c"],
     *       strides=[p_A_stride_n, p_A_stride_hi, p_A_stride_wi, const_i32(1)])
     *   .transform(
     *       unmerge_magic_dynamic("m", into=["n","ho","wo"], ...),
     *       embed_dynamic(["ho","y"] -> "hi", ...),
     *       embed_dynamic(["wo","x"] -> "wi", ...),
     *       unmerge_magic_dynamic("k", into=["y","x","c"], ...),
     *       pad_dynamic("y"), pad_dynamic("x"))
     */
    const bool is_3d = ctx->params_is_3d;
    const char* coord_names_2d[4] = {"n", "hi", "wi", "c"};
    const char* coord_names_3d[5] = {"n", "di", "hi", "wi", "c"};
    const char** coord_names = is_3d ? coord_names_3d : coord_names_2d;
    const int n_coords = is_3d ? 5 : 4;
    rocke_value_t* strides[5];
    rocke_dynamic_tensor_descriptor_t* desc;

    /* Negated padding offsets, emitted first -- Python computes them at the
     * top of make_a_descriptor_dynamic, before the stride array, so anything
     * emitted ahead of them here shifts every later SSA id. p_pD_neg follows
     * the other two because Python only computes it inside the 3-D branch,
     * after the H/W pair. */
    ctx->p_pH_neg = rocke_b_sub(b, rocke_b_const_i32(b, 0), ctx->p_pH);
    ctx->p_pW_neg = rocke_b_sub(b, rocke_b_const_i32(b, 0), ctx->p_pW);
    if(is_3d)
    {
        ctx->p_pD_neg = rocke_b_sub(b, rocke_b_const_i32(b, 0), ctx->p_pD);
    }

    {
        int si = 0;
        strides[si++] = opts->stride_n;
        if(is_3d)
        {
            strides[si++] = opts->stride_di;
        }
        strides[si++] = opts->stride_hi;
        strides[si++] = opts->stride_wi;
        strides[si++] = rocke_b_const_i32(b, 1);
    }

    desc = rocke_tensor_descriptor_naive_dynamic(b, opts->name, coord_names, n_coords, strides);
    if(desc == NULL)
    {
        return NULL;
    }

    /* Build the transform chain. */
    {
        const rocke_transform_t* xforms[12];
        int n_x = 0;
        /* ctx->grouped carries the fwd merge override; wgrad/dgrad contexts
         * leave it unset, so keep the groups test alongside it. */
        bool grouped = ctx->grouped || (ctx->p->groups > 1);

        /* unmerge_magic_dynamic("m" -> ["n",["do",]"ho","wo"]) if decompose_m */
        if(decompose_m)
        {
            const char* into_m_2d[3] = {"n", "ho", "wo"};
            const char* into_m_3d[4] = {"n", "do", "ho", "wo"};
            rocke_magic_triple_t trips_m[3];
            int nt = 0;
            if(is_3d)
            {
                trips_m[nt].mult = opts->spatial_di.mult;
                trips_m[nt].shift = opts->spatial_di.shift;
                trips_m[nt].dim = ctx->p_Do;
                nt++;
            }
            trips_m[nt].mult = opts->spatial_hi.mult;
            trips_m[nt].shift = opts->spatial_hi.shift;
            trips_m[nt].dim = ctx->p_Ho;
            nt++;
            trips_m[nt].mult = opts->spatial_wi.mult;
            trips_m[nt].shift = opts->spatial_wi.shift;
            trips_m[nt].dim = ctx->p_Wo;
            nt++;
            xforms[n_x] = rocke_unmerge_magic_dynamic(
                b,
                (opts->spatial_upper != NULL) ? opts->spatial_upper : "m",
                is_3d ? into_m_3d : into_m_2d,
                nt + 1,
                trips_m);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }

        /* embed_dynamic(["do","z"] -> "di", strides=[p_sD, p_dD], offset=p_pD_neg,
         * lo=0, hi=p_Di) -- 3-D only, ahead of the H/W embeds. */
        if(is_3d)
        {
            const char* up_do[2] = {"do", "z"};
            rocke_value_t* strides_do[2] = {ctx->p_sD, ctx->p_dD};
            xforms[n_x] = rocke_embed_dynamic_lo_const(
                b, up_do, 2, "di", strides_do, ctx->p_pD_neg, 0, ctx->p_Di);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }

        /* embed_dynamic(["ho","y"] -> "hi", strides=[p_sH, p_dH], offset=p_pH_neg, lo=0, hi=p_Hi) */
        {
            const char* up_ho[2] = {"ho", "y"};
            rocke_value_t* strides_ho[2] = {ctx->p_sH, ctx->p_dH};
            xforms[n_x] = rocke_embed_dynamic_lo_const(
                b, up_ho, 2, "hi", strides_ho, ctx->p_pH_neg, 0, ctx->p_Hi);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }

        /* embed_dynamic(["wo","x"] -> "wi", strides=[p_sW, p_dW], offset=p_pW_neg, lo=0, hi=p_Wi) */
        {
            const char* up_wo[2] = {"wo", "x"};
            rocke_value_t* strides_wo[2] = {ctx->p_sW, ctx->p_dW};
            xforms[n_x] = rocke_embed_dynamic_lo_const(
                b, up_wo, 2, "wi", strides_wo, ctx->p_pW_neg, 0, ctx->p_Wi);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }

        /* unmerge_magic_dynamic("k" -> ["y","x","c"] or ["y","x","c_in_group"]) */
        {
            /* k -> [[z,] y, x, c] (ungrouped) or [[z,] y, x, c_in_group]. */
            const char* last = grouped ? "c_in_group" : "c";
            const char* into_k_2d[3] = {"y", "x", NULL};
            const char* into_k_3d[4] = {"z", "y", "x", NULL};
            rocke_magic_triple_t trips_k[3];
            int nt = 0;
            into_k_2d[2] = last;
            into_k_3d[3] = last;
            if(is_3d)
            {
                trips_k[nt].mult = opts->channel_y.mult;
                trips_k[nt].shift = opts->channel_y.shift;
                trips_k[nt].dim = ctx->p_Y;
                nt++;
            }
            trips_k[nt].mult = opts->channel_x.mult;
            trips_k[nt].shift = opts->channel_x.shift;
            trips_k[nt].dim = ctx->p_X;
            nt++;
            trips_k[nt].mult = opts->channel_c.mult;
            trips_k[nt].shift = opts->channel_c.shift;
            trips_k[nt].dim = ctx->p_cpg;
            nt++;
            xforms[n_x] = rocke_unmerge_magic_dynamic(
                b,
                (opts->channel_upper != NULL) ? opts->channel_upper : "k",
                is_3d ? into_k_3d : into_k_2d,
                nt + 1,
                trips_k);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }
        if(grouped)
        {

            /* embed_dynamic(["group","c_in_group"] -> "c", strides=[p_cpg,1],
             * offset=0, lo=0, hi=p_C). The literal 1 stride and the 0 offset
             * stay ints so the multiply is skipped and the constants are
             * emitted where Python emits them. */
            const char* up_grp[2] = {"group", "c_in_group"};
            rocke_value_t* strides_grp[2] = {ctx->p_cpg, NULL};
            const int strides_grp_c[2] = {0, 1};
            xforms[n_x] = rocke_embed_dynamic_mixed(
                b, up_grp, 2, "c", strides_grp, strides_grp_c, NULL, 0, 0, ctx->p_C);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }

        /* pad_dynamic("z", lo=0, hi=p_Z) -- 3-D only */
        if(is_3d)
        {
            xforms[n_x] = rocke_pad_dynamic_lo_const(b, "z", 0, ctx->p_Z);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }

        /* pad_dynamic("y", lo=0, hi=p_Y) */
        xforms[n_x] = rocke_pad_dynamic_lo_const(b, "y", 0, ctx->p_Y);
        if(!xforms[n_x])
        {
            return NULL;
        }
        n_x++;

        /* pad_dynamic("x", lo=0, hi=p_X) */
        xforms[n_x] = rocke_pad_dynamic_lo_const(b, "x", 0, ctx->p_X);
        if(!xforms[n_x])
        {
            return NULL;
        }
        n_x++;

        /* Apply the chain to the base descriptor. */
        rocke_tensor_descriptor_t* chained
            = rocke_tensor_descriptor_transform(b, &desc->base, xforms, n_x);
        if(!chained)
        {
            return NULL;
        }
        desc->base = *chained;
    }
    return desc;
}

/* Forward A descriptor: the p_A_stride_* slots and the m_/k_ magic families. */
struct rocke_dynamic_tensor_descriptor* rocke_conv_make_a_descriptor_dynamic(
    rocke_ir_builder_t* b, rocke_conv_build_ctx_t* ctx, bool decompose_m)
{
    rocke_conv_dyn_desc_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.name = ctx->params_is_3d ? "A_ndhwc" : "A_nhwc";
    opts.stride_n = ctx->p_A_stride_n;
    opts.stride_di = ctx->p_A_stride_di;
    opts.stride_hi = ctx->p_A_stride_hi;
    opts.stride_wi = ctx->p_A_stride_wi;
    opts.spatial_di.mult = ctx->p_magic_m_Do_mult;
    opts.spatial_di.shift = ctx->p_magic_m_Do_shift;
    opts.channel_y.mult = ctx->p_magic_k_Y_mult;
    opts.channel_y.shift = ctx->p_magic_k_Y_shift;
    opts.spatial_hi.mult = ctx->p_magic_m_Ho_mult;
    opts.spatial_hi.shift = ctx->p_magic_m_Ho_shift;
    opts.spatial_wi.mult = ctx->p_magic_m_Wo_mult;
    opts.spatial_wi.shift = ctx->p_magic_m_Wo_shift;
    opts.channel_x.mult = ctx->p_magic_k_X_mult;
    opts.channel_x.shift = ctx->p_magic_k_X_shift;
    opts.channel_c.mult = ctx->p_magic_k_cpg_mult;
    opts.channel_c.shift = ctx->p_magic_k_cpg_shift;
    return rocke_conv_make_a_descriptor_dynamic_opts(b, ctx, decompose_m, &opts);
}

struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_b_descriptor_dynamic_opts(rocke_ir_builder_t* b,
                                              const rocke_conv_build_ctx_t* ctx,
                                              const char* upper_name,
                                              const rocke_conv_dyn_desc_opts_t* opts)
{
    /* Mirrors Python _make_b_descriptor_dynamic:
     *   DynamicTensorDescriptor.create("B_kyxc",
     *       coord_names=["k_out","y","x","c"],
     *       strides=[p_B_stride_k, p_B_stride_y, p_B_stride_x, const_i32(1)])
     *   .transform(
     *       unmerge_magic_dynamic("k_gemm", into=["y","x","c"], ...),
     *       pad_dynamic("y"), pad_dynamic("x"))
     */
    const bool is_3d = ctx->params_is_3d;
    const char* coord_names_2d[4] = {"k_out", "y", "x", "c"};
    const char* coord_names_3d[5] = {"k_out", "z", "y", "x", "c"};
    const char** coord_names = is_3d ? coord_names_3d : coord_names_2d;
    const int n_coords = is_3d ? 5 : 4;
    rocke_value_t* strides[5];
    rocke_dynamic_tensor_descriptor_t* desc;

    {
        int si = 0;
        strides[si++] = opts->stride_n;
        if(is_3d)
        {
            strides[si++] = opts->stride_di;
        }
        strides[si++] = opts->stride_hi;
        strides[si++] = opts->stride_wi;
        strides[si++] = rocke_b_const_i32(b, 1);
    }

    desc = rocke_tensor_descriptor_naive_dynamic(b, opts->name, coord_names, n_coords, strides);
    if(!desc)
    {
        return NULL;
    }

    {
        const char* into_k_2d[3] = {"y", "x", "c"};
        const char* into_k_3d[4] = {"z", "y", "x", "c"};
        rocke_magic_triple_t trips[3];
        int nt = 0;
        if(is_3d)
        {
            trips[nt].mult = opts->channel_y.mult;
            trips[nt].shift = opts->channel_y.shift;
            trips[nt].dim = ctx->p_Y;
            nt++;
        }
        trips[nt].mult = opts->channel_x.mult;
        trips[nt].shift = opts->channel_x.shift;
        trips[nt].dim = ctx->p_X;
        nt++;
        trips[nt].mult = opts->channel_c.mult;
        trips[nt].shift = opts->channel_c.shift;
        trips[nt].dim = ctx->p_cpg;
        nt++;

        const rocke_transform_t* xforms[4];
        int n_x = 0;
        xforms[n_x] = rocke_unmerge_magic_dynamic(
            b, upper_name, is_3d ? into_k_3d : into_k_2d, nt + 1, trips);
        if(!xforms[n_x])
        {
            return NULL;
        }
        n_x++;
        if(is_3d)
        {
            xforms[n_x] = rocke_pad_dynamic_lo_const(b, "z", 0, ctx->p_Z);
            if(!xforms[n_x])
            {
                return NULL;
            }
            n_x++;
        }
        xforms[n_x] = rocke_pad_dynamic_lo_const(b, "y", 0, ctx->p_Y);
        if(!xforms[n_x])
        {
            return NULL;
        }
        n_x++;
        xforms[n_x] = rocke_pad_dynamic_lo_const(b, "x", 0, ctx->p_X);
        if(!xforms[n_x])
        {
            return NULL;
        }
        n_x++;

        rocke_tensor_descriptor_t* chained
            = rocke_tensor_descriptor_transform(b, &desc->base, xforms, n_x);
        if(!chained)
        {
            return NULL;
        }
        desc->base = *chained;
    }
    return desc;
}

/* wgrad dY descriptor: (k, m) -> NHWK with runtime dims.
 *
 * ``k`` is the wgrad reduction index over output positions, so it decomposes
 * exactly like the forward ``m``; ``m`` here is the output channel, which the
 * caller supplies group-absolute. The coord names are the forward A ones
 * ("m", "k") so the shared load phase can query it unchanged.
 */
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_dy_descriptor_dynamic(rocke_ir_builder_t* b,
                                          const rocke_conv_build_ctx_t* ctx,
                                          const rocke_conv_dyn_desc_opts_t* opts)
{
    const bool is_3d = ctx->params_is_3d;
    const char* coord_names_2d[4] = {"n", "ho", "wo", "m"};
    const char* coord_names_3d[5] = {"n", "do", "ho", "wo", "m"};
    const char** coord_names = is_3d ? coord_names_3d : coord_names_2d;
    const int n_coords = is_3d ? 5 : 4;
    rocke_value_t* strides[5];
    rocke_dynamic_tensor_descriptor_t* desc;

    {
        int si = 0;
        strides[si++] = opts->stride_n;
        if(is_3d)
        {
            strides[si++] = opts->stride_di;
        }
        strides[si++] = opts->stride_hi;
        strides[si++] = opts->stride_wi;
        strides[si++] = rocke_b_const_i32(b, 1);
    }

    desc = rocke_tensor_descriptor_naive_dynamic(b, opts->name, coord_names, n_coords, strides);
    if(!desc)
    {
        return NULL;
    }

    {
        const char* into_k_2d[3] = {"n", "ho", "wo"};
        const char* into_k_3d[4] = {"n", "do", "ho", "wo"};
        rocke_magic_triple_t trips[3];
        const rocke_transform_t* xforms[1];
        rocke_tensor_descriptor_t* chained;
        int nt = 0;

        if(is_3d)
        {
            trips[nt].mult = opts->spatial_di.mult;
            trips[nt].shift = opts->spatial_di.shift;
            trips[nt].dim = ctx->p_Do;
            nt++;
        }
        trips[nt].mult = opts->spatial_hi.mult;
        trips[nt].shift = opts->spatial_hi.shift;
        trips[nt].dim = ctx->p_Ho;
        nt++;
        trips[nt].mult = opts->spatial_wi.mult;
        trips[nt].shift = opts->spatial_wi.shift;
        trips[nt].dim = ctx->p_Wo;
        nt++;

        xforms[0]
            = rocke_unmerge_magic_dynamic(b, "k", is_3d ? into_k_3d : into_k_2d, nt + 1, trips);
        if(!xforms[0])
        {
            return NULL;
        }
        chained = rocke_tensor_descriptor_transform(b, &desc->base, xforms, 1);
        if(!chained)
        {
            return NULL;
        }
        desc->base = *chained;
    }
    return desc;
}

/* Forward B descriptor: the p_B_stride_* slots and the k_ magic family. */
struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_b_descriptor_dynamic(rocke_ir_builder_t* b, const rocke_conv_build_ctx_t* ctx)
{
    rocke_conv_dyn_desc_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.name = ctx->params_is_3d ? "B_kzyxc" : "B_kyxc";
    opts.stride_n = ctx->p_B_stride_k;
    opts.stride_di = ctx->p_B_stride_z;
    opts.stride_hi = ctx->p_B_stride_y;
    opts.stride_wi = ctx->p_B_stride_x;
    opts.channel_y.mult = ctx->p_magic_k_Y_mult;
    opts.channel_y.shift = ctx->p_magic_k_Y_shift;
    opts.channel_x.mult = ctx->p_magic_k_X_mult;
    opts.channel_x.shift = ctx->p_magic_k_X_shift;
    opts.channel_c.mult = ctx->p_magic_k_cpg_mult;
    opts.channel_c.shift = ctx->p_magic_k_cpg_shift;
    return rocke_conv_make_b_descriptor_dynamic_opts(b, ctx, "k_gemm", &opts);
}

struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_d_nchw_descriptor_dynamic(rocke_ir_builder_t* b,
                                              const rocke_conv_build_ctx_t* ctx)
{
    /* Mirrors Python's `if spec.out_nchw:` D descriptor:
     *   _hw = b.mul(p_Ho, p_Wo)
     *   DynamicTensorDescriptor.create("D_nkhw",
     *       coord_names=["n","ho","wo","k_out"],
     *       strides=[p_D_stride_n, p_Wo, const_i32(1), _hw])
     *   .transform(spatial_unmerge_dynamic(params, upper="m", prefix="m_"))
     */
    const char* coord_names[4] = {"n", "ho", "wo", "k_out"};
    const char* into_m[3] = {"n", "ho", "wo"};
    rocke_value_t* strides[4];
    rocke_dynamic_tensor_descriptor_t* desc;
    rocke_magic_triple_t trips[2];
    const rocke_transform_t* xforms[1];
    rocke_tensor_descriptor_t* chained;
    rocke_value_t* hw;

    if(ctx->params_is_3d)
    {
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "out_nchw: 2-D only");
        return NULL;
    }
    hw = rocke_b_mul(b, ctx->p_Ho, ctx->p_Wo);
    strides[0] = ctx->p_D_stride_n;
    strides[1] = ctx->p_Wo;
    strides[2] = rocke_b_const_i32(b, 1);
    strides[3] = hw;
    desc = rocke_tensor_descriptor_naive_dynamic(b, "D_nkhw", coord_names, 4, strides);
    if(!desc)
        return NULL;
    trips[0].mult = ctx->p_magic_m_Ho_mult;
    trips[0].shift = ctx->p_magic_m_Ho_shift;
    trips[0].dim = ctx->p_Ho;
    trips[1].mult = ctx->p_magic_m_Wo_mult;
    trips[1].shift = ctx->p_magic_m_Wo_shift;
    trips[1].dim = ctx->p_Wo;
    xforms[0] = rocke_unmerge_magic_dynamic(b, "m", into_m, 3, trips);
    if(!xforms[0])
        return NULL;
    chained = rocke_tensor_descriptor_transform(b, &desc->base, xforms, 1);
    if(!chained)
        return NULL;
    desc->base = *chained;
    return desc;
}

struct rocke_dynamic_tensor_descriptor*
    rocke_conv_make_d_descriptor_dynamic(rocke_ir_builder_t* b, const rocke_conv_build_ctx_t* ctx)
{
    /* Mirrors Python _make_d_descriptor_dynamic:
     *   DynamicTensorDescriptor.create("D_nhwk",
     *       coord_names=["n","ho","wo","k_out"],
     *       strides=[p_D_stride_n, p_D_stride_ho, p_D_stride_wo, const_i32(1)])
     *   .transform(unmerge_magic_dynamic("m", into=["n","ho","wo"], ...))
     */
    const bool is_3d = ctx->params_is_3d;
    const char* coord_names_2d[4] = {"n", "ho", "wo", "k_out"};
    const char* coord_names_3d[5] = {"n", "do", "ho", "wo", "k_out"};
    const char** coord_names = is_3d ? coord_names_3d : coord_names_2d;
    const int n_coords = is_3d ? 5 : 4;
    rocke_value_t* strides[5];
    rocke_dynamic_tensor_descriptor_t* desc;

    {
        int si = 0;
        strides[si++] = ctx->p_D_stride_n;
        if(is_3d)
        {
            strides[si++] = ctx->p_D_stride_do;
        }
        strides[si++] = ctx->p_D_stride_ho;
        strides[si++] = ctx->p_D_stride_wo;
        strides[si++] = rocke_b_const_i32(b, 1);
    }

    desc = rocke_tensor_descriptor_naive_dynamic(
        b, is_3d ? "D_ndhwk" : "D_nhwk", coord_names, n_coords, strides);
    if(!desc)
    {
        return NULL;
    }

    {
        const char* into_m_2d[3] = {"n", "ho", "wo"};
        const char* into_m_3d[4] = {"n", "do", "ho", "wo"};
        rocke_magic_triple_t trips[3];
        int nt = 0;
        if(is_3d)
        {
            trips[nt].mult = ctx->p_magic_m_Do_mult;
            trips[nt].shift = ctx->p_magic_m_Do_shift;
            trips[nt].dim = ctx->p_Do;
            nt++;
        }
        trips[nt].mult = ctx->p_magic_m_Ho_mult;
        trips[nt].shift = ctx->p_magic_m_Ho_shift;
        trips[nt].dim = ctx->p_Ho;
        nt++;
        trips[nt].mult = ctx->p_magic_m_Wo_mult;
        trips[nt].shift = ctx->p_magic_m_Wo_shift;
        trips[nt].dim = ctx->p_Wo;
        nt++;

        const rocke_transform_t* xforms[1];
        xforms[0]
            = rocke_unmerge_magic_dynamic(b, "m", is_3d ? into_m_3d : into_m_2d, nt + 1, trips);
        if(!xforms[0])
        {
            return NULL;
        }

        rocke_tensor_descriptor_t* chained
            = rocke_tensor_descriptor_transform(b, &desc->base, xforms, 1);
        if(!chained)
        {
            return NULL;
        }
        desc->base = *chained;
    }
    return desc;
}
