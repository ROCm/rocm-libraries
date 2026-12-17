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

#include "rocke/exact_int.h"
#include "rocke/instance_gemm_internal.h" /* ROCKE_GEMM_TDM_MAX_DEPTH, helpers */
#include "rocke/instance_gemm_universal.h"

#include <stdio.h>
#include <string.h>

#include <string>

#include "rocke/arch_target_internal.h" /* rocke_ati_gemm_caps */
#include "rocke/dtypes.h" /* rocke_dtype_info                   */
#include "rocke/helper_rocke.core.arch.h" /* rocke_archtarget_*, rocke_mmaop_* */
#include "rocke/helper_rocke.helpers.io.h" /* rocke_io_ir_type               */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, ...  */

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
    std::string part_pipe;
    char part_spk[32];
    const char* parts[5];
    char part_abeb[32];
    char part_tdm[32];
    std::string part_c;
    const char* flag_names[15];
    int flag_on[15];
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
    /* The trait strings are caller text of any length (Python joins them whole),
     * so this part is a std::string, not a fixed buffer. A NULL prints as
     * "(null)", as snprintf's %s did. An allocation failure is reported, not
     * thrown across this C entry. */
    try
    {
        const char* pl = tr->pipeline != NULL ? tr->pipeline : "(null)";
        const char* sc = tr->scheduler != NULL ? tr->scheduler : "(null)";
        const char* ep = tr->epilogue != NULL ? tr->epilogue : "(null)";
        part_pipe = std::string(pl) + "_" + sc + "_" + ep;
    }
    catch(...)
    {
        return ROCKE_ERR_OOM;
    }

    /* parts after the prefix (in Python positional order). */
    parts[0] = spec->data.dtype_a;
    parts[1] = part_t;
    parts[2] = part_w;
    parts[3] = part_wt;
    parts[4] = part_pipe.c_str();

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
    part_c = std::string("c") + (spec->data.dtype_c ? spec->data.dtype_c : "");
    flag_names[14] = part_c.c_str();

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

    return rocke_kernel_name_join(
        spec->name, parts, 5, flag_names, flag_on, 15, out, out_cap, NULL);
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
    if(strcmp(d->layout, "RCR") != 0)
    {
        if(reason != NULL && reason_cap > 0)
        {
            snprintf(reason,
                     reason_cap,
                     "UniversalGemmSpec only supports RCR layout, got '%s'",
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

/* _ab_lds_plan(spec, arch) -> (ab_single, db, two_buf). Pure ints/bools. */
static void ck_gemm_ab_lds_plan(const rocke_gemm_universal_spec_t* spec,
                                const rocke_archtarget_t* target,
                                rocke_exact::I128* out_ab_single,
                                bool* out_db,
                                bool* out_two_buf)
{
    const rocke_gemm_tile_spec_t* t = &spec->tile;
    rocke_exact::I128 ab_single;
    int lds_pad;
    rocke_exact::I128 lds_cap;
    bool db_fits_2wg;
    bool db;

    /* The LDS row is tile_k + lds_k_pad elements wide, not tile_k: the pad is
     * physically allocated on every row, which is how it breaks bank conflicts.
     * Charging only tile_k under-reserves by (lds_k_pad / tile_k) of the whole
     * AB region -- invisible at tdm_depth 1-2, but at depth >= 3 it is enough to
     * admit specs that then fail in the backend rather than being rejected
     * here. DirectToLDS allocates no pad. Mirrors _ab_lds_plan in
     * gemm_universal.py. Exact (rocke/exact_int.h, no __int128 so MSVC builds
     * it): Python's ints do not wrap. */
    lds_pad = spec->trait.direct_to_lds ? 0 : spec->trait.lds_k_pad;
    ab_single
        = rocke_exact::mul(rocke_exact::mul(rocke_exact::from_i64((int64_t)t->tile_m + t->tile_n),
                                            (int64_t)t->tile_k + lds_pad),
                           rocke_gemm_elem_bytes(spec));
    lds_cap = rocke_exact::from_i64((target != NULL) ? target->lds_capacity_bytes : 0);
    db_fits_2wg
        = rocke_exact::cmp(rocke_exact::mul(rocke_exact::mul(ab_single, 2), 2), lds_cap) <= 0;
    db = (strcmp(spec->trait.pipeline, "compv4") == 0)
         && (strcmp(spec->trait.epilogue, "cshuffle") != 0) && (!spec->trait.direct_to_lds)
         && db_fits_2wg;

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

static bool ck_gemm_validate(const rocke_gemm_universal_spec_t* spec,
                             const char* arch,
                             char* reason,
                             size_t reason_cap,
                             const char* block_size_exact)
{
    const rocke_archtarget_t* target;
    const rocke_gemm_tile_spec_t* t;
    const char* family;
    const char* a_name;
    const char* acc_name;
    int atom_m, atom_n, atom_k;
    rocke_exact::I128 expected_bs;
    rocke_exact::I128 ab_single;
    bool ab_dbl;
    rocke_exact::I128 ab_bytes;
    rocke_exact::I128 c_bytes;
    rocke_exact::I128 bytes_lds;
    rocke_exact::I128 threads;
    rocke_exact::I128 block_size; /* exact: spec->block_size, or the wide value */
    int64_t a_total; /* two C ints: fits 64 bits */
    int64_t b_total;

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
    /* A block_size no C int holds arrives as exact decimal text (spec->block_size
     * then holds its clamp): every comparison and every printed block_size below
     * uses the exact value. */
    block_size = rocke_exact::from_i64(spec->block_size);
    if(block_size_exact != NULL && !rocke_exact::from_decimal(block_size_exact, &block_size))
    {
        CK_GEMM_REJECT("block_size is past what the C++ engine can hold");
    }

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
            long long row_bytes = (long long)t->tile_k * rocke_gemm_elem_bytes(spec);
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
                CK_GEMM_REJECT("tdm needs a dword-multiple tile row (got %lldB)", row_bytes);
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
        /* floor(block_size / wave_size) < 4, exact. */
        const bool few_waves
            = block_size_exact != NULL
                  ? (spec->wave_size > 0
                         ? rocke_exact::cmp(block_size,
                                            rocke_exact::from_i64(4LL * spec->wave_size))
                               < 0
                         : rocke_exact::cmp(block_size,
                                            rocke_exact::from_i64(4LL * spec->wave_size))
                               > 0)
                  : (spec->block_size / spec->wave_size < 4);
        if(few_waves)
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
     * pipelines and the matmul-only default / cshuffle epilogues. */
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
        /* The direct-to-LDS loader copies whole tile_k rows and has no K mask:
         * refuse pad_k rather than emit a kernel that ignores it. */
        if(spec->trait.pad_k)
        {
            CK_GEMM_REJECT("pad_k=True, expected False with direct_to_lds: the direct-to-LDS "
                           "loader has no K mask (use direct_to_lds=False for a K that is not "
                           "a multiple of tile_k)");
        }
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

    /* Geometry divisibility. Python's `%` by a zero product is
     * ZeroDivisionError("integer modulo by zero"), carried as that reason text
     * (the caller turns it into the exception); the products are exact. */
    {
        const int64_t dm = (int64_t)t->warp_m * t->warp_tile_m; /* two C ints */
        if(dm == 0)
        {
            CK_GEMM_REJECT("integer modulo by zero");
        }
        if(((int64_t)t->tile_m % dm) != 0)
        {
            CK_GEMM_REJECT("tile_m not divisible by warp_m * warp_tile_m");
        }
        const int64_t dn = (int64_t)t->warp_n * t->warp_tile_n;
        if(dn == 0)
        {
            CK_GEMM_REJECT("integer modulo by zero");
        }
        if(((int64_t)t->tile_n % dn) != 0)
        {
            CK_GEMM_REJECT("tile_n not divisible by warp_n * warp_tile_n");
        }
        if(t->warp_tile_k == 0)
        {
            CK_GEMM_REJECT("integer modulo by zero");
        }
        if((t->tile_k % t->warp_tile_k) != 0)
        {
            CK_GEMM_REJECT("tile_k not divisible by warp_tile_k");
        }
    }

    /* block_size = warp_m * warp_n * wave_size (exact: three C ints fit 127 bits). */
    expected_bs
        = rocke_exact::mul(rocke_exact::from_i64((int64_t)t->warp_m * t->warp_n), spec->wave_size);
    if(rocke_exact::cmp(expected_bs, block_size) != 0)
    {
        char s_exp[48], s_bs[48];
        CK_GEMM_REJECT("block_size %s != warp_m*warp_n*wave_size = %s",
                       rocke_exact::to_str(block_size, s_bs),
                       rocke_exact::to_str(expected_bs, s_exp));
    }

    /* LDS budget. */
    ck_gemm_ab_lds_plan(spec, target, &ab_single, NULL, &ab_dbl);
    {
        int ring = rocke_gemm_tdm_ring_depth(&spec->trait);
        ab_bytes = rocke_exact::mul(ab_single, ring ? ring : (ab_dbl ? 2 : 1));
    }
    c_bytes = (strcmp(spec->trait.epilogue, "cshuffle") == 0)
                  ? rocke_exact::mul(rocke_exact::from_i64((int64_t)t->tile_m * t->tile_n),
                                     rocke_gemm_dtype_bytes(spec->data.dtype_c))
                  : rocke_exact::from_i64(0);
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
    if(rocke_exact::cmp(c_bytes, rocke_exact::from_i64(0)) != 0
       && rocke_ati_gemm_caps(target)->cshuffle_lds_aliased && !spec->trait.cshuffle_no_alias
       && !spec->trait.persistent)
    {
        bytes_lds = (rocke_exact::cmp(ab_bytes, c_bytes) > 0) ? ab_bytes : c_bytes;
    }
    else
    {
        bytes_lds = rocke_exact::add(ab_bytes, c_bytes);
    }
    if(!(rocke_exact::cmp(bytes_lds, rocke_exact::from_i64(target->lds_capacity_bytes)) <= 0))
    {
        char s_bytes[48], s_ab[48], s_c[48];
        CK_GEMM_REJECT("LDS budget %s > %d cap (AB=%s, C=%s) on %s",
                       rocke_exact::to_str(bytes_lds, s_bytes),
                       target->lds_capacity_bytes,
                       rocke_exact::to_str(ab_bytes, s_ab),
                       rocke_exact::to_str(c_bytes, s_c),
                       arch);
    }

    /* Per-WG thread cap. */
    if(rocke_exact::cmp(block_size,
                        rocke_exact::from_i64(rocke_archtarget_max_threads_per_block(target)))
       > 0)
    {
        char s_bs[48];
        CK_GEMM_REJECT("block_size %s > %d (hardware cap) on %s",
                       rocke_exact::to_str(block_size, s_bs),
                       rocke_archtarget_max_threads_per_block(target),
                       arch);
    }

    /* Global -> LDS vectorised load divisibility: >= 1 element/thread/phase. */
    threads = block_size;
    a_total = (int64_t)t->tile_m * t->tile_k;
    b_total = (int64_t)t->tile_n * t->tile_k;
    if(rocke_exact::cmp(rocke_exact::from_i64(a_total), threads) < 0
       || rocke_exact::cmp(rocke_exact::from_i64(b_total), threads) < 0)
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
    return ck_gemm_validate(spec, arch, reason, reason_cap, NULL);
}

bool rocke_gemm_universal_is_valid_spec_wide(const rocke_gemm_universal_spec_t* spec,
                                             const char* arch,
                                             char* reason,
                                             size_t reason_cap,
                                             const char* block_size_exact)
{
    return ck_gemm_validate(spec, arch, reason, reason_cap, block_size_exact);
}

/* ck_gemm_resolve_mma_op / ck_gemm_mfma_atom_widths mirror the Python module's
 * file-scope _resolve_mma_op / _mfma_atom_widths. The validity gate above calls
 * ck_gemm_resolve_mma_op (an atom without A/B lane maps is rejected there, as in
 * Python). ck_gemm_mfma_atom_widths is not called within this TU; it is kept
 * defined for source parity and marked [[maybe_unused]]. (A prior "anchor"
 * function that referenced it tripped clang's -Wunneeded-internal-declaration,
 * since it was itself never emitted.) */
