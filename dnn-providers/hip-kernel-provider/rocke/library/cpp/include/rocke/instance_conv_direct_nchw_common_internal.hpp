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
 * the problem guards, the operand-size bound, the masked-access offset, the
 * halo load width and its 16x16x32 MFMA (K32Mfma). Most of it is host-side
 * spec validation and geometry; NchwStage (the twin of Python's
 * NchwStageEmitter) emits the IR the forward and dgrad builders share, in
 * Python's op order. Internal: not part of the public C API.
 */
#pragma once

#include <stdint.h>
#include <string.h>

#include <string>
#include <utility>
#include <vector>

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

/* Bound of the LDS geometry products: geom_mul saturates at +/- kGeomCap, so
 * an absurd pad or tile cannot wrap the LDS size into range. Any value that
 * large exceeds every arch's LDS, so the C++ validators refuse what Python's
 * exact integers refuse; the cap leaves room to add and double such terms
 * without overflowing a long long. */
constexpr long long kGeomCap = 1LL << 60;

inline long long geom_mul(long long a, long long b)
{
    if(a == 0 || b == 0)
    {
        return 0;
    }
    long long ua = a < 0 ? -a : a;
    long long ub = b < 0 ? -b : b;
    if(ua > kGeomCap / ub)
    {
        return (a < 0) != (b < 0) ? -kGeomCap : kGeomCap;
    }
    return a * b;
}

inline long long geom_mul(long long a, long long b, long long c)
{
    return geom_mul(geom_mul(a, b), c);
}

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

/* check_nchw_problem: 16-bit storage, one group (the grouped binaries: more
 * than one, not depthwise), stride 1 or 2, a dilated filter at stride 1 only. */
inline bool check_nchw_problem(const rocke_direct_conv_problem_t* p,
                               char* reason,
                               size_t reason_cap,
                               bool grouped = false)
{
    if(!rocke_dwg::problem_dtype_ok(p))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "unsupported dtype %s (16-bit storage only)", p->dtype);
        return false;
    }
    if(grouped)
    {
        if(p->groups < 2)
        {
            rocke_spec_set_reason(reason, reason_cap, "grouped binaries serve groups > 1 only");
            return false;
        }
        if(p->cpg < 2 || p->kpg < 2)
        {
            rocke_spec_set_reason(
                reason, reason_cap, "grouped: depthwise (1 channel per group) not served");
            return false;
        }
    }
    else if(p->groups != 1)
    {
        rocke_spec_set_reason(reason, reason_cap, "groups==1 only");
        return false;
    }
    if(p->stride != 1 && p->stride != 2)
    {
        rocke_spec_set_reasonf(reason, reason_cap, "stride %d not supported (1 or 2)", p->stride);
        return false;
    }
    bool dilated = p->dil_h != 1 || p->dil_w != 1;
    if(dilated && (p->stride != 1 || p->dil_h < 1 || p->dil_w < 1))
    {
        rocke_spec_set_reason(reason, reason_cap, "a dilated filter takes stride 1 only");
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

/* Whether lds_bytes fits the arch's LDS. The comparison is made in 64 bits:
 * rocke_arch_fits_lds takes a long, which is 32 bits on LLP64 hosts (Windows)
 * and would truncate an oversized size into range. */
inline bool lds_fits(const rocke_arch_target_t* target, long long lds_bytes)
{
    return target != NULL && lds_bytes >= 0 && lds_bytes <= (long long)target->lds_capacity_bytes;
}

/* Whether `dwords` is in target.async_lds_dwords (a per-lane width of the
 * arch's buffer_load ... lds). */
inline bool async_lds_has_dwords(const rocke_arch_target_t* target, int dwords)
{
    int widths[ROCKE_LDS_DMA_ENCODED_DWORDS_N];
    int n = rocke_arch_async_lds_dwords(target, widths);
    for(int i = 0; i < n; ++i)
    {
        if(widths[i] == dwords)
        {
            return true;
        }
    }
    return false;
}

/* mma_reason: whether target has the tile x tile x k MFMA `atom_name` with
 * fp32 accumulation for the 16-bit storage type (bf16 or f16). */
inline bool mma_check(const rocke_arch_target_t* target,
                      const char* arch,
                      const char* atom_name,
                      int tile,
                      int k,
                      bool bf16,
                      char* reason,
                      size_t reason_cap)
{
    const char* ab = bf16 ? "bf16" : "f16";
    if(!rocke_mma_catalog_has_shape(&target->mma, "mma", ab, ab, "fp32", tile, tile, k))
    {
        rocke_spec_set_reasonf(reason, reason_cap, "missing mfma %s %s on %s", atom_name, ab, arch);
        return false;
    }
    return true;
}

/* k32_mfma_reason: whether target runs a K32Mfma for the 16-bit storage type:
 * it has the 16x16x32 MFMA or the 16x16x16 one the split takes (the reason
 * names both atoms). */
inline bool k32_mfma_check(
    const rocke_arch_target_t* target, const char* arch, bool bf16, char* reason, size_t reason_cap)
{
    const char* ab = bf16 ? "bf16" : "f16";
    if(rocke_mma_catalog_has_shape(&target->mma, "mma", ab, ab, "fp32", 16, 16, 32)
       || rocke_mma_catalog_has_shape(&target->mma, "mma", ab, ab, "fp32", 16, 16, 16))
    {
        return true;
    }
    rocke_spec_set_reasonf(reason,
                           reason_cap,
                           "missing mfma_f32_16x16x32_%s and mfma_f32_16x16x16_%s on %s",
                           ab,
                           ab,
                           arch);
    return false;
}

/* The archs the native-NCHW wgrad kernels are validated on: gfx950, then the
 * archs NCHW_ARCH_ATOMS (conv_direct_nchw_common.py) ports the grids to, in
 * sorted order -- Python's ["gfx950", *sorted(NCHW_ARCH_ATOMS)].
 * test_conv_direct_nchw_wgrad.py holds the two lists equal. */
inline constexpr const char* NCHW_WGRAD_ARCHS[] = {"gfx950", "gfx942"};

/* nchw_wgrad_arch_reason: whether the native-NCHW wgrad kernels take arch:
 * they are validated on device on NCHW_WGRAD_ARCHS only, so another arch that
 * has the MFMAs and wave64 (e.g. gfx90a) is refused until it is. */
inline bool nchw_wgrad_arch_check(const char* arch, char* reason, size_t reason_cap)
{
    std::string ported;
    for(const char* validated : NCHW_WGRAD_ARCHS)
    {
        if(strcmp(arch, validated) == 0)
        {
            return true;
        }
        ported += (ported.empty() ? "" : " and ") + std::string(validated);
    }
    rocke_spec_set_reasonf(reason,
                           reason_cap,
                           "native NCHW wgrad is validated on %s only (not %s)",
                           ported.c_str(),
                           arch);
    return false;
}

/* xcd_remap (conv_direct_nchw_wgrad.py): the logical block id of dispatch id
 * `lin` in an `n_blocks` 1-D grid dealt round-robin over `xcds` XCDs (the
 * num_xcds kernarg). XCD x gets n_blocks / xcds ids plus one tail id when
 * x < n_blocks % xcds and is handed the contiguous logical run after those of
 * XCDs 0..x-1: a bijection on [0, n_blocks). Shared by the dense and pp native
 * wgrad builders; emits Python's ops in Python's order. */
inline rocke_dwg::V
    xcd_remap(rocke_ir_builder_t* b, rocke_dwg::V lin, rocke_dwg::V n_blocks, rocke_dwg::V xcds)
{
    rocke_dwg::V xcd = rocke_b_mod(b, lin, xcds);
    rocke_dwg::V pos = rocke_b_div(b, lin, xcds);
    rocke_dwg::V per_x = rocke_b_div(b, n_blocks, xcds);
    rocke_dwg::V rem = rocke_b_mod(b, n_blocks, xcds);
    rocke_dwg::V run = rocke_b_mul(b, xcd, per_x);
    rocke_dwg::V tail = rocke_b_smin(b, xcd, rem);
    rocke_dwg::V start = rocke_b_add(b, run, tail);
    return rocke_b_add(b, start, pos);
}

/* K32Mfma: the 16 x 16 x 32 16-bit MFMA of the native-NCHW wgrad kernels.
 *
 * v_mfma_f32_16x16x32_{f16,bf16} where the arch has it (gfx950); else (gfx942)
 * two v_mfma_f32_16x16x16 over the halves of every lane's 8-element
 * fragments: elements 0..3 of the A and B fragments are a K=16 operand pair,
 * elements 4..7 another, and the two issues add every product of the K=32 one
 * into the same 4 x f32 accumulator layout.
 *
 * A fragment goes through operand() (or pack()) once, after its LDS read, and
 * any number of MFMAs then take it; on the native atom both are the identity,
 * so its emitted code is the K=32 kernel's. Valid once k32_mfma_check passed. */
struct K32Mfma
{
    /* An MFMA operand: the <8 x 16-bit> fragment (native), or its halves. */
    struct Frag
    {
        rocke_dwg::V lo = NULL, hi = NULL;
    };

    rocke_ir_builder_t* b;
    const rocke_type_t* io;
    bool native;
    rocke_dconv_nongrouped_mfma_fn fn;

    K32Mfma(rocke_ir_builder_t* b_,
            const rocke_arch_target_t* target,
            bool bf16,
            const rocke_type_t* io_)
        : b(b_)
        , io(io_)
    {
        const char* ab = bf16 ? "bf16" : "f16";
        native = rocke_mma_catalog_has_shape(&target->mma, "mma", ab, ab, "fp32", 16, 16, 32);
        fn = atom_mfma(native ? "16x16x32" : "16x16x16", bf16);
    }

    /* The operand of 8 scalar fragment elements (reduction order). */
    Frag pack(const rocke_dwg::V* elems) const
    {
        Frag f;
        if(native)
        {
            f.lo = rocke_b_vec_pack(b, elems, 8, io);
            return f;
        }
        f.lo = rocke_b_vec_pack(b, elems, 4, io);
        f.hi = rocke_b_vec_pack(b, elems + 4, 4, io);
        return f;
    }

    /* The operand of an <8 x 16-bit> fragment: its halves as the two 64-bit
     * words of the vector, each bitcast to <4 x 16-bit>. */
    Frag operand(rocke_dwg::V v) const
    {
        Frag f;
        if(native)
        {
            f.lo = v;
            return f;
        }
        rocke_dwg::V words = rocke_b_vec_bitcast(b, v, rocke_vector_type(b, rocke_i64(), 2));
        const rocke_type_t* half = rocke_vector_type(b, io, 4);
        f.lo = rocke_b_bitcast(b, rocke_b_vec_extract(b, words, 0), half);
        f.hi = rocke_b_bitcast(b, rocke_b_vec_extract(b, words, 1), half);
        return f;
    }

    rocke_dwg::V operator()(const Frag& a, const Frag& bv, rocke_dwg::V acc) const
    {
        if(native)
        {
            return fn(b, a.lo, bv.lo, acc);
        }
        rocke_dwg::V lo = fn(b, a.lo, bv.lo, acc);
        return fn(b, a.hi, bv.hi, lo);
    }
};

/* launch_arch_reason: whether target can launch a block of threads_per_block
 * threads in waves of wave_size using lds_bytes of LDS -- the arch checks
 * every native-NCHW family runs after its own validation. */
inline bool launch_arch_check(const rocke_arch_target_t* target,
                              int wave_size,
                              long long threads_per_block,
                              long long lds_bytes,
                              char* reason,
                              size_t reason_cap)
{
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
    if(!lds_fits(target, lds_bytes))
    {
        rocke_spec_set_reasonf(
            reason, reason_cap, "LDS %lld B exceeds %d B", lds_bytes, target->lds_capacity_bytes);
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
                            long long threads_per_block,
                            long long lds_bytes,
                            char* reason,
                            size_t reason_cap)
{
    return mma_check(target, arch, atom_name, atom.tile, atom.k, bf16, reason, reason_cap)
           && launch_arch_check(
               target, wave_size, threads_per_block, lds_bytes, reason, reason_cap);
}

/* WideHalo: the wide-halo geometry of the dgrad and wgrad specs. A halo past
 * kAlign columns (halo_l / halo_r: the window's columns left and right of the
 * tile) is staged as whole kAlign-column runs, and the window starts col_lead
 * columns into the far left run. */
struct WideHalo
{
    bool wide;
    int runs_l, runs_r;
    int col_lead;
};

inline WideHalo wide_halo_of(int halo_l, int halo_r)
{
    WideHalo h;
    h.wide = (halo_l > halo_r ? halo_l : halo_r) > kAlign;
    h.runs_l = (halo_l + kAlign - 1) / kAlign;
    h.runs_r = (halo_r + kAlign - 1) / kAlign;
    h.col_lead = h.wide ? kAlign * h.runs_l - halo_l : 0;
    return h;
}

/* tail_end_load: w_tail's re-read of the buffer's last element, a 2-byte
 * load at nbytes - 2 (in range). */
inline rocke_dwg::V
    tail_end_load(const rocke_dwg::Em& e, bool bf16, rocke_dwg::V rsrc, rocke_dwg::V nbytes)
{
    rocke_dwg::V off = e.subi(nbytes, 2);
    rocke_dwg::V k0 = e.ci(0);
    return bf16 ? rocke_b_buffer_load_bf16(e.b, rsrc, off, k0)
                : rocke_b_buffer_load_f16(e.b, rsrc, off, k0);
}

/* tail_has: whether the tile base .. base + size - 1 holds index count - 1. */
inline rocke_dwg::V
    tail_has(const rocke_dwg::Em& e, rocke_dwg::V base, int size, rocke_dwg::V count)
{
    rocke_dwg::V last = e.subi(count, 1);
    rocke_dwg::V h1 = rocke_b_cmp_le(e.b, base, last);
    rocke_dwg::V h2 = e.addi(base, size);
    rocke_dwg::V h3 = e.lt(last, h2);
    return e.land(h1, h3);
}

/* tail_in: 0 <= x < n. */
inline rocke_dwg::V tail_in(const rocke_dwg::Em& e, rocke_dwg::V x, int n)
{
    rocke_dwg::V nv = e.ci(n);
    rocke_dwg::V t1 = e.gei(x, 0);
    rocke_dwg::V t2 = e.lt(x, nv);
    return e.land(t1, t2);
}

/* One X staging unit: a byte offset select (OOB-masked), the window columns
 * it writes, their LDS destinations (OOB-dumped), and its vector width. */
struct XUnit
{
    rocke_dwg::V off;
    std::vector<int> elems;
    std::vector<rocke_dwg::V> dsts;
    int width;
};

/* One W staging slot: (global byte offset, LDS element index; NULL for the
 * w_kcyx forms, whose slots NchwStage::w_dsts holds). */
struct WSlot
{
    rocke_dwg::V off;
    rocke_dwg::V lds_idx;
};

/* The W source form (NchwStageEmitter.w_mode): a repacked fragment-slot
 * filter, or the graph's filter read in place (w_kcyx) by reduction rows, by
 * per-lane runs, or by per-lane runs element by element (c_mask). */
enum WMode
{
    kWFrag = 0,
    kWRows = 1,
    kWRuns = 2,
    kWRunsCm = 3,
};

/* One W load of a chunk (a w_thunks entry): the unit's offset after the
 * eager masks, and its index within the unit (row / tap / channel*taps+tap). */
struct WLoad
{
    rocke_dwg::V off;
    int i;
};

/* The compile-time geometry NchwStage reads: the NchwMfmaTiling properties
 * of a validated forward or dgrad spec. */
struct StageGeom
{
    int threads, wave, atom_tile, atom_k, frag, acc_per_lane;
    int m_tiles_total, m_tiles_per_wave, k_atoms, c_stride;
    int lds_h, stage_group, ck, n_taps;
    long long lds_w_elems;
};

/* StageGeom of a forward or dgrad port's Derived geometry. */
template <class D>
inline StageGeom stage_geom(const D& d, int wave, int stage_group, int ck, int n_taps)
{
    StageGeom g;
    g.threads = static_cast<int>(d.threads_per_block); /* validated */
    g.wave = wave;
    g.atom_tile = d.atom_tile;
    g.atom_k = d.atom_k;
    g.frag = d.frag;
    g.acc_per_lane = d.acc_per_lane;
    g.m_tiles_total = d.m_tiles_total;
    g.m_tiles_per_wave = d.m_tiles_per_wave;
    g.k_atoms = d.k_atoms;
    g.c_stride = static_cast<int>(d.c_stride); /* validated: fits the LDS */
    g.lds_h = static_cast<int>(d.lds_h); /* validated */
    g.stage_group = stage_group;
    g.ck = ck;
    g.n_taps = n_taps;
    g.lds_w_elems = d.lds_w_elems;
    return g;
}

/* NchwStageEmitter (conv_direct_nchw_common.py): X / W LDS staging, the LDS
 * fragment reads, the MFMA and the channel chunk loop the forward and dgrad
 * builders share. "X" is the staged activation operand (X forward, dY dgrad),
 * "M" the output-channel dimension (K forward, C dgrad). Every method emits
 * in the order of its Python twin. */
struct NchwStage
{
    using V = rocke_dwg::V;
    static constexpr int EB = 2;

    rocke_ir_builder_t* b;
    rocke_dwg::Em e;
    StageGeom g;
    bool bf16;
    const rocke_type_t* io;
    rocke_dconv_nongrouped_mfma_fn mfma_fn;
    V tid, c0, c1, c_eb, oob;
    V x_rsrc, w_rsrc, X_smem, W_smem;
    V x_stride; /* elements between consecutive reduction channels of X */
    std::vector<XUnit> x_units;
    std::vector<WSlot> w_meta;
    V x_chunk_bytes = NULL, w_chunk_bytes = NULL;
    V x_base = NULL, w_base = NULL;
    /* Tails, set by a builder that has them (dgrad). w_tail: x_rem holds, per
     * X unit, the row's columns left from its first load column; the commit
     * zeroes the elements at or past it. c_tail: x_grp / w_red_in hold, per X
     * unit its channel group and per W slot its first chunk-relative
     * reduction channel; the loads of channels at or past the reduction
     * extent take the out-of-bounds offset (c_mask: every X channel load on
     * its own). */
    bool w_tail = false;
    bool c_tail = false;
    bool c_mask = false;
    std::vector<V> x_rem, x_grp, w_red_in;
    /* W source form (stage_w / stage_w_rows / stage_w_runs); w_dsts holds,
     * per W unit of the w_kcyx forms, the LDS slots it commits to. */
    WMode w_mode = kWFrag;
    std::vector<std::vector<V>> w_dsts;
    std::vector<V> w_row_step;

    NchwStage(rocke_ir_builder_t* b_,
              const StageGeom& g_,
              const char* atom,
              bool bf16_,
              const rocke_type_t* io_,
              V tid_,
              V c0_,
              V c1_,
              V c_eb_,
              V oob_,
              V x_rsrc_,
              V w_rsrc_,
              V X_smem_,
              V W_smem_,
              V x_stride_)
        : b(b_)
        , e{b_}
        , g(g_)
        , bf16(bf16_)
        , io(io_)
        , mfma_fn(atom_mfma(atom, bf16_))
        , tid(tid_)
        , c0(c0_)
        , c1(c1_)
        , c_eb(c_eb_)
        , oob(oob_)
        , x_rsrc(x_rsrc_)
        , w_rsrc(w_rsrc_)
        , X_smem(X_smem_)
        , W_smem(W_smem_)
        , x_stride(x_stride_)
    {
    }

    /* (u, in_tile) per pass of the block over n_units; in_tile NULL when
     * every pass is full. */
    std::vector<std::pair<V, V>> unit_passes(int n_units) const
    {
        std::vector<std::pair<V, V>> out;
        int npass = rocke_dwg::cdiv(n_units, g.threads);
        for(int j = 0; j < npass; ++j)
        {
            V u = j ? e.add(tid, e.ci(j * g.threads)) : tid;
            V in_tile = NULL;
            if(n_units % g.threads)
            {
                in_tile = e.lt(u, e.ci(n_units));
            }
            out.push_back({u, in_tile});
        }
        return out;
    }

    /* Split u = (channel group, window row, inner) with inner fastest; src is
     * the element offset of the group's first channel at window row row.
     * band_ti > 0 stages a dilated filter's row bands: window row row is input
     * row row0 + (row / band_ti) * band_dh + row % band_ti. */
    void row_meta(V u,
                  int n_inner,
                  V row0,
                  V h_bound,
                  V img,
                  V row_w,
                  V* inner,
                  V* row,
                  V* grp,
                  V* ok_h,
                  V* src,
                  int band_ti = 0,
                  int band_dh = 1) const
    {
        if(n_inner > 1)
        {
            *inner = e.mod(u, e.ci(n_inner));
        }
        else
        {
            *inner = c0;
        }
        V rest = (n_inner > 1) ? e.div(u, e.ci(n_inner)) : u;
        *row = e.mod(rest, e.ci(g.lds_h));
        *grp = e.div(rest, e.ci(g.lds_h));
        V h;
        if(band_ti > 0)
        {
            /* Band row / TI (filter row) of the dilated filter, row % TI in it. */
            V band = band_ti > 1 ? e.div(*row, e.ci(band_ti)) : *row;
            V bh = e.mul(band, e.ci(band_dh));
            h = e.add(row0, bh);
            if(band_ti > 1)
            {
                V in_band = e.mod(*row, e.ci(band_ti));
                h = e.add(h, in_band);
            }
        }
        else
        {
            h = e.add(row0, *row);
        }
        V ok_lo = e.ge(h, c0);
        V ok_hi = e.lt(h, h_bound);
        *ok_h = e.land(ok_lo, ok_hi);
        V ch0 = e.mul(*grp, e.ci(g.stage_group));
        V t1 = e.mul(ch0, x_stride);
        V t2 = e.add(img, t1);
        V t3 = e.mul(h, row_w);
        *src = e.add(t2, t3);
    }

    /* W fragment-slot metadata from an [M][KH][KW][R] source (red_total the
     * R stride), then the byte step of one chunk in each operand. m_row_off
     * (grouped) offsets the source row by the group's first output channel;
     * red_in collects each slot's first chunk-relative reduction channel. */
    void stage_w(V m_base,
                 V m_total,
                 V red_total,
                 V m_row_off = NULL,
                 std::vector<V>* red_in = NULL,
                 bool flip = false)
    {
        const int W_SLOTS = g.n_taps * g.m_tiles_total * g.k_atoms * g.wave;
        int w_passes = rocke_dwg::cdiv(W_SLOTS, g.threads);
        for(int j = 0; j < w_passes; ++j)
        {
            V gg = e.add(tid, e.ci(j * g.threads));
            V g_lane = e.mod(gg, e.ci(g.wave));
            V rest = e.div(gg, e.ci(g.wave));
            V katom = e.mod(rest, e.ci(g.k_atoms));
            V rest2 = e.div(rest, e.ci(g.k_atoms));
            V m_tile = e.mod(rest2, e.ci(g.m_tiles_total));
            V tap = e.div(rest2, e.ci(g.m_tiles_total));
            V mb1 = e.mul(m_tile, e.ci(g.atom_tile));
            V mb2 = e.mod(g_lane, e.ci(g.atom_tile));
            V mb3 = e.add(mb1, mb2);
            V m_out = e.add(m_base, mb3);
            V ri1 = e.mul(katom, e.ci(g.atom_k));
            V ri2 = e.div(g_lane, e.ci(g.atom_tile));
            V ri3 = e.mul(ri2, e.ci(g.frag));
            V r_in = e.add(ri1, ri3);
            if(red_in != NULL)
            {
                red_in->push_back(r_in);
            }
            V valid = e.lt(m_out, m_total);
            V lds_idx = e.mul(gg, e.ci(g.frag));
            if(W_SLOTS % g.threads)
            {
                V in_tile = e.lt(gg, e.ci(W_SLOTS));
                valid = e.land(valid, in_tile);
                lds_idx = e.select(in_tile, lds_idx, e.ci((int64_t)g.lds_w_elems));
            }
            V m_row = m_row_off != NULL ? e.add(m_row_off, m_out) : m_out;
            V em1 = e.mul(m_row, e.ci(g.n_taps));
            if(flip)
            {
                /* Tap (r, s) from source tap (KH-1-r, KW-1-s). */
                V last = e.ci(g.n_taps - 1);
                tap = e.sub(last, tap);
            }
            V em2 = e.add(em1, tap);
            V em3 = e.mul(em2, red_total);
            V elems = e.add(em3, r_in);
            V em4 = e.mul(elems, c_eb);
            V off = e.select(valid, em4, oob);
            w_meta.push_back({off, lds_idx});
        }
        /* Emitted once: a builder that stages a later tile from inside a
         * branch reuses the values of the first call. */
        if(x_chunk_bytes == NULL)
        {
            V x_chunk_bytes_a = e.mul(e.ci(g.ck), x_stride);
            x_chunk_bytes = e.mul(x_chunk_bytes_a, c_eb);
            w_chunk_bytes = e.ci(g.ck * EB);
        }
    }

    /* stage_w_rows (w_kcyx, an [R][M][KH][KW] source read in place): a unit is
     * FRAG consecutive reduction rows of the chunk times one 8-element run of
     * the tile's m_tile * taps span (FRAG 16-byte loads), transposed into the
     * fragments of its 8 (m, tap) positions at commit. row_off (grouped) is
     * the group's first source row; flip as in stage_w. The slots do not
     * depend on the tile: only the first call records them. */
    void stage_w_rows(
        V m_base, V m_total, V row_off = NULL, std::vector<V>* red_in = NULL, bool flip = false)
    {
        const int M_TILE = g.m_tiles_total * g.atom_tile;
        const int VR = M_TILE * g.n_taps / kAlign;
        const int UNITS = (g.ck / g.frag) * VR;
        const bool fill = w_dsts.empty();
        w_mode = kWRows;
        V span = e.muli(m_total, g.n_taps);
        for(const auto& up : unit_passes(UNITS))
        {
            V u = up.first, in_tile = up.second;
            V v = e.modi(u, VR);
            V r0_1 = e.divi(u, VR);
            V r0 = e.muli(r0_1, g.frag);
            if(red_in != NULL)
            {
                red_in->push_back(r0);
            }
            V pos_1 = e.muli(m_base, g.n_taps);
            V pos_2 = e.muli(v, kAlign);
            V pos = e.add(pos_1, pos_2);
            V valid = e.lt(pos, span);
            if(in_tile != NULL)
            {
                valid = e.land(valid, in_tile);
            }
            V row = row_off != NULL ? e.add(row_off, r0) : r0;
            V el_1 = e.mul(row, span);
            V elems = e.add(el_1, pos);
            V el_2 = e.mul(elems, c_eb);
            w_meta.push_back({e.select(valid, el_2, oob), NULL});
            if(!fill)
            {
                continue;
            }
            /* Position e: m = (8v + e) / taps, tap (8v + e) % taps; rows
             * r0 .. r0 + FRAG - 1 are one fragment (lane_hi, k atom). */
            V katom = e.divi(r0, g.atom_k);
            V lh_1 = e.modi(r0, g.atom_k);
            V lane_hi = e.divi(lh_1, g.frag);
            std::vector<V> dsts;
            for(int ee = 0; ee < kAlign; ++ee)
            {
                V q_1 = e.muli(v, kAlign);
                V q = e.addi(q_1, ee);
                V m_l = e.divi(q, g.n_taps);
                V tap = e.modi(q, g.n_taps);
                if(flip)
                {
                    V last = e.ci(g.n_taps - 1);
                    tap = e.sub(last, tap);
                }
                V m_tile = e.divi(m_l, g.atom_tile);
                V gl_1 = e.modi(m_l, g.atom_tile);
                V gl_2 = e.muli(lane_hi, g.atom_tile);
                V g_lane = e.add(gl_1, gl_2);
                V sl_1 = e.muli(tap, g.m_tiles_total);
                V slot = e.add(sl_1, m_tile);
                V sl_2 = e.muli(slot, g.k_atoms);
                slot = e.add(sl_2, katom);
                V d_1 = e.muli(slot, g.wave);
                V d_2 = e.add(d_1, g_lane);
                V dd = e.muli(d_2, g.frag);
                if(in_tile != NULL)
                {
                    dd = e.select(in_tile, dd, e.ci((int64_t)g.lds_w_elems));
                }
                dsts.push_back(dd);
            }
            w_dsts.push_back(dsts);
        }
        if(x_chunk_bytes == NULL)
        {
            V x_chunk_bytes_a = e.mul(e.ci(g.ck), x_stride);
            x_chunk_bytes = e.mul(x_chunk_bytes_a, c_eb);
            V wcb = e.ci(g.ck * g.n_taps * EB);
            w_chunk_bytes = e.mul(wcb, m_total);
        }
        if(w_row_step.empty())
        {
            w_row_step.assign(1, NULL);
            for(int i = 1; i < g.frag; ++i)
            {
                w_row_step.push_back(e.muli(m_total, i * g.n_taps * EB));
            }
        }
    }

    /* stage_w_runs (w_kcyx, an [M][R][KH][KW] source read in place): a unit is
     * one lane's FRAG reduction channels of (m tile, k atom) over every tap,
     * a contiguous run of FRAG * taps elements (taps FRAG-wide loads),
     * committed as one fragment per tap. c_mask: the run is read element by
     * element, the channels at or past the reduction extent out of bounds. */
    void stage_w_runs(V m_base,
                      V m_total,
                      V red_total,
                      V m_row_off = NULL,
                      std::vector<V>* red_in = NULL,
                      bool cmask = false)
    {
        const int UNITS = g.m_tiles_total * g.k_atoms * g.wave;
        const bool fill = w_dsts.empty();
        w_mode = cmask ? kWRunsCm : kWRuns;
        for(const auto& up : unit_passes(UNITS))
        {
            V u = up.first, in_tile = up.second;
            V g_lane = e.modi(u, g.wave);
            V rest = e.divi(u, g.wave);
            V katom = e.modi(rest, g.k_atoms);
            V m_tile = e.divi(rest, g.k_atoms);
            V mo_1 = e.muli(m_tile, g.atom_tile);
            V mo_2 = e.modi(g_lane, g.atom_tile);
            V mo_3 = e.add(mo_1, mo_2);
            V m_out = e.add(m_base, mo_3);
            V ri_1 = e.muli(katom, g.atom_k);
            V ri_2 = e.divi(g_lane, g.atom_tile);
            V ri_3 = e.muli(ri_2, g.frag);
            V r_in = e.add(ri_1, ri_3);
            if(red_in != NULL)
            {
                red_in->push_back(r_in);
            }
            V valid = e.lt(m_out, m_total);
            if(in_tile != NULL)
            {
                valid = e.land(valid, in_tile);
            }
            if(fill)
            {
                std::vector<V> dsts;
                for(int t = 0; t < g.n_taps; ++t)
                {
                    if(t)
                    {
                        V d_1 = e.addi(u, (int64_t)t * UNITS);
                        dsts.push_back(e.muli(d_1, g.frag));
                    }
                    else
                    {
                        dsts.push_back(e.muli(u, g.frag));
                    }
                }
                if(in_tile != NULL)
                {
                    V dump = e.ci((int64_t)g.lds_w_elems);
                    for(V& dd : dsts)
                    {
                        dd = e.select(in_tile, dd, dump);
                    }
                }
                w_dsts.push_back(dsts);
            }
            V m_row = m_row_off != NULL ? e.add(m_row_off, m_out) : m_out;
            V el_1 = e.mul(m_row, red_total);
            V el_2 = e.add(el_1, r_in);
            V elems = e.muli(el_2, g.n_taps);
            V el_3 = e.mul(elems, c_eb);
            w_meta.push_back({e.select(valid, el_3, oob), NULL});
        }
        if(x_chunk_bytes == NULL)
        {
            V x_chunk_bytes_a = e.mul(e.ci(g.ck), x_stride);
            x_chunk_bytes = e.mul(x_chunk_bytes_a, c_eb);
            w_chunk_bytes = e.ci(g.ck * g.n_taps * EB);
        }
    }

    /* w_thunks, eager half: the W loads of one chunk in issue order, from the
     * units' (masked) offsets; left = the reduction channels left from the
     * chunk's first one (kWRunsCm masks each channel against it). */
    std::vector<WLoad> w_loads(const std::vector<V>& w_offs, V left) const
    {
        std::vector<WLoad> out;
        switch(w_mode)
        {
        case kWFrag:
            for(V o : w_offs)
            {
                out.push_back({o, 0});
            }
            break;
        case kWRows:
            for(V o : w_offs)
            {
                for(int i = 0; i < g.frag; ++i)
                {
                    out.push_back({o, i});
                }
            }
            break;
        case kWRuns:
            for(V o : w_offs)
            {
                for(int t = 0; t < g.n_taps; ++t)
                {
                    out.push_back({o, t});
                }
            }
            break;
        case kWRunsCm:
            for(size_t ui = 0; ui < w_offs.size(); ++ui)
            {
                for(int c = 0; c < g.frag; ++c)
                {
                    V o_c = w_offs[ui];
                    if(c)
                    {
                        V k_1 = e.addi(w_red_in[ui], c);
                        V keep = e.lt(k_1, left);
                        o_c = e.select(keep, w_offs[ui], oob);
                    }
                    for(int t = 0; t < g.n_taps; ++t)
                    {
                        out.push_back({o_c, c * g.n_taps + t});
                    }
                }
            }
            break;
        }
        return out;
    }

    /* w_thunks, lazy half: emit one W load at chunk byte offset cw. */
    V w_load(const WLoad& ld, V cw) const
    {
        switch(w_mode)
        {
        case kWFrag:
        {
            V a = e.add(ld.off, cw);
            return rocke_dconv_buf_load_vN(b, bf16, w_rsrc, a, c0, g.frag / 2);
        }
        case kWRows:
        {
            V a = e.add(ld.off, cw);
            if(ld.i)
            {
                a = e.add(a, w_row_step[(size_t)ld.i]);
            }
            return rocke_dconv_buf_load_vN(b, bf16, w_rsrc, a, c0, kAlign / 2);
        }
        case kWRuns:
        {
            V a = e.add(ld.off, cw);
            if(ld.i)
            {
                a = e.addi(a, (int64_t)ld.i * g.frag * EB);
            }
            return rocke_dconv_buf_load_vN(b, bf16, w_rsrc, a, c0, g.frag / 2);
        }
        case kWRunsCm:
        {
            V a = e.add(ld.off, cw);
            if(ld.i)
            {
                a = e.addi(a, (int64_t)ld.i * EB);
            }
            return bf16 ? rocke_b_buffer_load_bf16(b, w_rsrc, a, c0)
                        : rocke_b_buffer_load_f16(b, w_rsrc, a, c0);
        }
        }
        return nullptr; /* unreachable: the switch covers every WMode */
    }

    /* commit_w: store one chunk's W loads to LDS (w_meta_first: the slots of
     * the first staged tile; NULL = w_meta). */
    void commit_w(const std::vector<V>& ws, const std::vector<WSlot>* w_meta_first = NULL) const
    {
        if(w_mode == kWFrag)
        {
            const std::vector<WSlot>& m = w_meta_first ? *w_meta_first : w_meta;
            for(size_t k = 0; k < m.size(); ++k)
            {
                e.smem_store(W_smem, c0, m[k].lds_idx, ws[k], g.frag);
            }
            return;
        }
        if(w_mode == kWRows)
        {
            /* Position e of the FRAG rows -> one fragment (its channels the rows). */
            for(size_t ui = 0; ui < w_dsts.size(); ++ui)
            {
                for(size_t ee = 0; ee < w_dsts[ui].size(); ++ee)
                {
                    std::vector<V> vals;
                    for(int r = 0; r < g.frag; ++r)
                    {
                        vals.push_back(rocke_b_vec_extract(b, ws[ui * g.frag + r], (int)ee));
                    }
                    V packed = rocke_b_vec_pack(b, vals.data(), (int)vals.size(), io);
                    e.smem_store(W_smem, c0, w_dsts[ui][ee], packed, g.frag);
                }
            }
            return;
        }
        if(w_mode == kWRuns)
        {
            /* Run element c * taps + t -> the fragment of tap t, channel c. */
            for(size_t ui = 0; ui < w_dsts.size(); ++ui)
            {
                for(int t = 0; t < g.n_taps; ++t)
                {
                    std::vector<V> vals;
                    for(int c = 0; c < g.frag; ++c)
                    {
                        int el = c * g.n_taps + t;
                        V run = ws[ui * g.n_taps + (size_t)(el / g.frag)];
                        vals.push_back(rocke_b_vec_extract(b, run, el % g.frag));
                    }
                    V packed = rocke_b_vec_pack(b, vals.data(), (int)vals.size(), io);
                    e.smem_store(W_smem, c0, w_dsts[ui][(size_t)t], packed, g.frag);
                }
            }
            return;
        }
        /* kWRunsCm: one element per (channel c, tap t). */
        const size_t per = (size_t)g.frag * g.n_taps;
        for(size_t ui = 0; ui < w_dsts.size(); ++ui)
        {
            for(int t = 0; t < g.n_taps; ++t)
            {
                std::vector<V> vals;
                for(int c = 0; c < g.frag; ++c)
                {
                    vals.push_back(ws[ui * per + (size_t)(c * g.n_taps + t)]);
                }
                V packed = rocke_b_vec_pack(b, vals.data(), (int)vals.size(), io);
                e.smem_store(W_smem, c0, w_dsts[ui][(size_t)t], packed, g.frag);
            }
        }
    }

    /* The global loads of one chunk: G runs per X unit, one fragment per W
     * slot; cx / cw are the chunk's byte offsets. With the channel tails, ch
     * is the chunk and red_total the reduction extent: groups / fragments at
     * or past it read zero. */
    void issue_loads(V cx,
                     V cw,
                     std::vector<V>* xs_out,
                     std::vector<V>* ws_out,
                     V ch = NULL,
                     V red_total = NULL) const
    {
        const int G = g.stage_group;
        std::vector<V> x_offs, w_offs;
        for(const XUnit& u : x_units)
        {
            x_offs.push_back(u.off);
        }
        for(const WSlot& ws : w_meta)
        {
            w_offs.push_back(ws.off);
        }
        std::vector<std::vector<V>> x_keep;
        V left = NULL;
        if(ch != NULL)
        {
            /* Channels left from this chunk's first one. */
            V l1 = e.muli(ch, g.ck);
            left = e.sub(red_total, l1);
            if(c_mask)
            {
                /* Per channel load: channel grp*G + e of the chunk. */
                for(V grp : x_grp)
                {
                    V cc = G > 1 ? e.muli(grp, G) : grp;
                    std::vector<V> keep;
                    for(int ee = 0; ee < G; ++ee)
                    {
                        V ce = ee ? e.addi(cc, ee) : cc;
                        keep.push_back(e.lt(ce, left));
                    }
                    x_keep.push_back(keep);
                }
            }
            else
            {
                V g_left = G > 1 ? e.divi(left, G) : left;
                for(size_t i = 0; i < x_offs.size(); ++i)
                {
                    V in = e.lt(x_grp[i], g_left);
                    x_offs[i] = e.select(in, x_offs[i], oob);
                }
            }
            for(size_t i = 0; i < w_offs.size(); ++i)
            {
                V in = e.lt(w_red_in[i], left);
                w_offs[i] = e.select(in, w_offs[i], oob);
            }
        }
        for(size_t ui = 0; ui < x_units.size(); ++ui)
        {
            const XUnit& u = x_units[ui];
            for(int ee = 0; ee < G; ++ee)
            {
                V off = x_offs[ui];
                if(!x_keep.empty())
                {
                    off = e.select(x_keep[ui][(size_t)ee], x_offs[ui], oob);
                }
                V a;
                if(ee)
                {
                    V t1 = e.mul(x_stride, e.ci(ee * EB));
                    V t2 = e.add(cx, t1);
                    a = e.add(off, t2);
                }
                else
                {
                    a = e.add(off, cx);
                }
                if(u.width == 1)
                {
                    V v = bf16 ? rocke_b_buffer_load_bf16(b, x_rsrc, a, c0)
                               : rocke_b_buffer_load_f16(b, x_rsrc, a, c0);
                    V one[1] = {v};
                    v = rocke_b_vec_pack(b, one, 1, io);
                    xs_out->push_back(v);
                }
                else
                {
                    xs_out->push_back(rocke_dconv_buf_load_vN(b, bf16, x_rsrc, a, c0, u.width / 2));
                }
            }
        }
        for(const WLoad& ld : w_loads(w_offs, left))
        {
            ws_out->push_back(w_load(ld, cw));
        }
    }

    /* Store one chunk's loads to LDS. */
    void commit(const std::vector<V>& xs, const std::vector<V>& ws) const
    {
        const int G = g.stage_group;
        size_t i = 0;
        V zero16 = NULL;
        if(w_tail)
        {
            V zv = rocke_b_zero_vec(b, io, 2);
            zero16 = rocke_b_vec_extract(b, zv, 0);
        }
        for(size_t ui = 0; ui < x_units.size(); ++ui)
        {
            const XUnit& u = x_units[ui];
            std::vector<V> runs(xs.begin() + i, xs.begin() + i + G);
            i += G;
            for(size_t k = 0; k < u.elems.size(); ++k)
            {
                int elem = u.elems[k];
                V d2 = u.dsts[k];
                std::vector<V> vals;
                for(V r : runs)
                {
                    vals.push_back(rocke_b_vec_extract(b, r, elem));
                }
                if(w_tail)
                {
                    /* Row column (first load column + e) at or past the row
                     * end: zero. */
                    V ec = e.ci(elem);
                    V keep = e.lt(ec, x_rem[ui]);
                    for(V& v : vals)
                    {
                        v = e.select(keep, v, zero16);
                    }
                }
                if(G == 1)
                {
                    e.smem_store(X_smem, c0, d2, vals[0], 1);
                }
                else
                {
                    V packed = rocke_b_vec_pack(b, vals.data(), (int)vals.size(), io);
                    e.smem_store(X_smem, c0, d2, packed, G);
                }
            }
        }
        commit_w(ws);
    }

    /* x_base / w_base: a lane's first X / W fragment element; x_row_elems is
     * the window positions one wave's rows span, x_lead the elements the X
     * window starts into the LDS buffer. */
    void read_bases(
        V wave_m, V wave_n, V lane, V lane_col, V lane_hi, int x_row_elems, int x_lead = 0)
    {
        V x_base_1 = e.muli(wave_n, x_row_elems);
        V x_base_2 = e.add(x_base_1, lane_col);
        V x_base_3 = e.mul(x_base_2, e.ci(g.c_stride));
        V x_base_4 = e.mul(lane_hi, e.ci(g.frag));
        x_base = e.add(x_base_3, x_base_4);
        if(x_lead)
        {
            x_base = e.addi(x_base, x_lead);
        }
        V w_base_1 = e.muli(wave_m, g.m_tiles_per_wave * g.k_atoms * g.wave * g.frag);
        V w_base_2 = e.mul(lane, e.ci(g.frag));
        w_base = e.add(w_base_1, w_base_2);
    }

    V read_w(int tap, int mt, int katom) const
    {
        int off = ((tap * g.m_tiles_total + mt) * g.k_atoms + katom) * g.wave * g.frag;
        V idx = e.addi(w_base, off);
        return e.smem_load(W_smem, c0, idx, io, g.frag);
    }

    /* The X fragment off elements past the lane's base. */
    V read_x(int off) const
    {
        V idx = e.addi(x_base, off);
        return e.smem_load(X_smem, c0, idx, io, g.frag);
    }

    V mfma(V a, V bb, V acc) const
    {
        return mfma_fn(b, a, bb, acc);
    }

    /* The reduction loop over ck-deep chunks: commit chunk c to LDS while
     * chunk c + 1's loads are in flight, then emit_mfmas(accs). Returns the
     * final accumulators. */
    template <class Fn>
    std::vector<V> chunk_loop(int n_acc,
                              V red_total,
                              Fn&& emit_mfmas,
                              const char* iv_name,
                              bool pin_prefetch,
                              bool tail = false)
    {
        V red = tail ? red_total : NULL;
        std::vector<V> xs0, ws0;
        issue_loads(c0, c0, &xs0, &ws0, tail ? c0 : NULL, red);
        size_t n_x = xs0.size();
        V zero = rocke_b_zero_vec_f32(b, g.acc_per_lane);

        std::vector<std::string> names;
        std::vector<V> inits;
        for(int i = 0; i < n_acc; ++i)
        {
            names.push_back("acc" + std::to_string(i));
            inits.push_back(zero);
        }
        for(size_t i = 0; i < xs0.size(); ++i)
        {
            names.push_back("xs" + std::to_string(i));
            inits.push_back(xs0[i]);
        }
        for(size_t i = 0; i < ws0.size(); ++i)
        {
            names.push_back("ws" + std::to_string(i));
            inits.push_back(ws0[i]);
        }
        V n_chunks;
        if(tail)
        {
            n_chunks = e.cdivi(red_total, g.ck);
        }
        else
        {
            V n_chunks_a = e.div(red_total, e.ci(g.ck));
            n_chunks = e.smax(n_chunks_a, c1);
        }

        auto body_fn = [&](V iv, const std::vector<V>& carried) -> std::vector<V> {
            std::vector<V> accs(carried.begin(), carried.begin() + n_acc);
            std::vector<V> xs(carried.begin() + n_acc, carried.begin() + n_acc + n_x);
            std::vector<V> ws(carried.begin() + n_acc + n_x, carried.end());
            rocke_b_sync_fence(b, "workgroup");
            commit(xs, ws);
            rocke_b_sync_fence(b, "workgroup");
            V nxt = e.add(iv, c1);
            V cx = e.mul(nxt, x_chunk_bytes);
            V cw = e.mul(nxt, w_chunk_bytes);
            std::vector<V> xs_n, ws_n;
            issue_loads(cx, cw, &xs_n, &ws_n, tail ? nxt : NULL, red);
            if(pin_prefetch)
            {
                rocke_b_sched_barrier(b, 0);
            }
            emit_mfmas(accs);
            std::vector<V> out = accs;
            out.insert(out.end(), xs_n.begin(), xs_n.end());
            out.insert(out.end(), ws_n.begin(), ws_n.end());
            return out;
        };
        std::vector<V> results = e.for_iter(c0, n_chunks, c1, names, inits, iv_name, body_fn);
        if((int)results.size() < n_acc)
        {
            return std::vector<V>();
        }
        return std::vector<V>(results.begin(), results.begin() + n_acc);
    }
};

} // namespace rocke_dnchw
