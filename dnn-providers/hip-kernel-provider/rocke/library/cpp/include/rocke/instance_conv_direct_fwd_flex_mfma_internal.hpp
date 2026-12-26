/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/instance_conv_direct_fwd_flex_mfma_internal.hpp -- PRIVATE helpers
 * shared by the C++ port of library/kernels/common/conv_direct_fwd_flex_mfma.py
 * (conv_direct_fwd_flex_mfma.cpp: spec, validator and the main kernel;
 * conv_direct_fwd_flex_mfma_cs4.cpp / _cs2.cpp: the cs 4 / cs 2 kernels).
 * Declares no public API.
 *
 * The Python module's WIP switches (EPI_CONC, CS4_UNROLL, P1_WALK, ...) are
 * module constants; the port follows the paths their committed values select
 * and drops the others. Changing one in Python is an emission change that
 * needs the same change here.
 *
 * Every IR op (including each arith.constant) is emitted in the order the
 * Python builder emits it; see the contract in
 * rocke/instance_conv_direct_wgrad_internal.hpp.
 */
#ifndef ROCKE_INSTANCE_CONV_DIRECT_FWD_FLEX_MFMA_INTERNAL_HPP
#define ROCKE_INSTANCE_CONV_DIRECT_FWD_FLEX_MFMA_INTERNAL_HPP

#include <stdint.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "rocke/instance_conv_direct_fwd_flex_mfma.h"
#include "rocke/instance_conv_direct_grouped_internal.h" /* rocke_dconv_* */
#include "rocke/instance_conv_direct_wgrad_internal.hpp"

namespace rocke_ffx
{

using rocke_dwg::V;

constexpr int kCK = 64; /* channels per chunk */
constexpr int kXT = 4; /* 16-pixel MFMA tiles per wave */
constexpr int kPersist = ROCKE_DIRECT_PERSISTENT_BLOCKS; /* blocks of the persistent grid */
constexpr int kRot = 97; /* per-round rotation of the item walk */
constexpr int kWaves = 8;
constexpr int64_t kOob = ((int64_t)1 << 31) - 1;
/* zf: the dX pixel index of the epilogue's LDS table keeps the low ZF_BITS
 * bits; bit ZF_BITS + d flags that tapless neighbour d lies inside dX. */
constexpr int kZfBits = 26;
/* zl: phase pixels of a light zero unit (8 per wave) */
constexpr int kZlPx = 64;
/* The index and at least one flag bit share a non-negative i32 word; the
 * validator refuses N * H * W >= 2^kZfBits and kZfBits + |ds_zero_deltas| > 31. */
static_assert(kZfBits >= 1 && kZfBits + 1 <= 31, "zf: no room for a flag bit");

/* One axis phase of a ds dgrad: (taps T, input offset pa, filter position of
 * tap 0). */
struct Phase
{
    int t, pa, f0;
};

/* ds_strides(spec): row and column phases (h1: one row phase). */
std::pair<int, int> ds_strides(const rocke_fwd_flex_mfma_spec_t* s);
/* ds_phases(spec): per axis (rows, columns), per output phase. */
std::pair<std::vector<Phase>, std::vector<Phase>> ds_phases(const rocke_fwd_flex_mfma_spec_t* s);
/* ds_order(spec): the output phases (a, b) in falling tap count. */
std::vector<std::pair<int, int>> ds_order(const rocke_fwd_flex_mfma_spec_t* s);
/* ds_zero_deltas(spec): zf's (row, column) offsets to the tapless phases. */
std::vector<std::pair<int, int>> ds_zero_deltas(const rocke_fwd_flex_mfma_spec_t* s);
/* _tap_grid(spec): rows and columns of the taps a step walks. */
std::pair<int, int> tap_grid(const rocke_fwd_flex_mfma_spec_t* s);
/* _tab_taps / _tab_bytes / _wt_half / _w_elems / _nxi / _tab_db. */
int tab_taps(const rocke_fwd_flex_mfma_spec_t* s);
long long tab_bytes(const rocke_fwd_flex_mfma_spec_t* s);
int wt_half(const rocke_fwd_flex_mfma_spec_t* s);
long long w_elems(const rocke_fwd_flex_mfma_spec_t* s);
int nxi(const rocke_fwd_flex_mfma_spec_t* s);
bool tab_db(const rocke_fwd_flex_mfma_spec_t* s, const char* arch);

/* The kernel prologue every builder shares: the kernel attributes and the
 * forward (ds: dgrad) kernarg block. */
bool emit_prologue(rocke_ir_builder_t* b,
                   const rocke_fwd_flex_mfma_spec_t* spec,
                   const rocke_type_t* io_type,
                   const char* direction,
                   rocke_dconv_params_t* P);

/* _Div: division by a runtime divisor through a magic number formed once. */
struct Div
{
    V d = NULL, m = NULL, l = NULL;
    V div(rocke_ir_builder_t* b, V n) const;
    V mod(rocke_ir_builder_t* b, V n) const;
};

/* _divs(b, lane, ds): the magic numbers of every divisor formed together, lane
 * i for divisor i, then read back with v_readlane. */
std::vector<Div> divs(rocke_ir_builder_t* b, V lane, const std::vector<V>& ds);

/* `b.inline_asm("", "=v,0" / "=s,0", [v], I32, sideeffect=True)`. */
V opaque(rocke_ir_builder_t* b, V v, bool sgpr);

/* _dma_lds: 16-byte buffer_load ... lds of every lane into LDS at dst. */
void dma_lds(rocke_ir_builder_t* b, V rsrc, V dst, V voff, V soff);
/* _dma_lds_at: the same at the wave-uniform base (an SGPR) plus imm. */
void dma_lds_at(rocke_ir_builder_t* b, V rsrc, V base, int imm, V voff, V soff);

/* `b.s_setprio(prio); b.s_barrier_bare(); b.sched_barrier(0)`. */
void bar(rocke_ir_builder_t* b, int prio);

/* _pf_split(b, spec, params, G, nch, tid, compute): pf (cold-robust weight
 * prefetch): blocks below G run compute, the rest touch the weights' 128-byte
 * lines (_pf_weights); without pf every block runs compute. */
void pf_split(rocke_ir_builder_t* b,
              const rocke_fwd_flex_mfma_spec_t* spec,
              const rocke_dconv_params_t* P,
              V G,
              V nch,
              V tid,
              const std::function<void()>& compute);

/* The cs 4 and cs 2 kernels (the spec is valid). */
rocke_kernel_def_t*
    build_cs4(rocke_ir_builder_t* b, const rocke_fwd_flex_mfma_spec_t* spec, const char* arch);
rocke_kernel_def_t*
    build_cs2(rocke_ir_builder_t* b, const rocke_fwd_flex_mfma_spec_t* spec, const char* arch);

} // namespace rocke_ffx

#endif /* ROCKE_INSTANCE_CONV_DIRECT_FWD_FLEX_MFMA_INTERNAL_HPP */
