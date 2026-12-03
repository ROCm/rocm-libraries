/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * C++ GEMM dispatcher (rocke/gemm_dispatch.h): the validity and launch rules of the universal
 * GEMM body on the full spec mirror -- instances/common/gemm_universal.py (is_valid_spec,
 * launch_shape_error, _g1_launch_error, sia_table, the LDS plan), gemm_asm_loop.py (the
 * hand-ordered K-tile tables), gemm_mn_operand.py (MN-contiguous operands) and
 * dispatch/gemm/support.py (the dispatcher's support predicates).
 */
#include "gemm_dispatch_internal.h"
#include "gemm_universal_rules.h"

#include <algorithm>
#include <map>
#include <set>
#include <sstream>

namespace rocke
{
namespace gemm_dispatch
{
namespace detail
{

namespace
{

bool is_gemm_layout(const std::string& lay)
{
    return lay == "RCR" || lay == "RRR" || lay == "CRR" || lay == "CCR";
}

std::string upper(std::string s)
{
    for(auto& c : s)
        c = (char)toupper((unsigned char)c);
    return s;
}

bool ilog2_exact(int64_t x, int64_t* out)
{
    if(x <= 0 || (x & (x - 1)))
        return false;
    int64_t b = 0;
    while((int64_t(1) << b) < x)
        ++b;
    *out = b;
    return true;
}

} // namespace

/* ------------------------------------------------------------------ load vectors */

bool choose_load_vec(
    int64_t tile_m, int64_t tile_n, int64_t tile_k, int64_t block_size, int64_t* out)
{
    int64_t threads = block_size;
    int64_t v = 8;
    while(v >= 1)
    {
        if(tile_k % v)
        {
            v /= 2;
            continue;
        }
        int64_t a_vecs = (tile_m * tile_k) / v;
        int64_t b_vecs = (tile_n * tile_k) / v;
        if(threads == 0 || a_vecs < threads || b_vecs < threads || a_vecs % threads
           || b_vecs % threads)
        {
            v /= 2;
            continue;
        }
        *out = v;
        return true;
    }
    return false;
}

/* --------------------------------------------------------------------- LDS plan */

bool ab_double_buffer_decision(const UGemm& s, int64_t lds_cap, int64_t eb_a, int64_t eb_b)
{
    const Trait& tr = s.trait;
    if(tr.pipeline != "compv4" || tr.direct_to_lds)
        return false;
    if(tr.ab_double_buffer.has_value())
        return *tr.ab_double_buffer;
    int64_t ab_single
        = (s.tile.tile_m * eb_a + s.tile.tile_n * eb_b) * (s.tile.tile_k + tr.lds_k_pad);
    bool db_fits_2wg = (2 * ab_single) * 2 <= lds_cap;
    return tr.epilogue != "cshuffle" && db_fits_2wg;
}

void universal_lds_bytes(const UGemm& s,
                         int64_t lds_cap,
                         int64_t eb_a,
                         int64_t eb_b,
                         int64_t eb_c,
                         int64_t* total,
                         int64_t* ab_out,
                         int64_t* c_out)
{
    const Trait& tr = s.trait;
    const Tile& t = s.tile;
    int64_t pad = tr.direct_to_lds ? 0 : tr.lds_k_pad;
    int64_t ab_single = (t.tile_m * eb_a + t.tile_n * eb_b) * (t.tile_k + pad);
    bool db = ab_double_buffer_decision(s, lds_cap, eb_a, eb_b);
    int64_t ab = ab_single * ((tr.dtl_prefetch || db) ? 2 : 1);
    if(tr.direct_to_lds && tr.dtl_prefetch && tr.dtl_stages >= 2)
        ab = ab_single * tr.dtl_stages;
    int64_t c = tr.epilogue == "cshuffle" ? t.tile_m * t.tile_n * eb_c : 0;
    *total = tr.cshuffle_no_alias ? ab + c : std::max(ab, c);
    *ab_out = ab;
    *c_out = c;
}

/* ------------------------------------------------------------- gemm_mn_operand */

bool mn_layout_letters_x(const std::string& layout, bool* a_mn, bool* b_mn)
{
    std::string lay = upper(layout);
    if(lay.size() != 3 || (lay[0] != 'R' && lay[0] != 'C') || (lay[1] != 'R' && lay[1] != 'C')
       || lay[2] != 'R')
        return false;
    *a_mn = lay[0] == 'C';
    *b_mn = lay[1] == 'R';
    return true;
}

bool MnLayout::conflict_free() const
{
    return blk_bits.size() >= 3 && blk_bits[0] == 0 && blk_bits[1] == 1 && blk_bits[2] == 3;
}

namespace
{

/* gemm_mn_operand.default_mn_chunk (false: ValueError) */
bool default_mn_chunk(int64_t tile_mn, int64_t tile_k, int64_t warp_ext, int64_t* out)
{
    if(tile_mn > 128)
    {
        int64_t w = std::max({warp_ext, (int64_t)1024 * 4 / tile_k, (int64_t)16});
        if(w <= 256 && (w & (w - 1)) == 0 && tile_mn % w == 0
           && (warp_ext % w == 0 || w % warp_ext == 0))
        {
            *out = w;
            return true;
        }
    }
    int64_t best = 0;
    int64_t w = 16;
    while(w <= std::min(tile_mn, (int64_t)256))
    {
        bool ok = tile_mn % w == 0 && (warp_ext % w == 0 || w % warp_ext == 0);
        if(ok && tile_k * w * 2 >= 1024)
            best = w;
        w *= 2;
    }
    if(!best)
        return false;
    *out = best;
    return true;
}

} // namespace

bool make_mn_layout(int64_t tile_mn,
                    int64_t tile_k,
                    int64_t block_size,
                    int64_t wave_size,
                    int64_t warp_ext,
                    int64_t pad,
                    int64_t chunk,
                    bool sub_perm,
                    MnLayout* out,
                    std::string* why)
{
    MnLayout l;
    l.tile_mn = tile_mn;
    l.tile_k = tile_k;
    l.block_size = block_size;
    l.wave_size = wave_size;
    l.warp_ext = warp_ext;
    l.pad = pad;
    l.chunk = chunk;
    l.sub_perm = sub_perm;
    int64_t W = chunk;
    if(!W && !default_mn_chunk(tile_mn, tile_k, warp_ext, &W))
        return set_why(why, "no MN chunk width");
    l.W = W;
    if(wave_size != 64)
        return set_why(why, "MN operand DTL is built for wave64 (1 KiB per wave)");
    if(tile_k < 32)
        return set_why(why, "MN operand reader needs tile_k >= 32 (16x16x32 atoms)");
    if(W == 0 || tile_mn % W || 2 * W > 1024 || W < 16)
        return set_why(why, "MN chunk does not tile tile_mn");
    if(warp_ext == 0 || !(warp_ext % W == 0 || W % warp_ext == 0))
        return set_why(why, "MN chunk vs wave extent");
    int64_t R = 1024 / (2 * W);
    l.R = R;
    int64_t tk, wb, rb;
    if(!ilog2_exact(tile_k, &tk))
        return set_why(why, "tile_k is not a power of two");
    if(!ilog2_exact(W, &wb))
        return set_why(why, "MN chunk is not a power of two");
    std::vector<int64_t> low;
    for(int64_t bt : {0, 1, 3})
        if(bt < tk)
            low.push_back(bt);
    std::vector<int64_t> rest;
    for(int64_t bt = 0; bt < tk; ++bt)
        if(std::find(low.begin(), low.end(), bt) == low.end())
            rest.push_back(bt);
    if(!ilog2_exact(R, &rb))
        return set_why(why, "rows per block is not a power of two");
    std::vector<int64_t> row(rest.begin(), rest.begin() + std::min((size_t)rb, rest.size()));
    rest.erase(rest.begin(), rest.begin() + std::min((size_t)rb, rest.size()));
    while((int64_t)row.size() < rb)
    {
        if(low.empty())
            return set_why(why, "pop from empty list");
        row.push_back(low.back());
        low.pop_back();
    }
    l.row_bits = row;
    l.blk_bits = low;
    l.blk_bits.insert(l.blk_bits.end(), rest.begin(), rest.end());
    if(l.n_waves() == 0 || l.n_blocks() % l.n_waves())
        return set_why(why, "LDS blocks are not whole DTL passes");
    *out = l;
    return true;
}

bool uses_mn_dtl(const UGemm& s)
{
    return s.trait.direct_to_lds && s.trait.dtl_prefetch && s.trait.dtl_stages >= 2;
}

bool spec_mn_layouts(const UGemm& s,
                     bool a_sub_perm,
                     bool* has_a,
                     MnLayout* la,
                     bool* has_b,
                     MnLayout* lb,
                     std::string* why)
{
    bool a_mn, b_mn;
    if(!mn_layout_letters_x(s.data.layout, &a_mn, &b_mn))
        return set_why(why, "unsupported GEMM layout '" + s.data.layout + "'");
    *has_a = false;
    *has_b = false;
    if(!uses_mn_dtl(s))
        return true;
    const Tile& t = s.tile;
    if(a_mn)
    {
        if(t.warp_m == 0)
            return set_why(why, "warp_m 0");
        if(!make_mn_layout(t.tile_m,
                           t.tile_k,
                           s.block_size,
                           s.wave_size,
                           t.tile_m / t.warp_m,
                           s.trait.mn_pad,
                           s.trait.mn_chunk,
                           a_sub_perm,
                           la,
                           why))
            return false;
        *has_a = true;
    }
    if(b_mn)
    {
        if(t.warp_n == 0)
            return set_why(why, "warp_n 0");
        if(!make_mn_layout(t.tile_n,
                           t.tile_k,
                           s.block_size,
                           s.wave_size,
                           t.tile_n / t.warp_n,
                           s.trait.mn_pad,
                           s.trait.mn_chunk,
                           s.trait.sab_vec16,
                           lb,
                           why))
            return false;
        *has_b = true;
    }
    return true;
}

namespace
{

/* gemm_mn_operand._vp_mn_error */
std::string vp_mn_error(
    const UGemm& s, bool a_mn, bool b_mn, const std::string& why0, int64_t v, int64_t kv)
{
    const Tile& t = s.tile;
    const Trait& tr = s.trait;
    if(kv != 2 && kv != 4 && kv != 8)
        return why0 + ": vp_mn_kv must be 2 / 4 / 8 (got " + std::to_string(kv) + ")";
    if(v != 2 && v != 4 && v != 8)
        return why0 + ": vp_mn_kv needs mn_vec 2 / 4 / 8 (whole-dword loads; got "
               + std::to_string(v) + ")";
    if(tr.vp_mn_order < 0 || tr.vp_mn_order > 3)
        return why0 + ": vp_mn_order must be 0..3 (got " + std::to_string(tr.vp_mn_order) + ")";
    if(tr.vp_mn_worder < 0 || tr.vp_mn_worder > 3)
        return why0 + ": vp_mn_worder must be 0..3 (got " + std::to_string(tr.vp_mn_worder) + ")";
    if(tr.vp_mn_pipe != 0 && tr.vp_mn_pipe != 1)
        return why0 + ": vp_mn_pipe must be 0 / 1 (got " + std::to_string(tr.vp_mn_pipe) + ")";
    if(tr.vp_mn_wrap != 0 && tr.vp_mn_wrap != 1)
        return why0 + ": vp_mn_wrap must be 0 / 1 (got " + std::to_string(tr.vp_mn_wrap) + ")";
    bool mns[2] = {a_mn, b_mn};
    int64_t tiles[2] = {t.tile_m, t.tile_n};
    const char* nms[2] = {"A", "B"};
    for(int i = 0; i < 2; ++i)
    {
        if(!mns[i])
            continue;
        int64_t tile_mn = tiles[i];
        std::string blk = why0 + ": " + nms[i] + " tile " + std::to_string(tile_mn) + "x"
                          + std::to_string(t.tile_k) + " is not a whole number of "
                          + std::to_string(kv) + "x" + std::to_string(v) + " micro-blocks";
        if(tile_mn % v || t.tile_k % kv)
            return blk;
        if(((tile_mn / v) * (t.tile_k / kv)) % s.block_size && !tr.vp_mn_wrap)
            return blk + " per thread (" + std::to_string(s.block_size) + " threads)";
        int64_t q = tr.vp_mn_order == 2 ? 4 : (tr.vp_mn_order == 3 ? 2 : 1);
        if((tile_mn / v) % q)
            return why0 + ": vp_mn_order " + std::to_string(tr.vp_mn_order) + " groups "
                   + std::to_string(q) + " M / N blocks; " + nms[i] + " has "
                   + std::to_string(tile_mn / v);
    }
    return "";
}

/* gemm_mn_operand._mn_generic_error */
std::string mn_generic_error(
    const UGemm& s, const std::string& arch, bool a_mn, bool b_mn, const std::string& why0)
{
    const Tile& t = s.tile;
    const Trait& tr = s.trait;
    if(arch != "gfx942" && arch != "gfx950")
        return why0 + ": the VGPR-staged MN operand path is built for ('gfx942', 'gfx950')";
    if(s.data.dtype_a != "fp16" && s.data.dtype_a != "bf16")
        return why0 + ": 16-bit A/B only";
    if(tr.direct_to_lds)
        return why0
               + ": direct_to_lds without the alias-scoped ring (dtl_stages >= 2) is "
                 "K-contiguous-only";
    if(tr.preshuffle_b)
        return why0 + ": preshuffle_b is K-contiguous-only";
    if(tr.streamk)
        return why0 + ": streamk is K-contiguous-only";
    if(tr.pipeline == "wsp3")
        return why0 + ": pipeline wsp3 is K-contiguous-only";
    if(tr.vgpr_prefetch > 0 && !tr.vp_mn_kv)
        return why0 + ": vgpr_prefetch without vp_mn_kv is K-contiguous-only";
    int64_t v = tr.mn_vec;
    if(v != 1 && v != 2 && v != 4 && v != 8)
        return why0 + ": mn_vec must be 1 / 2 / 4 / 8 (got " + std::to_string(v) + ")";
    if(tr.vp_mn_kv)
        return vp_mn_error(s, a_mn, b_mn, why0, v, tr.vp_mn_kv);
    bool mns[2] = {a_mn, b_mn};
    int64_t tiles[2] = {t.tile_m, t.tile_n};
    for(int i = 0; i < 2; ++i)
    {
        if(!mns[i])
            continue;
        int64_t tile_mn = tiles[i];
        if(tile_mn % v || s.block_size == 0 || (tile_mn * t.tile_k / v) % s.block_size)
            return why0 + ": " + (i == 0 ? "A" : "B") + " tile " + std::to_string(tile_mn) + "x"
                   + std::to_string(t.tile_k) + " is not a whole number of " + std::to_string(v)
                   + "-element loads per thread (" + std::to_string(s.block_size) + " threads)";
    }
    return "";
}

/* gemm_mn_operand.mn_layout_error ("" = None) */
std::string mn_layout_error(const UGemm& s, const std::string& arch, bool a_sub_perm)
{
    bool a_mn, b_mn;
    if(!mn_layout_letters_x(s.data.layout, &a_mn, &b_mn))
        return "unsupported GEMM layout '" + s.data.layout + "'";
    const Tile& t = s.tile;
    const Trait& tr = s.trait;
    if(!(a_mn || b_mn))
    {
        if(tr.mn_ld_any)
            return "mn_ld_any needs an MN-contiguous operand (layout RRR / CRR / CCR)";
        return "";
    }
    std::string why = "layout " + s.data.layout;
    if(tr.mn_ld_any)
    {
        if(!uses_mn_dtl(s))
            return why + ": mn_ld_any is a DTL-ring lever (dtl_stages >= 2)";
        if(tr.split_k > 1 || tr.split_k_serial || tr.streamk)
            return why
                   + ": mn_ld_any shifts the last tile onto rows of the one before it (split-K / "
                     "stream-K would add those partials twice)";
        if(s.batched)
            return why + ": mn_ld_any is built for the non-batched body";
    }
    if(!uses_mn_dtl(s))
        return mn_generic_error(s, arch, a_mn, b_mn, why);
    if(arch != "gfx950")
        return why + ": MN-contiguous operands need ds_read_b64_tr_b16 (('gfx950',))";
    if(s.data.dtype_a != "fp16" && s.data.dtype_a != "bf16")
        return why + ": 16-bit A/B only";
    if(!(tr.direct_to_lds && tr.dtl_prefetch && tr.dtl_stages >= 2))
        return why
               + ": needs the alias-scoped DTL ring (direct_to_lds, dtl_prefetch, dtl_stages >= "
                 "2)";
    if(!(t.warp_tile_m == 16 && t.warp_tile_n == 16 && t.warp_tile_k == 32))
        return why + ": transpose fragments are built for the 16x16x32 atom";
    if(t.warp_k != 1)
        return why + ": warp_k must be 1";
    if(tr.pingpong > 0)
        return why + ": pingpong is K-contiguous-only";
    if(!tr.asm_loop.empty())
        return why + ": asm_loop is K-contiguous-only";
    if(tr.asm_loop_rawrd)
        return why + ": asm_loop_rawrd is K-contiguous-only";
    if(b_mn && tr.rilv_vec_epilogue)
        return why + ": rilv_vec_epilogue with an N-contiguous B is K-contiguous-only";
    if(tr.preshuffle_b)
        return why + ": preshuffle_b is K-contiguous-only";
    if(tr.streamk)
        return why + ": streamk is K-contiguous-only";
    if(tr.lds_row_interleave)
    {
        if(a_mn && b_mn)
            return why + ": lds_row_interleave with both operands MN-contiguous (register spills)";
        if(tr.sched_strategy != "iterative-minreg")
            return why
                   + ": lds_row_interleave with an MN-contiguous operand requires "
                     "sched_strategy='iterative-minreg'";
    }
    if(!(tr.mn_pad == 0 || tr.mn_pad == 16 || tr.mn_pad == 32 || tr.mn_pad == 64))
        return why + ": mn_pad must be 0 / 16 / 32 / 64 (got " + std::to_string(tr.mn_pad) + ")";
    bool ha, hb;
    MnLayout la, lb;
    std::string w;
    if(!spec_mn_layouts(s, a_sub_perm, &ha, &la, &hb, &lb, &w))
        return why + ": " + w;
    if(tr.pad_k && !(tr.dtl_tight_rsrc && !tr.dtl_tight_ragged_only))
        return why + ": pad_k with an MN-contiguous operand needs dtl_tight_rsrc on every operand";
    if(a_mn && tr.pad_m && !tr.dtl_tight_rsrc)
        return why + ": pad_m with an M-contiguous A needs dtl_tight_rsrc";
    if(b_mn && tr.pad_n && !tr.dtl_tight_rsrc)
        return why + ": pad_n with an N-contiguous B needs dtl_tight_rsrc";
    return "";
}

/* gemm_mn_operand.mn_launch_error ("" = None) */
std::string mn_launch_error(const UGemm& s, int64_t M, int64_t N, int64_t K)
{
    (void)K;
    bool a_mn, b_mn;
    if(!mn_layout_letters_x(s.data.layout, &a_mn, &b_mn))
        return "unsupported GEMM layout '" + s.data.layout + "'";
    bool dtl = uses_mn_dtl(s);
    int64_t v = dtl ? 8 : s.trait.mn_vec;
    bool any_ld = dtl && s.trait.mn_ld_any;
    bool mns[2] = {a_mn, b_mn};
    int64_t lds[2] = {M, N};
    int64_t tiles[2] = {s.tile.tile_m, s.tile.tile_n};
    for(int i = 0; i < 2; ++i)
    {
        if(mns[i] && any_ld)
        {
            if(lds[i] < tiles[i])
                return "layout " + s.data.layout + ": mn_ld_any leading dimension below the tile";
            continue;
        }
        if(mns[i] && (v == 0 || pmod(lds[i], v)))
            return "layout " + s.data.layout + ": MN-contiguous leading dimension not a multiple";
    }
    return "";
}

/* gemm_mn_operand.mn_lds_extra_bytes */
int64_t mn_lds_extra_bytes(const UGemm& s, bool a_sub_perm)
{
    bool ha, hb;
    MnLayout la, lb;
    std::string w;
    if(!spec_mn_layouts(s, a_sub_perm, &ha, &la, &hb, &lb, &w))
        return 0;
    int64_t S = s.trait.dtl_stages;
    int64_t out = 0;
    if(ha)
        out += la.n_blocks() * la.pad * S;
    if(hb)
        out += lb.n_blocks() * lb.pad * S;
    return out;
}

/* ---------------------------------------------------------------------- sia */

/* gemm_universal.sia_table: "" = ok, else the ValueError text */
std::string sia_table_error(const UGemm& s)
{
    const Tile& t = s.tile;
    const Trait& tr = s.trait;
    int64_t mm = 0, mn = 0;
    if(!t.mfmas_m(&mm) || !t.mfmas_n(&mn))
        return "tile not divisible";
    int64_t n = mm * mn;
    int64_t ntot = 2 * n;
    int64_t e = std::max((int64_t)1, tr.sia_read_every);
    int64_t bs = std::max((int64_t)1, s.block_size);
    std::map<char, int64_t> cnt = {{'A', mm}, {'B', mn}};
    std::map<char, int64_t> npass
        = {{'A', cdiv(t.tile_m * t.tile_k / 8, bs)}, {'B', cdiv(t.tile_n * t.tile_k / 8, bs)}};
    char X = tr.sia_b_first ? 'B' : 'A';
    char Y = tr.sia_b_first ? 'A' : 'B';
    if(tr.sia_tensile)
    {
        if(!(mm == 8 && mn == 8 && npass['A'] == 8 && npass['B'] == 8))
            return "sia_tensile needs 8x8 MFMAs per atom and 8 + 8 DTL issues";
        return "";
    }
    int64_t gap = std::max((int64_t)1, tr.sia_rel_gap);
    struct Rd
    {
        int64_t slot;
        char op;
        int64_t idx;
    };
    std::vector<std::pair<char, int64_t>> useq;
    if(tr.sia_use_order)
    {
        useq.push_back({'A', 0});
        for(int64_t j = 0; j < mn; ++j)
            useq.push_back({'B', j});
        for(int64_t j = 1; j < mm; ++j)
            useq.push_back({'A', j});
    }
    std::vector<Rd> rd1;
    for(int64_t j = 0; j < cnt[X]; ++j)
        rd1.push_back({j * e, X, j});
    if(rd1.empty())
        return "list index out of range";
    int64_t last_x = rd1.back().slot;
    int64_t rel_x = 0, y0;
    if(tr.sia_split_rel)
    {
        rel_x = last_x + gap;
        y0 = rel_x + 1;
    }
    else
        y0 = last_x + e;
    for(int64_t j = 0; j < cnt[Y]; ++j)
        rd1.push_back({y0 + j * e, Y, j});
    if(tr.sia_use_order)
    {
        rd1.clear();
        for(size_t j = 0; j < useq.size(); ++j)
            rd1.push_back({(int64_t)j * e, useq[j].first, useq[j].second});
    }
    int64_t last_y = rd1.back().slot;
    int64_t rel_y = last_y + gap;
    std::vector<std::pair<int64_t, std::string>> rel;
    if(tr.sia_split_rel)
        rel = {{rel_x, std::string(1, X)}, {rel_y, std::string(1, Y)}};
    else
        rel = {{rel_y, std::string(1, X) + Y}};
    int64_t acq_x = tr.sia_plr ? n + tr.sia_acq_gap : n + fdiv(n, 2);
    if(tr.sia_merge_sync)
    {
        acq_x = std::max(acq_x, last_y + 1);
        rel.clear();
    }
    else if(acq_x <= rel_y)
        acq_x = rel_y + 1;
    std::vector<Rd> rd0;
    std::vector<std::pair<int64_t, std::string>> acq;
    int64_t nread0 = cnt[X] + cnt[Y];
    auto fit = [&](int64_t start, int64_t k) {
        int64_t room = ntot - start;
        return std::max((int64_t)1, std::min(e, fdiv(room, std::max((int64_t)1, k))));
    };
    if(tr.sia_split_acq)
    {
        acq.push_back({acq_x, std::string(1, X)});
        int64_t ex = fit(acq_x + 1, nread0);
        for(int64_t j = 0; j < cnt[X]; ++j)
            rd0.push_back({acq_x + 1 + j * ex, X, j});
        int64_t acq_y = rd0.back().slot + 1;
        acq.push_back({acq_y, std::string(1, Y)});
        int64_t ey = fit(acq_y + 1, cnt[Y]);
        for(int64_t j = 0; j < cnt[Y]; ++j)
            rd0.push_back({acq_y + 1 + j * ey, Y, j});
    }
    else
    {
        acq.push_back({acq_x, std::string(1, X) + Y});
        int64_t ex = fit(acq_x + 1, nread0);
        for(int64_t j = 0; j < cnt[X]; ++j)
            rd0.push_back({acq_x + 1 + j * ex, X, j});
        int64_t st = rd0.back().slot + ex;
        for(int64_t j = 0; j < cnt[Y]; ++j)
            rd0.push_back({st + j * ex, Y, j});
        if(tr.sia_merge_sync)
            for(auto& r : rd0)
                r.slot -= 1;
        if(tr.sia_use_order)
        {
            int64_t st0 = tr.sia_merge_sync ? acq_x : acq_x + 1;
            rd0.clear();
            for(size_t j = 0; j < useq.size(); ++j)
                rd0.push_back({st0 + (int64_t)j * ex, useq[j].first, useq[j].second});
        }
    }
    if(rd0.back().slot >= ntot)
        return "next-tile reads overflow the tile";
    if(last_y >= n)
        return "next-atom reads must finish inside the first atom";
    std::map<char, int64_t> rel_of;
    for(const auto& r : rel)
        for(char op : r.second)
            rel_of[op] = r.first;
    if(tr.sia_merge_sync)
        rel_of = {{X, acq_x}, {Y, acq_x}};
    std::set<int64_t> busy;
    for(const auto& r : rd1)
        busy.insert(r.slot);
    for(const auto& r : rd0)
        busy.insert(r.slot);
    for(const auto& r : rel)
        busy.insert(r.first);
    for(const auto& r : acq)
        busy.insert(r.first);
    int64_t stride = std::max((int64_t)1, tr.sia_dtl_stride);
    std::vector<std::pair<char, int64_t>> seq;
    for(int64_t p = 0; p < npass[X]; ++p)
        seq.push_back({X, p});
    for(int64_t p = 0; p < npass[Y]; ++p)
        seq.push_back({Y, p});
    if(!rel_of.count(X) || !rel_of.count(Y))
        return "KeyError";
    int64_t lo0 = rel_of[X] + 1;
    std::vector<int64_t> dtl;
    int64_t L = (int64_t)seq.size();
    if(tr.sia_dtl_spread)
    {
        std::vector<int64_t> fr;
        for(int64_t sl = lo0; sl < ntot; ++sl)
            if(!busy.count(sl))
                fr.push_back(sl);
        int64_t prev = -1;
        for(int64_t j = 0; j < L; ++j)
        {
            char op = seq[j].first;
            int64_t left = L - j;
            int64_t tgt
                = !fr.empty()
                      ? fr[std::min((int64_t)fr.size() - 1, fdiv(j * (int64_t)fr.size(), L))]
                      : lo0;
            int64_t want = std::max({tgt, rel_of[op] + 1, prev + 1});
            if(prev >= 0 && (ntot - (prev + stride)) >= left * 1)
                want = std::max(want, prev + stride);
            int64_t nxt = -1;
            for(int64_t sl : fr)
                if(sl >= want)
                {
                    nxt = sl;
                    break;
                }
            if(nxt >= 0 && ntot - nxt >= left)
                want = nxt;
            want = std::min(want, ntot - left);
            want = std::max({want, rel_of[op] + 1, prev + 1});
            dtl.push_back(want);
            prev = want;
        }
    }
    else
    {
        int64_t span = ntot - lo0;
        int64_t prev = -1;
        for(int64_t j = 0; j < L; ++j)
        {
            char op = seq[j].first;
            int64_t want = std::max({lo0 + fdiv(j * span, L), rel_of[op] + 1, prev + 1});
            dtl.push_back(want);
            prev = want;
        }
    }
    if(!dtl.empty() && *std::max_element(dtl.begin(), dtl.end()) >= ntot)
        return "DTL issues overflow the tile";
    return "";
}

/* -------------------------------------------------------------- asm loop tables */

struct Event
{
    int64_t k;
    std::string kind;
    std::string op;
    int64_t idx;
};

std::string seqs(int64_t k0, int64_t step, const std::string& ev, int n = 8)
{
    std::string o;
    for(int j = 0; j < n; ++j)
        o += (j ? " " : "") + std::to_string(k0 + j * step) + "/" + ev + "." + std::to_string(j);
    return o;
}

std::string join(const std::vector<std::string>& v)
{
    std::string o;
    for(size_t i = 0; i < v.size(); ++i)
        o += (i ? " " : "") + v[i];
    return o;
}

std::string table_tensile()
{
    return join({seqs(1, 2, "rB1"),
                 "20/wl 21/bar",
                 "23/dB.0 25/rA1.0 26/dB.1 28/rA1.1 29/dB.2 31/rA1.2",
                 "32/dB.3 34/rA1.3 35/dB.4 37/rA1.4 39/rA1.5 41/rA1.6",
                 "43/rA1.7",
                 "51/wl 52/bar",
                 "53/dB.5 56/dB.6 59/dB.7 62/dA.0 65/dA.1",
                 "68/vB 69/bar",
                 seqs(70, 2, "rB0"),
                 "86/dA.2 88/dA.3 90/dA.4 97/dA.5 101/dA.6",
                 "105/vA 106/bar",
                 seqs(107, 2, "rA0"),
                 "125/dA.7"});
}

std::string table_custom()
{
    return join({seqs(1, 2, "rB1"),
                 "21/wl 22/bar",
                 "23/dB.0 25/rA1.0 26/dB.1 28/rA1.1 29/dB.2 31/rA1.2",
                 "32/dB.3 34/rA1.3 35/dB.4 37/rA1.4 39/rA1.5 41/rA1.6",
                 "43/rA1.7",
                 "51/wl 52/bar",
                 "53/dB.5 56/dB.6 59/dB.7 62/dA.0 65/dA.1",
                 "86/dA.2 88/dA.3 90/dA.4",
                 "92/vAB 93/bar",
                 "94/rB0.0 95/rB0.1 96/rB0.2 97/dA.5 98/rB0.3 99/rB0.4",
                 "101/dA.6 103/rB0.5 104/rB0.6 105/rB0.7",
                 "106/rA0.0 107/rA0.1 110/rA0.2 113/rA0.3 115/rA0.4",
                 "118/rA0.5 121/rA0.6 124/rA0.7 125/dA.7 127/wl"});
}

std::string table_tensile_odd()
{
    return join({seqs(2, 2, "rB1"),
                 "20/wl 21/bar",
                 "23/rA1.0 24/dB.0 26/rA1.1 27/dB.1 29/rA1.2 30/dB.2",
                 "32/rA1.3 33/dB.3 35/rA1.4 36/dB.4 38/rA1.5 40/rA1.6",
                 "42/rA1.7",
                 "51/wl 52/bar",
                 "54/dB.5 57/dB.6 60/dB.7 63/dA.0 66/dA.1",
                 "68/vB 69/bar",
                 seqs(71, 2, "rB0", 7) + " 91/rB0.7",
                 "85/dA.2 87/dA.3 89/dA.4 96/dA.5 100/dA.6",
                 "105/vA 106/bar",
                 seqs(108, 2, "rA0"),
                 "124/dA.7"});
}

std::string table_custom_odd()
{
    return join({seqs(1, 2, "rB1"),
                 "21/wl 22/bar",
                 "23/rA1.0 24/dB.0 26/rA1.1 27/dB.1 29/rA1.2 30/dB.2",
                 "32/rA1.3 33/dB.3 35/rA1.4 36/dB.4 39/rA1.5 41/rA1.6",
                 "43/rA1.7",
                 "51/wl 52/bar",
                 "54/dB.5 57/dB.6 60/dB.7 63/dA.0 66/dA.1",
                 "85/dA.2 87/dA.3 89/dA.4",
                 "92/vAB 93/bar",
                 "94/rB0.0 95/rB0.1 96/dA.5 97/rB0.2 98/rB0.3 99/rB0.4",
                 "100/dA.6 103/rB0.5 104/rB0.6 105/rB0.7",
                 "106/rA0.0 107/rA0.1 110/rA0.2 113/rA0.3 115/rA0.4",
                 "118/rA0.5 121/rA0.6 123/rA0.7 124/dA.7 127/wl"});
}

std::string table_hbr(int64_t shift)
{
    std::vector<std::pair<char, int64_t>> order;
    order.push_back({'A', 0});
    for(int64_t j = 0; j < 8; ++j)
        order.push_back({'B', j});
    for(int64_t j = 1; j < 8; ++j)
        order.push_back({'A', j});
    std::vector<std::string> t;
    for(size_t j = 0; j < order.size(); ++j)
        t.push_back(std::to_string(1 + 2 * (int64_t)j + shift) + "/r" + order[j].first + "1."
                    + std::to_string(order[j].second));
    int64_t rel = 1 + 2 * ((int64_t)order.size() - 1) + 4;
    t.push_back(std::to_string(rel) + "/wl");
    t.push_back(std::to_string(rel) + "/bar");
    int64_t span = 128 - (rel - 1);
    std::vector<std::pair<char, int64_t>> dl;
    for(int64_t j = 0; j < 8; ++j)
        dl.push_back({'A', j});
    for(int64_t j = 0; j < 8; ++j)
        dl.push_back({'B', j});
    for(size_t j = 0; j < dl.size(); ++j)
        t.push_back(std::to_string(rel + fdiv((int64_t)j * span, (int64_t)dl.size()) + shift) + "/d"
                    + dl[j].first + "." + std::to_string(dl[j].second));
    int64_t acq = 64 + 4;
    t.push_back(std::to_string(acq) + "/wl");
    t.push_back(std::to_string(acq) + "/vAB");
    t.push_back(std::to_string(acq) + "/bar");
    for(size_t j = 0; j < order.size(); ++j)
        t.push_back(std::to_string(std::min((int64_t)128, acq + 1 + 2 * (int64_t)j + shift)) + "/r"
                    + order[j].first + "0." + std::to_string(order[j].second));
    return join(t);
}

bool is_digits(const std::string& s)
{
    if(s.empty())
        return false;
    for(char c : s)
        if(c < '0' || c > '9')
            return false;
    return true;
}

bool py_int(const std::string& s, int64_t* out)
{
    FieldValue v = parse_value(s);
    if(v.kind != FieldValue::INT)
        return false;
    *out = v.i;
    return true;
}

/* gemm_asm_loop.parse_table ("" = ok) */
std::string parse_table(const std::string& text, std::vector<Event>* out)
{
    struct E
    {
        int64_t k;
        size_t pos;
        Event e;
    };
    std::vector<E> evs;
    std::istringstream is(text);
    std::string tok;
    size_t pos = 0;
    while(is >> tok)
    {
        size_t sl = tok.find('/');
        if(sl == std::string::npos)
            return "asm_loop token '" + tok + "': expected K/EVENT";
        std::string ks = tok.substr(0, sl), ev = tok.substr(sl + 1);
        int64_t k;
        if(!py_int(ks, &k))
            return "invalid literal for int()";
        Event e{k, "", "", 0};
        if(ev == "wl" || ev == "bar")
            e.kind = ev;
        else if(ev == "vA" || ev == "vB" || ev == "vAB")
        {
            e.kind = "v";
            e.op = ev.substr(1);
        }
        else if(!ev.empty() && ev[0] == 'p' && is_digits(ev.substr(1)))
        {
            e.kind = "p";
            e.idx = std::strtoll(ev.c_str() + 1, nullptr, 10);
        }
        else if(!ev.empty() && ev[0] == 'l' && is_digits(ev.substr(1)))
        {
            e.kind = "l";
            e.idx = std::strtoll(ev.c_str() + 1, nullptr, 10);
        }
        else if(!ev.empty() && (ev[0] == 'r' || ev[0] == 'd') && ev.find('.') != std::string::npos)
        {
            size_t dot = ev.find('.');
            std::string head = ev.substr(0, dot), idx = ev.substr(dot + 1);
            int64_t ii;
            if(head == "rA1" || head == "rB1" || head == "rA0" || head == "rB0")
            {
                if(!py_int(idx, &ii))
                    return "invalid literal for int()";
                e.kind = std::string("r") + head[2];
                e.op = std::string(1, head[1]);
                e.idx = ii;
            }
            else if(head == "dA" || head == "dB")
            {
                if(!py_int(idx, &ii))
                    return "invalid literal for int()";
                e.kind = "d";
                e.op = std::string(1, head[1]);
                e.idx = ii;
            }
            else
                return "asm_loop token '" + tok + "': unknown event";
        }
        else
            return "asm_loop token '" + tok + "': unknown event";
        evs.push_back({k, pos, e});
        ++pos;
    }
    std::stable_sort(evs.begin(), evs.end(), [](const E& a, const E& b) {
        return a.k != b.k ? a.k < b.k : a.pos < b.pos;
    });
    out->clear();
    for(const auto& e : evs)
        out->push_back(e.e);
    return "";
}

/* gemm_asm_loop.check_table ("" = None) */
std::string check_table(const std::vector<Event>& evs)
{
    std::set<std::tuple<std::string, std::string, int64_t>> seen;
    for(const auto& e : evs)
    {
        if(!(0 <= e.k && e.k <= 128))
            return "event slot outside 0..128";
        if(e.kind == "r1" || e.kind == "r0" || e.kind == "d")
        {
            int64_t lim = 8;
            if(!(0 <= e.idx && e.idx < lim))
                return "index outside";
            auto key = std::make_tuple(e.kind, e.op, e.idx);
            if(seen.count(key))
                return "appears twice";
            seen.insert(key);
        }
        if(e.kind == "p" && !(0 <= e.idx && e.idx <= 3))
            return "s_setprio outside 0..3";
        if(e.kind == "l" && !(0 <= e.idx && e.idx <= 15))
            return "lgkmcnt outside 0..15";
    }
    for(const char* kind : {"r1", "r0", "d"})
        for(const char* op : {"A", "B"})
            for(int64_t j = 0; j < 8; ++j)
                if(!seen.count(std::make_tuple(std::string(kind), std::string(op), j)))
                    return "missing";
    for(const auto& e : evs)
        if(e.kind == "r1" && e.k > 64)
            return "after the second atom started";
    std::map<char, int> n_r1 = {{'A', 0}, {'B', 0}};
    std::map<char, bool> released = {{'A', false}, {'B', false}};
    std::map<char, bool> acquired = {{'A', false}, {'B', false}};
    std::map<char, bool> wl_ok = {{'A', false}, {'B', false}};
    std::map<char, bool> pend_v = {{'A', false}, {'B', false}};
    for(const auto& e : evs)
    {
        char op = e.op.empty() ? 0 : e.op[0];
        if(e.kind == "r1")
        {
            if(released[op])
                return "read after its stage was released";
            n_r1[op] += 1;
        }
        else if(e.kind == "wl")
        {
            for(char o : {'A', 'B'})
                if(n_r1[o] == 8)
                    wl_ok[o] = true;
        }
        else if(e.kind == "bar")
        {
            for(char o : {'A', 'B'})
            {
                if(wl_ok[o])
                    released[o] = true;
                if(pend_v[o])
                {
                    acquired[o] = true;
                    pend_v[o] = false;
                }
            }
        }
        else if(e.kind == "v")
        {
            for(char o : e.op)
                pend_v[o] = true;
        }
        else if(e.kind == "d")
        {
            if(!released[op])
                return "DTL before the stage release";
        }
        else if(e.kind == "r0")
        {
            if(!acquired[op])
                return "read before the acquire";
        }
    }
    for(char o : {'A', 'B'})
        if(!(released[o] && acquired[o]))
            return "no release / acquire in the table";
    return "";
}

/* gemm_asm_loop.table_text ("" error text in *err) */
bool table_text(const Trait& tr, bool odd, std::string* text, std::string* err)
{
    const std::string& mode = tr.asm_loop;
    if(mode == "table")
    {
        std::vector<std::string> parts;
        size_t p = 0;
        while(true)
        {
            size_t q = tr.asm_loop_table.find("||", p);
            parts.push_back(
                tr.asm_loop_table.substr(p, q == std::string::npos ? std::string::npos : q - p));
            if(q == std::string::npos)
                break;
            p = q + 2;
        }
        if(parts.size() > 2)
        {
            *err = "asm_loop_table: at most one '||' (even || odd)";
            return false;
        }
        *text = parts[odd && parts.size() == 2 ? 1 : 0];
        return true;
    }
    std::string key = mode + (odd ? "_odd" : "");
    if(key == "hbr")
        *text = table_hbr(0);
    else if(key == "hbr_odd")
        *text = table_hbr(1);
    else if(key == "tensile")
        *text = table_tensile();
    else if(key == "custom")
        *text = table_custom();
    else if(key == "tensile_odd")
        *text = table_tensile_odd();
    else if(key == "custom_odd")
        *text = table_custom_odd();
    else
    {
        *err = "'" + key + "'"; /* KeyError */
        return false;
    }
    return true;
}

/* table_events + check_table ("" = None; the caught ValueError / KeyError text otherwise) */
std::string table_check(const Trait& tr, bool odd, std::vector<Event>* evs)
{
    std::string text, err;
    if(!table_text(tr, odd, &text, &err))
        return err;
    err = parse_table(text, evs);
    if(!err.empty())
        return err;
    return "";
}

std::vector<std::vector<std::string>> table_proto(const std::vector<Event>& evs)
{
    std::vector<std::vector<std::string>> out;
    std::vector<std::string> st;
    for(const auto& e : evs)
    {
        if(e.kind == "wl" || e.kind == "v")
            st.push_back(e.kind + e.op);
        else if(e.kind == "bar")
        {
            out.push_back(st);
            st.clear();
        }
    }
    return out;
}

/* gemm_asm_loop.check_skew ("" = None) */
std::string check_skew(const Trait& tr)
{
    std::vector<Event> e, o;
    std::string w = table_check(tr, false, &e);
    if(!w.empty())
        return w;
    w = table_check(tr, true, &o);
    if(!w.empty())
        return w;
    w = check_table(e);
    if(!w.empty())
        return "even table: " + w;
    w = check_table(o);
    if(!w.empty())
        return "odd table: " + w;
    auto nbar = [](const std::vector<Event>& v) {
        return std::count_if(v.begin(), v.end(), [](const Event& x) { return x.kind == "bar"; });
    };
    if(nbar(e) != nbar(o))
        return "even / odd tables have different barrier counts";
    if(table_proto(e) != table_proto(o))
        return "even / odd tables: the barriers release / acquire different operands";
    return "";
}

} // namespace

/* --------------------------------------------------------------- is_valid_spec */

/* The Python-only helpers of the rule home (gemm_universal_rules.h). */
std::string rules_sia_table_error(const UGemm& s)
{
    return sia_table_error(s);
}

std::string rules_asm_table_error(const Trait& tr)
{
    std::vector<Event> evs;
    std::string w = table_check(tr, false, &evs);
    if(w.empty())
        w = check_table(evs);
    return w;
}

std::string rules_asm_skew_error(const Trait& tr)
{
    return check_skew(tr);
}

std::string rules_mn_layout_error(const UGemm& s, const std::string& arch, bool a_sub_perm)
{
    return mn_layout_error(s, arch, a_sub_perm);
}

int64_t rules_mn_lds_extra_bytes(const UGemm& s, bool a_sub_perm)
{
    return mn_lds_extra_bytes(s, a_sub_perm);
}

/* is_valid_spec: the rules of the one C++ home (gemm_spec.cpp,
 * rocke_gemm_universal_rules) over the engine spec of `spec`, with the full
 * mirror for the Python-engine-only levers and the dispatcher's CU count. */
bool is_valid_spec_x(
    const UGemm& spec, const std::string& arch, bool gett, bool a_sub_perm, std::string* why)
{
    UGemm u = spec;
    u.post_init();
    rocke_gemm_universal_spec_t c = rocke_gemm_dispatch_engine_spec(u);
    rocke_gemm_rules_ext_t ext;
    ext.full = &u;
    ext.num_cus = current_cus();
    ext.gett = gett;
    ext.a_sub_perm = a_sub_perm;
    char reason[2048];
    reason[0] = '\0';
    if(rocke_gemm_universal_rules(&c, arch.c_str(), &ext, reason, sizeof reason))
        return true;
    return set_why(why, reason);
}

} // namespace detail
} // namespace gemm_dispatch
} // namespace rocke

/* every TraitSpec field the C struct carries, by the generated field list: a
 * field the struct lacks (a Python-engine-only lever) is skipped */
rocke_gemm_universal_spec_t rocke_gemm_dispatch_engine_spec(const rocke::gemm_dispatch::UGemm& u)
{
    using rocke::gemm_dispatch::Trait;
    rocke_gemm_universal_spec_t c = rocke_gemm_universal_spec_default();
    c.name = u.name.c_str();
    c.tile.tile_m = (int)u.tile.tile_m;
    c.tile.tile_n = (int)u.tile.tile_n;
    c.tile.tile_k = (int)u.tile.tile_k;
    c.tile.warp_m = (int)u.tile.warp_m;
    c.tile.warp_n = (int)u.tile.warp_n;
    c.tile.warp_k = (int)u.tile.warp_k;
    c.tile.warp_tile_m = (int)u.tile.warp_tile_m;
    c.tile.warp_tile_n = (int)u.tile.warp_tile_n;
    c.tile.warp_tile_k = (int)u.tile.warp_tile_k;
    auto copy_trait = [](auto& ct, const Trait& tr) {
#define ROCKE_GD_COPY_B(name) ct.name = tr.name;
#define ROCKE_GD_COPY_I(name) ct.name = (int)tr.name;
#define ROCKE_GD_COPY_S(name) ct.name = tr.name.c_str();
#define ROCKE_GD_COPY_OI(name)           \
    ct.name##_set = tr.name.has_value(); \
    if(tr.name.has_value())              \
        ct.name = (int)*tr.name;
#define ROCKE_GD_COPY_OB(name)           \
    ct.name##_set = tr.name.has_value(); \
    if(tr.name.has_value())              \
        ct.name = *tr.name;
#define ROCKE_GD_TRAIT(kind, name, dflt) \
    if constexpr(requires { ct.name; })  \
    {                                    \
        ROCKE_GD_COPY_##kind(name)       \
    }
#include "rocke/gemm_dispatch_fields.inc"
#undef ROCKE_GD_TRAIT
#undef ROCKE_GD_COPY_B
#undef ROCKE_GD_COPY_I
#undef ROCKE_GD_COPY_S
#undef ROCKE_GD_COPY_OI
#undef ROCKE_GD_COPY_OB
    };
    copy_trait(c.trait, u.trait);
    /* the dataclass always carries mn_pad (the binding sets it from the dict) */
    c.trait.mn_pad_set = true;
    c.data.dtype_a = u.data.dtype_a.c_str();
    c.data.dtype_b = u.data.dtype_b.c_str();
    c.data.dtype_c = u.data.dtype_c.c_str();
    c.data.dtype_acc = u.data.dtype_acc.c_str();
    c.data.layout = u.data.layout.c_str();
    c.wave_size = (int)u.wave_size;
    c.block_size = (int)u.block_size;
    c.batched = u.batched;
    return c;
}

namespace rocke
{
namespace gemm_dispatch
{
namespace detail
{

/* -------------------------------------------------------------- launch rules */

namespace
{

std::string g1_launch_error(const UGemm& s, int64_t M, int64_t N, int64_t K)
{
    const Tile& t = s.tile;
    const Trait& tr = s.trait;
    bool m_rag = pmod(M, t.tile_m) != 0;
    bool n_rag = pmod(N, t.tile_n) != 0;
    if(m_rag || n_rag)
    {
        if(tr.direct_to_lds)
        {
            if(!tr.dtl_tight_rsrc)
                return "direct_to_lds with ragged M / N needs dtl_tight_rsrc";
            if(tr.dtl_tight_ragged_only && ((m_rag && !tr.pad_m) || (n_rag && !tr.pad_n)))
                return "dtl_tight_ragged_only bounds only the padded operand";
        }
        else if(!(tr.pad_row_clamp || tr.kc_row_guard || s.data.layout != "RCR"
                  || tr.vgpr_prefetch))
            return "ragged M / N on the global-load body needs pad_row_clamp";
    }
    if(n_rag && tr.preshuffle_b)
        return "preshuffle_b needs N % tile_n == 0";
    if(tr.direct_to_lds && pmod(K, t.tile_k))
    {
        if(s.data.layout != "RCR")
        {
            bool a_mn, b_mn;
            mn_layout_letters_x(s.data.layout, &a_mn, &b_mn);
            bool mns[2] = {a_mn, b_mn};
            bool pads[2] = {tr.pad_m, tr.pad_n};
            for(int i = 0; i < 2; ++i)
                if(mns[i] && !(tr.dtl_tight_rsrc && (!tr.dtl_tight_ragged_only || pads[i])))
                    return "direct_to_lds K tail with an MN-contiguous operand needs "
                           "dtl_tight_rsrc on it";
        }
        if(!tr.dtl_k_tail)
            return "direct_to_lds: K % tile_k != 0 needs dtl_k_tail";
        if(pmod(K, DTL_K_TAIL_ALIGN))
            return "dtl_k_tail: K is not a multiple of 8";
    }
    if(K < 1 || M < 1 || N < 1)
        return "empty GEMM";
    if(!tr.persistent_ctas && cdiv(M, t.tile_m) > GRID_YZ_MAX)
        return "row tiles exceed the grid.y limit";
    if(tr.split_k > GRID_YZ_MAX)
        return "split_k exceeds the grid.z limit";
    int64_t ra = M, rb = N;
    if(tr.wide_addr)
    {
        int64_t span_b = t.tile_n;
        if(t.tile_m * K * 2 > DTL_BUFFER_NUM_RECORDS || span_b * K * 2 > DTL_BUFFER_NUM_RECORDS)
            return "wide_addr: an operand tile spans past the DTL buffer range";
        if(t.tile_m * N > (int64_t(1) << 31))
            return "wide_addr: a C tile spans more than 2**31 elements";
        return "";
    }
    if(ra * K > (int64_t(1) << 31) || rb * K > (int64_t(1) << 31) || M * N > (int64_t(1) << 31))
        return "operand elements beyond the i32 element offsets";
    if(tr.direct_to_lds && std::max(ra, rb) * K * 2 > DTL_BUFFER_NUM_RECORDS)
        return "direct_to_lds: an operand exceeds the DTL buffer range";
    return "";
}

} // namespace

} // namespace detail

using namespace detail;

bool mn_layout_letters(const std::string& layout, bool* a_mn, bool* b_mn)
{
    return mn_layout_letters_x(layout, a_mn, b_mn);
}

bool is_valid_spec(const UGemm& spec, const std::string& arch, std::string* why)
{
    return is_valid_spec_x(spec, arch, false, false, why);
}

std::string launch_shape_error(const UGemm& spec, int64_t M, int64_t N, int64_t K)
{
    const Tile& t = spec.tile;
    const Trait& tr = spec.trait;
    /* every rule below divides by a tile extent: a public caller's non-positive
     * extent is refused here instead of dividing by zero (Python raises
     * ZeroDivisionError) */
    if(t.tile_m <= 0 || t.tile_n <= 0 || t.tile_k <= 0)
        return "tile_m / tile_n / tile_k must be positive (got " + std::to_string(t.tile_m) + " / "
               + std::to_string(t.tile_n) + " / " + std::to_string(t.tile_k) + ")";
    if(!tr.pad_m && pmod(M, t.tile_m))
        return "M is not a multiple of tile_m and pad_m is off";
    if(!tr.pad_n && pmod(N, t.tile_n))
        return "N is not a multiple of tile_n and pad_n is off";
    if(!tr.pad_k && pmod(K, t.tile_k))
        return "K is not a multiple of tile_k and pad_k is off";
    if(tr.direct_to_lds && pmod(K, t.tile_k) && !tr.dtl_k_tail)
        return "direct_to_lds: K is not a multiple of tile_k (needs dtl_k_tail)";
    int64_t ra = M, rb = N;
    if(tr.dtl_tight_rsrc && !tr.wide_addr && std::max(ra, rb) * K * 2 >= (int64_t(1) << 31))
        return "dtl_tight_rsrc: operand bytes do not fit the i32 buffer range";
    if(tr.rve_pad && tr.pad_n && pmod(N, 8))
        return "rve_pad: N is not a multiple of 8";
    if(tr.rve_pad == 2 && M * N * 2 >= (int64_t(1) << 32))
        return "rve_pad 2: C bytes do not fit the u32 buffer range";
    std::string lay = spec.data.layout;
    for(auto& c : lay)
        c = (char)toupper((unsigned char)c);
    if(tr.vgpr_prefetch && tr.pad_k && lay != "CRR")
    {
        int64_t lv = 0;
        if(!choose_load_vec(t.tile_m, t.tile_n, t.tile_k, spec.block_size, &lv))
            return "no usable load_vec";
        if(pmod(K, lv))
            return "vgpr_prefetch with pad_k: K is not a multiple of the global load vector";
    }
    if(tr.split_k_serial)
    {
        int64_t tiles = cdiv(M, t.tile_m) * cdiv(N, t.tile_n);
        int64_t wf = tr.split_k_serial == 3 ? M * N : tr.split_k * tiles * t.tile_m * t.tile_n;
        if(wf * 4 >= (int64_t(1) << 31))
            return "split_k_serial: the partial workspace does not fit the i32 slot byte offsets";
    }
    int64_t vp_lim = (tr.pad_m || tr.pad_n) ? (int64_t(1) << 31) : (int64_t(1) << 32);
    if(lay != "RCR" && tr.pad_k)
        vp_lim = int64_t(1) << 31;
    /* (wide_addr: 64-bit tile origins, only a tile's span is checked) */
    if(tr.vgpr_prefetch && !tr.wide_addr && std::max(M, N) * K * 2 >= vp_lim)
        return "vgpr_prefetch: operand bytes do not fit the buffer range";
    if(tr.split_k > 1 && !tr.split_k_aligned)
    {
        if(pmod(K, tr.split_k))
            return "K is not a multiple of split_k";
        if(pmod(fdiv(K, tr.split_k), t.tile_k))
            return "K is not a multiple of split_k * tile_k";
    }
    if(tr.split_k > 1 && tr.split_k_aligned && tr.direct_to_lds)
    {
        if(pmod(K, t.tile_k))
            return "K is not a multiple of tile_k (split_k_aligned ring)";
        int64_t ks_t = cdiv(fdiv(K, t.tile_k), tr.split_k);
        if((tr.split_k - 1) * ks_t >= fdiv(K, t.tile_k))
            return "split_k gives empty aligned slices";
    }
    if(spec.data.layout != "RCR")
    {
        std::string err = mn_launch_error(spec, M, N, K);
        if(!err.empty())
            return err;
    }
    return g1_launch_error(spec, M, N, K);
}

namespace detail
{

/* ---------------------------------------------------------------- support.py */

namespace
{

int64_t dtype_bytes(const std::string& dt, bool* ok)
{
    std::string d = dt;
    for(auto& c : d)
        c = (char)tolower((unsigned char)c);
    if(d == "f16" || d == "half")
        d = "fp16";
    static const std::map<std::string, int64_t> m = {{"fp16", 2},
                                                     {"f16", 2},
                                                     {"bf16", 2},
                                                     {"fp8", 1},
                                                     {"f8", 1},
                                                     {"bf8", 1},
                                                     {"fp8e4m3", 1},
                                                     {"bf8e5m2", 1},
                                                     {"i8", 1},
                                                     {"fp32", 4},
                                                     {"f32", 4},
                                                     {"i32", 4}};
    auto it = m.find(d);
    *ok = it != m.end();
    return *ok ? it->second : 0;
}

/* support.gemm_config_supported */
bool gemm_config_supported(const UGemm& s, const std::string& arch, std::string* why)
{
    ArchFacts target;
    if(!arch_facts(arch, &target))
        return set_why(why, "unknown arch");
    std::string lay = s.data.layout;
    for(auto& c : lay)
        c = (char)toupper((unsigned char)c);
    if(!is_gemm_layout(lay))
        return set_why(why, "unsupported GEMM layout");
    if(s.data.dtype_a != s.data.dtype_b || s.data.dtype_a != s.data.dtype_c)
        return set_why(why, "phase-1 UniversalGemm requires homogeneous A/B/C dtypes");
    std::string acc = s.data.dtype_acc;
    for(auto& c : acc)
        c = (char)tolower((unsigned char)c);
    if(acc == "f16" || acc == "half")
        acc = "fp16";
    if(acc != "fp32")
        return set_why(why, "phase-1 UniversalGemm requires fp32 accumulation");
    const Tile& t = s.tile;
    std::string dtype = s.data.dtype_a;
    for(auto& c : dtype)
        c = (char)tolower((unsigned char)c);
    if(dtype == "f16" || dtype == "half")
        dtype = "fp16";
    if(!supports_dtype(arch, dtype))
        return set_why(why, "unsupported GEMM dtype");
    if(!mma_shape(arch, dtype, t.warp_tile_m, t.warp_tile_n, t.warp_tile_k, nullptr, nullptr))
        return set_why(why, "unsupported warp_tile");
    if(s.wave_size != target.wave_size)
        return set_why(why, "spec wave_size != arch wave_size");
    if(t.warp_m * t.warp_tile_m == 0 || t.tile_m % (t.warp_m * t.warp_tile_m))
        return set_why(why, "tile_m not divisible by warp_m * warp_tile_m");
    if(t.warp_n * t.warp_tile_n == 0 || t.tile_n % (t.warp_n * t.warp_tile_n))
        return set_why(why, "tile_n not divisible by warp_n * warp_tile_n");
    if(t.warp_k * t.warp_tile_k == 0 || t.tile_k % (t.warp_k * t.warp_tile_k))
        return set_why(why, "tile_k not divisible by warp_k * warp_tile_k");
    int64_t expected_bs = t.warp_m * t.warp_n * t.warp_k * s.wave_size;
    if(expected_bs != s.block_size)
        return set_why(why, "block_size != warp_m*warp_n*warp_k*wave_size");
    if(s.block_size > target.max_threads_per_block)
        return set_why(why, "block_size above the hardware cap");
    if(s.trait.scheduler != "intrawave" && s.trait.scheduler != "interwave")
        return set_why(why, "unknown scheduler");
    int64_t lds_cap = target.lds_capacity_bytes;
    bool oka, okb, okc;
    int64_t ea = dtype_bytes(s.data.dtype_a, &oka), eb = dtype_bytes(s.data.dtype_b, &okb),
            ec = dtype_bytes(s.data.dtype_c, &okc);
    if(!s.trait.direct_to_lds && !s.trait.vgpr_prefetch)
    {
        int64_t cap
            = (s.trait.pipeline == "compv4" || s.trait.pipeline == "preshufflev2") ? 32768 : 65536;
        cap = std::min(cap, lds_cap);
        if(!oka || !okb)
            return set_why(why, "unknown GEMM dtype for LDS sizing");
        int64_t used = t.tile_m * t.tile_k * ea + t.tile_n * t.tile_k * eb;
        if(used > cap)
            return set_why(why, "LDS budget (CK estimate) exceeded");
    }
    if(!oka || !okb || !okc)
        return set_why(why, "unknown GEMM dtype for LDS sizing");
    int64_t total, ab, c;
    universal_lds_bytes(s, lds_cap, ea, eb, ec, &total, &ab, &c);
    if(total > lds_cap)
        return set_why(why, "LDS budget exceeded");
    if(t.tile_m * t.tile_k < s.block_size || t.tile_n * t.tile_k < s.block_size)
        return set_why(why, "block too small for one element/thread/phase");
    return true;
}

} // namespace

bool universal_spec_supported(const UGemm& s, const std::string& arch, std::string* why)
{
    if(!gemm_config_supported(s, arch, why))
        return false;
    std::string w;
    if(!is_valid_spec_x(s, arch, false, false, &w))
        return set_why(why, "is_valid_spec: " + w);
    return true;
}

bool request_shape_supported(const Request& r, const UGemm& s, std::string* why)
{
    const Tile& t = s.tile;
    const Trait& tr = s.trait;
    if(!tr.pad_m && pmod(r.M, t.tile_m))
        return set_why(why, "M not divisible by tile_m and pad_m is disabled");
    if(!tr.pad_n && pmod(r.N, t.tile_n))
        return set_why(why, "N not divisible by tile_n and pad_n is disabled");
    if(!tr.pad_k && pmod(r.K, t.tile_k))
        return set_why(why, "K not divisible by tile_k and pad_k is disabled");
    std::string err = launch_shape_error(s, r.M, r.N, r.K);
    if(!err.empty())
        return set_why(why, err);
    std::string lay = s.data.layout;
    for(auto& c : lay)
        c = (char)toupper((unsigned char)c);
    if(!tr.direct_to_lds && lay == "RCR" && !tr.kc_row_guard && !tr.pad_row_clamp
       && !tr.vgpr_prefetch)
    {
        if(pmod(r.M, t.tile_m) || pmod(r.N, t.tile_n))
            return set_why(why, "the unguarded VGPR-staged loader would read past the operand");
    }
    /* operand_range_supported */
    bool ok;
    int64_t eb = dtype_bytes(s.data.dtype_a, &ok);
    if(!ok)
        return set_why(why, "unknown GEMM dtype for LDS sizing");
    int64_t M = r.M, N = r.N, K = r.K;
    if(M * K > (int64_t(1) << 31) || N * K > (int64_t(1) << 31) || M * N > (int64_t(1) << 31))
        return set_why(why, "operand elements beyond the i32 element offsets");
    if(tr.direct_to_lds)
        if(M * K * eb > DTL_BUFFER_NUM_RECORDS || N * K * eb > DTL_BUFFER_NUM_RECORDS)
            return set_why(why, "direct_to_lds: operand beyond the DTL buffer range");
    return true;
}

} // namespace detail
} // namespace gemm_dispatch
} // namespace rocke
