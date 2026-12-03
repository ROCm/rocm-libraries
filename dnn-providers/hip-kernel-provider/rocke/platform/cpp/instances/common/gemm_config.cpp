// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * gemm_config.cpp -- dispatch/gemm/selector.parse_config into a universal GEMM
 * tile + trait. See rocke/instance_gemm_config.h. The config string is parsed by
 * the GEMM dispatcher's parser (gemm_dispatch::parse_config, the one C++ copy of
 * the selector's grammar); this file only copies the result into the C ABI
 * structs, refusing what they cannot hold.
 */
#include "rocke/instance_gemm_config.h"

#include <limits.h>

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "rocke/gemm_dispatch.h"

namespace rocke
{
namespace
{

using gemm_dispatch::FieldValue;

bool set_why(std::string* why, const std::string& m)
{
    if(why != nullptr)
        *why = m;
    return false;
}

/* a C ABI int field holds an int; Python's is unbounded */
bool to_int(const std::string& k, int64_t v, int* f, std::string* why)
{
    if(v < INT_MIN || v > INT_MAX)
        return set_why(why, "TraitSpec " + k + "=" + std::to_string(v) + ": out of the int range");
    *f = (int)v;
    return true;
}

/* the strings a trait refers to must outlive it */
const char* intern(const std::string& s)
{
    static std::mutex mu;
    static std::vector<std::unique_ptr<std::string>> pool;
    std::lock_guard<std::mutex> lock(mu);
    for(const auto& p : pool)
        if(*p == s)
            return p->c_str();
    pool.emplace_back(new std::string(s));
    return pool.back()->c_str();
}

/* one non-default TraitSpec field of the parsed trait into the C ABI trait (the dispatcher's
 * parser already checked the kind) */
bool set_field(rocke_gemm_trait_spec_t* t,
               const std::string& k,
               const FieldValue& v,
               std::string* why)
{
    auto B = [&](bool* f) {
        *f = v.kind == FieldValue::BOOL ? v.b : v.i != 0;
        return true;
    };
    auto I = [&](int* f) {
        return to_int(k, v.kind == FieldValue::BOOL ? (v.b ? 1 : 0) : v.i, f, why);
    };
    auto OI = [&](bool* set, int* f) {
        *set = v.kind != FieldValue::NONE;
        return !*set || I(f);
    };
    auto OB = [&](bool* set, bool* f) {
        *set = v.kind != FieldValue::NONE;
        return !*set || B(f);
    };
    auto S = [&](const char** f) {
        *f = intern(v.s);
        return true;
    };
    if(k == "pipeline")
        return S(&t->pipeline);
    if(k == "scheduler")
        return S(&t->scheduler);
    if(k == "epilogue")
        return S(&t->epilogue);
    if(k == "pad_m")
        return B(&t->pad_m);
    if(k == "pad_n")
        return B(&t->pad_n);
    if(k == "pad_k")
        return B(&t->pad_k);
    if(k == "persistent")
        return B(&t->persistent);
    if(k == "chiplet_swizzle")
        return B(&t->chiplet_swizzle);
    if(k == "chiplet_wgm")
        return I(&t->chiplet_wgm);
    if(k == "chiplet_num_xcds")
        return I(&t->chiplet_num_xcds);
    if(k == "chiplet_chunk_size")
        return I(&t->chiplet_chunk_size);
    if(k == "waves_per_eu")
        return OI(&t->waves_per_eu_set, &t->waves_per_eu);
    if(k == "preshuffle_b")
        return B(&t->preshuffle_b);
    if(k == "direct_to_lds")
        return B(&t->direct_to_lds);
    if(k == "dtl_cache_a")
        return I(&t->dtl_cache_a);
    if(k == "dtl_cache_b")
        return I(&t->dtl_cache_b);
    if(k == "dtl_prefetch")
        return B(&t->dtl_prefetch);
    if(k == "active_tile_skip")
        return B(&t->active_tile_skip);
    if(k == "lds_k_pad")
        return I(&t->lds_k_pad);
    if(k == "lds_swizzle")
        return B(&t->lds_swizzle);
    if(k == "emit_sched_hints")
        return OB(&t->emit_sched_hints_set, &t->emit_sched_hints);
    if(k == "split_k")
        return I(&t->split_k);
    if(k == "cshuffle_no_alias")
        return B(&t->cshuffle_no_alias);
    if(k == "ab_double_buffer")
        return OB(&t->ab_double_buffer_set, &t->ab_double_buffer);
    if(k == "interwave_setprio")
        return B(&t->interwave_setprio);
    if(k == "dtl_stages")
        return I(&t->dtl_stages);
    if(k == "dtl_issue_spread")
        return B(&t->dtl_issue_spread);
    if(k == "dtl_frag_prefetch")
        return B(&t->dtl_frag_prefetch);
    if(k == "dtl_stream_barrier")
        return B(&t->dtl_stream_barrier);
    if(k == "mfma_swap_ab")
        return B(&t->mfma_swap_ab);
    if(k == "iglp_opt")
        return OI(&t->iglp_opt_set, &t->iglp_opt);
    if(k == "persistent_ctas")
        return I(&t->persistent_ctas);
    if(k == "acc_agpr")
        return B(&t->acc_agpr);
    if(k == "mfma_interleave")
        return B(&t->mfma_interleave);
    if(k == "acc_agpr_pin")
        return B(&t->acc_agpr_pin);
    if(k == "ilv_dtl_every")
        return I(&t->ilv_dtl_every);
    if(k == "ilv_barrier_after")
        return I(&t->ilv_barrier_after);
    if(k == "ilv_merge")
        return B(&t->ilv_merge);
    if(k == "lds_swizzle_r")
        return I(&t->lds_swizzle_r);
    if(k == "dtl_hoist")
        return B(&t->dtl_hoist);
    if(k == "streamk")
        return B(&t->streamk);
    if(k == "dtl_tight_rsrc")
        return B(&t->dtl_tight_rsrc);
    if(k == "pad_fast_tile")
        return B(&t->pad_fast_tile);
    if(k == "ilv_early_release")
        return I(&t->ilv_early_release);
    if(k == "ilv_release_at")
        return I(&t->ilv_release_at);
    if(k == "ilv_acquire_at")
        return I(&t->ilv_acquire_at);
    if(k == "acc_out_vgpr")
        return B(&t->acc_out_vgpr);
    if(k == "ilv_read_span")
        return I(&t->ilv_read_span);
    if(k == "ilv_dtl_span")
        return I(&t->ilv_dtl_span);
    if(k == "lds_row_interleave")
        return B(&t->lds_row_interleave);
    if(k == "rilv_pad")
        return I(&t->rilv_pad);
    if(k == "rilv_vec_epilogue")
        return B(&t->rilv_vec_epilogue);
    if(k == "rve_store_nt")
        return B(&t->rve_store_nt);
    if(k == "dtl_soff0")
        return B(&t->dtl_soff0);
    if(k == "wide_addr")
        return B(&t->wide_addr);
    if(k == "mn_pad")
    {
        t->mn_pad_set = true;
        return I(&t->mn_pad);
    }
    if(k == "mn_chunk")
        return I(&t->mn_chunk);
    if(k == "mn_ld_any")
        return B(&t->mn_ld_any);
    if(k == "hb_sched")
        return B(&t->hb_sched);
    if(k == "hb_rel_slot")
        return I(&t->hb_rel_slot);
    if(k == "hb_acq_slot")
        return I(&t->hb_acq_slot);
    if(k == "hb_read_every")
        return I(&t->hb_read_every);
    if(k == "hb_dtl_every")
        return I(&t->hb_dtl_every);
    if(k == "hb_acq_b_slot")
        return I(&t->hb_acq_b_slot);
    if(k == "hb_split_rel")
        return B(&t->hb_split_rel);
    if(k == "hb_rel_gap")
        return I(&t->hb_rel_gap);
    if(k == "kloop_unroll")
        return I(&t->kloop_unroll);
    if(k == "dtl_addr_spread")
        return B(&t->dtl_addr_spread);
    if(k == "hb_dtl_delay")
        return I(&t->hb_dtl_delay);
    if(k == "hb_skew")
        return I(&t->hb_skew);
    if(k == "hb_skew_dtl")
        return I(&t->hb_skew_dtl);
    if(k == "hb_tile_lgkm0")
        return I(&t->hb_tile_lgkm0);
    if(k == "das_anchor")
        return B(&t->das_anchor);
    if(k == "das_late")
        return B(&t->das_late);
    if(k == "mfma_serpentine")
        return B(&t->mfma_serpentine);
    if(k == "mfma_order")
        return I(&t->mfma_order);
    if(k == "rve_pad")
        return I(&t->rve_pad);
    if(k == "dtl_tight_ragged_only")
        return B(&t->dtl_tight_ragged_only);
    /* the gfx1250 TDM K-loop and load-width fields */
    if(k == "tdm")
        return B(&t->tdm);
    if(k == "tdm_depth")
        return I(&t->tdm_depth);
    if(k == "ab_load_elem_bytes")
        return OI(&t->ab_load_elem_bytes_set, &t->ab_load_elem_bytes);
    if(k == "split_barrier")
        return B(&t->split_barrier);
    if(k == "tdm_alternate_issuers")
        return B(&t->tdm_alternate_issuers);
    if(k == "tdm_early_refill")
        return B(&t->tdm_early_refill);
    /* the VGPR-staged prefetch, split-K and LDS swizzle fields */
    if(k == "vgpr_prefetch")
        return I(&t->vgpr_prefetch);
    if(k == "vgpr_prefetch_depth")
        return I(&t->vgpr_prefetch_depth);
    if(k == "vp_unroll")
        return I(&t->vp_unroll);
    if(k == "vp_late_reads")
        return I(&t->vp_late_reads);
    if(k == "vp_release_atoms")
        return I(&t->vp_release_atoms);
    if(k == "vp_tail_pack")
        return I(&t->vp_tail_pack);
    if(k == "vp_pair_reads")
        return I(&t->vp_pair_reads);
    if(k == "vp_mfma_first")
        return I(&t->vp_mfma_first);
    if(k == "split_k_aligned")
        return B(&t->split_k_aligned);
    if(k == "split_k_serial")
        return I(&t->split_k_serial);
    if(k == "lds_swizzle_l")
        return I(&t->lds_swizzle_l);
    return set_why(
        why, "TraitSpec " + k + ": implemented by the Python engine only (no C++ mirror yet)");
}

} // namespace

bool parse_universal_config(const std::string& cfg,
                            rocke_gemm_tile_spec_t* tile,
                            rocke_gemm_trait_spec_t* trait,
                            std::string* why)
{
    gemm_dispatch::Tile t;
    gemm_dispatch::Trait tr;
    if(!gemm_dispatch::parse_config(cfg, &t, &tr, why))
        return false;
    std::string py = gemm_dispatch::python_only_levers(tr);
    if(!py.empty())
        return set_why(
            why, "TraitSpec " + py + ": implemented by the Python engine only (no C++ mirror yet)");
    rocke_gemm_universal_spec_t d = rocke_gemm_universal_spec_default();
    rocke_gemm_tile_spec_t ot = d.tile;
    const std::pair<const char*, int64_t> tv[] = {{"tile_m", t.tile_m},
                                                  {"tile_n", t.tile_n},
                                                  {"tile_k", t.tile_k},
                                                  {"warp_m", t.warp_m},
                                                  {"warp_n", t.warp_n},
                                                  {"warp_k", t.warp_k},
                                                  {"warp_tile_m", t.warp_tile_m},
                                                  {"warp_tile_n", t.warp_tile_n},
                                                  {"warp_tile_k", t.warp_tile_k}};
    int* td[] = {&ot.tile_m,
                 &ot.tile_n,
                 &ot.tile_k,
                 &ot.warp_m,
                 &ot.warp_n,
                 &ot.warp_k,
                 &ot.warp_tile_m,
                 &ot.warp_tile_n,
                 &ot.warp_tile_k};
    for(size_t i = 0; i < 9; ++i)
        if(tv[i].second > INT_MAX)
            return set_why(why,
                           std::string("TileSpec ") + tv[i].first + "="
                               + std::to_string(tv[i].second) + ": out of the int range");
        else
            *td[i] = (int)tv[i].second;
    rocke_gemm_trait_spec_t out = d.trait;
    /* the fields the string sets away from the TraitSpec defaults (a field set to its default
     * leaves the C ABI default, which is the Python default) */
    auto f = gemm_dispatch::trait_fields(tr);
    auto df = gemm_dispatch::trait_fields(gemm_dispatch::Trait{});
    for(size_t i = 0; i < f.size(); ++i)
    {
        const FieldValue& a = f[i].second;
        const FieldValue& b = df[i].second;
        bool same = a.kind == b.kind
                    && (a.kind == FieldValue::NONE || (a.kind == FieldValue::BOOL && a.b == b.b)
                        || (a.kind == FieldValue::INT && a.i == b.i)
                        || (a.kind == FieldValue::STR && a.s == b.s));
        if(!same && !set_field(&out, f[i].first, a, why))
            return false;
    }
    *tile = ot;
    *trait = out;
    return true;
}

} // namespace rocke
