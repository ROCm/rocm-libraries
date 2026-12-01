// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * gemm_config.cpp -- dispatch/gemm/selector.parse_config into a universal GEMM
 * tile + trait. See rocke/instance_gemm_config.h.
 */
#include "rocke/instance_gemm_config.h"

#include <ctype.h>
#include <stdlib.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rocke
{
namespace
{

/* the Python TraitSpec fields and their defaults (json.dumps text) */
const std::pair<const char*, const char*> k_trait_fields[] = {
#include "gemm_traitspec_fields.inc"
};

bool set_why(std::string* why, const std::string& m)
{
    if(why != nullptr)
        *why = m;
    return false;
}

} // namespace


namespace
{

/* Python selector._parse_value */
struct PVal
{
    enum Kind
    {
        BOOL,
        NONE,
        INT,
        FLOAT,
        STR
    } k;
    bool b = false;
    long long i = 0;
    std::string s;
};

PVal parse_value(const std::string& v)
{
    PVal p;
    if(v == "True" || v == "False")
    {
        p.k = PVal::BOOL;
        p.b = v == "True";
        return p;
    }
    if(v == "None")
    {
        p.k = PVal::NONE;
        return p;
    }
    {
        /* int(v): optional sign, digits (Python also strips whitespace) */
        size_t a = 0;
        std::string t = v;
        if(!t.empty() && (t[0] == '-' || t[0] == '+'))
            a = 1;
        bool digits = a < t.size();
        for(size_t i = a; i < t.size(); ++i)
            digits = digits && isdigit((unsigned char)t[i]);
        if(digits)
        {
            p.k = PVal::INT;
            p.i = std::stoll(t);
            return p;
        }
    }
    {
        char* end = nullptr;
        (void)strtod(v.c_str(), &end);
        if(!v.empty() && end != nullptr && *end == '\0')
        {
            p.k = PVal::FLOAT;
            p.s = v;
            return p;
        }
    }
    p.k = PVal::STR;
    p.s = v;
    return p;
}

bool parse_uint(const std::string& s, size_t* pos, int* out)
{
    size_t a = *pos;
    while(*pos < s.size() && isdigit((unsigned char)s[*pos]))
        ++*pos;
    if(*pos == a)
        return false;
    *out = std::stoi(s.substr(a, *pos - a));
    return true;
}

bool expect(const std::string& s, size_t* pos, char c)
{
    if(*pos < s.size() && s[*pos] == c)
    {
        ++*pos;
        return true;
    }
    return false;
}

std::string strip(const std::string& s)
{
    size_t a = s.find_first_not_of(" \t\r\n");
    size_t e = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, e - a + 1);
}

/* the strings a trait refers to must outlive it */
const char* intern(const std::string& s)
{
    static std::vector<std::unique_ptr<std::string>> pool;
    for(const auto& p : pool)
        if(*p == s)
            return p->c_str();
    pool.emplace_back(new std::string(s));
    return pool.back()->c_str();
}

bool set_field(rocke_gemm_trait_spec_t* t, const std::string& k, const PVal& v, std::string* why)
{
    auto B = [&](bool* f) {
        if(v.k != PVal::BOOL && v.k != PVal::INT)
            return set_why(why, "trait " + k + ": not a bool");
        *f = v.k == PVal::BOOL ? v.b : v.i != 0;
        return true;
    };
    auto I = [&](int* f) {
        if(v.k == PVal::BOOL)
            *f = v.b ? 1 : 0;
        else if(v.k == PVal::INT)
            *f = (int)v.i;
        else
            return set_why(why, "trait " + k + ": not an int");
        return true;
    };
    auto OI = [&](bool* set, int* f) {
        if(v.k == PVal::NONE)
        {
            *set = false;
            return true;
        }
        *set = true;
        return I(f);
    };
    auto OB = [&](bool* set, bool* f) {
        if(v.k == PVal::NONE)
        {
            *set = false;
            return true;
        }
        *set = true;
        return B(f);
    };
    auto S = [&](const char** f) {
        if(v.k != PVal::STR)
            return set_why(why, "trait " + k + ": not a string");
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
    for(const auto& f : k_trait_fields)
        if(k == f.first)
            return set_why(why,
                           "TraitSpec " + k
                               + ": implemented by the Python engine only (no C++ mirror yet)");
    return set_why(why, "TraitSpec has no field '" + k + "'");
}

} // namespace

bool parse_universal_config(const std::string& cfg_in,
                            rocke_gemm_tile_spec_t* tile,
                            rocke_gemm_trait_spec_t* trait,
                            std::string* why)
{
    std::string cfg = strip(cfg_in);
    size_t pos = 0;
    int v[9];
    const char* seps = "xx_xx_xx";
    bool ok = expect(cfg, &pos, 't');
    for(int i = 0; ok && i < 9; ++i)
    {
        ok = parse_uint(cfg, &pos, &v[i]);
        if(ok && i < 8)
        {
            ok = expect(cfg, &pos, seps[i]);
            if(ok && i == 2)
                ok = expect(cfg, &pos, 'w');
            if(ok && i == 5)
                ok = expect(cfg, &pos, 'a');
        }
    }
    if(!ok)
        return set_why(why, "not a gemm config string: '" + cfg_in + "'");
    expect(cfg, &pos, '|');
    std::string rest = cfg.substr(pos);
    rocke_gemm_universal_spec_t d = rocke_gemm_universal_spec_default();
    *tile = d.tile;
    tile->tile_m = v[0];
    tile->tile_n = v[1];
    tile->tile_k = v[2];
    tile->warp_m = v[3];
    tile->warp_n = v[4];
    tile->warp_k = v[5];
    tile->warp_tile_m = v[6];
    tile->warp_tile_n = v[7];
    tile->warp_tile_k = v[8];
    *trait = d.trait;
    size_t a = 0;
    while(!rest.empty() && a <= rest.size())
    {
        size_t e = rest.find(',', a);
        std::string kv = rest.substr(a, e == std::string::npos ? std::string::npos : e - a);
        if(!kv.empty())
        {
            size_t eq = kv.find('=');
            std::string key = kv.substr(0, eq);
            std::string val = eq == std::string::npos ? std::string() : kv.substr(eq + 1);
            if(!set_field(trait, key, parse_value(val), why))
                return false;
        }
        if(e == std::string::npos)
            break;
        a = e + 1;
    }
    return true;
}

} // namespace rocke
