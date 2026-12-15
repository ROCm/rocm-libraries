// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// first draft from library/kernels/gfx950/gdn_decode.py:7aef4188567a by tr/translate.py; hand-maintained from here.

#include "rocke/instance_gfx950_gdn_decode.h"

#include <climits>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "../common/rocke_py.hpp"
#include "../common/rocke_py_adapters.hpp"
#include "rocke/arch_target.h"
#include "rocke/error.hpp"
#include "rocke/helper_rocke.helpers.grid.h"
#include "rocke/helper_rocke.helpers.io.h"
#include "rocke/helper_rocke.helpers.reduction.h"
#include "rocke/intexpr.h"
#include "rocke/ir_internal.h"

const char* const ROCKE_GFX950_GDN_DECODE_GDN_DTYPES[ROCKE_GFX950_GDN_DECODE_GDN_DTYPES_N]
    = {"f16", "bf16"};
const char* const ROCKE_GFX950_GDN_DECODE_STATE_DTYPES[ROCKE_GFX950_GDN_DECODE_STATE_DTYPES_N]
    = {"f16", "bf16", "f32"};
const char* const ROCKE_GFX950_GDN_DECODE_STATE_HINTS[ROCKE_GFX950_GDN_DECODE_STATE_HINTS_N]
    = {"default", "streaming"};
const char* const ROCKE_GFX950_GDN_DECODE_ROW_LOADS[ROCKE_GFX950_GDN_DECODE_ROW_LOADS_N]
    = {"auto", "first", "late"};

#ifndef ROCKE_GFX950_GDN_DECODE_IV_DEFINED
#define ROCKE_GFX950_GDN_DECODE_IV_DEFINED
typedef struct rocke_gfx950_gdn_decode_iv
{
    rocke_value_t* v;
    int64_t i;
} rocke_gfx950_gdn_decode_iv_t;
static inline rocke_gfx950_gdn_decode_iv_t rocke_gfx950_gdn_decode_iv_int(int64_t i)
{
    rocke_gfx950_gdn_decode_iv_t out = {NULL, i};
    return out;
}
static inline rocke_gfx950_gdn_decode_iv_t rocke_gfx950_gdn_decode_iv_val(rocke_value_t* v)
{
    rocke_gfx950_gdn_decode_iv_t out = {v, 0};
    return out;
}
#endif

struct py_rec_var__load_conv_once_item_t
{
    bool has_f = false;
    rocke_value_t* f{};
    bool has_hi = false;
    int64_t hi{};
    bool has_ch = false;
    rocke_value_t* ch{};
    bool has_x = false;
    rocke_value_t* x{};
    bool has_taps = false;
    std::vector<rocke_value_t*> taps{};
    bool has_w = false;
    std::vector<rocke_value_t*> w{};
    bool has_a = false;
    rocke_value_t* a{};
    bool has_dt = false;
    rocke_value_t* dt{};
    bool has_og = false;
    rocke_value_t* og{};
    bool has_nw = false;
    rocke_value_t* nw{};
};

struct py_rec_var__warp_tiled_args_fused_t
{
    bool has_CST = false;
    rocke_value_t* CST{};
    bool has_CW = false;
    rocke_value_t* CW{};
    bool has_OG = false;
    rocke_value_t* OG{};
    bool has_NWT = false;
    rocke_value_t* NWT{};
    bool has_qkv_stride = false;
    rocke_value_t* qkv_stride{};
    bool has_og_stride = false;
    rocke_value_t* og_stride{};
    bool has_norm_eps = false;
    rocke_value_t* norm_eps{};
    bool has_lds_rn = false;
    rocke_value_t* lds_rn{};
    bool has_lds_once = false;
    rocke_value_t* lds_once{};
    bool has_lds_out = false;
    rocke_value_t* lds_out{};
};

static const char* OUT_GATE_ACTIVATION_at(const char* key)
{
    if(py::eq(key, "gdn"))
        return "silu";
    if(py::eq(key, "kda"))
        return "sigmoid";
    throw ckc::KeyError(py::repr(key));
}
static const int64_t CONV_TAPS = 3;
static const py::tuple<const char*> ROW_LOADS = {"auto", "first", "late"};
static const py::tuple<const char*> STATE_HINTS = {"default", "streaming"};
static const int64_t MAX_WAVES_PER_EU = 8;
static const py::tuple<const char*> GDN_DTYPES = {"f16", "bf16"};
static const py::tuple<const char*> STATE_DTYPES = {"f16", "bf16", "f32"};
static const int64_t STATE_VEC = 8;
static const double EXP2_CLAMP = 126.0;
static const int64_t KDA_DT_BIAS_ALIGN = 32;
static const int64_t VEC_ALIGN = 16;
static rocke_temporal_hint_t TEMPORAL_at(const char* key)
{
    if(py::eq(key, "default"))
        return ROCKE_TEMPORAL_DEFAULT;
    if(py::eq(key, "streaming"))
        return ROCKE_TEMPORAL_STREAMING;
    throw ckc::KeyError(py::repr(key));
}
static const double NORM_EPS = 1e-06;
static const char* HINT_TOKEN_get(const char* key, const char* dflt)
{
    if(py::eq(key, "streaming"))
        return "nt";
    return dflt;
}
static int64_t ELEM_BYTES_at(const char* key)
{
    if(py::eq(key, "f16"))
        return 2;
    if(py::eq(key, "bf16"))
        return 2;
    if(py::eq(key, "f32"))
        return 4;
    throw ckc::KeyError(py::repr(key));
}

namespace
{

inline int64_t checked_add64(int64_t a, int64_t b)
{
    int64_t out = 0;
    if(!rocke_intexpr_checked_add(a, b, &out))
        throw ckc::ValueError("64-bit integer addition overflow");
    return out;
}

inline int64_t checked_mul64(int64_t a, int64_t b)
{
    int64_t out = 0;
    if(!rocke_intexpr_checked_mul(a, b, &out))
        throw ckc::ValueError("64-bit integer multiplication overflow");
    return out;
}

inline int checked_int32(int64_t v)
{
    if(v < INT_MIN || v > INT_MAX)
        throw ckc::ValueError("integer result out of 32-bit int range");
    return static_cast<int>(v);
}

/* py: the lower_bound token of GdnDecodeSpec.kernel_name. ``%.6g`` (Python's
 * ``:g``) while it round-trips, so every recorded name is unchanged; else all
 * 17 significant digits (``%.17g``, Python's ``:.17g``), so two bounds that
 * differ beyond six digits get two names. */
inline std::string lower_bound_token(double x)
{
    if(std::isnan(x))
        return "nan";
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "%.6g", x);
    if(n < 0 || n >= static_cast<int>(sizeof(buf)))
        throw ckc::ValueError("lower_bound token: buffer overflow");
    if(strtod(buf, nullptr) != x)
    {
        n = snprintf(buf, sizeof(buf), "%.17g", x);
        if(n < 0 || n >= static_cast<int>(sizeof(buf)))
            throw ckc::ValueError("lower_bound token: buffer overflow");
    }
    return std::string(buf, static_cast<size_t>(n));
}

/* py: class _Tile */
struct py_Tile_t
{
    int64_t HK{};
    int64_t HV{};
    int64_t DK{};
    int64_t DV{};
    int64_t WAVE{};
    int64_t WTK{};
    int64_t WTV{};
    int64_t NW{};
    int64_t VPT{};
    int64_t BS{};
    int64_t WARP_TILE_K{};
    int64_t WTK_ITERS{};
    int64_t WGROUP_V{};
    int64_t BPV{};
    int64_t TILE_V{};
    int64_t WTV_ITERS{};
    int64_t K_RUN{};
    int64_t K_PIECES{};
    int64_t S_SLOT{};
    int64_t CST_SLOT{};
    int64_t V_CHAN0{};
    bool LATE_ROW_INPUTS{};
    bool LANE_NORM{};
    int64_t OUT_W{};
    int64_t N_OUT{};
    int64_t OUT_ROUNDS{};
    int64_t Q0{};
    int64_t K0{};
    int64_t V0{};
    int64_t N_CONV{};
    int64_t N_DEC{};
    int64_t N_GW{};
    int64_t GW0{};
    int64_t N_ONCE{};
};

/* py: _Tile.v_row_step. Row offset from a lane's first V row to its ``vi``-th V row. */
inline int64_t py_Tile_v_row_step(const py_Tile_t* self, int64_t vi)
{
    return vi * self->WGROUP_V;
}

/* py: _Tile.k_run_step. Column offset from ``warp_k_start`` to chunk ``ki``, run ``p``. */
inline int64_t py_Tile_k_run_step(const py_Tile_t* self, int64_t ki, int64_t p)
{
    return ki * self->WARP_TILE_K + p * self->WTK * self->K_RUN;
}

/* py: _Tile.state_step_elems. In-head state element offset for row ``vi``, K chunk ``ki``, run ``p``. */
inline int64_t py_Tile_state_step_elems(const py_Tile_t* self, int64_t vi, int64_t ki, int64_t p)
{
    return py_Tile_v_row_step(self, vi) * self->DK + py_Tile_k_run_step(self, ki, p);
}

/* py: class _Args */
struct py_Args_t
{
    rocke_value_t* Q{};
    rocke_value_t* K{};
    rocke_value_t* Vv{};
    rocke_value_t* Ag{};
    rocke_value_t* Bg{};
    rocke_value_t* DTB{};
    rocke_value_t* ALOG{};
    rocke_value_t* RIDX{};
    rocke_value_t* WIDX{};
    rocke_value_t* STATE{};
    rocke_value_t* OUT{};
    rocke_value_t* batch_size{};
    rocke_value_t* CST{};
    rocke_value_t* CW{};
    rocke_value_t* qkv_stride{};
    rocke_value_t* OG{};
    rocke_value_t* NWT{};
    rocke_value_t* og_stride{};
    rocke_value_t* norm_eps{};
    rocke_value_t* lds_rn{};
    rocke_value_t* lds_once{};
    rocke_value_t* lds_out{};
};

/* py: class _Lane */
struct py_Lane_t
{
    rocke_ir_builder_t* b{};
    rocke_gfx950_gdn_decode_spec_t spec{};
    py_Tile_t t{};
    py_Args_t a{};
    rocke_value_t* tid{};
    rocke_value_t* b_i{};
    rocke_value_t* hv_i{};
    rocke_value_t* hk_i{};
    rocke_value_t* k_lane{};
    rocke_value_t* gv_start{};
    rocke_value_t* read_pool{};
    rocke_value_t* write_pool{};
    std::vector<std::vector<rocke_value_t*>> k_offs{};
    std::vector<rocke_value_t*> v_rows{};
    std::vector<rocke_value_t*> s_rows{};
    rocke_value_t* s_uni_bytes{};
    rocke_value_t* s_lane_bytes{};
};

/* py: class _GateIn */
struct py_GateIn_t
{
    py::tuple<rocke_value_t*> head{};
    std::vector<std::vector<rocke_value_t*>> gvs{};
    std::vector<std::vector<rocke_value_t*>> dtvecs{};
    rocke_value_t* g_row{};
    rocke_value_t* dtb_row{};
};

/* py: class _ConvQk */
struct py_ConvQk_t
{
    rocke_value_t* qkv_row{};
    rocke_value_t* cst_r{};
    std::optional<std::vector<std::vector<rocke_value_t*>>> qchs{};
    std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>> q_taps{};
    std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>> k_taps{};
    std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>> q_w{};
    std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>> k_w{};
    rocke_value_t* cst_w{};
    std::optional<std::vector<py_rec_var__load_conv_once_item_t>> once_items{};
};

/* py: class _StateIn */
struct py_StateIn_t
{
    rocke_value_t* state_r{};
    std::optional<py::dict<std::array<int64_t, 2>, std::vector<rocke_value_t*>>> s_raw{};
};

/* py: class _VRows */
struct py_VRows_t
{
    std::vector<rocke_value_t*> v_idx{};
    std::optional<std::vector<rocke_value_t*>> rv{};
    std::optional<std::vector<rocke_value_t*>> vch{};
    std::optional<std::vector<rocke_value_t*>> v_raw{};
    std::optional<std::vector<std::vector<rocke_value_t*>>> v_taps{};
    std::optional<std::vector<std::vector<rocke_value_t*>>> v_w{};
};

bool py_dpp_reduce_applies(const rocke_gfx950_gdn_decode_spec_t* spec);
bool py_xcd_remap_applies(const rocke_gfx950_gdn_decode_spec_t* spec);
bool py_stream_rows_applies(const rocke_gfx950_gdn_decode_spec_t* spec);
bool py_interleave_cols_applies(const rocke_gfx950_gdn_decode_spec_t* spec);
bool py_state_saddr_applies(const rocke_gfx950_gdn_decode_spec_t* spec);
bool py_late_row_inputs(const rocke_gfx950_gdn_decode_spec_t* spec);
bool py_row_loads_overrides(const rocke_gfx950_gdn_decode_spec_t* spec);
bool py__is_row_loads(const char* value);

/* py: block_size (gdn_decode.py:820) */
int64_t py_GdnDecodeSpec_block_size(const rocke_gfx950_gdn_decode_spec_t* self)
{
    if(self == nullptr)
        throw ckc::ValueError("spec is null");
    return ((self->simple) ? (int64_t)self->head_v_dim
                           : checked_mul64((int64_t)self->num_warps, (int64_t)self->wave_size));
}

/* py: v_per_k_head (gdn_decode.py:824) */
int64_t py_GdnDecodeSpec_v_per_k_head(const rocke_gfx950_gdn_decode_spec_t* self)
{
    if(self == nullptr)
        throw ckc::ValueError("spec is null");
    return py::floordiv(self->num_v_heads, self->num_k_heads);
}

/* py: conv_dim (gdn_decode.py:828) */
int64_t py_GdnDecodeSpec_conv_dim(const rocke_gfx950_gdn_decode_spec_t* self)
{
    if(self == nullptr)
        throw ckc::ValueError("spec is null");
    const int64_t qk
        = checked_mul64(checked_mul64(2, (int64_t)self->num_k_heads), (int64_t)self->head_k_dim);
    const int64_t vv = checked_mul64((int64_t)self->num_v_heads, (int64_t)self->head_v_dim);
    return checked_add64(qk, vv);
}

/* py: out_gate_activation (gdn_decode.py:835) */
std::string py_GdnDecodeSpec_out_gate_activation(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return std::string(OUT_GATE_ACTIVATION_at(self->gate_kind));
}

/* py: rows_per_lane (gdn_decode.py:840) */
int64_t py_GdnDecodeSpec_rows_per_lane(const rocke_gfx950_gdn_decode_spec_t* self)
{
    if(self == nullptr)
        throw ckc::ValueError("spec is null");
    int64_t lanes_v = checked_mul64(py::floordiv(self->wave_size, self->warp_threads_k),
                                    (int64_t)self->num_warps);
    return py::floordiv(py::floordiv(self->head_v_dim, self->blocks_per_v_dim), lanes_v);
}

/* py: dpp_reduce_on (gdn_decode.py:848) */
bool py_GdnDecodeSpec_dpp_reduce_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    bool cond_3 = false;
    cond_3 = self->dpp_reduce;
    if(cond_3)
    {
        bool dpp_reduce_applies_4 = py_dpp_reduce_applies(self);
        cond_3 = dpp_reduce_applies_4;
    }
    return cond_3;
}

/* py: xcd_remap_on (gdn_decode.py:852) */
bool py_GdnDecodeSpec_xcd_remap_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    bool cond_3 = false;
    cond_3 = self->xcd_remap;
    if(cond_3)
    {
        bool xcd_remap_applies_4 = py_xcd_remap_applies(self);
        cond_3 = xcd_remap_applies_4;
    }
    return cond_3;
}

/* py: stream_rows_on (gdn_decode.py:856) */
bool py_GdnDecodeSpec_stream_rows_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    bool cond_3 = false;
    cond_3 = self->stream_rows;
    if(cond_3)
    {
        bool stream_rows_applies_4 = py_stream_rows_applies(self);
        cond_3 = stream_rows_applies_4;
    }
    return cond_3;
}

/* py: interleave_cols_on (gdn_decode.py:860) */
bool py_GdnDecodeSpec_interleave_cols_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    bool cond_3 = false;
    cond_3 = self->interleave_cols;
    if(cond_3)
    {
        bool interleave_cols_applies_4 = py_interleave_cols_applies(self);
        cond_3 = interleave_cols_applies_4;
    }
    return cond_3;
}

/* py: state_saddr_on (gdn_decode.py:876) */
bool py_GdnDecodeSpec_state_saddr_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return self->state_saddr && py_state_saddr_applies(self);
}

/* py: kernel_name (gdn_decode.py:863) */
std::string py_GdnDecodeSpec_kernel_name(const rocke_gfx950_gdn_decode_spec_t* self)
{
    std::string e_1 = std::string("kh") + py::str(self->num_k_heads);
    std::string e_2 = std::string("vh") + py::str(self->num_v_heads);
    std::string e_3 = std::string("dk") + py::str(self->head_k_dim);
    std::string e_4 = std::string("dv") + py::str(self->head_v_dim);
    std::string e_5 = std::string("w") + py::str(self->num_warps) + "k"
                      + py::str(self->warp_threads_k) + "b" + py::str(self->blocks_per_v_dim);
    std::vector<std::string> parts
        = std::vector<std::string>{std::string(self->dtype), e_1, e_2, e_3, e_4, e_5};
    if(!py::eq(self->state_dtype, self->dtype))
    {
        std::string e_6 = std::string("st") + py::str(self->state_dtype);
        const auto& seq_7 = std::array<std::string, 1>{e_6};
        parts.insert(parts.end(), seq_7.begin(), seq_7.end());
    }
    if(!py::eq(self->gate_kind, "gdn"))
    {
        const auto& seq_8 = std::array<const char*, 1>{self->gate_kind};
        parts.insert(parts.end(), seq_8.begin(), seq_8.end());
        if(self->fuse_gate)
        {
            if(self->lower_bound != (-5.0))
            {
                std::string e_9 = std::string("lb") + lower_bound_token(self->lower_bound);
                const auto& seq_10 = std::array<std::string, 1>{e_9};
                parts.insert(parts.end(), seq_10.begin(), seq_10.end());
            }
        }
        else
        {
            const auto& seq_11 = std::array<const char*, 1>{"nofg"};
            parts.insert(parts.end(), seq_11.begin(), seq_11.end());
        }
    }
    if(self->wave_size != 64)
    {
        std::string e_12 = std::string("ws") + py::str(self->wave_size);
        const auto& seq_13 = std::array<std::string, 1>{e_12};
        parts.insert(parts.end(), seq_13.begin(), seq_13.end());
    }
    if(!py::eq(self->state_load_hint, "default"))
    {
        std::string e_14 = std::string("lh")
                           + py::str(HINT_TOKEN_get(self->state_load_hint, self->state_load_hint));
        const auto& seq_15 = std::array<std::string, 1>{e_14};
        parts.insert(parts.end(), seq_15.begin(), seq_15.end());
    }
    if(!py::eq(self->state_store_hint, "default"))
    {
        std::string e_16
            = std::string("sh")
              + py::str(HINT_TOKEN_get(self->state_store_hint, self->state_store_hint));
        const auto& seq_17 = std::array<std::string, 1>{e_16};
        parts.insert(parts.end(), seq_17.begin(), seq_17.end());
    }
    if(self->waves_per_eu != 0)
    {
        std::string e_18 = std::string("wpe") + py::str(self->waves_per_eu);
        const auto& seq_19 = std::array<std::string, 1>{e_18};
        parts.insert(parts.end(), seq_19.begin(), seq_19.end());
    }
    bool is_row_loads_20 = py__is_row_loads(self->row_loads);
    if(!is_row_loads_20)
    {
        std::string e_21 = std::string("rl") + py::repr(self->row_loads);
        const auto& seq_22 = std::array<std::string, 1>{e_21};
        parts.insert(parts.end(), seq_22.begin(), seq_22.end());
    }
    std::vector<std::string> parts_23;
    parts_23.insert(parts_23.end(), parts.begin(), parts.end());
    bool dpp_reduce_on_24 = py_GdnDecodeSpec_dpp_reduce_on(self);
    bool xcd_remap_on_25 = py_GdnDecodeSpec_xcd_remap_on(self);
    bool stream_rows_on_26 = py_GdnDecodeSpec_stream_rows_on(self);
    bool interleave_cols_on_27 = py_GdnDecodeSpec_interleave_cols_on(self);
    py::dict<const char*, bool> dct_28;
    {
        const char* const order = "first";
        const char* const token = "rlf";
        bool cond_31 = false;
        cond_31 = py::eq(self->row_loads, order);
        if(cond_31)
        {
            bool row_loads_overrides_32 = py_row_loads_overrides(self);
            cond_31 = row_loads_overrides_32;
        }
        dct_28.set(token, cond_31);
    }
    {
        const char* const order = "late";
        const char* const token = "rll";
        bool cond_35 = false;
        cond_35 = py::eq(self->row_loads, order);
        if(cond_35)
        {
            bool row_loads_overrides_36 = py_row_loads_overrides(self);
            cond_35 = row_loads_overrides_36;
        }
        dct_28.set(token, cond_35);
    }
    py::dict<std::string, bool> dct_37;
    dct_37.set(std::string("l2"), self->use_qk_l2norm);
    dct_37.set(std::string("s"), self->simple);
    dct_37.set(std::string("cv"), self->fuse_conv);
    dct_37.set(std::string("rn"), self->fuse_out_norm);
    dct_37.set(std::string("dppr"), dpp_reduce_on_24);
    dct_37.set(std::string("xcd"), xcd_remap_on_25);
    dct_37.set(std::string("sr"), stream_rows_on_26);
    dct_37.set(std::string("ic"), interleave_cols_on_27);
    dct_37.set(std::string("co"), self->conv_once);
    dct_37.set(std::string("ngo"), self->norm_gate_once);
    dct_37.set(std::string("olds"), self->out_lds);
    dct_37.set(std::string("sa"), py_GdnDecodeSpec_state_saddr_on(self));
    for(const auto& kv_38 : dct_28.items())
        dct_37.set(std::string(kv_38.first), kv_38.second);
    return py_adapt::kernel_name_join(self->name, parts_23, dct_37);
}

/* py: of (gdn_decode.py:1309) */
py_Tile_t py__Tile_of(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    int WAVE = spec->wave_size;
    int WTK = spec->warp_threads_k;
    int NW = spec->num_warps;
    int DK = spec->head_k_dim;
    int DV = spec->head_v_dim;
    int64_t WARP_TILE_K = (WTK * STATE_VEC);
    int64_t K_RUN = STATE_VEC;
    bool interleave_cols_on_1 = py_GdnDecodeSpec_interleave_cols_on(spec);
    if(interleave_cols_on_1)
    {
        K_RUN = py::floordiv(VEC_ALIGN, ELEM_BYTES_at(spec->state_dtype));
    }
    int64_t OUT_W = ((DV <= (2 * WAVE)) ? 2 : ((DV <= (4 * WAVE)) ? 4 : 8));
    int64_t N_CONV = ((2 * DK) + DV);
    int64_t N_DEC = ((py::eq(spec->gate_kind, "kda")) ? DK : 0);
    int64_t N_GW = ((spec->norm_gate_once) ? DV : 0);
    int64_t rows_per_lane_2 = py_GdnDecodeSpec_rows_per_lane(spec);
    int64_t conv_dim_3 = py_GdnDecodeSpec_conv_dim(spec);
    bool late_row_inputs_4 = py_late_row_inputs(spec);
    return py_Tile_t{
        .HK = spec->num_k_heads,
        .HV = spec->num_v_heads,
        .DK = DK,
        .DV = DV,
        .WAVE = WAVE,
        .WTK = WTK,
        .WTV = py::floordiv(WAVE, WTK),
        .NW = NW,
        .VPT = STATE_VEC,
        .BS = ((int64_t)NW * WAVE),
        .WARP_TILE_K = WARP_TILE_K,
        .WTK_ITERS = py::floordiv(DK, WARP_TILE_K),
        .WGROUP_V = (NW * py::floordiv(WAVE, WTK)),
        .BPV = spec->blocks_per_v_dim,
        .TILE_V = py::floordiv(DV, spec->blocks_per_v_dim),
        .WTV_ITERS = rows_per_lane_2,
        .K_RUN = K_RUN,
        .K_PIECES = py::floordiv(STATE_VEC, K_RUN),
        .S_SLOT = checked_mul64(checked_mul64(checked_mul64((int64_t)spec->num_v_heads, DV), DK),
                                ELEM_BYTES_at(spec->state_dtype)),
        .CST_SLOT = checked_mul64(checked_mul64(conv_dim_3, CONV_TAPS), ELEM_BYTES_at(spec->dtype)),
        .V_CHAN0 = checked_mul64(checked_mul64(2, (int64_t)spec->num_k_heads), DK),
        .LATE_ROW_INPUTS = late_row_inputs_4,
        .LANE_NORM = spec->fuse_out_norm && (!spec->out_lds) && (!spec->norm_gate_once),
        .OUT_W = OUT_W,
        .N_OUT = py::floordiv(DV, OUT_W),
        .OUT_ROUNDS = -(py::floordiv(-(py::floordiv(DV, OUT_W)), ((int64_t)NW * WAVE))),
        .Q0 = 0,
        .K0 = DK,
        .V0 = (2 * DK),
        .N_CONV = N_CONV,
        .N_DEC = N_DEC,
        .N_GW = N_GW,
        .GW0 = (N_CONV + N_DEC),
        .N_ONCE = ((N_CONV + N_DEC) + N_GW)};
}

/* py: wsum (gdn_decode.py:1421) */
rocke_value_t* py__Lane_wsum(const py_Lane_t* self, rocke_value_t* v)
{
    rocke_gfx950_gdn_decode_spec_t arg_1 = self->spec;
    bool dpp_reduce_on_2 = py_GdnDecodeSpec_dpp_reduce_on(&arg_1);
    rocke_ir_builder_t* b = self->b;
    bool dpp = dpp_reduce_on_2;
    std::vector<int64_t> lst_3;
    for(int64_t i : py::range((py::bit_length(self->t.WTK) - 1)))
    {
        lst_3.push_back(((int64_t)1 << i));
    }
    std::vector<int64_t> shfl = lst_3;
    for(int64_t off : shfl)
    {
        if(off <= 2)
        {
            rocke_value_t* shfl_4 = py_adapt::warp_shuffle_xor_quad(b, v, off);
            v = rocke_b_fadd(b, v, shfl_4);
        }
        else if(dpp && (off <= 8))
        {
            rocke_value_t* warp_shuffle_xor_dpp_6
                = rocke_b_warp_shuffle_xor_dpp(b, v, (int)((2 * off) - 1));
            v = rocke_b_fadd(b, v, warp_shuffle_xor_dpp_6);
        }
        else
        {
            rocke_value_t* warp_shuffle_xor_8 = rocke_b_warp_shuffle_xor(b, v, (int)off);
            v = rocke_b_fadd(b, v, warp_shuffle_xor_8);
        }
    }
    return v;
}

/* py: head_sum (gdn_decode.py:1448) */
rocke_value_t* py__Lane_head_sum(const py_Lane_t* self, const std::vector<rocke_value_t*>& xs)
{
    rocke_value_t* tree_reduce_1 = rocke_tree_reduce(
        self->b,
        [](rocke_ir_builder_t* b_, rocke_value_t* x_, rocke_value_t* y_, void*) -> rocke_value_t* {
            return rocke_b_fadd(b_, x_, y_);
        },
        nullptr,
        xs.data(),
        (int)py::len(xs));
    return py__Lane_wsum(self, tree_reduce_1);
}

/* py: chunk (gdn_decode.py:1453) */
std::vector<rocke_value_t*>
    py__Lane_chunk(const py_Lane_t* self, const std::vector<rocke_value_t*>& xs, int64_t ki)
{
    return py::slice(xs, (ki * self->t.VPT), ((ki + 1) * self->t.VPT));
}

/* py: is_k_lane0 (gdn_decode.py:1456) */
rocke_value_t* py__Lane_is_k_lane0(const py_Lane_t* self)
{
    rocke_value_t* const_i32_1 = rocke_b_const_i32(self->b, 0);
    return rocke_b_cmp_eq(self->b, self->k_lane, const_i32_1);
}

/* py: cst_chan (gdn_decode.py:1461) */
rocke_value_t* py__Lane_cst_chan(const py_Lane_t* self, rocke_value_t* ch)
{
    rocke_value_t* const_i32_1 = rocke_b_const_i32(self->b, CONV_TAPS);
    return rocke_b_mul(self->b, ch, const_i32_1);
}

/* py: q_chan (gdn_decode.py:1464) */
rocke_value_t* py__Lane_q_chan(const py_Lane_t* self, rocke_value_t* koff)
{
    rocke_value_t* const_i32_1 = rocke_b_const_i32(self->b, self->t.DK);
    rocke_value_t* first = rocke_b_mul(self->b, self->hk_i, const_i32_1);
    rocke_value_t* sel_4{};
    if(koff == nullptr)
    {
        sel_4 = first;
    }
    else
    {
        rocke_value_t* add_5 = rocke_b_add(self->b, first, koff);
        sel_4 = add_5;
    }
    return sel_4;
}

/* py: k_chan (gdn_decode.py:1470) */
rocke_value_t* py__Lane_k_chan(const py_Lane_t* self, rocke_value_t* qch, rocke_value_t* k_span)
{
    if(k_span == nullptr)
    {
        k_span = rocke_b_const_i32(self->b, (self->t.HK * self->t.DK));
    }
    return rocke_b_add(self->b, qch, k_span);
}

/* py: v_span_chan (gdn_decode.py:1479) */
rocke_value_t* py__Lane_v_span_chan(const py_Lane_t* self, rocke_gfx950_gdn_decode_iv_t row)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, self->t.DV);
    rocke_value_t* first = rocke_b_mul(b, self->hv_i, const_i32_1);
    rocke_value_t* sel_4{};
    if((row).v == nullptr)
    {
        rocke_value_t* const_i32_5 = rocke_b_const_i32(b, (row).i);
        sel_4 = const_i32_5;
    }
    else
    {
        sel_4 = (row).v;
    }
    return rocke_b_add(b, first, sel_4);
}

/* py: og_head_row (gdn_decode.py:1487) */
rocke_value_t* py__Lane_og_head_row(const py_Lane_t* self)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* mul_1 = rocke_b_mul(b, self->b_i, self->a.og_stride);
    rocke_value_t* const_i32_2 = rocke_b_const_i32(b, self->t.DV);
    rocke_value_t* mul_3 = rocke_b_mul(b, self->hv_i, const_i32_2);
    return rocke_b_add(b, mul_1, mul_3);
}

/* py: fuse_conv_heads_error (gdn_decode.py:177) */
std::optional<std::string> py_fuse_conv_heads_error(int num_k_heads, int num_v_heads)
{
    if(num_k_heads == num_v_heads)
    {
        return std::optional<std::string>();
    }
    return std::optional<std::string>(
        std::string("NOT_YET_IMPLEMENTED: fuse_conv requires num_k_heads == num_v_heads (the "
                    "in-place shift of shared q/k conv channels would race), got ")
        + py::str(num_k_heads) + "/" + py::str(num_v_heads));
}

/* py: dpp_reduce_applies (gdn_decode.py:328) */
bool py_dpp_reduce_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return (!spec->simple) && (spec->warp_threads_k >= 8);
}

/* py: xcd_remap_applies (gdn_decode.py:334) */
bool py_xcd_remap_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return !spec->simple;
}

/* py: stream_rows_applies (gdn_decode.py:340) */
bool py_stream_rows_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    bool cond_3 = false;
    cond_3 = !spec->simple;
    if(cond_3)
    {
        int64_t rows_per_lane_4 = py_GdnDecodeSpec_rows_per_lane(spec);
        cond_3 = rows_per_lane_4 > 1;
    }
    return cond_3;
}

/* py: interleave_cols_applies (gdn_decode.py:346) */
bool py_interleave_cols_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return (!spec->simple) && py::eq(spec->state_dtype, "f32") && (spec->warp_threads_k > 1);
}

/* py: state_saddr_applies (gdn_decode.py:363) */
bool py_state_saddr_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return !spec->simple;
}

/* py: row_loads_applies (gdn_decode.py:353) */
bool py_row_loads_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return (!spec->simple) && spec->fuse_conv && (spec->num_warps == 1);
}

/* py: auto_late_row_inputs (gdn_decode.py:362) */
bool py_auto_late_row_inputs(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    bool row_loads_applies_1 = py_row_loads_applies(spec);
    if(!row_loads_applies_1)
    {
        return false;
    }
    bool hoists = spec->conv_once && (spec->waves_per_eu == 0)
                  && ((spec->head_k_dim == spec->head_v_dim) && (spec->head_v_dim == 128))
                  && (spec->warp_threads_k == 4 || spec->warp_threads_k == 8);
    return !hoists;
}

/* py: late_row_inputs (gdn_decode.py:460) */
bool py_late_row_inputs(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    bool cond_3 = false;
    cond_3 = py::eq(spec->row_loads, "auto");
    if(!cond_3)
    {
        bool row_loads_applies_4 = py_row_loads_applies(spec);
        cond_3 = !row_loads_applies_4;
    }
    if(cond_3)
    {
        return py_auto_late_row_inputs(spec);
    }
    return py::eq(spec->row_loads, "late");
}

/* py: row_loads_overrides (gdn_decode.py:468) */
bool py_row_loads_overrides(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    bool late_row_inputs_1 = py_late_row_inputs(spec);
    bool auto_late_row_inputs_2 = py_auto_late_row_inputs(spec);
    return late_row_inputs_1 != auto_late_row_inputs_2;
}

/* py: register_demand (gdn_decode.py:475) */
int64_t py_register_demand(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    int64_t k_cols = py::floordiv(spec->head_k_dim, spec->warp_threads_k);
    int64_t qk = (((py::eq(spec->gate_kind, "kda")) ? 3 : 2) * k_cols);
    bool cond_5 = false;
    bool stream_rows_on_6 = py_GdnDecodeSpec_stream_rows_on(spec);
    cond_5 = stream_rows_on_6;
    if(cond_5)
    {
        bool late_row_inputs_7 = py_late_row_inputs(spec);
        cond_5 = late_row_inputs_7;
    }
    if(cond_5)
    {
        return (qk + k_cols);
    }
    int64_t rows_per_lane_8 = py_GdnDecodeSpec_rows_per_lane(spec);
    return (qk + py::floordiv(((rows_per_lane_8 * k_cols) * ELEM_BYTES_at(spec->state_dtype)), 4));
}

/* py: register_budget (gdn_decode.py:501) */
int64_t py_register_budget(const rocke_gfx950_gdn_decode_spec_t* spec, const char* arch)
{
    return py::floordiv(py_adapt::arch_target(arch)->limits.vgprs,
                        std::max<int64_t>(spec->waves_per_eu, 1));
}

/* py: register_error (gdn_decode.py:515) */
std::optional<std::string> py_register_error(const rocke_gfx950_gdn_decode_spec_t* spec,
                                             const char* arch)
{
    if(spec->simple)
    {
        return std::optional<std::string>();
    }
    int64_t register_demand_1 = py_register_demand(spec);
    int64_t register_budget_2 = py_register_budget(spec, arch);
    int64_t demand = register_demand_1;
    int64_t budget = register_budget_2;
    if(demand <= budget)
    {
        return std::optional<std::string>();
    }
    std::string sel_3{};
    if(spec->waves_per_eu != 0)
    {
        sel_3 = std::string(" at waves_per_eu=") + py::str(spec->waves_per_eu);
    }
    else
    {
        sel_3 = std::string("");
    }
    return std::optional<std::string>(
        (std::string((std::string(std::string("register demand ") + py::str(demand)
                                  + " per lane exceeds the " + py::str(budget)
                                  + " registers a wave has on " + py::str(arch))
                      + sel_3))
         + ", so the kernel would spill; use more warps or K lanes per head, or stream_rows with "
           "the late row order"));
}

/* py: _field_type_error (gdn_decode.py:934) */
std::optional<std::string> py__field_type_error(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    [[maybe_unused]] const char* _field{};
    {
        _field = "use_qk_l2norm";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("use_qk_l2norm", spec->use_qk_l2norm);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "fuse_gate";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("fuse_gate", spec->fuse_gate);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "simple";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("simple", spec->simple);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "fuse_conv";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("fuse_conv", spec->fuse_conv);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "fuse_out_norm";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("fuse_out_norm", spec->fuse_out_norm);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "dpp_reduce";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("dpp_reduce", spec->dpp_reduce);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "xcd_remap";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("xcd_remap", spec->xcd_remap);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "stream_rows";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("stream_rows", spec->stream_rows);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "interleave_cols";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("interleave_cols", spec->interleave_cols);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "conv_once";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("conv_once", spec->conv_once);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "norm_gate_once";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("norm_gate_once", spec->norm_gate_once);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "out_lds";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("out_lds", spec->out_lds);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "state_saddr";
        std::optional<std::string> _reason{};
        _reason = py_adapt::bool_flag_reason("state_saddr", spec->state_saddr);
        if(!(!_reason.has_value()))
        {
            return _reason;
        }
    }
    {
        _field = "num_k_heads";
        [[maybe_unused]] int _value = spec->num_k_heads;
    }
    {
        _field = "num_v_heads";
        [[maybe_unused]] int _value = spec->num_v_heads;
    }
    {
        _field = "head_k_dim";
        [[maybe_unused]] int _value = spec->head_k_dim;
    }
    {
        _field = "head_v_dim";
        [[maybe_unused]] int _value = spec->head_v_dim;
    }
    {
        _field = "wave_size";
        [[maybe_unused]] int _value = spec->wave_size;
    }
    {
        _field = "num_warps";
        [[maybe_unused]] int _value = spec->num_warps;
    }
    {
        _field = "warp_threads_k";
        [[maybe_unused]] int _value = spec->warp_threads_k;
    }
    {
        _field = "blocks_per_v_dim";
        [[maybe_unused]] int _value = spec->blocks_per_v_dim;
    }
    {
        _field = "waves_per_eu";
        [[maybe_unused]] int _value = spec->waves_per_eu;
    }
    return std::optional<std::string>();
}

/* py: _is_row_loads (gdn_decode.py:244) */
bool py__is_row_loads(const char* value)
{
    return ((value) != nullptr)
           && (py::eq(value, "auto") || py::eq(value, "first") || py::eq(value, "late"));
}

/* py: conv_once_applies (gdn_decode.py:311) */
bool py_conv_once_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return (spec->fuse_conv);
}

/* py: norm_gate_once_applies (gdn_decode.py:316) */
bool py_norm_gate_once_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return (spec->fuse_out_norm);
}

/* py: out_lds_applies (gdn_decode.py:323) */
bool py_out_lds_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return (spec->fuse_out_norm);
}

/* py: _knob_error (gdn_decode.py:979) */
std::optional<std::string> py__knob_error(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    {
        [[maybe_unused]] const char* _field = "state_load_hint";
        const char* _value = spec->state_load_hint;
        if(!(py::eq(_value, "default") || py::eq(_value, "streaming")))
        {
            return std::optional<std::string>(
                std::string("state_load_hint must be one of ('default', 'streaming'), got ")
                + py::repr(_value));
        }
    }
    {
        [[maybe_unused]] const char* _field = "state_store_hint";
        const char* _value = spec->state_store_hint;
        if(!(py::eq(_value, "default") || py::eq(_value, "streaming")))
        {
            return std::optional<std::string>(
                std::string("state_store_hint must be one of ('default', 'streaming'), got ")
                + py::repr(_value));
        }
    }
    bool is_row_loads_1 = py__is_row_loads(spec->row_loads);
    if(!is_row_loads_1)
    {
        return std::optional<std::string>(
            std::string("row_loads must be one of ('auto', 'first', 'late'), got ")
            + py::repr(spec->row_loads));
    }
    if(!((0 <= spec->waves_per_eu) && (spec->waves_per_eu <= MAX_WAVES_PER_EU)))
    {
        return std::optional<std::string>(std::string("waves_per_eu must be in [0, 8], got ")
                                          + py::repr(spec->waves_per_eu));
    }
    bool cond_4 = false;
    cond_4 = spec->conv_once;
    if(cond_4)
    {
        bool conv_once_applies_5 = py_conv_once_applies(spec);
        cond_4 = !conv_once_applies_5;
    }
    if(cond_4)
    {
        const char* opt_6 = "conv_once requires fuse_conv";
        return (opt_6 != nullptr ? std::optional<std::string>(std::string(opt_6))
                                 : std::optional<std::string>());
    }
    bool cond_9 = false;
    cond_9 = spec->norm_gate_once;
    if(cond_9)
    {
        bool norm_gate_once_applies_10 = py_norm_gate_once_applies(spec);
        cond_9 = !norm_gate_once_applies_10;
    }
    if(cond_9)
    {
        const char* opt_11 = "norm_gate_once requires fuse_out_norm";
        return (opt_11 != nullptr ? std::optional<std::string>(std::string(opt_11))
                                  : std::optional<std::string>());
    }
    bool cond_14 = false;
    cond_14 = spec->out_lds;
    if(cond_14)
    {
        bool out_lds_applies_15 = py_out_lds_applies(spec);
        cond_14 = !out_lds_applies_15;
    }
    if(cond_14)
    {
        const char* opt_16 = "out_lds requires fuse_out_norm";
        return (opt_16 != nullptr ? std::optional<std::string>(std::string(opt_16))
                                  : std::optional<std::string>());
    }
    if(spec->norm_gate_once && (!spec->conv_once))
    {
        const char* opt_17 = "NOT_YET_IMPLEMENTED: norm_gate_once requires conv_once (it shares "
                             "conv_once's LDS block)";
        return (opt_17 != nullptr ? std::optional<std::string>(std::string(opt_17))
                                  : std::optional<std::string>());
    }
    return std::optional<std::string>();
}

/* py: _spec_error (gdn_decode.py:1030) */
std::optional<std::string> py__spec_error(const rocke_gfx950_gdn_decode_spec_t* spec,
                                          const char* arch)
{
    if(spec == nullptr)
        return std::optional<std::string>("spec is null");
    if(spec->name == nullptr)
        return std::optional<std::string>("name must be a non-null string");
    const rocke_arch_target_t* target{};
    try
    {
        target = py_adapt::arch_target(arch);
    }
    catch(const ckc::KeyError& e)
    {
        return std::optional<std::string>(e.message());
    }
    std::optional<std::string> why = py__field_type_error(spec);
    if((why.has_value() && (!((*why)).empty())))
    {
        return why;
    }
    if(spec->wave_size != target->wave_size)
    {
        return std::optional<std::string>(std::string("spec.wave_size ") + py::str(spec->wave_size)
                                          + " != " + py::str(arch) + " wave size "
                                          + py::str(target->wave_size));
    }
    if((!(py::eq(spec->dtype, "f16") || py::eq(spec->dtype, "bf16")))
       || (!(py::eq(spec->state_dtype, "f16") || py::eq(spec->state_dtype, "bf16")
             || py::eq(spec->state_dtype, "f32"))))
    {
        return std::optional<std::string>(std::string("unsupported dtype ") + py::str(spec->dtype)
                                          + "/" + py::str(spec->state_dtype));
    }
    if(!(py::eq(spec->gate_kind, "gdn") || py::eq(spec->gate_kind, "kda")))
    {
        return std::optional<std::string>(std::string("gate_kind must be 'gdn' or 'kda' (got ")
                                          + py::repr(spec->gate_kind) + ")");
    }
    if(py::eq(spec->gate_kind, "gdn") && (!spec->fuse_gate))
    {
        const char* opt_2 = "gate_kind='gdn' requires fuse_gate=True";
        return (opt_2 != nullptr ? std::optional<std::string>(std::string(opt_2))
                                 : std::optional<std::string>());
    }
    why = py__knob_error(spec);
    if((why.has_value() && (!((*why)).empty())))
    {
        return why;
    }
    if(spec->fuse_conv || spec->fuse_out_norm)
    {
        if(spec->simple)
        {
            const char* opt_4 = "NOT_YET_IMPLEMENTED: fuse_conv / fuse_out_norm require the "
                                "warp-tiled path (simple=False)";
            return (opt_4 != nullptr ? std::optional<std::string>(std::string(opt_4))
                                     : std::optional<std::string>());
        }
        if(spec->blocks_per_v_dim != 1)
        {
            return std::optional<std::string>(
                std::string("NOT_YET_IMPLEMENTED: fuse_conv / fuse_out_norm require "
                            "blocks_per_v_dim == 1 (one workgroup per head), got ")
                + py::str(spec->blocks_per_v_dim));
        }
    }
    if(spec->fuse_conv)
    {
        why = py_fuse_conv_heads_error(spec->num_k_heads, spec->num_v_heads);
        if(!(!why.has_value()))
        {
            return std::optional<std::string>((*why));
        }
    }
    if(py::eq(spec->gate_kind, "kda") && spec->fuse_gate
       && ((!std::isfinite(static_cast<double>(spec->lower_bound))) || (spec->lower_bound >= 0.0)))
    {
        return std::optional<std::string>(
            std::string("lower_bound must be finite negative for the fused KDA gate, got ")
            + py::str(spec->lower_bound));
    }
    const char* _field{};
    int _value{};
    {
        _field = "num_k_heads";
        _value = spec->num_k_heads;
        if(_value <= 0)
        {
            return std::optional<std::string>(
                py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
        }
    }
    {
        _field = "num_v_heads";
        _value = spec->num_v_heads;
        if(_value <= 0)
        {
            return std::optional<std::string>(
                py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
        }
    }
    {
        _field = "head_k_dim";
        _value = spec->head_k_dim;
        if(_value <= 0)
        {
            return std::optional<std::string>(
                py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
        }
    }
    {
        _field = "head_v_dim";
        _value = spec->head_v_dim;
        if(_value <= 0)
        {
            return std::optional<std::string>(
                py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
        }
    }
    if(py::mod(spec->num_v_heads, spec->num_k_heads) != 0)
    {
        const char* opt_6 = "num_v_heads must be divisible by num_k_heads";
        return (opt_6 != nullptr ? std::optional<std::string>(std::string(opt_6))
                                 : std::optional<std::string>());
    }
    if(((py::mod(spec->head_k_dim, STATE_VEC) != 0) ? py::mod(spec->head_k_dim, STATE_VEC)
                                                    : py::mod(spec->head_v_dim, STATE_VEC))
       != 0)
    {
        return std::optional<std::string>(std::string("head dims must be multiples of 8"));
    }
    int64_t block_size_7 = py_GdnDecodeSpec_block_size(spec);
    if(block_size_7 > rocke_arch_max_threads_per_block(target))
    {
        int64_t block_size_8 = py_GdnDecodeSpec_block_size(spec);
        return std::optional<std::string>(
            std::string("block_size ") + py::str(block_size_8) + " > max_threads_per_block "
            + py::str(rocke_arch_max_threads_per_block(target)) + " on " + py::str(arch));
    }
    if(!spec->simple)
    {
        {
            _field = "num_warps";
            _value = spec->num_warps;
            if(_value <= 0)
            {
                return std::optional<std::string>(
                    py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
            }
        }
        {
            _field = "warp_threads_k";
            _value = spec->warp_threads_k;
            if(_value <= 0)
            {
                return std::optional<std::string>(
                    py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
            }
        }
        {
            _field = "blocks_per_v_dim";
            _value = spec->blocks_per_v_dim;
            if(_value <= 0)
            {
                return std::optional<std::string>(
                    py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
            }
        }
        {
            _field = "wave_size";
            _value = spec->wave_size;
            if(_value <= 0)
            {
                return std::optional<std::string>(
                    py::str(_field) + std::string(" must be positive, got ") + py::str(_value));
            }
        }
        if(py::mod(spec->wave_size, spec->warp_threads_k) != 0)
        {
            const char* opt_9 = "wave_size must be divisible by warp_threads_k";
            return (opt_9 != nullptr ? std::optional<std::string>(std::string(opt_9))
                                     : std::optional<std::string>());
        }
        int64_t vpt = STATE_VEC;
        int64_t warp_tile_k = (spec->warp_threads_k * vpt);
        int64_t wgroup_v = (spec->num_warps * py::floordiv(spec->wave_size, spec->warp_threads_k));
        if(py::mod(spec->head_k_dim, warp_tile_k) != 0)
        {
            return std::optional<std::string>(std::string("head_k_dim must be a multiple of ")
                                              + py::str(warp_tile_k));
        }
        if(py::mod(spec->head_v_dim, spec->blocks_per_v_dim) != 0)
        {
            const char* opt_10 = "head_v_dim must be a multiple of blocks_per_v_dim";
            return (opt_10 != nullptr ? std::optional<std::string>(std::string(opt_10))
                                      : std::optional<std::string>());
        }
        int64_t tile_v = py::floordiv(spec->head_v_dim, spec->blocks_per_v_dim);
        if(py::mod(tile_v, wgroup_v) != 0)
        {
            return std::optional<std::string>(
                std::string("head_v_dim/blocks_per_v_dim must be a multiple of ")
                + py::str(wgroup_v));
        }
    }
    return std::optional<std::string>();
}

/* py: is_valid_spec (gdn_decode.py:1018) */
std::tuple<bool, const char*> py_is_valid_spec(const rocke_gfx950_gdn_decode_spec_t* spec,
                                               const char* arch)
{
    std::optional<std::string> why = py__spec_error(spec, arch);
    const char* opt_2 = "";
    return std::tuple<bool, const char*>{
        !why.has_value(),
        py::keep((*(((why.has_value() && (!((*why)).empty())))
                        ? why
                        : (opt_2 != nullptr ? std::optional<std::string>(std::string(opt_2))
                                            : std::optional<std::string>()))))};
}

/* py: _dot (gdn_decode.py:679) */
rocke_value_t* py__dot(rocke_ir_builder_t* b,
                       const std::vector<rocke_value_t*>& xs,
                       const std::vector<rocke_value_t*>& ys,
                       std::function<rocke_value_t*(std::vector<rocke_value_t*>)> reduce)
{
    std::vector<rocke_value_t*> lst_1;
    for(int64_t i_2 = 0; i_2 < std::min<int64_t>({py::len(xs), py::len(ys)}); ++i_2)
    {
        rocke_value_t* x = xs[(size_t)i_2];
        rocke_value_t* y = ys[(size_t)i_2];
        rocke_value_t* fmul_3 = rocke_b_fmul(b, x, y);
        lst_1.push_back(fmul_3);
    }
    return reduce(lst_1);
}

/* py: _forget (gdn_decode.py:698) */
std::vector<rocke_value_t*>
    py__forget(rocke_ir_builder_t* b,
               const rocke_gfx950_gdn_decode_spec_t* spec,
               const std::vector<rocke_value_t*>& state,
               std::variant<rocke_value_t*, std::vector<rocke_value_t*>> decay)
{
    if(py::eq(spec->gate_kind, "gdn"))
    {
        std::vector<rocke_value_t*> lst_1;
        for(rocke_value_t* const& s : state)
        {
            rocke_value_t* fmul_2 = rocke_b_fmul(b, s, std::get<rocke_value_t*>(decay));
            lst_1.push_back(fmul_2);
        }
        return lst_1;
    }
    std::vector<rocke_value_t*> lst_3;
    for(int64_t i_4 = 0;
        i_4 < std::min<int64_t>(
            {py::len(state), py::len(std::get<std::vector<rocke_value_t*>>(decay))});
        ++i_4)
    {
        rocke_value_t* s = state[(size_t)i_4];
        rocke_value_t* d = std::get<std::vector<rocke_value_t*>>(decay)[(size_t)i_4];
        rocke_value_t* fmul_5 = rocke_b_fmul(b, s, d);
        lst_3.push_back(fmul_5);
    }
    return lst_3;
}

/* py: _gate_and_index_params (gdn_decode.py:409) */
std::array<rocke_value_t*, 6> py__gate_and_index_params(rocke_ir_builder_t* b,
                                                        const rocke_gfx950_gdn_decode_spec_t* spec,
                                                        const rocke_type_t* io_ty)
{
    auto ro = [&](const char* name, const rocke_type_t* ty) -> rocke_value_t* {
        rocke_param_opts_t opts_1{};
        opts_1.noalias = true;
        opts_1.noalias_set = true;
        opts_1.readonly = true;
        opts_1.readonly_set = true;
        return rocke_b_param(b, name, rocke_ptr_type(b, ty, "global"), &opts_1);
    };
    rocke_value_t* Ag = ro("a", io_ty);
    rocke_value_t* Bg = ro("b", io_ty);
    rocke_value_t* DTB = ro("dt_bias", ((py::eq(spec->gate_kind, "kda")) ? rocke_f32() : io_ty));
    rocke_value_t* ALOG = ro("A_log", rocke_f32());
    rocke_value_t* RIDX = ro("read_indices", rocke_i32());
    rocke_value_t* WIDX = ro("write_indices", rocke_i32());
    return std::array<rocke_value_t*, 6>{Ag, Bg, DTB, ALOG, RIDX, WIDX};
}

/* py: _gdn_gate_inputs (gdn_decode.py:576) */
std::array<rocke_value_t*, 4> py__gdn_gate_inputs(rocke_ir_builder_t* b,
                                                  const rocke_gfx950_gdn_decode_spec_t* spec,
                                                  rocke_value_t* Ag,
                                                  rocke_value_t* Bg,
                                                  rocke_value_t* DTB,
                                                  rocke_value_t* ALOG,
                                                  rocke_value_t* a_idx,
                                                  rocke_value_t* hv_i)
{
    rocke_value_t* ra = rocke_b_load_scalar_as_f32(b, Ag, a_idx, spec->dtype);
    rocke_value_t* rb = rocke_b_load_scalar_as_f32(b, Bg, a_idx, spec->dtype);
    rocke_value_t* rdt = rocke_b_load_scalar_as_f32(b, DTB, hv_i, spec->dtype);
    rocke_value_t* ral = rocke_b_global_load_f32(b, ALOG, hv_i, 4);
    return std::array<rocke_value_t*, 4>{ra, rb, rdt, ral};
}

/* py: _exp_f32 (gdn_decode.py:537) */
rocke_value_t* py__exp_f32(rocke_ir_builder_t* b, rocke_value_t* x)
{
    rocke_value_t* const_f32_1 = rocke_b_const_f32(b, 1.4426950408889634 /* LOG2E */);
    rocke_value_t* arg = rocke_b_fmul(b, x, const_f32_1);
    rocke_value_t* const_f32_3 = rocke_b_const_f32(b, -126.0);
    rocke_value_t* fmax_4 = rocke_b_fmax(b, arg, const_f32_3);
    rocke_value_t* const_f32_5 = rocke_b_const_f32(b, EXP2_CLAMP);
    arg = rocke_b_fmin(b, fmax_4, const_f32_5);
    return rocke_b_exp2_fast(b, arg);
}

/* py: _log1p (gdn_decode.py:571) */
rocke_value_t* py__log1p(rocke_ir_builder_t* b, rocke_value_t* x)
{
    rocke_value_t* const_f32_1 = rocke_b_const_f32(b, 1.0);
    rocke_value_t* fadd_2 = rocke_b_fadd(b, const_f32_1, x);
    rocke_value_t* log2_3 = rocke_b_log2(b, fadd_2);
    rocke_value_t* const_f32_4 = rocke_b_const_f32(b, 0.6931471805599453 /* LN2 */);
    return rocke_b_fmul(b, log2_3, const_f32_4);
}

/* py: _sigmoid (gdn_decode.py:561) */
rocke_value_t* py__sigmoid(rocke_ir_builder_t* b, rocke_value_t* x)
{
    rocke_value_t* const_f32_1 = rocke_b_const_f32(b, 1.0);
    rocke_value_t* fneg_2 = rocke_b_fneg(b, x);
    rocke_value_t* exp_f32_3 = py__exp_f32(b, fneg_2);
    rocke_value_t* fadd_4 = rocke_b_fadd(b, const_f32_1, exp_f32_3);
    return rocke_b_rcp_fast(b, fadd_4);
}

/* py: _gdn_gate_math (gdn_decode.py:587) */
std::array<rocke_value_t*, 2> py__gdn_gate_math(rocke_ir_builder_t* b,
                                                rocke_value_t* ra,
                                                rocke_value_t* rb,
                                                rocke_value_t* rdt,
                                                rocke_value_t* ral)
{
    rocke_value_t* x = rocke_b_fadd(b, ra, rdt);
    rocke_value_t* const_f32_2 = rocke_b_const_f32(b, 20.0 /* SOFTPLUS_THRESHOLD */);
    rocke_value_t* fcmp_3 = rocke_b_fcmp(b, "ogt", x, const_f32_2);
    rocke_value_t* exp_f32_4 = py__exp_f32(b, x);
    rocke_value_t* log1p_5 = py__log1p(b, exp_f32_4);
    rocke_value_t* sp = rocke_b_select(b, fcmp_3, x, log1p_5);
    rocke_value_t* exp_f32_7 = py__exp_f32(b, ral);
    rocke_value_t* fmul_8 = rocke_b_fmul(b, exp_f32_7, sp);
    rocke_value_t* fneg_9 = rocke_b_fneg(b, fmul_8);
    rocke_value_t* decay = py__exp_f32(b, fneg_9);
    rocke_value_t* beta = py__sigmoid(b, rb);
    return std::array<rocke_value_t*, 2>{decay, beta};
}

/* py: _gdn_gate (gdn_decode.py:602) */
std::array<rocke_value_t*, 2> py__gdn_gate(rocke_ir_builder_t* b,
                                           const rocke_gfx950_gdn_decode_spec_t* spec,
                                           rocke_value_t* Ag,
                                           rocke_value_t* Bg,
                                           rocke_value_t* DTB,
                                           rocke_value_t* ALOG,
                                           rocke_value_t* a_idx,
                                           rocke_value_t* hv_i)
{
    std::array<rocke_value_t*, 4> gdn_gate_inputs_1
        = py__gdn_gate_inputs(b, spec, Ag, Bg, DTB, ALOG, a_idx, hv_i);
    return py__gdn_gate_math(
        b, gdn_gate_inputs_1[0], gdn_gate_inputs_1[1], gdn_gate_inputs_1[2], gdn_gate_inputs_1[3]);
}

/* py: _head_base (gdn_decode.py:445) */
rocke_value_t* py__head_base(
    rocke_ir_builder_t* b, rocke_value_t* b_i, rocke_value_t* h_i, int64_t heads, int64_t dim)
{
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, (heads * dim));
    rocke_value_t* mul_2 = rocke_b_mul(b, b_i, const_i32_1);
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, dim);
    rocke_value_t* mul_4 = rocke_b_mul(b, h_i, const_i32_3);
    return rocke_b_add(b, mul_2, mul_4);
}

/* py: _kda_gate_rows (gdn_decode.py:622) */
std::array<rocke_value_t*, 2> py__kda_gate_rows(rocke_ir_builder_t* b,
                                                const rocke_gfx950_gdn_decode_spec_t* spec,
                                                rocke_value_t* b_i,
                                                rocke_value_t* hv_i)
{
    int DK = spec->head_k_dim;
    rocke_value_t* g_row = py__head_base(b, b_i, hv_i, spec->num_v_heads, DK);
    rocke_value_t* const_i32_2 = rocke_b_const_i32(b, DK);
    rocke_value_t* dtb_row = rocke_b_mul(b, hv_i, const_i32_2);
    return std::array<rocke_value_t*, 2>{g_row, dtb_row};
}

/* py: _kda_head_inputs (gdn_decode.py:609) */
std::array<rocke_value_t*, 2> py__kda_head_inputs(rocke_ir_builder_t* b,
                                                  const rocke_gfx950_gdn_decode_spec_t* spec,
                                                  rocke_value_t* Bg,
                                                  rocke_value_t* ALOG,
                                                  rocke_value_t* a_idx,
                                                  rocke_value_t* hv_i)
{
    rocke_value_t* rb = rocke_b_load_scalar_as_f32(b, Bg, a_idx, spec->dtype);
    rocke_value_t* ral = rocke_b_global_load_f32(b, ALOG, hv_i, 4);
    return std::array<rocke_value_t*, 2>{rb, ral};
}

/* py: _kda_head_math (gdn_decode.py:616) */
std::array<rocke_value_t*, 2>
    py__kda_head_math(rocke_ir_builder_t* b, rocke_value_t* rb, rocke_value_t* ral)
{
    rocke_value_t* sigmoid_1 = py__sigmoid(b, rb);
    rocke_value_t* exp_f32_2 = py__exp_f32(b, ral);
    return std::array<rocke_value_t*, 2>{sigmoid_1, exp_f32_2};
}

/* py: _kda_gate_head (gdn_decode.py:630) */
py::tuple<rocke_value_t*> py__kda_gate_head(rocke_ir_builder_t* b,
                                            const rocke_gfx950_gdn_decode_spec_t* spec,
                                            rocke_value_t* Bg,
                                            rocke_value_t* ALOG,
                                            rocke_value_t* a_idx,
                                            rocke_value_t* b_i,
                                            rocke_value_t* hv_i)
{
    std::array<rocke_value_t*, 2> kda_head_inputs_1
        = py__kda_head_inputs(b, spec, Bg, ALOG, a_idx, hv_i);
    rocke_value_t* rb = kda_head_inputs_1[0];
    rocke_value_t* ral = kda_head_inputs_1[1];
    std::array<rocke_value_t*, 2> kda_head_math_2 = py__kda_head_math(b, rb, ral);
    rocke_value_t* beta = kda_head_math_2[0];
    rocke_value_t* exp_alog = kda_head_math_2[1];
    std::array<rocke_value_t*, 2> kda_gate_rows_3 = py__kda_gate_rows(b, spec, b_i, hv_i);
    std::vector<rocke_value_t*> seq_4;
    seq_4.push_back(beta);
    seq_4.push_back(exp_alog);
    seq_4.insert(seq_4.end(), kda_gate_rows_3.begin(), kda_gate_rows_3.end());
    return py::tuple<rocke_value_t*>(seq_4.begin(), seq_4.end());
}

/* py: _kda_channel_decay (gdn_decode.py:638) */
rocke_value_t* py__kda_channel_decay(rocke_ir_builder_t* b,
                                     const rocke_gfx950_gdn_decode_spec_t* spec,
                                     rocke_value_t* exp_alog,
                                     rocke_value_t* g,
                                     std::function<rocke_value_t*()> dt)
{
    rocke_value_t* log_decay{};
    if(spec->fuse_gate)
    {
        rocke_value_t* dt_1 = dt();
        rocke_value_t* fadd_2 = rocke_b_fadd(b, g, dt_1);
        rocke_value_t* inner = rocke_b_fmul(b, exp_alog, fadd_2);
        rocke_value_t* sig = py__sigmoid(b, inner);
        rocke_value_t* const_f32_5 = rocke_b_const_f32(b, spec->lower_bound);
        log_decay = rocke_b_fmul(b, const_f32_5, sig);
    }
    else
    {
        log_decay = g;
    }
    return py__exp_f32(b, log_decay);
}

/* py: _load_f32_vec (gdn_decode.py:255) */
std::vector<rocke_value_t*> py__load_f32_vec(rocke_ir_builder_t* b,
                                             rocke_value_t* ptr,
                                             rocke_value_t* idx,
                                             int64_t n,
                                             int64_t align,
                                             rocke_temporal_hint_t temporal_hint)
{
    rocke_mem_opts_t mopts_1 = ROCKE_MEM_OPTS_INIT;
    mopts_1.temporal_hint = temporal_hint;
    rocke_value_t* v
        = rocke_b_global_load_vN_ex(b, ptr, idx, rocke_f32(), (int)n, (int)align, &mopts_1);
    std::vector<rocke_value_t*> lst_3;
    for(int64_t i : py::range(n))
    {
        rocke_value_t* vec_extract_4 = rocke_b_vec_extract(b, v, (int)i);
        lst_3.push_back(vec_extract_4);
    }
    return lst_3;
}

/* py: _kda_head_decay (gdn_decode.py:656) */
std::vector<rocke_value_t*> py__kda_head_decay(rocke_ir_builder_t* b,
                                               const rocke_gfx950_gdn_decode_spec_t* spec,
                                               rocke_value_t* Ag,
                                               rocke_value_t* DTB,
                                               rocke_value_t* exp_alog,
                                               rocke_value_t* g_row,
                                               rocke_value_t* dtb_row)
{
    std::vector<rocke_value_t*> decay;
    for(int64_t c : py::range(0, spec->head_k_dim, STATE_VEC))
    {
        rocke_value_t* const_i32_1 = rocke_b_const_i32(b, c);
        rocke_value_t* add_2 = rocke_b_add(b, g_row, const_i32_1);
        std::vector<rocke_value_t*> gv = py_adapt::load_vec_as_f32(
            b, Ag, add_2, spec->dtype, STATE_VEC, ROCKE_TEMPORAL_DEFAULT);
        rocke_value_t* const_i32_4 = rocke_b_const_i32(b, c);
        rocke_value_t* add_5 = rocke_b_add(b, dtb_row, const_i32_4);
        std::vector<rocke_value_t*> dtv
            = py__load_f32_vec(b, DTB, add_5, STATE_VEC, KDA_DT_BIAS_ALIGN, ROCKE_TEMPORAL_DEFAULT);
        std::vector<rocke_value_t*> lst_7;
        for(int64_t i_8 = 0; i_8 < std::min<int64_t>({py::len(gv), py::len(dtv)}); ++i_8)
        {
            rocke_value_t* g = gv[(size_t)i_8];
            rocke_value_t* d = dtv[(size_t)i_8];
            rocke_value_t* kda_channel_decay_9 = py__kda_channel_decay(
                b, spec, exp_alog, g, [&, d = d]() -> rocke_value_t* { return d; });
            lst_7.push_back(kda_channel_decay_9);
        }
        decay.insert(decay.end(), lst_7.begin(), lst_7.end());
    }
    return decay;
}

/* py: _load_state_f32 (gdn_decode.py:269) */
std::vector<rocke_value_t*> py__load_state_f32(rocke_ir_builder_t* b,
                                               rocke_value_t* ptr,
                                               rocke_value_t* idx,
                                               const char* state_dtype,
                                               int64_t n,
                                               const char* hint)
{
    if(py::eq(state_dtype, "f32"))
    {
        return py__load_f32_vec(b, ptr, idx, n, VEC_ALIGN, TEMPORAL_at(hint));
    }
    return py_adapt::load_vec_as_f32(b, ptr, idx, state_dtype, n, TEMPORAL_at(hint));
}

/* py: _pack_state (gdn_decode.py:284) */
rocke_value_t* py__pack_state(rocke_ir_builder_t* b,
                              const std::vector<rocke_value_t*>& values,
                              const char* state_dtype)
{
    if(py::eq(state_dtype, "f32"))
    {
        return rocke_b_vec_pack(b, values.data(), (int)py::len(values), rocke_f32());
    }
    return py_adapt::pack_f32_to(b, values, state_dtype);
}

/* py: _pool_slots (gdn_decode.py:427) */
std::array<rocke_value_t*, 3> py__pool_slots(rocke_ir_builder_t* b,
                                             rocke_value_t* RIDX,
                                             rocke_value_t* WIDX,
                                             rocke_value_t* b_i)
{
    rocke_value_t* read_pool = rocke_b_global_load_i32(b, RIDX, b_i, 4);
    rocke_value_t* write_pool = rocke_b_global_load_i32(b, WIDX, b_i, 4);
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, 0);
    rocke_value_t* cmp_ge_4 = rocke_b_cmp_ge(b, read_pool, const_i32_3);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, 0);
    rocke_value_t* cmp_ge_6 = rocke_b_cmp_ge(b, write_pool, const_i32_5);
    rocke_value_t* active = rocke_b_land(b, cmp_ge_4, cmp_ge_6);
    return std::array<rocke_value_t*, 3>{read_pool, write_pool, active};
}

/* py: _scale_qk (gdn_decode.py:684) */
std::array<std::vector<rocke_value_t*>, 2>
    py__scale_qk(rocke_ir_builder_t* b,
                 const std::vector<rocke_value_t*>& qv,
                 const std::vector<rocke_value_t*>& kv,
                 bool use_l2norm,
                 double scale,
                 std::function<rocke_value_t*(std::vector<rocke_value_t*>)> reduce)
{
    if(!use_l2norm)
    {
        std::vector<rocke_value_t*> lst_1;
        for(rocke_value_t* const& x : qv)
        {
            rocke_value_t* const_f32_2 = rocke_b_const_f32(b, scale);
            rocke_value_t* fmul_3 = rocke_b_fmul(b, x, const_f32_2);
            lst_1.push_back(fmul_3);
        }
        return std::array<std::vector<rocke_value_t*>, 2>{lst_1, kv};
    }
    rocke_value_t* sum_q2 = py__dot(b, qv, qv, reduce);
    rocke_value_t* sum_k2 = py__dot(b, kv, kv, reduce);
    rocke_value_t* const_f32_6 = rocke_b_const_f32(b, NORM_EPS);
    rocke_value_t* fadd_7 = rocke_b_fadd(b, sum_q2, const_f32_6);
    rocke_value_t* inv_q = rocke_b_rsqrt(b, fadd_7);
    rocke_value_t* const_f32_9 = rocke_b_const_f32(b, NORM_EPS);
    rocke_value_t* fadd_10 = rocke_b_fadd(b, sum_k2, const_f32_9);
    rocke_value_t* inv_k = rocke_b_rsqrt(b, fadd_10);
    rocke_value_t* const_f32_12 = rocke_b_const_f32(b, scale);
    rocke_value_t* sq = rocke_b_fmul(b, inv_q, const_f32_12);
    std::vector<rocke_value_t*> lst_14;
    for(rocke_value_t* const& x : qv)
    {
        rocke_value_t* fmul_15 = rocke_b_fmul(b, x, sq);
        lst_14.push_back(fmul_15);
    }
    std::vector<rocke_value_t*> lst_16;
    for(rocke_value_t* const& x : kv)
    {
        rocke_value_t* fmul_17 = rocke_b_fmul(b, x, inv_k);
        lst_16.push_back(fmul_17);
    }
    return std::array<std::vector<rocke_value_t*>, 2>{lst_14, lst_16};
}

/* py: _slot_ptr (gdn_decode.py:438) */
rocke_value_t* py__slot_ptr(rocke_ir_builder_t* b,
                            rocke_value_t* base,
                            rocke_value_t* pool,
                            int64_t slot_bytes)
{
    rocke_value_t* sext_1 = rocke_b_sext(b, pool, rocke_i64());
    rocke_value_t* const_i64_2 = rocke_b_const_i64(b, slot_bytes);
    rocke_value_t* mul_3 = rocke_b_mul(b, sext_1, const_i64_2);
    return rocke_b_global_ptr_add(b, base, mul_3);
}

/* py: _state_ir_type (gdn_decode.py:251) */
const rocke_type_t* py__state_ir_type(const char* state_dtype)
{
    const rocke_type_t* sel_2{};
    if(py::eq(state_dtype, "f32"))
    {
        sel_2 = rocke_f32();
    }
    else
    {
        const rocke_type_t* io_ir_type_3 = rocke_io_ir_type(state_dtype);
        sel_2 = io_ir_type_3;
    }
    return sel_2;
}

/* py: _state_row (gdn_decode.py:451) */
rocke_value_t* py__state_row(rocke_ir_builder_t* b,
                             rocke_value_t* hv_i,
                             rocke_value_t* row,
                             const rocke_gfx950_gdn_decode_spec_t* spec)
{
    int DK = spec->head_k_dim;
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, ((int64_t)spec->head_v_dim * DK));
    rocke_value_t* mul_2 = rocke_b_mul(b, hv_i, const_i32_1);
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, DK);
    rocke_value_t* mul_4 = rocke_b_mul(b, row, const_i32_3);
    return rocke_b_add(b, mul_2, mul_4);
}

/* py: _state_base (gdn_decode.py:1917) */
rocke_value_t* py__state_base(const py_Lane_t* ln, rocke_value_t* pool)
{
    rocke_value_t* base = py__slot_ptr(ln->b, ln->a.STATE, pool, ln->t.S_SLOT);
    if(py_GdnDecodeSpec_state_saddr_on(&ln->spec))
    {
        return rocke_b_global_ptr_add(ln->b, base, ln->s_uni_bytes);
    }
    return base;
}

/* py: _state_saddr_ptr (gdn_decode.py:1926) */
rocke_value_t* py__state_saddr_ptr(
    const py_Lane_t* ln, rocke_value_t* head_ptr, int64_t vi, int64_t ki, int64_t p)
{
    int64_t c = checked_mul64(py_Tile_state_step_elems(&ln->t, vi, ki, p),
                              ELEM_BYTES_at(ln->spec.state_dtype));
    rocke_value_t* row_ptr = head_ptr;
    if(c != 0)
    {
        rocke_value_t* const_i64_c = rocke_b_const_i64(ln->b, c);
        row_ptr = rocke_b_global_ptr_add(ln->b, head_ptr, const_i64_c);
    }
    return rocke_b_global_ptr_add(ln->b, row_ptr, ln->s_lane_bytes);
}

/* py: _state_access (gdn_decode.py:1936) */
std::pair<rocke_value_t*, rocke_value_t*> py__state_access(
    const py_Lane_t* ln, rocke_value_t* state_base, int64_t vi, int64_t ki, int64_t p)
{
    if(py_GdnDecodeSpec_state_saddr_on(&ln->spec))
    {
        rocke_value_t* ptr = py__state_saddr_ptr(ln, state_base, vi, ki, p);
        rocke_value_t* idx = rocke_b_const_i32(ln->b, 0);
        return {ptr, idx};
    }
    rocke_value_t* idx
        = rocke_b_add(ln->b, py::at(ln->s_rows, vi), py::at(py::at(ln->k_offs, ki), p));
    return {state_base, idx};
}

/* py: _store_state (gdn_decode.py:291) */
void py__store_state(rocke_ir_builder_t* b,
                     rocke_value_t* ptr,
                     rocke_value_t* idx,
                     rocke_value_t* vec,
                     const char* state_dtype,
                     int64_t n,
                     const char* hint)
{
    if(py::eq(state_dtype, "f32"))
    {
        rocke_mem_opts_t mopts_1 = ROCKE_MEM_OPTS_INIT;
        mopts_1.temporal_hint = TEMPORAL_at(hint);
        rocke_b_global_store_vN_ex(b, ptr, idx, vec, (int)n, VEC_ALIGN, &mopts_1);
        return;
    }
    py_adapt::store_vec(b, ptr, idx, vec, n, TEMPORAL_at(hint));
}

/* py: _vec_param (gdn_decode.py:401) */
rocke_value_t*
    py__vec_param(rocke_ir_builder_t* b, const char* name, const rocke_type_t* ty, py::attrs access)
{
    rocke_param_opts_t opts_1{};
    py_adapt::param_opts(access, &opts_1);
    opts_1.noalias = true;
    opts_1.noalias_set = true;
    opts_1.align = VEC_ALIGN;
    opts_1.align_set = true;
    return rocke_b_param(b, name, rocke_ptr_type(b, ty, "global"), &opts_1);
}

/* py: _build_simple (gdn_decode.py:1141) */
rocke_kernel_def_t* py__build_simple(rocke_ir_builder_t* b,
                                     const rocke_gfx950_gdn_decode_spec_t* spec)
{
    int HK = spec->num_k_heads;
    int HV = spec->num_v_heads;
    int DK = spec->head_k_dim;
    int DV = spec->head_v_dim;
    int64_t S_SLOT = checked_mul64(checked_mul64(checked_mul64((int64_t)HV, DV), DK),
                                   ELEM_BYTES_at(spec->state_dtype));
    std::string kernel_name_1 = py_GdnDecodeSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_1).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    int64_t block_size_2 = py_GdnDecodeSpec_block_size(spec);
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", block_size_2);
    if(spec->waves_per_eu != 0)
    {
        const auto& seq_4 = std::array<int64_t, 2>{spec->waves_per_eu, MAX_WAVES_PER_EU};
        std::vector<int64_t> ints_3(seq_4.begin(), seq_4.end());
        rocke_attr_set_int_list(b,
                                &rocke_ir_builder_kernel(b)->attrs,
                                "waves_per_eu",
                                ints_3.data(),
                                (int)ints_3.size());
    }
    std::function<rocke_value_t*(std::vector<rocke_value_t*>)> reduce
        = [=](const std::vector<rocke_value_t*>& xs_) -> rocke_value_t* {
        return rocke_tree_reduce(
            b,
            [](rocke_ir_builder_t* b_, rocke_value_t* x_, rocke_value_t* y_, void*)
                -> rocke_value_t* { return rocke_b_fadd(b_, x_, y_); },
            nullptr,
            xs_.data(),
            (int)xs_.size());
    };
    const rocke_type_t* io_ty = rocke_io_ir_type(spec->dtype);
    rocke_value_t* Q = py__vec_param(b, "query", io_ty, py::attrs{{{"readonly", (int64_t)(true)}}});
    rocke_value_t* K = py__vec_param(b, "key", io_ty, py::attrs{{{"readonly", (int64_t)(true)}}});
    rocke_value_t* Vv
        = py__vec_param(b, "value", io_ty, py::attrs{{{"readonly", (int64_t)(true)}}});
    std::array<rocke_value_t*, 6> gate_and_index_params_9
        = py__gate_and_index_params(b, spec, io_ty);
    rocke_value_t* Ag = gate_and_index_params_9[0];
    rocke_value_t* Bg = gate_and_index_params_9[1];
    rocke_value_t* DTB = gate_and_index_params_9[2];
    rocke_value_t* ALOG = gate_and_index_params_9[3];
    rocke_value_t* RIDX = gate_and_index_params_9[4];
    rocke_value_t* WIDX = gate_and_index_params_9[5];
    const rocke_type_t* state_ir_type_10 = py__state_ir_type(spec->state_dtype);
    rocke_value_t* STATE = py__vec_param(b, "state", state_ir_type_10, py::attrs{{}});
    rocke_value_t* OUT
        = py__vec_param(b, "out", io_ty, py::attrs{{{"writeonly", (int64_t)(true)}}});
    rocke_param_opts_t opts_13 = {};
    [[maybe_unused]] rocke_value_t* _ = rocke_b_param(b, "batch_size", rocke_i32(), &opts_13);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* bidx = rocke_b_block_id_x(b);
    rocke_value_t* const_i32_17 = rocke_b_const_i32(b, HV);
    rocke_value_t* b_i = rocke_b_div(b, bidx, const_i32_17);
    rocke_value_t* const_i32_19 = rocke_b_const_i32(b, HV);
    rocke_value_t* hv_i = rocke_b_mod(b, bidx, const_i32_19);
    int64_t v_per_k_head_21 = py_GdnDecodeSpec_v_per_k_head(spec);
    rocke_value_t* const_i32_22 = rocke_b_const_i32(b, v_per_k_head_21);
    rocke_value_t* hk_i = rocke_b_div(b, hv_i, const_i32_22);
    std::array<rocke_value_t*, 3> pool_slots_24 = py__pool_slots(b, RIDX, WIDX, b_i);
    rocke_value_t* read_pool = pool_slots_24[0];
    rocke_value_t* write_pool = pool_slots_24[1];
    rocke_value_t* active = pool_slots_24[2];
    rocke_if_t if_25 = rocke_b_scf_if(b, active);
    rocke_b_region_enter(b, if_25.then_region);
    {
        rocke_value_t* q_base = py__head_base(b, b_i, hk_i, HK, DK);
        std::vector<rocke_value_t*> qv = std::vector<rocke_value_t*>{};
        std::vector<rocke_value_t*> kv = std::vector<rocke_value_t*>{};
        int64_t c{};
        rocke_value_t* off{};
        for(int64_t c_27 : py::range(0, DK, STATE_VEC))
        {
            c = c_27;
            rocke_value_t* const_i32_28 = rocke_b_const_i32(b, c);
            off = rocke_b_add(b, q_base, const_i32_28);
            std::vector<rocke_value_t*> load_vec_30 = py_adapt::load_vec_as_f32(
                b, Q, off, spec->dtype, STATE_VEC, ROCKE_TEMPORAL_DEFAULT);
            qv.insert(qv.end(), load_vec_30.begin(), load_vec_30.end());
            std::vector<rocke_value_t*> load_vec_31 = py_adapt::load_vec_as_f32(
                b, K, off, spec->dtype, STATE_VEC, ROCKE_TEMPORAL_DEFAULT);
            kv.insert(kv.end(), load_vec_31.begin(), load_vec_31.end());
        }
        std::array<std::vector<rocke_value_t*>, 2> scale_qk_32
            = py__scale_qk(b,
                           qv,
                           kv,
                           spec->use_qk_l2norm,
                           py::truediv(1.0, std::sqrt(static_cast<double>(DK))),
                           reduce);
        std::vector<rocke_value_t*> qn = scale_qk_32[0];
        std::vector<rocke_value_t*> kn = scale_qk_32[1];
        rocke_value_t* const_i32_33 = rocke_b_const_i32(b, HV);
        rocke_value_t* mul_34 = rocke_b_mul(b, b_i, const_i32_33);
        rocke_value_t* a_idx = rocke_b_add(b, mul_34, hv_i);
        std::variant<rocke_value_t*, std::vector<rocke_value_t*>> decay{};
        rocke_value_t* beta{};
        if(py::eq(spec->gate_kind, "gdn"))
        {
            std::array<rocke_value_t*, 2> gdn_gate_36
                = py__gdn_gate(b, spec, Ag, Bg, DTB, ALOG, a_idx, hv_i);
            decay = std::variant<rocke_value_t*, std::vector<rocke_value_t*>>(gdn_gate_36[0]);
            beta = gdn_gate_36[1];
        }
        else
        {
            py::tuple<rocke_value_t*> kda_gate_head_37
                = py__kda_gate_head(b, spec, Bg, ALOG, a_idx, b_i, hv_i);
            if(py::len(kda_gate_head_37) != 4)
                throw ckc::ValueError("wrong number of values to unpack");
            beta = kda_gate_head_37[0];
            rocke_value_t* exp_alog = kda_gate_head_37[1];
            rocke_value_t* g_row = kda_gate_head_37[2];
            rocke_value_t* dtb_row = kda_gate_head_37[3];
            std::vector<rocke_value_t*> kda_head_decay_38
                = py__kda_head_decay(b, spec, Ag, DTB, exp_alog, g_row, dtb_row);
            decay = std::variant<rocke_value_t*, std::vector<rocke_value_t*>>(kda_head_decay_38);
        }
        rocke_value_t* dot_kq = py__dot(b, kn, qn, reduce);
        rocke_value_t* state_r = py__slot_ptr(b, STATE, read_pool, S_SLOT);
        rocke_value_t* rs_base = py__state_row(b, hv_i, tid, spec);
        std::vector<rocke_value_t*> sv;
        for(int64_t c_42 : py::range(0, DK, STATE_VEC))
        {
            c = c_42;
            rocke_value_t* const_i32_43 = rocke_b_const_i32(b, c);
            off = rocke_b_add(b, rs_base, const_i32_43);
            std::vector<rocke_value_t*> load_state_f32_45 = py__load_state_f32(
                b, state_r, off, spec->state_dtype, STATE_VEC, spec->state_load_hint);
            sv.insert(sv.end(), load_state_f32_45.begin(), load_state_f32_45.end());
        }
        sv = py__forget(b, spec, sv, decay);
        rocke_value_t* sum_hk = py__dot(b, sv, kn, reduce);
        rocke_value_t* sum_hq = py__dot(b, sv, qn, reduce);
        rocke_value_t* head_base_49 = py__head_base(b, b_i, hv_i, HV, DV);
        rocke_value_t* v_idx = rocke_b_add(b, head_base_49, tid);
        rocke_value_t* rv = rocke_b_load_scalar_as_f32(b, Vv, v_idx, spec->dtype);
        rocke_value_t* fsub_52 = rocke_b_fsub(b, rv, sum_hk);
        rocke_value_t* v_new = rocke_b_fmul(b, fsub_52, beta);
        rocke_value_t* fmul_54 = rocke_b_fmul(b, v_new, dot_kq);
        rocke_value_t* out_val = rocke_b_fadd(b, sum_hq, fmul_54);
        rocke_b_store_scalar_from_f32(b, OUT, v_idx, out_val, spec->dtype);
        rocke_value_t* state_w = py__slot_ptr(b, STATE, write_pool, S_SLOT);
        rocke_value_t* ws_base = py__state_row(b, hv_i, tid, spec);
        std::vector<rocke_value_t*> lst_58;
        for(int64_t i_59 = 0; i_59 < std::min<int64_t>({py::len(kn), py::len(sv)}); ++i_59)
        {
            rocke_value_t* k = kn[(size_t)i_59];
            rocke_value_t* s = sv[(size_t)i_59];
            rocke_value_t* fma_60 = rocke_b_fma(b, k, v_new, s);
            lst_58.push_back(fma_60);
        }
        std::vector<rocke_value_t*> new_s = lst_58;
        for(int64_t c_61 : py::range(0, DK, STATE_VEC))
        {
            c = c_61;
            rocke_value_t* vec
                = py__pack_state(b, py::slice(new_s, c, (c + STATE_VEC)), spec->state_dtype);
            rocke_value_t* const_i32_63 = rocke_b_const_i32(b, c);
            off = rocke_b_add(b, ws_base, const_i32_63);
            py__store_state(
                b, state_w, off, vec, spec->state_dtype, STATE_VEC, spec->state_store_hint);
        }
    }
    rocke_b_region_leave(b);
    return rocke_ir_builder_kernel(b);
}

/* py: _active_lane (gdn_decode.py:1541) */
template <class Body_>
void py__active_lane(rocke_ir_builder_t* b,
                     const rocke_gfx950_gdn_decode_spec_t* spec,
                     const py_Tile_t* t,
                     const py_Args_t* a,
                     Body_&& body_)
{
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* bidx = rocke_b_block_id_x(b);
    bool xcd_remap_on_3 = py_GdnDecodeSpec_xcd_remap_on(spec);
    if(xcd_remap_on_3)
    {
        rocke_value_t* const_i32_4 = rocke_b_const_i32(b, (t->HV * t->BPV));
        rocke_value_t* mul_5 = rocke_b_mul(b, a->batch_size, const_i32_4);
        bidx = rocke_xcd_remap_contiguous(b, bidx, mul_5, 8 /* NUM_XCDS_GFX950 */);
    }
    rocke_value_t* const_i32_7 = rocke_b_const_i32(b, t->BPV);
    rocke_value_t* b_hv_i = rocke_b_div(b, bidx, const_i32_7);
    rocke_value_t* const_i32_9 = rocke_b_const_i32(b, t->BPV);
    rocke_value_t* mod_10 = rocke_b_mod(b, bidx, const_i32_9);
    rocke_value_t* const_i32_11 = rocke_b_const_i32(b, t->TILE_V);
    rocke_value_t* tile_v_start = rocke_b_mul(b, mod_10, const_i32_11);
    rocke_value_t* const_i32_13 = rocke_b_const_i32(b, t->HV);
    rocke_value_t* b_i = rocke_b_div(b, b_hv_i, const_i32_13);
    rocke_value_t* const_i32_15 = rocke_b_const_i32(b, t->HV);
    rocke_value_t* hv_i = rocke_b_mod(b, b_hv_i, const_i32_15);
    int64_t v_per_k_head_17 = py_GdnDecodeSpec_v_per_k_head(spec);
    rocke_value_t* const_i32_18 = rocke_b_const_i32(b, v_per_k_head_17);
    rocke_value_t* hk_i = rocke_b_div(b, hv_i, const_i32_18);
    rocke_value_t* const_i32_20 = rocke_b_const_i32(b, t->WAVE);
    rocke_value_t* w_tid = rocke_b_mod(b, tid, const_i32_20);
    rocke_value_t* const_i32_22 = rocke_b_const_i32(b, t->WAVE);
    rocke_value_t* wid = rocke_b_div(b, tid, const_i32_22);
    rocke_value_t* const_i32_24 = rocke_b_const_i32(b, t->WTK);
    rocke_value_t* k_lane = rocke_b_mod(b, w_tid, const_i32_24);
    rocke_value_t* const_i32_26 = rocke_b_const_i32(b, t->WTK);
    rocke_value_t* v_lane = rocke_b_div(b, w_tid, const_i32_26);
    rocke_value_t* const_i32_28 = rocke_b_const_i32(b, t->K_RUN);
    rocke_value_t* warp_k_start = rocke_b_mul(b, k_lane, const_i32_28);
    rocke_value_t* const_i32_30 = rocke_b_const_i32(b, t->WTV);
    rocke_value_t* mul_31 = rocke_b_mul(b, wid, const_i32_30);
    rocke_value_t* gv_start = rocke_b_add(b, mul_31, v_lane);
    std::array<rocke_value_t*, 3> pool_slots_33 = py__pool_slots(b, a->RIDX, a->WIDX, b_i);
    rocke_value_t* read_pool = pool_slots_33[0];
    rocke_value_t* write_pool = pool_slots_33[1];
    rocke_value_t* active = pool_slots_33[2];
    rocke_if_t if_34 = rocke_b_scf_if(b, active);
    rocke_b_region_enter(b, if_34.then_region);
    {
        std::vector<std::vector<rocke_value_t*>> lst_35;
        for(int64_t ki : py::range(t->WTK_ITERS))
        {
            std::vector<rocke_value_t*> lst_36;
            for(int64_t p : py::range(t->K_PIECES))
            {
                rocke_value_t* const_i32_37
                    = rocke_b_const_i32(b, ((ki * t->WARP_TILE_K) + ((p * t->WTK) * t->K_RUN)));
                rocke_value_t* add_38 = rocke_b_add(b, warp_k_start, const_i32_37);
                lst_36.push_back(add_38);
            }
            lst_35.push_back(lst_36);
        }
        std::vector<std::vector<rocke_value_t*>> k_offs = lst_35;
        std::vector<rocke_value_t*> lst_39;
        for(int64_t vi : py::range(t->WTV_ITERS))
        {
            rocke_value_t* const_i32_40 = rocke_b_const_i32(b, (vi * t->WGROUP_V));
            rocke_value_t* add_41 = rocke_b_add(b, gv_start, const_i32_40);
            rocke_value_t* add_42 = rocke_b_add(b, tile_v_start, add_41);
            lst_39.push_back(add_42);
        }
        std::vector<rocke_value_t*> v_rows = lst_39;
        std::vector<rocke_value_t*> s_rows;
        rocke_value_t* s_uni_bytes = nullptr;
        rocke_value_t* s_lane_bytes = nullptr;
        if(py_GdnDecodeSpec_state_saddr_on(spec))
        {
            int64_t eb = ELEM_BYTES_at(spec->state_dtype);
            rocke_value_t* zext_hv = rocke_b_zext(b, hv_i, rocke_i64());
            rocke_value_t* const_i64_uni
                = rocke_b_const_i64(b, checked_mul64(checked_mul64(t->DV, t->DK), eb));
            s_uni_bytes = rocke_b_mul(b, zext_hv, const_i64_uni);
            if(t->BPV > 1)
            {
                rocke_value_t* zext_tv = rocke_b_zext(b, tile_v_start, rocke_i64());
                rocke_value_t* const_i64_tv = rocke_b_const_i64(b, checked_mul64(t->DK, eb));
                rocke_value_t* mul_tv = rocke_b_mul(b, zext_tv, const_i64_tv);
                s_uni_bytes = rocke_b_add(b, s_uni_bytes, mul_tv);
            }
            rocke_value_t* const_i32_dk = rocke_b_const_i32(b, t->DK);
            rocke_value_t* mul_dk = rocke_b_mul(b, gv_start, const_i32_dk);
            rocke_value_t* lane_elems = rocke_b_add(b, mul_dk, warp_k_start);
            rocke_value_t* const_i32_eb = rocke_b_const_i32(b, eb);
            rocke_value_t* mul_eb = rocke_b_mul(b, lane_elems, const_i32_eb);
            s_lane_bytes = rocke_b_zext(b, mul_eb, rocke_i64());
        }
        else
        {
            for(rocke_value_t* const& v_row : v_rows)
            {
                rocke_value_t* state_row_44 = py__state_row(b, hv_i, v_row, spec);
                s_rows.push_back(state_row_44);
            }
        }
        body_(py_Lane_t{.b = b,
                        .spec = *(spec),
                        .t = *(t),
                        .a = *(a),
                        .tid = tid,
                        .b_i = b_i,
                        .hv_i = hv_i,
                        .hk_i = hk_i,
                        .k_lane = k_lane,
                        .gv_start = gv_start,
                        .read_pool = read_pool,
                        .write_pool = write_pool,
                        .k_offs = k_offs,
                        .v_rows = v_rows,
                        .s_rows = s_rows,
                        .s_uni_bytes = s_uni_bytes,
                        .s_lane_bytes = s_lane_bytes});
    }
    rocke_b_region_leave(b);
}

/* py: _silu (gdn_decode.py:566) */
rocke_value_t* py__silu(rocke_ir_builder_t* b, rocke_value_t* x)
{
    rocke_value_t* sigmoid_1 = py__sigmoid(b, x);
    return rocke_b_fmul(b, x, sigmoid_1);
}

/* py: _conv_silu (gdn_decode.py:2060) */
rocke_value_t* py__conv_silu(rocke_ir_builder_t* b,
                             const std::vector<rocke_value_t*>& h,
                             const std::vector<rocke_value_t*>& w,
                             rocke_value_t* x)
{
    std::vector<rocke_value_t*> lst_1;
    std::vector<rocke_value_t*> lst_2;
    std::vector<rocke_value_t*> list_3 = std::vector<rocke_value_t*>(h.begin(), h.end());
    lst_2.insert(lst_2.end(), list_3.begin(), list_3.end());
    lst_2.push_back(x);
    for(int64_t i_4 = 0; i_4 < std::min<int64_t>({py::len(lst_2), py::len(w)}); ++i_4)
    {
        rocke_value_t* t = lst_2[(size_t)i_4];
        rocke_value_t* wt = w[(size_t)i_4];
        rocke_value_t* fmul_5 = rocke_b_fmul(b, t, wt);
        lst_1.push_back(fmul_5);
    }
    rocke_value_t* acc = rocke_tree_reduce(
        b,
        [](rocke_ir_builder_t* b_, rocke_value_t* x_, rocke_value_t* y_, void*) -> rocke_value_t* {
            return rocke_b_fadd(b_, x_, y_);
        },
        nullptr,
        lst_1.data(),
        (int)py::len(lst_1));
    return py__silu(b, acc);
}

/* py: _lds_f32 (gdn_decode.py:2072) */
std::vector<rocke_value_t*>
    py__lds_f32(rocke_ir_builder_t* b, rocke_value_t* buf, rocke_value_t* idx, int64_t n)
{
    int64_t m = std::min<int64_t>(n, 4);
    std::vector<rocke_value_t*> lst_1;
    for(int64_t q : py::range(py::floordiv(n, m)))
    {
        rocke_value_t* sel_5{};
        if(q != 0)
        {
            rocke_value_t* const_i32_6 = rocke_b_const_i32(b, (m * q));
            rocke_value_t* add_7 = rocke_b_add(b, idx, const_i32_6);
            sel_5 = add_7;
        }
        else
        {
            sel_5 = idx;
        }
        std::vector<rocke_value_t*> indices_2;
        indices_2.push_back(sel_5);
        rocke_value_t* smem_load_vN_f32_8
            = rocke_b_smem_load_vN_f32(b, buf, indices_2.data(), (int)py::len(indices_2), (int)m);
        lst_1.push_back(smem_load_vN_f32_8);
    }
    std::vector<rocke_value_t*> vecs = lst_1;
    std::vector<rocke_value_t*> lst_9;
    for(rocke_value_t* const& v : vecs)
    {
        for(int64_t i : py::range(m))
        {
            rocke_value_t* vec_extract_10 = rocke_b_vec_extract(b, v, (int)i);
            lst_9.push_back(vec_extract_10);
        }
    }
    return lst_9;
}

/* py: _out_gate_act (gdn_decode.py:2067) */
std::function<rocke_value_t*(rocke_ir_builder_t*, rocke_value_t*)>
    py__out_gate_act(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    std::string out_gate_activation_1 = py_GdnDecodeSpec_out_gate_activation(spec);
    return ((py::eq(out_gate_activation_1, "silu")) ? py__silu : py__sigmoid);
}

/* py: _store_shifted_taps (gdn_decode.py:1928) */
void py__store_shifted_taps(const py_Lane_t* ln,
                            rocke_value_t* cst_w,
                            rocke_value_t* c,
                            const std::vector<rocke_value_t*>& taps,
                            rocke_value_t* x)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_value_t* base = py__Lane_cst_chan(ln, c);
    std::vector<rocke_value_t*> lst_2;
    const auto& seq_3 = py::slice(taps, 1, py::len(taps));
    std::vector<rocke_value_t*> list_4 = std::vector<rocke_value_t*>(seq_3.begin(), seq_3.end());
    lst_2.insert(lst_2.end(), list_4.begin(), list_4.end());
    lst_2.push_back(x);
    for(int64_t i_5 = 0; i_5 < py::len(lst_2); ++i_5)
    {
        int64_t j = i_5;
        rocke_value_t* val = lst_2[(size_t)i_5];
        rocke_value_t* const_i32_6 = rocke_b_const_i32(b, j);
        rocke_value_t* add_7 = rocke_b_add(b, base, const_i32_6);
        rocke_b_store_scalar_from_f32(b, cst_w, add_7, val, ln->spec.dtype);
    }
}

/* py: _conv_once (gdn_decode.py:2082) */
std::tuple<std::vector<std::vector<rocke_value_t*>>,
           std::vector<std::vector<rocke_value_t*>>,
           std::vector<rocke_value_t*>,
           std::variant<rocke_value_t*, std::vector<rocke_value_t*>>>
    py__conv_once(const py_Lane_t* ln,
                  const py_ConvQk_t* conv,
                  std::variant<rocke_value_t*, std::vector<rocke_value_t*>> decay,
                  rocke_value_t* exp_alog,
                  const char* fence)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    py_Args_t a = ln->a;
    int64_t N_CONV = t.N_CONV;
    int64_t GW0 = t.GW0;
    int64_t N_ONCE = t.N_ONCE;
    rocke_value_t* lds = a.lds_once;
    int64_t K0 = t.K0;
    int64_t V0 = t.V0;
    std::function<rocke_value_t*(rocke_ir_builder_t*, rocke_value_t*)> gate_act
        = py__out_gate_act(&spec);
    for(const py_rec_var__load_conv_once_item_t& item : py::deref(conv->once_items))
    {
        rocke_value_t* f = (item.has_f ? item.f : (throw ckc::KeyError("'f'"), item.f));
        int64_t hi = (item.has_hi ? item.hi : (throw ckc::KeyError("'hi'"), item.hi));
        rocke_value_t* val = nullptr;
        if(item.has_ch)
        {
            val = py__conv_silu(
                b,
                (item.has_taps ? item.taps : (throw ckc::KeyError("'taps'"), item.taps)),
                (item.has_w ? item.w : (throw ckc::KeyError("'w'"), item.w)),
                (item.has_x ? item.x : (throw ckc::KeyError("'x'"), item.x)));
        }
        if(item.has_a)
        {
            rocke_value_t* dec = py__kda_channel_decay(
                b,
                &spec,
                exp_alog,
                (item.has_a ? item.a : (throw ckc::KeyError("'a'"), item.a)),
                [&, item = item]() -> rocke_value_t* {
                    return (item.has_dt ? item.dt : (throw ckc::KeyError("'dt'"), item.dt));
                });
            rocke_value_t* sel_7{};
            if(val == nullptr)
            {
                sel_7 = dec;
            }
            else
            {
                rocke_value_t* const_i32_8 = rocke_b_const_i32(b, N_CONV);
                rocke_value_t* cmp_lt_9 = rocke_b_cmp_lt(b, f, const_i32_8);
                rocke_value_t* select_10 = rocke_b_select(b, cmp_lt_9, val, dec);
                sel_7 = select_10;
            }
            val = sel_7;
        }
        if(item.has_og)
        {
            rocke_value_t* gate_act_11
                = gate_act(b, (item.has_og ? item.og : (throw ckc::KeyError("'og'"), item.og)));
            rocke_value_t* gw = rocke_b_fmul(
                b, gate_act_11, (item.has_nw ? item.nw : (throw ckc::KeyError("'nw'"), item.nw)));
            rocke_value_t* sel_16{};
            if(val == nullptr)
            {
                sel_16 = gw;
            }
            else
            {
                rocke_value_t* const_i32_17 = rocke_b_const_i32(b, GW0);
                rocke_value_t* cmp_lt_18 = rocke_b_cmp_lt(b, f, const_i32_17);
                rocke_value_t* select_19 = rocke_b_select(b, cmp_lt_18, val, gw);
                sel_16 = select_19;
            }
            val = sel_16;
        }
        if(hi > N_ONCE)
        {
            rocke_value_t* const_i32_20 = rocke_b_const_i32(b, N_ONCE);
            rocke_value_t* cmp_lt_21 = rocke_b_cmp_lt(b, f, const_i32_20);
            rocke_if_t if_22 = rocke_b_scf_if(b, cmp_lt_21);
            rocke_b_region_enter(b, if_22.then_region);
            {
                rocke_b_smem_store_vN_f32(b,
                                          lds,
                                          std::vector<rocke_value_t*>{f}.data(),
                                          (int)py::len(std::vector<rocke_value_t*>{f}),
                                          val,
                                          1);
            }
            rocke_b_region_leave(b);
        }
        else
        {
            rocke_b_smem_store_vN_f32(b,
                                      lds,
                                      std::vector<rocke_value_t*>{f}.data(),
                                      (int)py::len(std::vector<rocke_value_t*>{f}),
                                      val,
                                      1);
        }
        if(item.has_ch)
        {
            std::function<void()> shift_taps = [&, ln = ln]() -> void {
                py__store_shifted_taps(
                    ln,
                    conv->cst_w,
                    (item.has_ch ? item.ch : (throw ckc::KeyError("'ch'"), item.ch)),
                    (item.has_taps ? item.taps : (throw ckc::KeyError("'taps'"), item.taps)),
                    (item.has_x ? item.x : (throw ckc::KeyError("'x'"), item.x)));
            };
            if(hi > N_CONV)
            {
                rocke_value_t* const_i32_23 = rocke_b_const_i32(b, N_CONV);
                rocke_value_t* cmp_lt_24 = rocke_b_cmp_lt(b, f, const_i32_23);
                rocke_if_t if_25 = rocke_b_scf_if(b, cmp_lt_24);
                rocke_b_region_enter(b, if_25.then_region);
                {
                    shift_taps();
                }
                rocke_b_region_leave(b);
            }
            else
            {
                shift_taps();
            }
        }
    }
    rocke_b_sync_lds_only_fence(b, fence);
    std::vector<std::vector<rocke_value_t*>> qn = std::vector<std::vector<rocke_value_t*>>{};
    std::vector<std::vector<rocke_value_t*>> kn = std::vector<std::vector<rocke_value_t*>>{};
    std::vector<rocke_value_t*> lds_decay = std::vector<rocke_value_t*>{};
    for(const std::vector<rocke_value_t*>& runs : ln->k_offs)
    {
        std::vector<rocke_value_t*> q_c = std::vector<rocke_value_t*>{};
        std::vector<rocke_value_t*> k_c = std::vector<rocke_value_t*>{};
        std::vector<rocke_value_t*> d_c = std::vector<rocke_value_t*>{};
        for(rocke_value_t* koff : runs)
        {
            std::vector<rocke_value_t*> lds_f32_26 = py__lds_f32(b, lds, koff, t.K_RUN);
            q_c.insert(q_c.end(), lds_f32_26.begin(), lds_f32_26.end());
            rocke_value_t* const_i32_27 = rocke_b_const_i32(b, K0);
            rocke_value_t* add_28 = rocke_b_add(b, koff, const_i32_27);
            std::vector<rocke_value_t*> lds_f32_29 = py__lds_f32(b, lds, add_28, t.K_RUN);
            k_c.insert(k_c.end(), lds_f32_29.begin(), lds_f32_29.end());
            if(t.N_DEC != 0)
            {
                rocke_value_t* const_i32_30 = rocke_b_const_i32(b, N_CONV);
                rocke_value_t* add_31 = rocke_b_add(b, koff, const_i32_30);
                std::vector<rocke_value_t*> lds_f32_32 = py__lds_f32(b, lds, add_31, t.K_RUN);
                d_c.insert(d_c.end(), lds_f32_32.begin(), lds_f32_32.end());
            }
        }
        qn.push_back(q_c);
        kn.push_back(k_c);
        lds_decay.insert(lds_decay.end(), d_c.begin(), d_c.end());
    }
    std::vector<rocke_value_t*> lst_33;
    for(rocke_value_t* const& v_row : ln->v_rows)
    {
        rocke_value_t* const_i32_34 = rocke_b_const_i32(b, V0);
        rocke_value_t* add_35 = rocke_b_add(b, v_row, const_i32_34);
        std::vector<rocke_value_t*> lds_f32_36 = py__lds_f32(b, lds, add_35, 1);
        lst_33.push_back(py::at(lds_f32_36, 0));
    }
    std::vector<rocke_value_t*> rv = lst_33;
    std::variant<rocke_value_t*, std::vector<rocke_value_t*>> sel_39{};
    if(t.N_DEC != 0)
    {
        const auto& seq_41 = std::get<std::vector<rocke_value_t*>>(decay);
        std::vector<rocke_value_t*> cat_40(seq_41.begin(), seq_41.end());
        cat_40.insert(cat_40.end(), lds_decay.begin(), lds_decay.end());
        sel_39 = std::variant<rocke_value_t*, std::vector<rocke_value_t*>>(cat_40);
    }
    else
    {
        sel_39 = decay;
    }
    return std::tuple<std::vector<std::vector<rocke_value_t*>>,
                      std::vector<std::vector<rocke_value_t*>>,
                      std::vector<rocke_value_t*>,
                      std::variant<rocke_value_t*, std::vector<rocke_value_t*>>>{
        qn, kn, rv, sel_39};
}

/* py: _conv_qkv (gdn_decode.py:2149) */
std::tuple<std::vector<std::vector<rocke_value_t*>>,
           std::vector<std::vector<rocke_value_t*>>,
           std::optional<std::vector<rocke_value_t*>>>
    py__conv_qkv(const py_Lane_t* ln,
                 const std::vector<std::vector<rocke_value_t*>>& q_raw,
                 const std::vector<std::vector<rocke_value_t*>>& k_raw,
                 const py_ConvQk_t* conv,
                 const py_VRows_t* v)
{
    rocke_ir_builder_t* b = ln->b;
    py_Tile_t t = ln->t;
    std::vector<std::vector<rocke_value_t*>> lst_1;
    for(int64_t ki : py::range(t.WTK_ITERS))
    {
        std::vector<rocke_value_t*> lst_2;
        for(int64_t i : py::range(t.VPT))
        {
            rocke_value_t* conv_silu_3
                = py__conv_silu(b,
                                py::at(py::at(py::deref(conv->q_taps), ki), i),
                                py::at(py::at(py::deref(conv->q_w), ki), i),
                                py::at(py::at(q_raw, ki), i));
            lst_2.push_back(conv_silu_3);
        }
        lst_1.push_back(lst_2);
    }
    std::vector<std::vector<rocke_value_t*>> qn = lst_1;
    std::vector<std::vector<rocke_value_t*>> lst_4;
    for(int64_t ki : py::range(t.WTK_ITERS))
    {
        std::vector<rocke_value_t*> lst_5;
        for(int64_t i : py::range(t.VPT))
        {
            rocke_value_t* conv_silu_6
                = py__conv_silu(b,
                                py::at(py::at(py::deref(conv->k_taps), ki), i),
                                py::at(py::at(py::deref(conv->k_w), ki), i),
                                py::at(py::at(k_raw, ki), i));
            lst_5.push_back(conv_silu_6);
        }
        lst_4.push_back(lst_5);
    }
    std::vector<std::vector<rocke_value_t*>> kn = lst_4;
    if(t.LATE_ROW_INPUTS)
    {
        return std::tuple<std::vector<std::vector<rocke_value_t*>>,
                          std::vector<std::vector<rocke_value_t*>>,
                          std::optional<std::vector<rocke_value_t*>>>{
            qn, kn, std::optional<std::vector<rocke_value_t*>>()};
    }
    std::vector<rocke_value_t*> lst_7;
    for(int64_t i_8 = 0; i_8 < std::min<int64_t>({py::len(py::deref(v->v_taps)),
                                                  py::len(py::deref(v->v_w)),
                                                  py::len(py::deref(v->v_raw))});
        ++i_8)
    {
        std::vector<rocke_value_t*> h = py::deref(v->v_taps)[(size_t)i_8];
        std::vector<rocke_value_t*> w = py::deref(v->v_w)[(size_t)i_8];
        rocke_value_t* x = py::deref(v->v_raw)[(size_t)i_8];
        rocke_value_t* conv_silu_9 = py__conv_silu(b, h, w, x);
        lst_7.push_back(conv_silu_9);
    }
    std::vector<rocke_value_t*> rv = lst_7;
    return std::tuple<std::vector<std::vector<rocke_value_t*>>,
                      std::vector<std::vector<rocke_value_t*>>,
                      std::optional<std::vector<rocke_value_t*>>>{
        qn, kn, std::optional<std::vector<rocke_value_t*>>(rv)};
}

/* py: _gate_math (gdn_decode.py:2027) */
std::
    tuple<std::variant<rocke_value_t*, std::vector<rocke_value_t*>>, rocke_value_t*, rocke_value_t*>
    py__gate_math(const py_Lane_t* ln, const py_GateIn_t* gate_in)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    rocke_value_t* beta{};
    if(py::eq(spec.gate_kind, "gdn"))
    {
        if(py::len(gate_in->head) != 4)
            throw ckc::TypeError("wrong argument count");
        std::array<rocke_value_t*, 2> gdn_gate_math_1 = py__gdn_gate_math(b,
                                                                          py::at(gate_in->head, 0),
                                                                          py::at(gate_in->head, 1),
                                                                          py::at(gate_in->head, 2),
                                                                          py::at(gate_in->head, 3));
        rocke_value_t* decay_1 = gdn_gate_math_1[0];
        beta = gdn_gate_math_1[1];
        return std::tuple<std::variant<rocke_value_t*, std::vector<rocke_value_t*>>,
                          rocke_value_t*,
                          rocke_value_t*>{
            std::variant<rocke_value_t*, std::vector<rocke_value_t*>>(decay_1), beta, nullptr};
    }
    if(py::len(gate_in->head) != 2)
        throw ckc::TypeError("wrong argument count");
    std::array<rocke_value_t*, 2> kda_head_math_2
        = py__kda_head_math(b, py::at(gate_in->head, 0), py::at(gate_in->head, 1));
    beta = kda_head_math_2[0];
    rocke_value_t* exp_alog = kda_head_math_2[1];
    std::vector<rocke_value_t*> decay;
    for(int64_t i_3 = 0; i_3 < std::min<int64_t>({py::len(gate_in->gvs), py::len(gate_in->dtvecs)});
        ++i_3)
    {
        std::vector<rocke_value_t*> gv = gate_in->gvs[(size_t)i_3];
        std::vector<rocke_value_t*> dts = gate_in->dtvecs[(size_t)i_3];
        std::vector<rocke_value_t*> lst_4;
        for(int64_t i : py::range(t.VPT))
        {
            rocke_value_t* kda_channel_decay_6 = py__kda_channel_decay(
                b, &spec, exp_alog, py::at(gv, i), [&, i = i]() -> rocke_value_t* {
                    return rocke_b_vec_extract(
                        b, py::at(dts, py::floordiv(i, t.K_RUN)), (int)py::mod(i, t.K_RUN));
                });
            lst_4.push_back(kda_channel_decay_6);
        }
        decay.insert(decay.end(), lst_4.begin(), lst_4.end());
    }
    return std::tuple<std::variant<rocke_value_t*, std::vector<rocke_value_t*>>,
                      rocke_value_t*,
                      rocke_value_t*>{
        std::variant<rocke_value_t*, std::vector<rocke_value_t*>>(decay), beta, exp_alog};
}

/* py: _load_gate_inputs (gdn_decode.py:1667) */
py_GateIn_t py__load_gate_inputs(const py_Lane_t* ln)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    py_Args_t a = ln->a;
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, t.HV);
    rocke_value_t* mul_2 = rocke_b_mul(b, ln->b_i, const_i32_1);
    rocke_value_t* a_idx = rocke_b_add(b, mul_2, ln->hv_i);
    if(py::eq(spec.gate_kind, "gdn"))
    {
        std::array<rocke_value_t*, 4> gdn_in
            = py__gdn_gate_inputs(b, &spec, a.Ag, a.Bg, a.DTB, a.ALOG, a_idx, ln->hv_i);
        return py_GateIn_t{.head = py::tuple<rocke_value_t*>(gdn_in.begin(), gdn_in.end()),
                           .gvs = std::vector<std::vector<rocke_value_t*>>{},
                           .dtvecs = std::vector<std::vector<rocke_value_t*>>{}};
    }
    std::array<rocke_value_t*, 2> kda_in
        = py__kda_head_inputs(b, &spec, a.Bg, a.ALOG, a_idx, ln->hv_i);
    std::array<rocke_value_t*, 2> kda_gate_rows_6 = py__kda_gate_rows(b, &spec, ln->b_i, ln->hv_i);
    rocke_value_t* g_row = kda_gate_rows_6[0];
    rocke_value_t* dtb_row = kda_gate_rows_6[1];
    std::vector<std::vector<rocke_value_t*>> gvs = std::vector<std::vector<rocke_value_t*>>{};
    std::vector<std::vector<rocke_value_t*>> dtvecs = std::vector<std::vector<rocke_value_t*>>{};
    if(!spec.conv_once)
    {
        int64_t dt_align = std::min<int64_t>(KDA_DT_BIAS_ALIGN, (t.K_RUN * 4));
        for(const std::vector<rocke_value_t*>& runs : ln->k_offs)
        {
            std::vector<rocke_value_t*> gv = std::vector<rocke_value_t*>{};
            std::vector<rocke_value_t*> dts = std::vector<rocke_value_t*>{};
            for(rocke_value_t* koff : runs)
            {
                rocke_value_t* add_7 = rocke_b_add(b, g_row, koff);
                std::vector<rocke_value_t*> load_vec_8 = py_adapt::load_vec_as_f32(
                    b, a.Ag, add_7, spec.dtype, t.K_RUN, ROCKE_TEMPORAL_DEFAULT);
                gv.insert(gv.end(), load_vec_8.begin(), load_vec_8.end());
                rocke_value_t* add_9 = rocke_b_add(b, dtb_row, koff);
                rocke_value_t* global_load_vN_10 = rocke_b_global_load_vN(
                    b, a.DTB, add_9, rocke_f32(), (int)t.K_RUN, (int)dt_align);
                dts.push_back(global_load_vN_10);
            }
            gvs.push_back(gv);
            dtvecs.push_back(dts);
        }
    }
    return py_GateIn_t{.head = py::tuple<rocke_value_t*>(kda_in.begin(), kda_in.end()),
                       .gvs = gvs,
                       .dtvecs = dtvecs,
                       .g_row = g_row,
                       .dtb_row = dtb_row};
}

/* py: _load_out_lds_inputs (gdn_decode.py:1978) */
std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
           std::optional<std::vector<std::vector<rocke_value_t*>>>,
           std::optional<std::vector<std::vector<rocke_value_t*>>>>
    py__load_out_lds_inputs(const py_Lane_t* ln)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    py_Args_t a = ln->a;
    std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>> out_j;
    rocke_value_t* jc{};
    for(int64_t r : py::range(t.OUT_ROUNDS))
    {
        rocke_value_t* sel_3{};
        if(r != 0)
        {
            rocke_value_t* const_i32_4 = rocke_b_const_i32(b, (r * t.BS));
            rocke_value_t* add_5 = rocke_b_add(b, ln->tid, const_i32_4);
            sel_3 = add_5;
        }
        else
        {
            sel_3 = ln->tid;
        }
        rocke_value_t* j = sel_3;
        bool guard = ((r + 1) * t.BS) > t.N_OUT;
        rocke_value_t* sel_8{};
        if(guard)
        {
            rocke_value_t* const_i32_9 = rocke_b_const_i32(b, (t.N_OUT - 1));
            rocke_value_t* smin_10 = rocke_b_smin(b, j, const_i32_9);
            sel_8 = smin_10;
        }
        else
        {
            sel_8 = j;
        }
        jc = sel_8;
        out_j.push_back(std::tuple<rocke_value_t*, rocke_value_t*, bool>{j, jc, guard});
    }
    if(spec.norm_gate_once)
    {
        return std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                          std::optional<std::vector<std::vector<rocke_value_t*>>>,
                          std::optional<std::vector<std::vector<rocke_value_t*>>>>{
            out_j,
            std::optional<std::vector<std::vector<rocke_value_t*>>>(),
            std::optional<std::vector<std::vector<rocke_value_t*>>>()};
    }
    rocke_value_t* og_row = py__Lane_og_head_row(ln);
    std::vector<std::vector<rocke_value_t*>> o_og = std::vector<std::vector<rocke_value_t*>>{};
    std::vector<std::vector<rocke_value_t*>> o_nw = std::vector<std::vector<rocke_value_t*>>{};
    for(const auto& item_12 : out_j)
    {
        jc = std::get<1>(item_12);
        rocke_value_t* const_i32_13 = rocke_b_const_i32(b, t.OUT_W);
        rocke_value_t* row0 = rocke_b_mul(b, jc, const_i32_13);
        std::vector<rocke_value_t*> lst_15;
        for(int64_t e : py::range(t.OUT_W))
        {
            rocke_value_t* const_i32_16 = rocke_b_const_i32(b, e);
            rocke_value_t* add_17 = rocke_b_add(b, row0, const_i32_16);
            rocke_value_t* add_18 = rocke_b_add(b, og_row, add_17);
            rocke_value_t* load_scalar_as_f32_19
                = rocke_b_load_scalar_as_f32(b, a.OG, add_18, spec.dtype);
            lst_15.push_back(load_scalar_as_f32_19);
        }
        o_og.push_back(lst_15);
        std::vector<rocke_value_t*> load_f32_vec_20
            = py__load_f32_vec(b, a.NWT, row0, t.OUT_W, 4, ROCKE_TEMPORAL_DEFAULT);
        o_nw.push_back(load_f32_vec_20);
    }
    return std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                      std::optional<std::vector<std::vector<rocke_value_t*>>>,
                      std::optional<std::vector<std::vector<rocke_value_t*>>>>{
        out_j,
        std::optional<std::vector<std::vector<rocke_value_t*>>>(o_og),
        std::optional<std::vector<std::vector<rocke_value_t*>>>(o_nw)};
}

/* py: _conv_taps (gdn_decode.py:1699) */
std::vector<std::vector<rocke_value_t*>>
    py__conv_taps(const py_Lane_t* ln, rocke_value_t* slot, rocke_value_t* ch, int64_t n)
{
    rocke_ir_builder_t* b = ln->b;
    std::vector<rocke_value_t*> taps;
    for(int64_t j : py::range(CONV_TAPS))
    {
        rocke_value_t* cst_chan_1 = py__Lane_cst_chan(ln, ch);
        rocke_value_t* const_i32_2 = rocke_b_const_i32(b, (n * j));
        rocke_value_t* add_3 = rocke_b_add(b, cst_chan_1, const_i32_2);
        std::vector<rocke_value_t*> load_vec_4
            = py_adapt::load_vec_as_f32(b, slot, add_3, ln->spec.dtype, n, ROCKE_TEMPORAL_DEFAULT);
        taps.insert(taps.end(), load_vec_4.begin(), load_vec_4.end());
    }
    std::vector<std::vector<rocke_value_t*>> lst_5;
    for(int64_t i : py::range(n))
    {
        lst_5.push_back(py::slice(taps, (CONV_TAPS * i), (CONV_TAPS * (i + 1))));
    }
    return lst_5;
}

/* py: _conv_weights (gdn_decode.py:1715) */
std::vector<std::vector<rocke_value_t*>>
    py__conv_weights(const py_Lane_t* ln, rocke_value_t* ch, int64_t n)
{
    rocke_ir_builder_t* b = ln->b;
    std::vector<rocke_value_t*> ws;
    for(int64_t j : py::range(ROCKE_GFX950_GDN_DECODE_CONV_WIDTH))
    {
        rocke_value_t* const_i32_1 = rocke_b_const_i32(b, ROCKE_GFX950_GDN_DECODE_CONV_WIDTH);
        rocke_value_t* mul_2 = rocke_b_mul(b, ch, const_i32_1);
        rocke_value_t* const_i32_3 = rocke_b_const_i32(b, (n * j));
        rocke_value_t* add_4 = rocke_b_add(b, mul_2, const_i32_3);
        std::vector<rocke_value_t*> load_f32_vec_5
            = py__load_f32_vec(b, ln->a.CW, add_4, n, VEC_ALIGN, ROCKE_TEMPORAL_DEFAULT);
        ws.insert(ws.end(), load_f32_vec_5.begin(), load_f32_vec_5.end());
    }
    std::vector<std::vector<rocke_value_t*>> lst_6;
    for(int64_t i : py::range(n))
    {
        lst_6.push_back(py::slice(ws,
                                  (ROCKE_GFX950_GDN_DECODE_CONV_WIDTH * i),
                                  (ROCKE_GFX950_GDN_DECODE_CONV_WIDTH * (i + 1))));
    }
    return lst_6;
}

/* py: _chan_taps (gdn_decode.py:1905) */
std::vector<rocke_value_t*>
    py__chan_taps(const py_Lane_t* ln, rocke_value_t* cst_r, rocke_value_t* c, rocke_value_t* tap0)
{
    rocke_ir_builder_t* b = ln->b;
    std::vector<rocke_value_t*> lst_1;
    for(int64_t j : py::range(CONV_TAPS))
    {
        rocke_value_t* sel_3{};
        if(tap0 == nullptr)
        {
            rocke_value_t* cst_chan_4 = py__Lane_cst_chan(ln, c);
            sel_3 = cst_chan_4;
        }
        else
        {
            sel_3 = tap0;
        }
        rocke_value_t* const_i32_5 = rocke_b_const_i32(b, j);
        rocke_value_t* add_6 = rocke_b_add(b, sel_3, const_i32_5);
        rocke_value_t* load_scalar_as_f32_7
            = rocke_b_load_scalar_as_f32(b, cst_r, add_6, ln->spec.dtype);
        lst_1.push_back(load_scalar_as_f32_7);
    }
    return lst_1;
}

/* py: _chan_w (gdn_decode.py:1921) */
std::vector<rocke_value_t*> py__chan_w(const py_Lane_t* ln, rocke_value_t* c)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, ROCKE_GFX950_GDN_DECODE_CONV_WIDTH);
    rocke_value_t* mul_2 = rocke_b_mul(b, c, const_i32_1);
    return py__load_f32_vec(
        b, ln->a.CW, mul_2, ROCKE_GFX950_GDN_DECODE_CONV_WIDTH, VEC_ALIGN, ROCKE_TEMPORAL_DEFAULT);
}

/* py: _chan_x (gdn_decode.py:1901) */
rocke_value_t* py__chan_x(const py_Lane_t* ln, rocke_value_t* qkv_row, rocke_value_t* c)
{
    rocke_value_t* add_1 = rocke_b_add(ln->b, qkv_row, c);
    return rocke_b_load_scalar_as_f32(ln->b, ln->a.Vv, add_1, ln->spec.dtype);
}

/* py: _load_conv_once (gdn_decode.py:1801) */
std::tuple<rocke_value_t*, std::vector<py_rec_var__load_conv_once_item_t>> py__load_conv_once(
    const py_Lane_t* ln, rocke_value_t* qkv_row, rocke_value_t* cst_r, const py_GateIn_t* gate_in)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    py_Args_t a = ln->a;
    int64_t DK = t.DK;
    int64_t N_CONV = t.N_CONV;
    int64_t GW0 = t.GW0;
    int64_t K0 = t.K0;
    int64_t V0 = t.V0;
    rocke_value_t* cst_w = py__slot_ptr(b, a.CST, ln->write_pool, t.CST_SLOT);
    rocke_value_t* q_chan_2 = py__Lane_q_chan(ln, nullptr);
    rocke_value_t* q_chan_3 = py__Lane_q_chan(ln, nullptr);
    rocke_value_t* const_i32_4 = rocke_b_const_i32(b, ((t.HK * DK) - K0));
    rocke_value_t* k_chan_5 = py__Lane_k_chan(ln, q_chan_3, const_i32_4);
    rocke_value_t* v_span_chan_6
        = py__Lane_v_span_chan(ln, rocke_gfx950_gdn_decode_iv_int((t.V_CHAN0 - V0)));
    std::array<std::array<rocke_gfx950_gdn_decode_iv_t, 3>, 3> segs
        = std::array<std::array<rocke_gfx950_gdn_decode_iv_t, 3>, 3>{
            std::array<rocke_gfx950_gdn_decode_iv_t, 3>{rocke_gfx950_gdn_decode_iv_int(t.Q0),
                                                        rocke_gfx950_gdn_decode_iv_int(K0),
                                                        rocke_gfx950_gdn_decode_iv_val(q_chan_2)},
            std::array<rocke_gfx950_gdn_decode_iv_t, 3>{rocke_gfx950_gdn_decode_iv_int(K0),
                                                        rocke_gfx950_gdn_decode_iv_int(V0),
                                                        rocke_gfx950_gdn_decode_iv_val(k_chan_5)},
            std::array<rocke_gfx950_gdn_decode_iv_t, 3>{
                rocke_gfx950_gdn_decode_iv_int(V0),
                rocke_gfx950_gdn_decode_iv_int(N_CONV),
                rocke_gfx950_gdn_decode_iv_val(v_span_chan_6)}};
    std::vector<py_rec_var__load_conv_once_item_t> items;
    for(int64_t it : py::range(-(py::floordiv(-(t.N_ONCE), t.BS))))
    {
        int64_t lo = (it * t.BS);
        int64_t hi = ((it + 1) * t.BS);
        rocke_value_t* sel_9{};
        if(lo != 0)
        {
            rocke_value_t* const_i32_10 = rocke_b_const_i32(b, lo);
            rocke_value_t* add_11 = rocke_b_add(b, ln->tid, const_i32_10);
            sel_9 = add_11;
        }
        else
        {
            sel_9 = ln->tid;
        }
        rocke_value_t* f = sel_9;
        py_rec_var__load_conv_once_item_t rec_12{};
        rec_12.has_f = true;
        rec_12.f = f;
        rec_12.has_hi = true;
        rec_12.hi = hi;
        py_rec_var__load_conv_once_item_t item = rec_12;
        if(lo < N_CONV)
        {
            rocke_value_t* sel_15{};
            if(hi > N_CONV)
            {
                rocke_value_t* const_i32_16 = rocke_b_const_i32(b, (N_CONV - 1));
                rocke_value_t* smin_17 = rocke_b_smin(b, f, const_i32_16);
                sel_15 = smin_17;
            }
            else
            {
                sel_15 = f;
            }
            rocke_value_t* fc = sel_15;
            std::vector<std::array<rocke_gfx950_gdn_decode_iv_t, 3>> lst_18;
            for(const std::array<rocke_gfx950_gdn_decode_iv_t, 3>& s : segs)
            {
                if(!((py_adapt::iv_int_of(s[0]) < hi) && (py_adapt::iv_int_of(s[1]) > lo)))
                    continue;
                lst_18.push_back(s);
            }
            std::vector<std::array<rocke_gfx950_gdn_decode_iv_t, 3>> live = lst_18;
            rocke_gfx950_gdn_decode_iv_t ch_off = py::at(live, -1)[2];
            std::vector<std::array<rocke_gfx950_gdn_decode_iv_t, 3>> rev_19
                = py::reversed(py::slice(live, 0, -1));
            for(const std::array<rocke_gfx950_gdn_decode_iv_t, 3>& s : rev_19)
            {
                rocke_value_t* const_i32_20
                    = rocke_b_const_i32(b, (int64_t)py_adapt::iv_int_of(s[1]));
                rocke_value_t* cmp_lt_21 = rocke_b_cmp_lt(b, fc, const_i32_20);
                rocke_value_t* select_22 = rocke_b_select(
                    b, cmp_lt_21, py_adapt::iv_value(s[2]), py_adapt::iv_value(ch_off));
                ch_off = rocke_gfx950_gdn_decode_iv_val(select_22);
            }
            rocke_value_t* ch = rocke_b_add(b, fc, py_adapt::iv_value(ch_off));
            item.has_ch = true;
            item.ch = ch;
            rocke_value_t* chan_x_24 = py__chan_x(ln, qkv_row, ch);
            item.has_x = true;
            item.x = chan_x_24;
            rocke_value_t* cst_chan_25 = py__Lane_cst_chan(ln, ch);
            std::vector<rocke_value_t*> chan_taps_26 = py__chan_taps(ln, cst_r, ch, cst_chan_25);
            item.has_taps = true;
            item.taps = chan_taps_26;
            std::vector<rocke_value_t*> chan_w_27 = py__chan_w(ln, ch);
            item.has_w = true;
            item.w = chan_w_27;
        }
        if((t.N_DEC != 0) && (hi > N_CONV) && (lo < GW0))
        {
            rocke_value_t* const_i32_28 = rocke_b_const_i32(b, N_CONV);
            rocke_value_t* d = rocke_b_sub(b, f, const_i32_28);
            if(lo < N_CONV)
            {
                rocke_value_t* const_i32_30 = rocke_b_const_i32(b, 0);
                d = rocke_b_smax(b, d, const_i32_30);
            }
            if(hi > GW0)
            {
                rocke_value_t* const_i32_32 = rocke_b_const_i32(b, (t.N_DEC - 1));
                d = rocke_b_smin(b, d, const_i32_32);
            }
            rocke_value_t* add_34 = rocke_b_add(b, gate_in->g_row, d);
            rocke_value_t* load_scalar_as_f32_35
                = rocke_b_load_scalar_as_f32(b, a.Ag, add_34, spec.dtype);
            item.has_a = true;
            item.a = load_scalar_as_f32_35;
            rocke_value_t* add_36 = rocke_b_add(b, gate_in->dtb_row, d);
            rocke_value_t* global_load_f32_37 = rocke_b_global_load_f32(b, a.DTB, add_36, 4);
            item.has_dt = true;
            item.dt = global_load_f32_37;
        }
        if((t.N_GW != 0) && (hi > GW0))
        {
            rocke_value_t* const_i32_38 = rocke_b_const_i32(b, GW0);
            rocke_value_t* g = rocke_b_sub(b, f, const_i32_38);
            if(lo < GW0)
            {
                rocke_value_t* const_i32_40 = rocke_b_const_i32(b, 0);
                g = rocke_b_smax(b, g, const_i32_40);
            }
            if(hi > t.N_ONCE)
            {
                rocke_value_t* const_i32_42 = rocke_b_const_i32(b, (t.N_GW - 1));
                g = rocke_b_smin(b, g, const_i32_42);
            }
            rocke_value_t* og_head_row_44 = py__Lane_og_head_row(ln);
            rocke_value_t* add_45 = rocke_b_add(b, og_head_row_44, g);
            rocke_value_t* load_scalar_as_f32_46
                = rocke_b_load_scalar_as_f32(b, a.OG, add_45, spec.dtype);
            item.has_og = true;
            item.og = load_scalar_as_f32_46;
            rocke_value_t* global_load_f32_47 = rocke_b_global_load_f32(b, a.NWT, g, 4);
            item.has_nw = true;
            item.nw = global_load_f32_47;
        }
        items.push_back(item);
    }
    return std::tuple<rocke_value_t*, std::vector<py_rec_var__load_conv_once_item_t>>{cst_w, items};
}

/* py: _load_qk (gdn_decode.py:1750) */
std::tuple<std::vector<std::vector<rocke_value_t*>>,
           std::vector<std::vector<rocke_value_t*>>,
           std::optional<py_ConvQk_t>>
    py__load_qk(const py_Lane_t* ln, const py_GateIn_t* gate_in)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    py_Args_t a = ln->a;
    std::vector<std::vector<rocke_value_t*>> qn = std::vector<std::vector<rocke_value_t*>>{};
    std::vector<std::vector<rocke_value_t*>> kn = std::vector<std::vector<rocke_value_t*>>{};
    rocke_value_t* qk_base{};
    std::vector<rocke_value_t*> q_c{};
    std::vector<rocke_value_t*> k_c{};
    rocke_value_t* off{};
    if(!spec.fuse_conv)
    {
        qk_base = py__head_base(b, ln->b_i, ln->hk_i, t.HK, t.DK);
        for(const std::vector<rocke_value_t*>& runs : ln->k_offs)
        {
            q_c = std::vector<rocke_value_t*>{};
            k_c = std::vector<rocke_value_t*>{};
            for(rocke_value_t* koff : runs)
            {
                off = rocke_b_add(b, qk_base, koff);
                std::vector<rocke_value_t*> load_vec_3 = py_adapt::load_vec_as_f32(
                    b, a.Q, off, spec.dtype, t.K_RUN, ROCKE_TEMPORAL_DEFAULT);
                q_c.insert(q_c.end(), load_vec_3.begin(), load_vec_3.end());
                std::vector<rocke_value_t*> load_vec_4 = py_adapt::load_vec_as_f32(
                    b, a.K, off, spec.dtype, t.K_RUN, ROCKE_TEMPORAL_DEFAULT);
                k_c.insert(k_c.end(), load_vec_4.begin(), load_vec_4.end());
            }
            qn.push_back(q_c);
            kn.push_back(k_c);
        }
        return std::tuple<std::vector<std::vector<rocke_value_t*>>,
                          std::vector<std::vector<rocke_value_t*>>,
                          std::optional<py_ConvQk_t>>{qn, kn, std::optional<py_ConvQk_t>()};
    }
    rocke_value_t* qkv_row = rocke_b_mul(b, ln->b_i, a.qkv_stride);
    rocke_value_t* q_chan_6 = py__Lane_q_chan(ln, nullptr);
    qk_base = rocke_b_add(b, qkv_row, q_chan_6);
    rocke_value_t* k_shift = rocke_b_const_i32(b, (t.HK * t.DK));
    rocke_value_t* cst_r = py__slot_ptr(b, a.CST, ln->read_pool, t.CST_SLOT);
    if(spec.conv_once)
    {
        std::tuple<rocke_value_t*, std::vector<py_rec_var__load_conv_once_item_t>> load_conv_once_10
            = py__load_conv_once(ln, qkv_row, cst_r, gate_in);
        rocke_value_t* cst_w = std::get<0>(load_conv_once_10);
        std::vector<py_rec_var__load_conv_once_item_t> items = std::get<1>(load_conv_once_10);
        return std::tuple<std::vector<std::vector<rocke_value_t*>>,
                          std::vector<std::vector<rocke_value_t*>>,
                          std::optional<py_ConvQk_t>>{
            qn,
            kn,
            std::optional<py_ConvQk_t>(py_ConvQk_t{
                .qkv_row = qkv_row,
                .cst_r = cst_r,
                .cst_w = cst_w,
                .once_items
                = std::optional<std::vector<py_rec_var__load_conv_once_item_t>>(items)})};
    }
    std::vector<std::vector<std::vector<rocke_value_t*>>> q_taps
        = std::vector<std::vector<std::vector<rocke_value_t*>>>{};
    std::vector<std::vector<std::vector<rocke_value_t*>>> k_taps
        = std::vector<std::vector<std::vector<rocke_value_t*>>>{};
    std::vector<std::vector<std::vector<rocke_value_t*>>> q_w
        = std::vector<std::vector<std::vector<rocke_value_t*>>>{};
    std::vector<std::vector<std::vector<rocke_value_t*>>> k_w
        = std::vector<std::vector<std::vector<rocke_value_t*>>>{};
    std::vector<std::vector<rocke_value_t*>> lst_11;
    for(const std::vector<rocke_value_t*>& runs : ln->k_offs)
    {
        std::vector<rocke_value_t*> lst_12;
        for(rocke_value_t* const& koff : runs)
        {
            rocke_value_t* q_chan_13 = py__Lane_q_chan(ln, koff);
            lst_12.push_back(q_chan_13);
        }
        lst_11.push_back(lst_12);
    }
    std::vector<std::vector<rocke_value_t*>> qchs = lst_11;
    for(int64_t ki : py::range(t.WTK_ITERS))
    {
        q_c = std::vector<rocke_value_t*>{};
        k_c = std::vector<rocke_value_t*>{};
        std::vector<std::vector<rocke_value_t*>> qt = std::vector<std::vector<rocke_value_t*>>{};
        std::vector<std::vector<rocke_value_t*>> qw = std::vector<std::vector<rocke_value_t*>>{};
        std::vector<std::vector<rocke_value_t*>> kt = std::vector<std::vector<rocke_value_t*>>{};
        std::vector<std::vector<rocke_value_t*>> kw = std::vector<std::vector<rocke_value_t*>>{};
        for(int64_t p : py::range(t.K_PIECES))
        {
            off = rocke_b_add(b, qk_base, py::at(py::at(ln->k_offs, ki), p));
            std::vector<rocke_value_t*> load_vec_15 = py_adapt::load_vec_as_f32(
                b, a.Q, off, spec.dtype, t.K_RUN, ROCKE_TEMPORAL_DEFAULT);
            q_c.insert(q_c.end(), load_vec_15.begin(), load_vec_15.end());
            rocke_value_t* add_16 = rocke_b_add(b, off, k_shift);
            std::vector<rocke_value_t*> load_vec_17 = py_adapt::load_vec_as_f32(
                b, a.K, add_16, spec.dtype, t.K_RUN, ROCKE_TEMPORAL_DEFAULT);
            k_c.insert(k_c.end(), load_vec_17.begin(), load_vec_17.end());
            rocke_value_t* kch = py__Lane_k_chan(ln, py::at(py::at(qchs, ki), p), k_shift);
            std::vector<std::vector<rocke_value_t*>> conv_taps_19
                = py__conv_taps(ln, cst_r, py::at(py::at(qchs, ki), p), t.K_RUN);
            qt.insert(qt.end(), conv_taps_19.begin(), conv_taps_19.end());
            std::vector<std::vector<rocke_value_t*>> conv_weights_20
                = py__conv_weights(ln, py::at(py::at(qchs, ki), p), t.K_RUN);
            qw.insert(qw.end(), conv_weights_20.begin(), conv_weights_20.end());
            std::vector<std::vector<rocke_value_t*>> conv_taps_21
                = py__conv_taps(ln, cst_r, kch, t.K_RUN);
            kt.insert(kt.end(), conv_taps_21.begin(), conv_taps_21.end());
            std::vector<std::vector<rocke_value_t*>> conv_weights_22
                = py__conv_weights(ln, kch, t.K_RUN);
            kw.insert(kw.end(), conv_weights_22.begin(), conv_weights_22.end());
        }
        qn.push_back(q_c);
        kn.push_back(k_c);
        q_taps.push_back(qt);
        q_w.push_back(qw);
        k_taps.push_back(kt);
        k_w.push_back(kw);
    }
    return std::tuple<std::vector<std::vector<rocke_value_t*>>,
                      std::vector<std::vector<rocke_value_t*>>,
                      std::optional<py_ConvQk_t>>{
        qn,
        kn,
        std::optional<py_ConvQk_t>(py_ConvQk_t{
            .qkv_row = qkv_row,
            .cst_r = cst_r,
            .qchs = std::optional<std::vector<std::vector<rocke_value_t*>>>(qchs),
            .q_taps = std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>>(q_taps),
            .k_taps = std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>>(k_taps),
            .q_w = std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>>(q_w),
            .k_w = std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>>(k_w)})};
}

/* py: _state_chunk (gdn_decode.py:1867) */
std::vector<rocke_value_t*>
    py__state_chunk(const py_Lane_t* ln, rocke_value_t* state_r, int64_t vi, int64_t ki)
{
    std::vector<rocke_value_t*> vals;
    for(int64_t p : py::range(ln->t.K_PIECES))
    {
        std::pair<rocke_value_t*, rocke_value_t*> access = py__state_access(ln, state_r, vi, ki, p);
        std::vector<rocke_value_t*> load_state_f32_2 = py__load_state_f32(ln->b,
                                                                          access.first,
                                                                          access.second,
                                                                          ln->spec.state_dtype,
                                                                          ln->t.K_RUN,
                                                                          ln->spec.state_load_hint);
        vals.insert(vals.end(), load_state_f32_2.begin(), load_state_f32_2.end());
    }
    return vals;
}

/* py: _load_state (gdn_decode.py:1883) */
py_StateIn_t py__load_state(const py_Lane_t* ln)
{
    py_Tile_t t = ln->t;
    rocke_value_t* state_r = py__state_base(ln, ln->read_pool);
    if(t.LATE_ROW_INPUTS)
    {
        return py_StateIn_t{
            .state_r = state_r,
            .s_raw
            = std::optional<py::dict<std::array<int64_t, 2>, std::vector<rocke_value_t*>>>()};
    }
    py::dict<std::array<int64_t, 2>, std::vector<rocke_value_t*>> dct_2;
    for(int64_t vi : py::range(t.WTV_ITERS))
    {
        for(int64_t ki : py::range(t.WTK_ITERS))
        {
            std::vector<rocke_value_t*> state_chunk_3 = py__state_chunk(ln, state_r, vi, ki);
            dct_2.set(std::array<int64_t, 2>{vi, ki}, state_chunk_3);
        }
    }
    py::dict<std::array<int64_t, 2>, std::vector<rocke_value_t*>> s_raw = dct_2;
    return py_StateIn_t{
        .state_r = state_r,
        .s_raw
        = std::optional<py::dict<std::array<int64_t, 2>, std::vector<rocke_value_t*>>>(s_raw)};
}

/* py: _load_v (gdn_decode.py:1952) */
py_VRows_t py__load_v(const py_Lane_t* ln, const py_ConvQk_t* conv)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    std::vector<rocke_value_t*> lst_1;
    for(rocke_value_t* const& v_row : ln->v_rows)
    {
        rocke_value_t* head_base_2 = py__head_base(b, ln->b_i, ln->hv_i, t.HV, t.DV);
        rocke_value_t* add_3 = rocke_b_add(b, head_base_2, v_row);
        lst_1.push_back(add_3);
    }
    std::vector<rocke_value_t*> v_idx = lst_1;
    if(!spec.fuse_conv)
    {
        std::vector<rocke_value_t*> lst_4;
        for(rocke_value_t* const& i : v_idx)
        {
            rocke_value_t* load_scalar_as_f32_5
                = rocke_b_load_scalar_as_f32(b, ln->a.Vv, i, spec.dtype);
            lst_4.push_back(load_scalar_as_f32_5);
        }
        std::vector<rocke_value_t*> rv = lst_4;
        return py_VRows_t{.v_idx = v_idx, .rv = std::optional<std::vector<rocke_value_t*>>(rv)};
    }
    if(spec.conv_once)
    {
        return py_VRows_t{.v_idx = v_idx};
    }
    std::vector<rocke_value_t*> lst_6;
    for(rocke_value_t* const& v_row : ln->v_rows)
    {
        rocke_value_t* const_i32_7 = rocke_b_const_i32(b, t.V_CHAN0);
        rocke_value_t* v_span_chan_8
            = py__Lane_v_span_chan(ln, rocke_gfx950_gdn_decode_iv_val(v_row));
        rocke_value_t* add_9 = rocke_b_add(b, const_i32_7, v_span_chan_8);
        lst_6.push_back(add_9);
    }
    std::vector<rocke_value_t*> vch = lst_6;
    if(t.LATE_ROW_INPUTS)
    {
        return py_VRows_t{.v_idx = v_idx, .vch = std::optional<std::vector<rocke_value_t*>>(vch)};
    }
    std::vector<rocke_value_t*> lst_10;
    for(rocke_value_t* const& c : vch)
    {
        rocke_value_t* chan_x_11 = py__chan_x(ln, conv->qkv_row, c);
        lst_10.push_back(chan_x_11);
    }
    std::vector<std::vector<rocke_value_t*>> lst_12;
    for(rocke_value_t* const& c : vch)
    {
        std::vector<rocke_value_t*> chan_taps_13 = py__chan_taps(ln, conv->cst_r, c, nullptr);
        lst_12.push_back(chan_taps_13);
    }
    std::vector<std::vector<rocke_value_t*>> lst_14;
    for(rocke_value_t* const& c : vch)
    {
        std::vector<rocke_value_t*> chan_w_15 = py__chan_w(ln, c);
        lst_14.push_back(chan_w_15);
    }
    return py_VRows_t{.v_idx = v_idx,
                      .vch = std::optional<std::vector<rocke_value_t*>>(vch),
                      .v_raw = std::optional<std::vector<rocke_value_t*>>(lst_10),
                      .v_taps = std::optional<std::vector<std::vector<rocke_value_t*>>>(lst_12),
                      .v_w = std::optional<std::vector<std::vector<rocke_value_t*>>>(lst_14)};
}

/* py: _norm_inputs (gdn_decode.py:2015) */
std::array<std::vector<rocke_value_t*>, 2> py__norm_inputs(const py_Lane_t* ln)
{
    rocke_ir_builder_t* b = ln->b;
    py_Args_t a = ln->a;
    rocke_value_t* og_row = py__Lane_og_head_row(ln);
    std::vector<rocke_value_t*> lst_2;
    for(rocke_value_t* const& v_row : ln->v_rows)
    {
        rocke_value_t* add_3 = rocke_b_add(b, og_row, v_row);
        rocke_value_t* load_scalar_as_f32_4
            = rocke_b_load_scalar_as_f32(b, a.OG, add_3, ln->spec.dtype);
        lst_2.push_back(load_scalar_as_f32_4);
    }
    std::vector<rocke_value_t*> r_og = lst_2;
    std::vector<rocke_value_t*> lst_5;
    for(rocke_value_t* const& v_row : ln->v_rows)
    {
        rocke_value_t* global_load_f32_6 = rocke_b_global_load_f32(b, a.NWT, v_row, 4);
        lst_5.push_back(global_load_f32_6);
    }
    return std::array<std::vector<rocke_value_t*>, 2>{r_og, lst_5};
}

/* py: _norm_gate (gdn_decode.py:707) */
rocke_value_t* py__norm_gate(rocke_ir_builder_t* b,
                             rocke_value_t* o,
                             rocke_value_t* rstd,
                             const py::tuple<rocke_value_t*>& factors)
{
    rocke_value_t* y = rocke_b_fmul(b, o, rstd);
    for(rocke_value_t* f : factors)
    {
        y = rocke_b_fmul(b, y, f);
    }
    return y;
}

/* py: _store_out_lds (gdn_decode.py:2305) */
void py__store_out_lds(
    const py_Lane_t* ln,
    rocke_value_t* rstd,
    std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
               std::optional<std::vector<std::vector<rocke_value_t*>>>,
               std::optional<std::vector<std::vector<rocke_value_t*>>>> out_lds_in,
    const char* fence)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    py_Args_t a = ln->a;
    std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>> out_j = std::get<0>(out_lds_in);
    std::optional<std::vector<std::vector<rocke_value_t*>>> o_og = std::get<1>(out_lds_in);
    std::optional<std::vector<std::vector<rocke_value_t*>>> o_nw = std::get<2>(out_lds_in);
    if(t.NW == 1)
    {
        rocke_b_sync_lds_only_fence(b, fence);
    }
    std::function<rocke_value_t*(rocke_ir_builder_t*, rocke_value_t*)> gate_act
        = py__out_gate_act(&spec);
    rocke_value_t* out_row0 = py__head_base(b, ln->b_i, ln->hv_i, t.HV, t.DV);
    for(int64_t i_3 = 0; i_3 < py::len(out_j); ++i_3)
    {
        int64_t r = i_3;
        rocke_value_t* const j = std::get<0>(out_j[(size_t)i_3]);
        [[maybe_unused]] rocke_value_t* const _ = std::get<1>(out_j[(size_t)i_3]);
        const bool guard = std::get<2>(out_j[(size_t)i_3]);
        auto store_group = [&, r = r, j = j]() -> void {
            rocke_value_t* const_i32_4 = rocke_b_const_i32(b, t.OUT_W);
            rocke_value_t* row0 = rocke_b_mul(b, j, const_i32_4);
            std::vector<rocke_value_t*> o = py__lds_f32(b, a.lds_out, row0, t.OUT_W);
            std::vector<rocke_value_t*> ys{};
            if(spec.norm_gate_once)
            {
                rocke_value_t* const_i32_7 = rocke_b_const_i32(b, t.GW0);
                rocke_value_t* add_8 = rocke_b_add(b, row0, const_i32_7);
                std::vector<rocke_value_t*> gw = py__lds_f32(b, a.lds_once, add_8, t.OUT_W);
                std::vector<rocke_value_t*> lst_10;
                for(int64_t e : py::range(t.OUT_W))
                {
                    std::vector<rocke_value_t*> factors_11;
                    factors_11.push_back(py::at(gw, e));
                    rocke_value_t* norm_gate_12 = py__norm_gate(
                        b,
                        py::at(o, e),
                        rstd,
                        py::tuple<rocke_value_t*>(factors_11.begin(), factors_11.end()));
                    lst_10.push_back(norm_gate_12);
                }
                ys = lst_10;
            }
            else
            {
                ys = std::vector<rocke_value_t*>{};
                for(int64_t e : py::range(t.OUT_W))
                {
                    rocke_value_t* gate = gate_act(b, py::at(py::at(py::deref(o_og), r), e));
                    std::vector<rocke_value_t*> factors_14;
                    factors_14.push_back(py::at(py::at(py::deref(o_nw), r), e));
                    factors_14.push_back(gate);
                    rocke_value_t* norm_gate_15 = py__norm_gate(
                        b,
                        py::at(o, e),
                        rstd,
                        py::tuple<rocke_value_t*>(factors_14.begin(), factors_14.end()));
                    ys.push_back(norm_gate_15);
                }
            }
            rocke_value_t* add_16 = rocke_b_add(b, out_row0, row0);
            rocke_value_t* pack_17 = py_adapt::pack_f32_to(b, ys, spec.dtype);
            py_adapt::store_vec(b, a.OUT, add_16, pack_17, t.OUT_W, ROCKE_TEMPORAL_DEFAULT);
        };
        if(guard)
        {
            rocke_value_t* const_i32_18 = rocke_b_const_i32(b, t.N_OUT);
            rocke_value_t* cmp_lt_19 = rocke_b_cmp_lt(b, j, const_i32_18);
            rocke_if_t if_20 = rocke_b_scf_if(b, cmp_lt_19);
            rocke_b_region_enter(b, if_20.then_region);
            {
                store_group();
            }
            rocke_b_region_leave(b);
        }
        else
        {
            store_group();
        }
    }
}

/* py: _out_norm (gdn_decode.py:2263) */
void py__out_norm(
    const py_Lane_t* ln,
    const std::vector<rocke_value_t*>& outs,
    const std::vector<rocke_value_t*>& v_idx,
    std::optional<std::array<std::vector<rocke_value_t*>, 2>> r_norm,
    std::optional<std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                             std::optional<std::vector<std::vector<rocke_value_t*>>>,
                             std::optional<std::vector<std::vector<rocke_value_t*>>>>> out_lds_in,
    const char* fence)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    py_Args_t a = ln->a;
    int64_t vi{};
    if(spec.out_lds)
    {
        rocke_value_t* is_k_lane0_1 = py__Lane_is_k_lane0(ln);
        rocke_if_t if_2 = rocke_b_scf_if(b, is_k_lane0_1);
        rocke_b_region_enter(b, if_2.then_region);
        {
            for(int64_t vi_3 : py::range(t.WTV_ITERS))
            {
                vi = vi_3;
                rocke_b_smem_store_vN_f32(
                    b,
                    a.lds_out,
                    std::vector<rocke_value_t*>{py::at(ln->v_rows, vi)}.data(),
                    (int)py::len(std::vector<rocke_value_t*>{py::at(ln->v_rows, vi)}),
                    py::at(outs, vi),
                    1);
            }
        }
        rocke_b_region_leave(b);
    }
    if(t.LANE_NORM && t.LATE_ROW_INPUTS)
    {
        std::array<std::vector<rocke_value_t*>, 2> norm_inputs_4 = py__norm_inputs(ln);
        r_norm = std::optional<std::array<std::vector<rocke_value_t*>, 2>>(norm_inputs_4);
    }
    std::vector<rocke_value_t*> lst_5;
    for(rocke_value_t* const& o : outs)
    {
        rocke_value_t* fmul_6 = rocke_b_fmul(b, o, o);
        lst_5.push_back(fmul_6);
    }
    rocke_value_t* ss = rocke_tree_reduce(
        b,
        [](rocke_ir_builder_t* b_, rocke_value_t* x_, rocke_value_t* y_, void*) -> rocke_value_t* {
            return rocke_b_fadd(b_, x_, y_);
        },
        nullptr,
        lst_5.data(),
        (int)py::len(lst_5));
    rocke_value_t* is_k_lane0_8 = py__Lane_is_k_lane0(ln);
    rocke_value_t* const_f32_9 = rocke_b_const_f32(b, 0.0);
    rocke_value_t* contrib = rocke_b_select(b, is_k_lane0_8, ss, const_f32_9);
    rocke_value_t* total = rocke_block_lds_reduce_with_wave_prologue(
        b, contrib, a.lds_rn, ln->tid, (int)t.BS, ROCKE_REDUCE_SUM, (int)t.WAVE);
    rocke_value_t* const_f32_12 = rocke_b_const_f32(b, py::truediv(1.0, (double)t.DV));
    rocke_value_t* fmul_13 = rocke_b_fmul(b, total, const_f32_12);
    rocke_value_t* fadd_14 = rocke_b_fadd(b, fmul_13, a.norm_eps);
    rocke_value_t* rstd = rocke_b_rsqrt(b, fadd_14);
    if(spec.out_lds)
    {
        py__store_out_lds(ln, rstd, (*out_lds_in), fence);
        return;
    }
    std::function<rocke_value_t*(rocke_ir_builder_t*, rocke_value_t*)> gate_act
        = py__out_gate_act(&spec);
    for(int64_t vi_17 : py::range(t.WTV_ITERS))
    {
        vi = vi_17;
        rocke_value_t* y{};
        if(spec.norm_gate_once)
        {
            rocke_value_t* const_i32_18 = rocke_b_const_i32(b, t.GW0);
            rocke_value_t* gw_idx = rocke_b_add(b, py::at(ln->v_rows, vi), const_i32_18);
            std::vector<rocke_value_t*> lds_f32_20 = py__lds_f32(b, a.lds_once, gw_idx, 1);
            if(py::len(lds_f32_20) != 1)
                throw ckc::ValueError("wrong number of values to unpack");
            rocke_value_t* gw = lds_f32_20[0];
            std::vector<rocke_value_t*> factors_21;
            factors_21.push_back(gw);
            y = py__norm_gate(b,
                              py::at(outs, vi),
                              rstd,
                              py::tuple<rocke_value_t*>(factors_21.begin(), factors_21.end()));
        }
        else
        {
            const auto unpack_23 = py::deref(r_norm);
            std::vector<rocke_value_t*> r_og = unpack_23[0];
            std::vector<rocke_value_t*> r_nw = unpack_23[1];
            rocke_value_t* gate = gate_act(b, py::at(r_og, vi));
            std::vector<rocke_value_t*> factors_25;
            factors_25.push_back(py::at(r_nw, vi));
            factors_25.push_back(gate);
            y = py__norm_gate(b,
                              py::at(outs, vi),
                              rstd,
                              py::tuple<rocke_value_t*>(factors_25.begin(), factors_25.end()));
        }
        rocke_value_t* is_k_lane0_27 = py__Lane_is_k_lane0(ln);
        rocke_if_t if_28 = rocke_b_scf_if(b, is_k_lane0_27);
        rocke_b_region_enter(b, if_28.then_region);
        {
            rocke_b_store_scalar_from_f32(b, a.OUT, py::at(v_idx, vi), y, spec.dtype);
        }
        rocke_b_region_leave(b);
    }
}

/* py: _decay_row (gdn_decode.py:2175) */
std::vector<rocke_value_t*>
    py__decay_row(const py_Lane_t* ln,
                  const py_StateIn_t* st,
                  std::variant<rocke_value_t*, std::vector<rocke_value_t*>> decay,
                  int64_t vi)
{
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    std::vector<rocke_value_t*> row;
    for(int64_t ki : py::range(t.WTK_ITERS))
    {
        std::vector<rocke_value_t*> vec{};
        if(t.LATE_ROW_INPUTS)
        {
            vec = py__state_chunk(ln, st->state_r, vi, ki);
        }
        else
        {
            vec = py::deref(st->s_raw).at(std::array<int64_t, 2>{vi, ki});
        }
        std::variant<rocke_value_t*, std::vector<rocke_value_t*>> sel_3{};
        if(py::eq(spec.gate_kind, "gdn"))
        {
            sel_3 = decay;
        }
        else
        {
            std::vector<rocke_value_t*> chunk_4
                = py__Lane_chunk(ln, std::get<std::vector<rocke_value_t*>>(decay), ki);
            sel_3 = std::variant<rocke_value_t*, std::vector<rocke_value_t*>>(chunk_4);
        }
        std::vector<rocke_value_t*> forget_5 = py__forget(ln->b, &spec, vec, sel_3);
        row.insert(row.end(), forget_5.begin(), forget_5.end());
    }
    return row;
}

/* py: _recurrence (gdn_decode.py:2193) */
std::tuple<std::vector<rocke_value_t*>, py_VRows_t>
    py__recurrence(const py_Lane_t* ln,
                   const py_StateIn_t* st,
                   std::variant<rocke_value_t*, std::vector<rocke_value_t*>> decay,
                   rocke_value_t* beta,
                   const std::vector<std::vector<rocke_value_t*>>& qn,
                   const std::vector<std::vector<rocke_value_t*>>& kn,
                   std::optional<std::vector<rocke_value_t*>> rv,
                   py_VRows_t v,
                   const py_ConvQk_t* conv)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    std::vector<rocke_value_t*> lst_1;
    for(const std::vector<rocke_value_t*>& c : qn)
    {
        for(rocke_value_t* const& x : c)
        {
            lst_1.push_back(x);
        }
    }
    std::vector<rocke_value_t*> lst_2;
    for(const std::vector<rocke_value_t*>& c : kn)
    {
        for(rocke_value_t* const& x : c)
        {
            lst_2.push_back(x);
        }
    }
    std::function<rocke_value_t*(std::vector<rocke_value_t*>)> reduce_3
        = std::function<rocke_value_t*(std::vector<rocke_value_t*>)>(
            [recv_ = ln](std::vector<rocke_value_t*> a0_) -> rocke_value_t* {
                return py__Lane_head_sum(recv_, a0_);
            });
    std::array<std::vector<rocke_value_t*>, 2> scale_qk_4
        = py__scale_qk(b,
                       lst_1,
                       lst_2,
                       spec.use_qk_l2norm,
                       py::truediv(1.0, std::sqrt(static_cast<double>(t.DK))),
                       reduce_3);
    std::vector<rocke_value_t*> qn_1 = scale_qk_4[0];
    std::vector<rocke_value_t*> kn_1 = scale_qk_4[1];
    std::function<rocke_value_t*(std::vector<rocke_value_t*>)> reduce_5
        = std::function<rocke_value_t*(std::vector<rocke_value_t*>)>(
            [recv_ = ln](std::vector<rocke_value_t*> a0_) -> rocke_value_t* {
                return py__Lane_head_sum(recv_, a0_);
            });
    rocke_value_t* dot_kq = py__dot(b, kn_1, qn_1, reduce_5);
    bool stream = py_GdnDecodeSpec_stream_rows_on(&spec);
    std::vector<std::vector<rocke_value_t*>> sel_10{};
    if(stream)
    {
        sel_10 = std::vector<std::vector<rocke_value_t*>>{};
    }
    else
    {
        std::vector<std::vector<rocke_value_t*>> lst_11;
        for(int64_t vi : py::range(t.WTV_ITERS))
        {
            std::vector<rocke_value_t*> decay_row_12 = py__decay_row(ln, st, decay, vi);
            lst_11.push_back(decay_row_12);
        }
        sel_10 = lst_11;
    }
    std::vector<std::vector<rocke_value_t*>> sv = sel_10;
    rocke_value_t* state_w = py__state_base(ln, ln->write_pool);
    std::vector<rocke_value_t*> outs;
    bool late = t.LATE_ROW_INPUTS && (!spec.conv_once);
    std::vector<rocke_value_t*> v_raw{};
    std::vector<std::vector<rocke_value_t*>> v_taps{};
    if(late)
    {
        rv = std::optional<std::vector<rocke_value_t*>>(std::vector<rocke_value_t*>{});
        v_raw = std::vector<rocke_value_t*>{};
        v_taps = std::vector<std::vector<rocke_value_t*>>{};
    }
    for(int64_t vi : py::range(t.WTV_ITERS))
    {
        if(stream)
        {
            std::vector<rocke_value_t*> decay_row_14 = py__decay_row(ln, st, decay, vi);
            sv.push_back(decay_row_14);
        }
        std::function<rocke_value_t*(std::vector<rocke_value_t*>)> reduce_15
            = std::function<rocke_value_t*(std::vector<rocke_value_t*>)>(
                [recv_ = ln](std::vector<rocke_value_t*> a0_) -> rocke_value_t* {
                    return py__Lane_head_sum(recv_, a0_);
                });
        rocke_value_t* phk = py__dot(b, py::at(sv, vi), kn_1, reduce_15);
        std::function<rocke_value_t*(std::vector<rocke_value_t*>)> reduce_17
            = std::function<rocke_value_t*(std::vector<rocke_value_t*>)>(
                [recv_ = ln](std::vector<rocke_value_t*> a0_) -> rocke_value_t* {
                    return py__Lane_head_sum(recv_, a0_);
                });
        rocke_value_t* phq = py__dot(b, py::at(sv, vi), qn_1, reduce_17);
        if(late)
        {
            rocke_value_t* chan_x_19 = py__chan_x(ln, conv->qkv_row, py::at(py::deref(v.vch), vi));
            v_raw.push_back(chan_x_19);
            std::vector<rocke_value_t*> chan_taps_20
                = py__chan_taps(ln, conv->cst_r, py::at(py::deref(v.vch), vi), nullptr);
            v_taps.push_back(chan_taps_20);
            std::vector<rocke_value_t*> chan_w_21 = py__chan_w(ln, py::at(py::deref(v.vch), vi));
            rocke_value_t* conv_silu_22
                = py__conv_silu(b, py::at(v_taps, vi), chan_w_21, py::at(v_raw, vi));
            py::deref(rv).push_back(conv_silu_22);
        }
        rocke_value_t* fsub_23 = rocke_b_fsub(b, py::at(py::deref(rv), vi), phk);
        rocke_value_t* v_new = rocke_b_fmul(b, fsub_23, beta);
        rocke_value_t* fmul_25 = rocke_b_fmul(b, v_new, dot_kq);
        rocke_value_t* out_val = rocke_b_fadd(b, phq, fmul_25);
        if(spec.fuse_out_norm)
        {
            outs.push_back(out_val);
        }
        else
        {
            rocke_value_t* is_k_lane0_27 = py__Lane_is_k_lane0(ln);
            rocke_if_t if_28 = rocke_b_scf_if(b, is_k_lane0_27);
            rocke_b_region_enter(b, if_28.then_region);
            {
                rocke_b_store_scalar_from_f32(
                    b, ln->a.OUT, py::at(v.v_idx, vi), out_val, spec.dtype);
            }
            rocke_b_region_leave(b);
        }
        for(int64_t ki : py::range(t.WTK_ITERS))
        {
            std::vector<rocke_value_t*> chunk_29 = py__Lane_chunk(ln, kn_1, ki);
            std::vector<rocke_value_t*> chunk_30 = py__Lane_chunk(ln, py::at(sv, vi), ki);
            std::vector<rocke_value_t*> kc = chunk_29;
            std::vector<rocke_value_t*> sc = chunk_30;
            for(int64_t p : py::range(t.K_PIECES))
            {
                py::slice_obj run = py::slice_obj{(p * t.K_RUN), ((p + 1) * t.K_RUN)};
                std::vector<rocke_value_t*> lst_31;
                for(int64_t i_32 = 0;
                    i_32 < std::min<int64_t>({py::len(py::slice(kc, run.start, run.stop)),
                                              py::len(py::slice(sc, run.start, run.stop))});
                    ++i_32)
                {
                    rocke_value_t* k = py::slice(kc, run.start, run.stop)[(size_t)i_32];
                    rocke_value_t* s = py::slice(sc, run.start, run.stop)[(size_t)i_32];
                    rocke_value_t* fma_33 = rocke_b_fma(b, k, v_new, s);
                    lst_31.push_back(fma_33);
                }
                std::vector<rocke_value_t*> new_ = lst_31;
                rocke_value_t* vec = py__pack_state(b, new_, spec.state_dtype);
                std::pair<rocke_value_t*, rocke_value_t*> access
                    = py__state_access(ln, state_w, vi, ki, p);
                py__store_state(b,
                                access.first,
                                access.second,
                                vec,
                                spec.state_dtype,
                                t.K_RUN,
                                spec.state_store_hint);
            }
        }
    }
    if(late)
    {
        py_VRows_t repl_36 = v;
        repl_36.v_raw = std::optional<std::vector<rocke_value_t*>>(v_raw);
        repl_36.v_taps = std::optional<std::vector<std::vector<rocke_value_t*>>>(v_taps);
        v = repl_36;
    }
    return std::tuple<std::vector<rocke_value_t*>, py_VRows_t>{outs, v};
}

/* py: _shift_conv_taps (gdn_decode.py:2344) */
void py__shift_conv_taps(const py_Lane_t* ln,
                         const std::vector<std::vector<rocke_value_t*>>& q_raw,
                         const std::vector<std::vector<rocke_value_t*>>& k_raw,
                         const py_ConvQk_t* conv,
                         const py_VRows_t* v,
                         const char* fence)
{
    rocke_ir_builder_t* b = ln->b;
    rocke_gfx950_gdn_decode_spec_t spec = ln->spec;
    py_Tile_t t = ln->t;
    if((t.NW > 1) && (!spec.fuse_out_norm))
    {
        rocke_b_sync_fence(b, fence);
    }
    rocke_value_t* cst_w = py__slot_ptr(b, ln->a.CST, ln->write_pool, t.CST_SLOT);
    int64_t R = t.K_RUN;
    rocke_value_t* const_i32_2 = rocke_b_const_i32(b, 0);
    rocke_value_t* cmp_eq_3 = rocke_b_cmp_eq(b, ln->gv_start, const_i32_2);
    rocke_if_t if_4 = rocke_b_scf_if(b, cmp_eq_3);
    rocke_b_region_enter(b, if_4.then_region);
    {
        for(int64_t ki : py::range(t.WTK_ITERS))
        {
            for(int64_t p : py::range(t.K_PIECES))
            {
                rocke_value_t* qch = py::at(py::at(py::deref(conv->qchs), ki), p);
                rocke_value_t* kch = py__Lane_k_chan(ln, qch, nullptr);
                {
                    rocke_value_t* ch = qch;
                    std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>> taps
                        = conv->q_taps;
                    std::vector<std::vector<rocke_value_t*>> raw = q_raw;
                    std::vector<rocke_value_t*> shifted;
                    for(int64_t i : py::range((p * R), ((p + 1) * R)))
                    {
                        std::vector<rocke_value_t*> lst_6;
                        const auto& seq_7
                            = py::slice(py::at(py::at(py::deref(taps), ki), i),
                                        1,
                                        py::len(py::at(py::at(py::deref(taps), ki), i)));
                        std::vector<rocke_value_t*> list_8
                            = std::vector<rocke_value_t*>(seq_7.begin(), seq_7.end());
                        lst_6.insert(lst_6.end(), list_8.begin(), list_8.end());
                        lst_6.push_back(py::at(py::at(raw, ki), i));
                        shifted.insert(shifted.end(), lst_6.begin(), lst_6.end());
                    }
                    for(int64_t j : py::range(CONV_TAPS))
                    {
                        rocke_value_t* cst_chan_9 = py__Lane_cst_chan(ln, ch);
                        rocke_value_t* const_i32_10 = rocke_b_const_i32(b, (R * j));
                        rocke_value_t* add_11 = rocke_b_add(b, cst_chan_9, const_i32_10);
                        rocke_value_t* pack_12 = py_adapt::pack_f32_to(
                            b, py::slice(shifted, (R * j), (R * (j + 1))), spec.dtype);
                        py_adapt::store_vec(b, cst_w, add_11, pack_12, R, ROCKE_TEMPORAL_DEFAULT);
                    }
                }
                {
                    rocke_value_t* ch = kch;
                    std::optional<std::vector<std::vector<std::vector<rocke_value_t*>>>> taps
                        = conv->k_taps;
                    std::vector<std::vector<rocke_value_t*>> raw = k_raw;
                    std::vector<rocke_value_t*> shifted;
                    for(int64_t i : py::range((p * R), ((p + 1) * R)))
                    {
                        std::vector<rocke_value_t*> lst_13;
                        const auto& seq_14
                            = py::slice(py::at(py::at(py::deref(taps), ki), i),
                                        1,
                                        py::len(py::at(py::at(py::deref(taps), ki), i)));
                        std::vector<rocke_value_t*> list_15
                            = std::vector<rocke_value_t*>(seq_14.begin(), seq_14.end());
                        lst_13.insert(lst_13.end(), list_15.begin(), list_15.end());
                        lst_13.push_back(py::at(py::at(raw, ki), i));
                        shifted.insert(shifted.end(), lst_13.begin(), lst_13.end());
                    }
                    for(int64_t j : py::range(CONV_TAPS))
                    {
                        rocke_value_t* cst_chan_16 = py__Lane_cst_chan(ln, ch);
                        rocke_value_t* const_i32_17 = rocke_b_const_i32(b, (R * j));
                        rocke_value_t* add_18 = rocke_b_add(b, cst_chan_16, const_i32_17);
                        rocke_value_t* pack_19 = py_adapt::pack_f32_to(
                            b, py::slice(shifted, (R * j), (R * (j + 1))), spec.dtype);
                        py_adapt::store_vec(b, cst_w, add_18, pack_19, R, ROCKE_TEMPORAL_DEFAULT);
                    }
                }
            }
        }
    }
    rocke_b_region_leave(b);
    rocke_value_t* is_k_lane0_20 = py__Lane_is_k_lane0(ln);
    rocke_if_t if_21 = rocke_b_scf_if(b, is_k_lane0_20);
    rocke_b_region_enter(b, if_21.then_region);
    {
        for(int64_t vi : py::range(t.WTV_ITERS))
        {
            py__store_shifted_taps(ln,
                                   cst_w,
                                   py::at(py::deref(v->vch), vi),
                                   py::at(py::deref(v->v_taps), vi),
                                   py::at(py::deref(v->v_raw), vi));
        }
    }
    rocke_b_region_leave(b);
}

/* py: _warp_tiled_args (gdn_decode.py:1495) */
py_Args_t py__warp_tiled_args(rocke_ir_builder_t* b,
                              const rocke_gfx950_gdn_decode_spec_t* spec,
                              const py_Tile_t* t)
{
    bool CONV = spec->fuse_conv;
    bool RN = spec->fuse_out_norm;
    const rocke_type_t* io_ty = rocke_io_ir_type(spec->dtype);
    py_rec_var__warp_tiled_args_fused_t rec_2{};
    py_rec_var__warp_tiled_args_fused_t fused = rec_2;
    rocke_value_t* Q{};
    rocke_value_t* K{};
    rocke_value_t* Vv{};
    if(CONV)
    {
        rocke_value_t* vec_param_3
            = py__vec_param(b, "mixed_qkv", io_ty, py::attrs{{{"readonly", (int64_t)(true)}}});
        Q = (vec_param_3);
        K = (vec_param_3);
        Vv = (vec_param_3);
    }
    else
    {
        Q = py__vec_param(b, "query", io_ty, py::attrs{{{"readonly", (int64_t)(true)}}});
        K = py__vec_param(b, "key", io_ty, py::attrs{{{"readonly", (int64_t)(true)}}});
        Vv = py__vec_param(b, "value", io_ty, py::attrs{{{"readonly", (int64_t)(true)}}});
    }
    std::array<rocke_value_t*, 6> gate_and_index_params_7
        = py__gate_and_index_params(b, spec, io_ty);
    rocke_value_t* Ag = gate_and_index_params_7[0];
    rocke_value_t* Bg = gate_and_index_params_7[1];
    rocke_value_t* DTB = gate_and_index_params_7[2];
    rocke_value_t* ALOG = gate_and_index_params_7[3];
    rocke_value_t* RIDX = gate_and_index_params_7[4];
    rocke_value_t* WIDX = gate_and_index_params_7[5];
    const rocke_type_t* state_ir_type_8 = py__state_ir_type(spec->state_dtype);
    rocke_value_t* STATE = py__vec_param(b, "state", state_ir_type_8, py::attrs{{}});
    rocke_value_t* OUT
        = py__vec_param(b, "out", io_ty, py::attrs{{{"writeonly", (int64_t)(true)}}});
    if(CONV)
    {
        rocke_value_t* vec_param_11 = py__vec_param(b, "conv_state", io_ty, py::attrs{{}});
        fused.has_CST = true;
        fused.CST = vec_param_11;
        rocke_value_t* vec_param_12 = py__vec_param(
            b, "conv_weight", rocke_f32(), py::attrs{{{"readonly", (int64_t)(true)}}});
        fused.has_CW = true;
        fused.CW = vec_param_12;
    }
    if(RN)
    {
        rocke_param_opts_t opts_13{};
        opts_13.noalias = true;
        opts_13.noalias_set = true;
        opts_13.readonly = true;
        opts_13.readonly_set = true;
        rocke_value_t* param_14
            = rocke_b_param(b, "out_gate", rocke_ptr_type(b, io_ty, "global"), &opts_13);
        fused.has_OG = true;
        fused.OG = param_14;
        rocke_param_opts_t opts_15{};
        opts_15.noalias = true;
        opts_15.noalias_set = true;
        opts_15.readonly = true;
        opts_15.readonly_set = true;
        rocke_value_t* param_16
            = rocke_b_param(b, "norm_weight", rocke_ptr_type(b, rocke_f32(), "global"), &opts_15);
        fused.has_NWT = true;
        fused.NWT = param_16;
    }
    rocke_param_opts_t opts_17 = {};
    rocke_value_t* batch_size = rocke_b_param(b, "batch_size", rocke_i32(), &opts_17);
    if(CONV)
    {
        rocke_param_opts_t opts_19 = {};
        rocke_value_t* param_20 = rocke_b_param(b, "qkv_stride", rocke_i32(), &opts_19);
        fused.has_qkv_stride = true;
        fused.qkv_stride = param_20;
    }
    if(RN)
    {
        rocke_param_opts_t opts_21 = {};
        rocke_value_t* param_22 = rocke_b_param(b, "og_stride", rocke_i32(), &opts_21);
        fused.has_og_stride = true;
        fused.og_stride = param_22;
        rocke_param_opts_t opts_23 = {};
        rocke_value_t* param_24 = rocke_b_param(b, "norm_eps", rocke_f32(), &opts_23);
        fused.has_norm_eps = true;
        fused.norm_eps = param_24;
        if(t->NW > 1)
        {
            const auto& seq_26 = std::vector<int64_t>{t->NW};
            std::vector<int> ints_25(seq_26.begin(), seq_26.end());
            rocke_value_t* smem_alloc_f32_27 = rocke_b_smem_alloc_f32(
                b, ints_25.data(), (int)py::len(std::vector<int64_t>{t->NW}), "rn_partials");
            fused.has_lds_rn = true;
            fused.lds_rn = smem_alloc_f32_27;
        }
    }
    if(spec->conv_once)
    {
        const auto& seq_29 = std::vector<int64_t>{t->N_ONCE};
        std::vector<int> ints_28(seq_29.begin(), seq_29.end());
        rocke_value_t* smem_alloc_f32_30 = rocke_b_smem_alloc_f32(
            b, ints_28.data(), (int)py::len(std::vector<int64_t>{t->N_ONCE}), "conv_once");
        fused.has_lds_once = true;
        fused.lds_once = smem_alloc_f32_30;
    }
    if(spec->out_lds)
    {
        const auto& seq_32 = std::vector<int64_t>{t->DV};
        std::vector<int> ints_31(seq_32.begin(), seq_32.end());
        rocke_value_t* smem_alloc_f32_33 = rocke_b_smem_alloc_f32(
            b, ints_31.data(), (int)py::len(std::vector<int64_t>{t->DV}), "out_rows");
        fused.has_lds_out = true;
        fused.lds_out = smem_alloc_f32_33;
    }
    py_Args_t args_34{.Q = Q,
                      .K = K,
                      .Vv = Vv,
                      .Ag = Ag,
                      .Bg = Bg,
                      .DTB = DTB,
                      .ALOG = ALOG,
                      .RIDX = RIDX,
                      .WIDX = WIDX,
                      .STATE = STATE,
                      .OUT = OUT,
                      .batch_size = batch_size};
    if(fused.has_CST)
    {
        args_34.CST = fused.CST;
    }
    if(fused.has_CW)
    {
        args_34.CW = fused.CW;
    }
    if(fused.has_OG)
    {
        args_34.OG = fused.OG;
    }
    if(fused.has_NWT)
    {
        args_34.NWT = fused.NWT;
    }
    if(fused.has_qkv_stride)
    {
        args_34.qkv_stride = fused.qkv_stride;
    }
    if(fused.has_og_stride)
    {
        args_34.og_stride = fused.og_stride;
    }
    if(fused.has_norm_eps)
    {
        args_34.norm_eps = fused.norm_eps;
    }
    if(fused.has_lds_rn)
    {
        args_34.lds_rn = fused.lds_rn;
    }
    if(fused.has_lds_once)
    {
        args_34.lds_once = fused.lds_once;
    }
    if(fused.has_lds_out)
    {
        args_34.lds_out = fused.lds_out;
    }
    return args_34;
}

/* py: _build_warp_tiled (gdn_decode.py:1607) */
rocke_kernel_def_t* py__build_warp_tiled(rocke_ir_builder_t* b,
                                         const rocke_gfx950_gdn_decode_spec_t* spec)
{
    py_Tile_t t = py__Tile_of(spec);
    bool CONV = spec->fuse_conv;
    bool RN = spec->fuse_out_norm;
    bool ONCE = spec->conv_once;
    std::string kernel_name_2 = py_GdnDecodeSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_2).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", t.BS);
    if(spec->waves_per_eu != 0)
    {
        const auto& seq_4 = std::array<int64_t, 2>{spec->waves_per_eu, MAX_WAVES_PER_EU};
        std::vector<int64_t> ints_3(seq_4.begin(), seq_4.end());
        rocke_attr_set_int_list(b,
                                &rocke_ir_builder_kernel(b)->attrs,
                                "waves_per_eu",
                                ints_3.data(),
                                (int)ints_3.size());
    }
    py_Args_t a = py__warp_tiled_args(b, spec, &t);
    py__active_lane(b, spec, &t, &a, [&](const py_Lane_t& ln) {
        {
            py_GateIn_t gate_in = py__load_gate_inputs(&ln);
            std::tuple<std::vector<std::vector<rocke_value_t*>>,
                       std::vector<std::vector<rocke_value_t*>>,
                       std::optional<py_ConvQk_t>>
                load_qk_7 = py__load_qk(&ln, &gate_in);
            std::vector<std::vector<rocke_value_t*>> q_raw = std::get<0>(load_qk_7);
            std::vector<std::vector<rocke_value_t*>> k_raw = std::get<1>(load_qk_7);
            std::optional<py_ConvQk_t> conv = std::get<2>(load_qk_7);
            py_StateIn_t st = py__load_state(&ln);
            py_VRows_t v = py__load_v(&ln, (conv.has_value() ? &(*conv) : nullptr));
            std::optional<std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                                     std::optional<std::vector<std::vector<rocke_value_t*>>>,
                                     std::optional<std::vector<std::vector<rocke_value_t*>>>>>
                sel_11{};
            if(spec->out_lds)
            {
                std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                           std::optional<std::vector<std::vector<rocke_value_t*>>>,
                           std::optional<std::vector<std::vector<rocke_value_t*>>>>
                    load_out_lds_inputs_12 = py__load_out_lds_inputs(&ln);
                sel_11 = std::optional<
                    std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                               std::optional<std::vector<std::vector<rocke_value_t*>>>,
                               std::optional<std::vector<std::vector<rocke_value_t*>>>>>(
                    load_out_lds_inputs_12);
            }
            else
            {
                sel_11 = std::optional<
                    std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                               std::optional<std::vector<std::vector<rocke_value_t*>>>,
                               std::optional<std::vector<std::vector<rocke_value_t*>>>>>();
            }
            std::optional<std::tuple<std::vector<std::tuple<rocke_value_t*, rocke_value_t*, bool>>,
                                     std::optional<std::vector<std::vector<rocke_value_t*>>>,
                                     std::optional<std::vector<std::vector<rocke_value_t*>>>>>
                out_lds_in = sel_11;
            std::optional<std::array<std::vector<rocke_value_t*>, 2>> sel_14{};
            if(t.LANE_NORM && (!t.LATE_ROW_INPUTS))
            {
                std::array<std::vector<rocke_value_t*>, 2> norm_inputs_15 = py__norm_inputs(&ln);
                sel_14 = std::optional<std::array<std::vector<rocke_value_t*>, 2>>(norm_inputs_15);
            }
            else
            {
                sel_14 = std::optional<std::array<std::vector<rocke_value_t*>, 2>>();
            }
            std::optional<std::array<std::vector<rocke_value_t*>, 2>> r_norm = sel_14;
            std::tuple<std::variant<rocke_value_t*, std::vector<rocke_value_t*>>,
                       rocke_value_t*,
                       rocke_value_t*>
                gate_math_16 = py__gate_math(&ln, &gate_in);
            std::variant<rocke_value_t*, std::vector<rocke_value_t*>> decay
                = std::get<0>(gate_math_16);
            rocke_value_t* beta = std::get<1>(gate_math_16);
            rocke_value_t* exp_alog = std::get<2>(gate_math_16);
            std::vector<std::vector<rocke_value_t*>> qn{};
            std::vector<std::vector<rocke_value_t*>> kn{};
            std::optional<std::vector<rocke_value_t*>> rv{};
            if(ONCE)
            {
                std::tuple<std::vector<std::vector<rocke_value_t*>>,
                           std::vector<std::vector<rocke_value_t*>>,
                           std::vector<rocke_value_t*>,
                           std::variant<rocke_value_t*, std::vector<rocke_value_t*>>>
                    conv_once_17 = py__conv_once(
                        &ln, (conv.has_value() ? &(*conv) : nullptr), decay, exp_alog, fence);
                qn = std::get<0>(conv_once_17);
                kn = std::get<1>(conv_once_17);
                rv = std::optional<std::vector<rocke_value_t*>>(std::get<2>(conv_once_17));
                decay = std::get<3>(conv_once_17);
            }
            else if(CONV)
            {
                std::tuple<std::vector<std::vector<rocke_value_t*>>,
                           std::vector<std::vector<rocke_value_t*>>,
                           std::optional<std::vector<rocke_value_t*>>>
                    conv_qkv_18
                    = py__conv_qkv(&ln, q_raw, k_raw, (conv.has_value() ? &(*conv) : nullptr), &v);
                qn = std::get<0>(conv_qkv_18);
                kn = std::get<1>(conv_qkv_18);
                rv = std::get<2>(conv_qkv_18);
            }
            else
            {
                qn = q_raw;
                kn = k_raw;
                rv = v.rv;
            }
            std::tuple<std::vector<rocke_value_t*>, py_VRows_t> recurrence_19 = py__recurrence(
                &ln, &st, decay, beta, qn, kn, rv, v, (conv.has_value() ? &(*conv) : nullptr));
            std::vector<rocke_value_t*> outs = std::get<0>(recurrence_19);
            v = std::get<1>(recurrence_19);
            if(RN)
            {
                py__out_norm(&ln, outs, v.v_idx, r_norm, out_lds_in, fence);
            }
            if(CONV && (!ONCE))
            {
                py__shift_conv_taps(
                    &ln, q_raw, k_raw, (conv.has_value() ? &(*conv) : nullptr), &v, fence);
            }
        }
    });
    return rocke_ir_builder_kernel(b);
}

/* py: build_gdn_decode (gdn_decode.py:1133) */
rocke_kernel_def_t* py_build_gdn_decode(rocke_ir_builder_t* b,
                                        const rocke_gfx950_gdn_decode_spec_t* spec,
                                        const char* arch)
{
    std::tuple<bool, const char*> is_valid_spec_1 = py_is_valid_spec(spec, arch);
    bool ok = std::get<0>(is_valid_spec_1);
    const char* why = std::get<1>(is_valid_spec_1);
    if(!ok)
    {
        throw ckc::ValueError(std::string("invalid gdn_decode spec for ") + py::str(arch) + ": "
                              + py::str(why));
    }
    rocke_kernel_def_t* sel_4{};
    if(spec->simple)
    {
        rocke_kernel_def_t* build_simple_5 = py__build_simple(b, spec);
        sel_4 = build_simple_5;
    }
    else
    {
        rocke_kernel_def_t* build_warp_tiled_6 = py__build_warp_tiled(b, spec);
        sel_4 = build_warp_tiled_6;
    }
    return sel_4;
}

/* py: gdn_decode_grid (gdn_decode.py:2415) */
std::array<int64_t, 3> py_gdn_decode_grid(int batch, const rocke_gfx950_gdn_decode_spec_t* spec)
{
    if(spec == nullptr)
        throw ckc::ValueError("spec is null");
    int64_t bpv = ((spec->simple) ? 1 : (int64_t)spec->blocks_per_v_dim);
    int64_t total = checked_mul64(checked_mul64((int64_t)batch, (int64_t)spec->num_v_heads), bpv);
    return py_adapt::ceil_div_grid({std::array<int64_t, 2>{total, 1}});
}

} // namespace

int rocke_gfx950_gdn_decode_spec_block_size(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return checked_int32(py_GdnDecodeSpec_block_size(self));
    });
}

int rocke_gfx950_gdn_decode_spec_v_per_k_head(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return checked_int32(py_GdnDecodeSpec_v_per_k_head(self));
    });
}

int rocke_gfx950_gdn_decode_spec_conv_dim(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return checked_int32(py_GdnDecodeSpec_conv_dim(self));
    });
}

rocke_status_t rocke_gfx950_gdn_decode_spec_out_gate_activation(
    const rocke_gfx950_gdn_decode_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(out, out_cap, [&]() -> std::string {
        if(self == nullptr)
            throw ckc::ValueError("spec is null");
        return py_GdnDecodeSpec_out_gate_activation(self);
    });
}

int rocke_gfx950_gdn_decode_spec_rows_per_lane(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return checked_int32(py_GdnDecodeSpec_rows_per_lane(self));
    });
}

bool rocke_gfx950_gdn_decode_spec_dpp_reduce_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(self == nullptr)
            return false;
        return py_GdnDecodeSpec_dpp_reduce_on(self);
    });
}

bool rocke_gfx950_gdn_decode_spec_xcd_remap_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(self == nullptr)
            return false;
        return py_GdnDecodeSpec_xcd_remap_on(self);
    });
}

bool rocke_gfx950_gdn_decode_spec_stream_rows_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(self == nullptr)
            return false;
        return py_GdnDecodeSpec_stream_rows_on(self);
    });
}

bool rocke_gfx950_gdn_decode_spec_interleave_cols_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(self == nullptr)
            return false;
        return py_GdnDecodeSpec_interleave_cols_on(self);
    });
}

bool rocke_gfx950_gdn_decode_spec_state_saddr_on(const rocke_gfx950_gdn_decode_spec_t* self)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(self == nullptr)
            return false;
        return py_GdnDecodeSpec_state_saddr_on(self);
    });
}

rocke_status_t rocke_gfx950_gdn_decode_spec_kernel_name(const rocke_gfx950_gdn_decode_spec_t* self,
                                                        char* out,
                                                        size_t out_cap)
{
    return py_adapt::str_out(out, out_cap, [&]() -> std::string {
        if(self == nullptr)
            throw ckc::ValueError("spec is null");
        if(self->dtype == nullptr || self->state_dtype == nullptr || self->gate_kind == nullptr
           || self->state_load_hint == nullptr || self->state_store_hint == nullptr
           || self->row_loads == nullptr || self->name == nullptr)
            throw ckc::ValueError("spec has a null string field");
        return py_GdnDecodeSpec_kernel_name(self);
    });
}

const char* rocke_gfx950_gdn_decode_fuse_conv_heads_error(int num_k_heads, int num_v_heads)
{
    return py_adapt::no_throw<const char*>(nullptr, [&]() -> const char* {
        const auto res_ = py_fuse_conv_heads_error(num_k_heads, num_v_heads);
        return res_.has_value() ? py::keep(*res_) : nullptr;
    });
}

bool rocke_gfx950_gdn_decode_dpp_reduce_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_dpp_reduce_applies(spec);
    });
}

bool rocke_gfx950_gdn_decode_xcd_remap_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_xcd_remap_applies(spec);
    });
}

bool rocke_gfx950_gdn_decode_stream_rows_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_stream_rows_applies(spec);
    });
}

bool rocke_gfx950_gdn_decode_interleave_cols_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_interleave_cols_applies(spec);
    });
}

bool rocke_gfx950_gdn_decode_state_saddr_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_state_saddr_applies(spec);
    });
}

bool rocke_gfx950_gdn_decode_row_loads_applies(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_row_loads_applies(spec);
    });
}

bool rocke_gfx950_gdn_decode_auto_late_row_inputs(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_auto_late_row_inputs(spec);
    });
}

bool rocke_gfx950_gdn_decode_late_row_inputs(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_late_row_inputs(spec);
    });
}

bool rocke_gfx950_gdn_decode_row_loads_overrides(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr)
            return false;
        return py_row_loads_overrides(spec);
    });
}

int rocke_gfx950_gdn_decode_register_demand(const rocke_gfx950_gdn_decode_spec_t* spec)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(spec == nullptr)
            return -1;
        return checked_int32(py_register_demand(spec));
    });
}

int rocke_gfx950_gdn_decode_register_budget(const rocke_gfx950_gdn_decode_spec_t* spec,
                                            const char* arch,
                                            char* reason,
                                            size_t reason_cap)
{
    return py_adapt::with_reason<int>(reason, reason_cap, -1, [&]() -> int {
        if(spec == nullptr)
            throw ckc::ValueError("spec is null");
        return checked_int32(py_register_budget(spec, arch != nullptr ? arch : "gfx950"));
    });
}

const char* rocke_gfx950_gdn_decode_register_error(const rocke_gfx950_gdn_decode_spec_t* spec,
                                                   const char* arch)
{
    return py_adapt::no_throw<const char*>(nullptr, [&]() -> const char* {
        if(spec == nullptr)
            return nullptr;
        const auto res_ = py_register_error(spec, arch != nullptr ? arch : "gfx950");
        return res_.has_value() ? py::keep(*res_) : nullptr;
    });
}

bool rocke_gfx950_gdn_decode_is_valid_spec(const rocke_gfx950_gdn_decode_spec_t* spec,
                                           const char* arch,
                                           char* reason,
                                           size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        if(spec == nullptr)
            throw ckc::ValueError("spec is null");
        const auto res_ = py_is_valid_spec(spec, arch != nullptr ? arch : "gfx950");
        if(reason != nullptr && reason_cap > 0)
        {
            const std::string why_(std::get<1>(res_));
            strncpy(reason, why_.c_str(), reason_cap - 1);
            reason[reason_cap - 1] = '\0';
        }
        return std::get<0>(res_);
    });
}

rocke_kernel_def_t* rocke_build_gfx950_gdn_decode_new(rocke_ir_builder_t* b,
                                                      const rocke_gfx950_gdn_decode_spec_t* spec,
                                                      const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        if(spec == nullptr)
            throw ckc::ValueError("spec is null");
        return py_build_gdn_decode(b, spec, arch != nullptr ? arch : "gfx950");
    });
}

bool rocke_gfx950_gdn_decode_gdn_decode_grid(int batch,
                                             const rocke_gfx950_gdn_decode_spec_t* spec,
                                             int* out,
                                             char* reason,
                                             size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        if(spec == nullptr || out == nullptr)
            return false;
        const auto res_ = py_gdn_decode_grid(batch, spec);
        for(int i = 0; i < 3; ++i)
        {
            if(res_[(size_t)i] < INT_MIN || res_[(size_t)i] > INT_MAX)
                return false;
        }
        for(int i = 0; i < 3; ++i)
            out[i] = static_cast<int>(res_[(size_t)i]);
        return true;
    });
}

rocke_gfx950_gdn_decode_spec_t rocke_gfx950_gdn_decode_spec_default(void)
{
    rocke_gfx950_gdn_decode_spec_t s;
    memset(&s, 0, sizeof(s));
    s.num_k_heads = 16;
    s.num_v_heads = 32;
    s.head_k_dim = 128;
    s.head_v_dim = 128;
    s.dtype = "bf16";
    s.state_dtype = "bf16";
    s.use_qk_l2norm = true;
    s.gate_kind = "gdn";
    s.lower_bound = -5.0;
    s.fuse_gate = true;
    s.wave_size = 64;
    s.num_warps = 2;
    s.warp_threads_k = 16;
    s.blocks_per_v_dim = 8;
    s.simple = false;
    s.fuse_conv = false;
    s.fuse_out_norm = false;
    s.state_load_hint = "default";
    s.state_store_hint = "default";
    s.dpp_reduce = false;
    s.xcd_remap = false;
    s.stream_rows = false;
    s.interleave_cols = false;
    s.conv_once = false;
    s.norm_gate_once = false;
    s.out_lds = false;
    s.waves_per_eu = 0;
    s.row_loads = "auto";
    s.state_saddr = false;
    s.name = "rocke_gdn_decode";
    return s;
}
