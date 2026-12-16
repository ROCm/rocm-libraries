// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// first draft from library/kernels/gfx950/kda_chunkwise.py:7e67356b9035; hand-maintained from here.

#include "rocke/instance_gfx950_kda_chunkwise.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <climits>
#include <string>
#include <vector>

#include "../common/rocke_py.hpp"
#include "../common/rocke_py_adapters.hpp"
#include "rocke/error.hpp"
#include "rocke/helper_helper_rocke.helpers.spec.h"
#include "rocke/helper_rocke.helpers.activations.h"
#include "rocke/helper_rocke.helpers.atoms.h"
#include "rocke/helper_rocke.helpers.reduction.h"
#include "rocke/ir_internal.h"

const int ROCKE_GFX950_KDA_CHUNK_SIZES[ROCKE_GFX950_KDA_CHUNK_SIZES_N] = {16, 32};
const char* const ROCKE_GFX950_KDA_DTYPES[ROCKE_GFX950_KDA_DTYPES_N] = {"bf16"};

#ifndef ROCKE_GFX950_KDA_IV_DEFINED
#define ROCKE_GFX950_KDA_IV_DEFINED
typedef struct rocke_gfx950_kda_iv
{
    rocke_value_t* v;
    int64_t i;
} rocke_gfx950_kda_iv_t;
static inline rocke_gfx950_kda_iv_t rocke_gfx950_kda_iv_int(int64_t i)
{
    rocke_gfx950_kda_iv_t out = {NULL, i};
    return out;
}
static inline rocke_gfx950_kda_iv_t rocke_gfx950_kda_iv_val(rocke_value_t* v)
{
    rocke_gfx950_kda_iv_t out = {v, 0};
    return out;
}
#endif

static py_adapt::mfma_atom_fn_t SCAN_ATOMS_get(int64_t key, py_adapt::mfma_atom_fn_t dflt)
{
    if(key == 32)
        return +[]() -> const rocke_mfma_atom_t* { return rocke_mfma_atom("bf16", 32, 32, 16); };
    if(key == 16)
        return +[]() -> const rocke_mfma_atom_t* { return rocke_mfma_atom("bf16", 16, 16, 32); };
    return dflt;
}
static const py::tuple<int64_t> KDA_CHUNK_SIZES = {16, 32};
/* lds_capacity_bytes of the gfx950 row of the engine arch table
 * (platform/python/rocke/core/arch/data/arch_specs.json:128). */
static const int64_t LDS_LIMIT = 163840;
static const py::tuple<int64_t> RAW_VALUE_SPLITS = {1, 2, 4, 8};
static const rocke_type_t* DTYPE_IR_at(const char* key)
{
    if(py::eq(key, "bf16"))
        return rocke_bf16();
    throw ckc::KeyError(py::repr(key));
}

namespace
{
using py::checked_add64;
using py::checked_mul64;

inline int checked_narrow_lds_int(int64_t v)
{
    if(v < 0 || v > INT_MAX)
        throw ckc::ValueError("LDS byte count out of 32-bit int range");
    return static_cast<int>(v);
}

/* py: class _LdsTile */
struct py_LdsTile_t
{
    int64_t cols{};
    int64_t elem_bytes{};
    int64_t off{};
    rocke_value_t* pool{};
    int64_t rank{};
};

/* py: class _RawTokenAddr */
struct py_RawTokenAddr_t
{
    int64_t C{};
    int64_t DK{};
    rocke_value_t* H{};
    int64_t KVG{};
    rocke_value_t* T{};
    rocke_value_t* a_log{};
    rocke_ir_builder_t* b{};
    rocke_value_t* dt_bias{};
    rocke_value_t* nc{};
    rocke_value_t* stride_batch_beta{};
    rocke_value_t* stride_batch_qk{};
    rocke_value_t* stride_token_beta{};
    rocke_value_t* stride_token_qk{};
};

/* py: class _ChunkCtx */
struct py_ChunkCtx_t
{
    int64_t BLOCK{};
    int64_t C{};
    int64_t CREF{};
    int64_t DK{};
    const rocke_type_t* ELEM{};
    int64_t GROUP{};
    int64_t HALF{};
    int64_t NG{};
    int64_t N_CD{};
    int64_t PC{};
    int64_t PCB{};
    int64_t PDK{};
    std::variant<py_LdsTile_t, rocke_value_t*> a_lds{};
    const rocke_mfma_atom_t* atom{};
    rocke_ir_builder_t* b{};
    std::variant<py_LdsTile_t, rocke_value_t*> beta_lds{};
    rocke_value_t* beta_ptr{};
    rocke_value_t* c_clamp{};
    rocke_value_t* c_clamp_hi{};
    rocke_value_t* c_log2e{};
    rocke_value_t* frag_k_off{};
    std::variant<py_LdsTile_t, rocke_value_t*> g_lds{};
    rocke_value_t* g_ptr{};
    std::variant<py_LdsTile_t, rocke_value_t*> gl_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> k_lds{};
    rocke_value_t* k_ptr{};
    std::optional<py_LdsTile_t> kt_lds{};
    rocke_value_t* lane{};
    rocke_value_t* lane_h{};
    rocke_value_t* lane_m{};
    std::variant<py_LdsTile_t, rocke_value_t*> m_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> q_lds{};
    rocke_value_t* q_ptr{};
    std::variant<py_LdsTile_t, rocke_value_t*> qk_lds{};
    std::optional<py_RawTokenAddr_t> raw{};
    rocke_value_t* scale{};
    rocke_gfx950_kda_chunk_prep_spec_t spec{};
    std::optional<py_LdsTile_t> stb_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> tb_lds{};
    rocke_value_t* tid{};
    std::optional<py_LdsTile_t> vn_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> x_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> xq_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> y_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> zs_lds{};
};

/* py: class _ChunkOffsets */
struct py_ChunkOffsets_t
{
    rocke_value_t* c{};
    rocke_value_t* cc{};
    rocke_value_t* cd{};
    rocke_value_t* dk{};
    rocke_value_t* tile{};
};

/* py: class _GlobalTileSink */
struct py_GlobalTileSink_t
{
    rocke_value_t* a_ptr{};
    rocke_value_t* aqk_ptr{};
    rocke_value_t* dec_ptr{};
    rocke_value_t* gk_ptr{};
    rocke_value_t* gq_ptr{};
    rocke_value_t* kt_ptr{};
};

/* py: class _InputPrefetch */
struct py_InputPrefetch_t
{
    py_ChunkOffsets_t ch{};
    py_ChunkCtx_t ctx{};
};

/* py: class _LdsTileSink */
struct py_LdsTileSink_t
{
    std::variant<py_LdsTile_t, rocke_value_t*> ab_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> aqb_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> gk_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> gq_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> kt_lds{};
};

/* py: class _ScanCtx */
struct py_ScanCtx_t
{
    int64_t BLOCK{};
    int64_t C{};
    int64_t CPL{};
    int64_t DK{};
    const rocke_type_t* ELEM{};
    int64_t EV{};
    int64_t EV_stride{};
    int64_t KS_C{};
    int64_t KS_DK{};
    int64_t NC_T{};
    int64_t NS{};
    int64_t N_CV{};
    std::variant<py_LdsTile_t, rocke_value_t*> ab_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> aqb_lds{};
    const rocke_mfma_atom_t* atom{};
    rocke_ir_builder_t* b{};
    bool dec_is_log{};
    std::variant<py_LdsTile_t, rocke_value_t*> dec_lds{};
    std::function<rocke_value_t*(rocke_value_t*)> ex2{};
    rocke_value_t* frag_k_off{};
    std::variant<py_LdsTile_t, rocke_value_t*> gk_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> gq_lds{};
    std::optional<py_RawTokenAddr_t> io{};
    std::variant<py_LdsTile_t, rocke_value_t*> kt_lds{};
    rocke_value_t* lane{};
    rocke_value_t* lane_m{};
    rocke_value_t* o_ptr{};
    std::variant<py_LdsTile_t, rocke_value_t*> stb_lds{};
    rocke_value_t* tid{};
    std::optional<std::variant<py_LdsTile_t, rocke_value_t*>> v_lds{};
    rocke_value_t* v_ptr{};
    rocke_gfx950_kda_iv_t v_row_base{};
    std::variant<py_LdsTile_t, rocke_value_t*> vn_lds{};
    rocke_value_t* wrow{};
};

void py__ChunkCtx__init_overlay_lds(py_ChunkCtx_t* self);
void py__st(rocke_ir_builder_t* b,
            std::variant<py_LdsTile_t, rocke_value_t*> smem,
            rocke_value_t* value,
            int64_t n,
            const py::tuple<rocke_value_t*>& idx);
void py__emit_stage_commit(
    const py_ChunkCtx_t* ctx,
    std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      int64_t,
                                      rocke_value_t*,
                                      const char*>>,
               rocke_value_t*,
               rocke_value_t*> issued);
std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                  rocke_value_t*,
                                  rocke_value_t*,
                                  rocke_value_t*,
                                  int64_t,
                                  rocke_value_t*,
                                  const char*>>,
           rocke_value_t*,
           rocke_value_t*>
    py__emit_stage_issue(const py_ChunkCtx_t* ctx, const py_ChunkOffsets_t* ch);
rocke_value_t* py__ld(rocke_ir_builder_t* b,
                      std::variant<py_LdsTile_t, rocke_value_t*> smem,
                      const rocke_type_t* dtype,
                      int64_t n,
                      const py::tuple<rocke_value_t*>& idx);
py::dict<std::string, int64_t>
    py__fused_lds_layout(int64_t head_k, int64_t head_v, const rocke_gfx950_kda_tile_spec_t* tile);
const rocke_mfma_atom_t* py__scan_atom(const rocke_gfx950_kda_tile_spec_t* tile,
                                       const rocke_mfma_atom_t* default_);

/* py: __init__ (kda_chunkwise.py:144) */
void py__LdsTile___init__(py_LdsTile_t* self,
                          rocke_value_t* pool,
                          int64_t off,
                          const rocke_type_t* elem,
                          const py::tuple<int64_t>& shape)
{
    self->pool = pool;
    self->off = off;
    self->elem_bytes = ((py::eq(elem->name, "f32")) ? 4 : 2);
    self->rank = py::len(shape);
    self->cols = ((!(shape).empty()) ? (int64_t)py::at(shape, -1) : 1);
}

/* py: index (kda_chunkwise.py:151) */
rocke_value_t* py__LdsTile_index(const py_LdsTile_t* self,
                                 rocke_ir_builder_t* b,
                                 const py::tuple<rocke_value_t*>& idx)
{
    rocke_value_t* col{};
    if(self->rank == 1)
    {
        if(py::len(idx) != 1)
            throw ckc::ValueError("wrong number of values to unpack");
        col = idx[0];
        rocke_value_t* const_i32_1 = rocke_b_const_i32(b, self->off);
        rocke_value_t* const_i32_2 = rocke_b_const_i32(b, self->elem_bytes);
        rocke_value_t* mul_3 = rocke_b_mul(b, col, const_i32_2);
        return rocke_b_add(b, const_i32_1, mul_3);
    }
    if(py::len(idx) != 2)
        throw ckc::ValueError("wrong number of values to unpack");
    rocke_value_t* row = idx[0];
    col = idx[1];
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, self->off);
    rocke_value_t* const_i32_6 = rocke_b_const_i32(b, (self->cols * self->elem_bytes));
    rocke_value_t* mul_7 = rocke_b_mul(b, row, const_i32_6);
    rocke_value_t* const_i32_8 = rocke_b_const_i32(b, self->elem_bytes);
    rocke_value_t* mul_9 = rocke_b_mul(b, col, const_i32_8);
    rocke_value_t* add_10 = rocke_b_add(b, mul_7, mul_9);
    return rocke_b_add(b, const_i32_5, add_10);
}

/* py: wave_size (kda_chunkwise.py:312) */
int64_t py_KdaTileSpec_wave_size([[maybe_unused]] const rocke_gfx950_kda_tile_spec_t* self)
{
    return 64;
}

/* py: num_waves (kda_chunkwise.py:316) */
int64_t py_KdaTileSpec_num_waves(const rocke_gfx950_kda_tile_spec_t* self)
{
    int64_t wave_size_1 = py_KdaTileSpec_wave_size(self);
    return py::floordiv(self->block_size, wave_size_1);
}

/* py: name_parts (kda_chunkwise.py:319) */
py::tuple<std::string> py_KdaTileSpec_name_parts(const rocke_gfx950_kda_tile_spec_t* self)
{
    std::string e_1 = std::string("c") + py::str(self->chunk);
    std::string e_2 = std::string("b") + py::str(self->block_size);
    std::string e_3 = std::string("sb") + py::str(self->solve_block);
    std::vector<std::string> parts = std::vector<std::string>{e_1, e_2, e_3};
    std::array<int64_t, 2> arr_4 = std::array<int64_t, 2>{8, 4};
    if((std::array<int, 2>{self->pad_dk, self->pad_c})
       != (std::array<int, 2>{(int)arr_4[0], (int)arr_4[1]}))
    {
        std::string e_5 = std::string("p") + py::str(self->pad_dk) + "x" + py::str(self->pad_c);
        const auto& seq_6 = std::array<std::string, 1>{e_5};
        parts.insert(parts.end(), seq_6.begin(), seq_6.end());
    }
    if(self->pad_cb != 8)
    {
        std::string e_7 = std::string("pcb") + py::str(self->pad_cb);
        const auto& seq_8 = std::array<std::string, 1>{e_7};
        parts.insert(parts.end(), seq_8.begin(), seq_8.end());
    }
    if(self->scan_atom_m != 0)
    {
        std::string e_9 = std::string("sa") + py::str(self->scan_atom_m);
        const auto& seq_10 = std::array<std::string, 1>{e_9};
        parts.insert(parts.end(), seq_10.begin(), seq_10.end());
    }
    if(self->tile_atom_m != 32)
    {
        std::string e_11 = std::string("ta") + py::str(self->tile_atom_m);
        const auto& seq_12 = std::array<std::string, 1>{e_11};
        parts.insert(parts.end(), seq_12.begin(), seq_12.end());
    }
    if(self->waves_per_eu != 0)
    {
        std::string e_13 = std::string("wpe") + py::str(self->waves_per_eu);
        const auto& seq_14 = std::array<std::string, 1>{e_13};
        parts.insert(parts.end(), seq_14.begin(), seq_14.end());
    }
    return py::tuple<std::string>(parts.begin(), parts.end());
}

/* py: atom (kda_chunkwise.py:365) */
const rocke_mfma_atom_t* py_KdaChunkPrepSpec_atom(const rocke_gfx950_kda_chunk_prep_spec_t* self)
{
    py_adapt::mfma_atom_fn_t make = SCAN_ATOMS_get(self->tile.tile_atom_m, nullptr);
    if(make == nullptr)
    {
        throw ckc::ValueError(std::string("no bf16 tile atom with M/N extent ")
                              + py::str(self->tile.tile_atom_m) + "; have [16, 32]");
    }
    return make();
}

/* py: k_steps (kda_chunkwise.py:376) */
int64_t py_KdaChunkPrepSpec_k_steps(const rocke_gfx950_kda_chunk_prep_spec_t* self)
{
    const rocke_mfma_atom_t* atom_1 = py_KdaChunkPrepSpec_atom(self);
    return py::floordiv(self->head_k, atom_1->k);
}

/* py: lds_bytes (kda_chunkwise.py:379) */
int64_t py_KdaChunkPrepSpec_lds_bytes(const rocke_gfx950_kda_chunk_prep_spec_t* self)
{
    const int64_t c = self->tile.chunk;
    const int64_t dk = self->head_k;
    rocke_gfx950_kda_tile_spec_t t = self->tile;
    const int64_t pdk = checked_add64(dk, t.pad_dk);
    const int64_t pc = checked_add64(c, t.pad_c);
    const int64_t pcb = checked_add64(c, t.pad_cb);
    int64_t total = checked_mul64(checked_mul64(4, c), dk);
    total = checked_add64(total, checked_mul64(checked_mul64(2, c), dk));
    total = checked_add64(total, checked_mul64(checked_mul64(2, c), dk));
    total = checked_add64(total, checked_mul64(checked_mul64(2, c), pdk));
    total = checked_add64(total, checked_mul64(checked_mul64(2, c), pdk));
    total = checked_add64(total, checked_mul64(checked_mul64(2, c), pdk));
    total = checked_add64(total, checked_mul64(checked_mul64(4, c), pc));
    total = checked_add64(total, checked_mul64(checked_mul64(4, c), pc));
    total = checked_add64(total, checked_mul64(checked_mul64(4, c), pc));
    total = checked_add64(total, checked_mul64(checked_mul64(2, c), pcb));
    total = checked_add64(total, checked_mul64(checked_mul64(2, c), pcb));
    total = checked_add64(total, checked_mul64(4, c));
    total = checked_add64(total, checked_mul64(4, dk));
    return total;
}

/* py: kernel_name (kda_chunkwise.py:398) */
std::string py_KdaChunkPrepSpec_kernel_name(const rocke_gfx950_kda_chunk_prep_spec_t* self)
{
    if(self == nullptr || self->dtype == nullptr || self->name == nullptr
       || self->gate_kind == nullptr)
        throw ckc::ValueError("kda_chunk_prep spec has NULL field");
    std::string e_1 = std::string("dk") + py::str(self->head_k);
    std::string e_2 = std::string("dv") + py::str(self->head_v);
    rocke_gfx950_kda_tile_spec_t arg_3 = self->tile;
    py::tuple<std::string> name_parts_4 = py_KdaTileSpec_name_parts(&arg_3);
    std::vector<std::string> seq_5;
    seq_5.push_back(std::string(self->name));
    seq_5.push_back(e_1);
    seq_5.push_back(e_2);
    seq_5.push_back(std::string(self->dtype));
    seq_5.insert(seq_5.end(), name_parts_4.begin(), name_parts_4.end());
    std::vector<std::string> parts = seq_5;
    if(self->raw_inputs)
    {
        parts.push_back(std::string("raw"));
        if(self->fuse_qk_l2norm)
        {
            parts.push_back(std::string("nl2"));
        }
        if(self->fuse_gate)
        {
            parts.push_back(std::string("fg"));
        }
        if(self->fuse_beta_sigmoid)
        {
            parts.push_back(std::string("fb"));
        }
        if(self->has_dt_bias)
        {
            parts.push_back(std::string("db"));
        }
        if(self->lower_bound != (-5.0))
        {
            std::string tok;
            if(std::isnan(self->lower_bound))
            {
                tok = "nan";
            }
            else
            {
                char buf[64];
                int n = snprintf(buf, sizeof(buf), "%.6g", self->lower_bound);
                if(n < 0 || n >= static_cast<int>(sizeof(buf)))
                    throw ckc::ValueError("lower_bound token: buffer overflow");
                if(strtod(buf, nullptr) != self->lower_bound)
                {
                    n = snprintf(buf, sizeof(buf), "%.17g", self->lower_bound);
                    if(n < 0 || n >= static_cast<int>(sizeof(buf)))
                        throw ckc::ValueError("lower_bound token: buffer overflow");
                }
                tok.assign(buf, static_cast<size_t>(n));
            }
            std::string e_6 = std::string("lb") + tok;
            parts.push_back(e_6);
        }
    }
    if(!py::eq(self->gate_kind, "kda"))
    {
        parts.push_back(std::string(self->gate_kind));
    }
    if(self->kv_group != 1)
    {
        std::string e_7 = std::string("g") + py::str(self->kv_group);
        parts.push_back(e_7);
    }
    std::vector<std::string> args_8;
    args_8.insert(args_8.end(), parts.begin(), parts.end());
    std::vector<std::string> parts_9 = py::slice(args_8, 1, py::len(args_8));
    std::vector<const char*> cstrs_10;
    for(const auto& s_ : parts_9)
        cstrs_10.push_back(s_.c_str());
    char buf_11[1024] = "";
    [[maybe_unused]] const rocke_status_t ok_12
        = rocke_kernel_name_join(py::keep(py::at(args_8, 0)),
                                 cstrs_10.data(),
                                 (int)py::len(parts_9),
                                 nullptr,
                                 nullptr,
                                 0,
                                 buf_11,
                                 sizeof(buf_11),
                                 nullptr);
    if(ok_12 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_11);
}

/* py: __init__ (kda_chunkwise.py:673) */
void py__RawTokenAddr___init__(py_RawTokenAddr_t* self,
                               rocke_ir_builder_t* b,
                               rocke_value_t* heads,
                               rocke_value_t* tseq,
                               rocke_value_t* nc,
                               int64_t chunk,
                               int64_t dk,
                               rocke_value_t* a_log,
                               rocke_value_t* dt_bias,
                               int64_t kv_group)
{
    self->b = b;
    self->H = heads;
    self->T = tseq;
    self->nc = nc;
    self->C = chunk;
    self->DK = dk;
    self->a_log = a_log;
    self->dt_bias = dt_bias;
    self->KVG = kv_group;
    rocke_value_t* sel_3{};
    if(kv_group == 1)
    {
        sel_3 = heads;
    }
    else
    {
        rocke_value_t* const_i32_4 = rocke_b_const_i32(b, kv_group);
        rocke_value_t* div_5 = rocke_b_div(b, heads, const_i32_4);
        sel_3 = div_5;
    }
    rocke_value_t* hk = sel_3;
    rocke_value_t* const_i32_6 = rocke_b_const_i32(b, dk);
    rocke_value_t* mul_7 = rocke_b_mul(b, hk, const_i32_6);
    self->stride_token_qk = mul_7;
    rocke_value_t* mul_8 = rocke_b_mul(b, tseq, self->stride_token_qk);
    self->stride_batch_qk = mul_8;
    self->stride_token_beta = heads;
    rocke_value_t* mul_9 = rocke_b_mul(b, tseq, heads);
    self->stride_batch_beta = mul_9;
}

/* py: _parts (kda_chunkwise.py:703) */
std::array<rocke_value_t*, 3>
    py__RawTokenAddr__parts(const py_RawTokenAddr_t* self, rocke_value_t* tile, rocke_value_t* row)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* bh = rocke_b_div(b, tile, self->nc);
    rocke_value_t* chunk_n = rocke_b_mod(b, tile, self->nc);
    rocke_value_t* batch = rocke_b_div(b, bh, self->H);
    rocke_value_t* head = rocke_b_mod(b, bh, self->H);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, self->C);
    rocke_value_t* mul_6 = rocke_b_mul(b, chunk_n, const_i32_5);
    rocke_value_t* token = rocke_b_add(b, mul_6, row);
    return std::array<rocke_value_t*, 3>{batch, head, token};
}

/* py: qk_off (kda_chunkwise.py:712) */
rocke_value_t* py__RawTokenAddr_qk_off(const py_RawTokenAddr_t* self,
                                       rocke_value_t* tile,
                                       rocke_value_t* row,
                                       rocke_value_t* col)
{
    rocke_ir_builder_t* b = self->b;
    std::array<rocke_value_t*, 3> parts_1 = py__RawTokenAddr__parts(self, tile, row);
    rocke_value_t* batch = parts_1[0];
    rocke_value_t* head = parts_1[1];
    rocke_value_t* token = parts_1[2];
    rocke_value_t* sel_4{};
    if(self->KVG == 1)
    {
        sel_4 = head;
    }
    else
    {
        rocke_value_t* const_i32_5 = rocke_b_const_i32(b, self->KVG);
        rocke_value_t* div_6 = rocke_b_div(b, head, const_i32_5);
        sel_4 = div_6;
    }
    rocke_value_t* khead = sel_4;
    rocke_value_t* mul_7 = rocke_b_mul(b, batch, self->stride_batch_qk);
    rocke_value_t* mul_8 = rocke_b_mul(b, token, self->stride_token_qk);
    rocke_value_t* add_9 = rocke_b_add(b, mul_7, mul_8);
    rocke_value_t* const_i32_10 = rocke_b_const_i32(b, self->DK);
    rocke_value_t* mul_11 = rocke_b_mul(b, khead, const_i32_10);
    rocke_value_t* add_12 = rocke_b_add(b, mul_11, col);
    return rocke_b_add(b, add_9, add_12);
}

/* py: beta_off (kda_chunkwise.py:724) */
rocke_value_t* py__RawTokenAddr_beta_off(const py_RawTokenAddr_t* self,
                                         rocke_value_t* tile,
                                         rocke_value_t* row)
{
    rocke_ir_builder_t* b = self->b;
    std::array<rocke_value_t*, 3> parts_1 = py__RawTokenAddr__parts(self, tile, row);
    rocke_value_t* batch = parts_1[0];
    rocke_value_t* head = parts_1[1];
    rocke_value_t* token = parts_1[2];
    rocke_value_t* mul_2 = rocke_b_mul(b, batch, self->stride_batch_beta);
    rocke_value_t* mul_3 = rocke_b_mul(b, token, self->stride_token_beta);
    rocke_value_t* add_4 = rocke_b_add(b, mul_2, mul_3);
    return rocke_b_add(b, add_4, head);
}

/* py: a_off (kda_chunkwise.py:735) */
rocke_value_t*
    py__RawTokenAddr_a_off(const py_RawTokenAddr_t* self, rocke_value_t* tile, rocke_value_t* row)
{
    return py__RawTokenAddr_beta_off(self, tile, row);
}

/* py: v_off (kda_chunkwise.py:739) */
rocke_value_t* py__RawTokenAddr_v_off(const py_RawTokenAddr_t* self,
                                      rocke_value_t* tile,
                                      rocke_value_t* chunk_row,
                                      rocke_value_t* ev,
                                      int64_t ev_dim)
{
    rocke_ir_builder_t* b = self->b;
    std::array<rocke_value_t*, 3> parts_1 = py__RawTokenAddr__parts(self, tile, chunk_row);
    rocke_value_t* batch = parts_1[0];
    rocke_value_t* head = parts_1[1];
    rocke_value_t* token = parts_1[2];
    rocke_value_t* const_i32_2 = rocke_b_const_i32(b, ev_dim);
    rocke_value_t* stride_token = rocke_b_mul(b, self->H, const_i32_2);
    rocke_value_t* stride_batch = rocke_b_mul(b, self->T, stride_token);
    rocke_value_t* mul_5 = rocke_b_mul(b, batch, stride_batch);
    rocke_value_t* mul_6 = rocke_b_mul(b, token, stride_token);
    rocke_value_t* add_7 = rocke_b_add(b, mul_5, mul_6);
    rocke_value_t* const_i32_8 = rocke_b_const_i32(b, ev_dim);
    rocke_value_t* mul_9 = rocke_b_mul(b, head, const_i32_8);
    rocke_value_t* add_10 = rocke_b_add(b, mul_9, ev);
    return rocke_b_add(b, add_7, add_10);
}

/* py: __init__ (kda_chunkwise.py:763) */
void py__ChunkCtx___init__(py_ChunkCtx_t* self,
                           rocke_ir_builder_t* b,
                           const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                           std::variant<std::array<rocke_value_t*, 5>,
                                        std::tuple<rocke_value_t*,
                                                   rocke_value_t*,
                                                   rocke_value_t*,
                                                   rocke_value_t*,
                                                   rocke_value_t*,
                                                   std::optional<py_RawTokenAddr_t>>> inputs,
                           bool overlay)
{
    rocke_gfx950_kda_tile_spec_t t = spec->tile;
    self->b = b;
    self->spec = *(spec);
    const auto unpack_1 = std::visit(
        [](const auto& t_) -> std::array<rocke_value_t*, 5> {
            return std::array<rocke_value_t*, 5>{std::get<0>(t_),
                                                 std::get<1>(t_),
                                                 std::get<2>(t_),
                                                 std::get<3>(t_),
                                                 std::get<4>(t_)};
        },
        inputs);
    self->q_ptr = unpack_1[0];
    self->k_ptr = unpack_1[1];
    self->g_ptr = unpack_1[2];
    self->beta_ptr = unpack_1[3];
    self->scale = unpack_1[4];
    self->raw
        = ((std::visit(
                [](const auto& t_) -> int64_t {
                    return static_cast<int64_t>(std::tuple_size_v<std::decay_t<decltype(t_)>>);
                },
                inputs)
            > 5)
               ? std::visit(
                     [](const auto& t_) -> std::optional<py_RawTokenAddr_t> {
                         if constexpr(std::tuple_size_v<std::decay_t<decltype(t_)>> > 5)
                         {
                             return std::optional<py_RawTokenAddr_t>(std::get<5>(t_));
                         }
                         else
                         {
                             throw ckc::ValueError("tuple index out of range");
                         }
                     },
                     inputs)
               : std::optional<py_RawTokenAddr_t>());
    int C{};
    self->C = (t.chunk);
    C = (t.chunk);
    int DK{};
    self->DK = (spec->head_k);
    DK = (spec->head_k);
    self->BLOCK = t.block_size;
    self->PDK = ((int64_t)DK + t.pad_dk);
    self->PC = ((int64_t)C + t.pad_c);
    self->PCB = ((int64_t)C + t.pad_cb);
    self->CREF = py::floordiv(C, 2);
    self->HALF = py::floordiv(C, 2);
    self->NG = py::floordiv(self->BLOCK, DK);
    self->GROUP = py::floordiv(C, self->NG);
    self->ELEM = DTYPE_IR_at(spec->dtype);
    const rocke_mfma_atom_t* atom_2 = py_KdaChunkPrepSpec_atom(spec);
    self->atom = atom_2;
    self->N_CD = ((int64_t)C * DK);
    const rocke_type_t* ELEM = self->ELEM;
    if(overlay)
    {
        py__ChunkCtx__init_overlay_lds(self);
    }
    else
    {
        rocke_value_t* smem_alloc_3 = rocke_b_smem_alloc(b,
                                                         rocke_f32(),
                                                         std::vector<int>{C, DK}.data(),
                                                         (int)py::len(std::vector<int>{C, DK}),
                                                         "g_cum");
        self->g_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_3);
        rocke_value_t* smem_alloc_4 = rocke_b_smem_alloc(
            b, ELEM, std::vector<int>{C, DK}.data(), (int)py::len(std::vector<int>{C, DK}), "k_s");
        self->k_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_4);
        rocke_value_t* smem_alloc_5 = rocke_b_smem_alloc(
            b, ELEM, std::vector<int>{C, DK}.data(), (int)py::len(std::vector<int>{C, DK}), "q_s");
        self->q_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_5);
        const auto& seq_7 = std::vector<int64_t>{C, self->PDK};
        std::vector<int> ints_6(seq_7.begin(), seq_7.end());
        rocke_value_t* smem_alloc_8 = rocke_b_smem_alloc(
            b, ELEM, ints_6.data(), (int)py::len(std::vector<int64_t>{C, self->PDK}), "x_s");
        self->x_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_8);
        const auto& seq_10 = std::vector<int64_t>{C, self->PDK};
        std::vector<int> ints_9(seq_10.begin(), seq_10.end());
        rocke_value_t* smem_alloc_11 = rocke_b_smem_alloc(
            b, ELEM, ints_9.data(), (int)py::len(std::vector<int64_t>{C, self->PDK}), "y_s");
        self->y_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_11);
        const auto& seq_13 = std::vector<int64_t>{C, self->PDK};
        std::vector<int> ints_12(seq_13.begin(), seq_13.end());
        rocke_value_t* smem_alloc_14 = rocke_b_smem_alloc(
            b, ELEM, ints_12.data(), (int)py::len(std::vector<int64_t>{C, self->PDK}), "xq_s");
        self->xq_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_14);
        const auto& seq_16 = std::vector<int64_t>{C, self->PC};
        std::vector<int> ints_15(seq_16.begin(), seq_16.end());
        rocke_value_t* smem_alloc_17
            = rocke_b_smem_alloc(b,
                                 rocke_f32(),
                                 ints_15.data(),
                                 (int)py::len(std::vector<int64_t>{C, self->PC}),
                                 "m_mat");
        self->m_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_17);
        const auto& seq_19 = std::vector<int64_t>{C, self->PC};
        std::vector<int> ints_18(seq_19.begin(), seq_19.end());
        rocke_value_t* smem_alloc_20
            = rocke_b_smem_alloc(b,
                                 rocke_f32(),
                                 ints_18.data(),
                                 (int)py::len(std::vector<int64_t>{C, self->PC}),
                                 "a_mat");
        self->a_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_20);
        const auto& seq_22 = std::vector<int64_t>{C, self->PC};
        std::vector<int> ints_21(seq_22.begin(), seq_22.end());
        rocke_value_t* smem_alloc_23
            = rocke_b_smem_alloc(b,
                                 rocke_f32(),
                                 ints_21.data(),
                                 (int)py::len(std::vector<int64_t>{C, self->PC}),
                                 "aqk_mat");
        self->qk_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_23);
        const auto& seq_25 = std::vector<int64_t>{C, self->PCB};
        std::vector<int> ints_24(seq_25.begin(), seq_25.end());
        rocke_value_t* smem_alloc_26 = rocke_b_smem_alloc(
            b, ELEM, ints_24.data(), (int)py::len(std::vector<int64_t>{C, self->PCB}), "tb_s");
        self->tb_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_26);
        const auto& seq_28 = std::vector<int64_t>{C, self->PCB};
        std::vector<int> ints_27(seq_28.begin(), seq_28.end());
        rocke_value_t* smem_alloc_29 = rocke_b_smem_alloc(
            b, ELEM, ints_27.data(), (int)py::len(std::vector<int64_t>{C, self->PCB}), "zs_s");
        self->zs_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_29);
        rocke_value_t* smem_alloc_30 = rocke_b_smem_alloc(b,
                                                          rocke_f32(),
                                                          std::vector<int>{C}.data(),
                                                          (int)py::len(std::vector<int>{C}),
                                                          "beta_s");
        self->beta_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_30);
        rocke_value_t* smem_alloc_31 = rocke_b_smem_alloc(b,
                                                          rocke_f32(),
                                                          std::vector<int>{DK}.data(),
                                                          (int)py::len(std::vector<int>{DK}),
                                                          "gl_s");
        self->gl_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_31);
        self->kt_lds = std::optional<py_LdsTile_t>();
        self->stb_lds = std::optional<py_LdsTile_t>();
        self->vn_lds = std::optional<py_LdsTile_t>();
    }
    rocke_value_t* thread_id_x_32 = rocke_b_thread_id_x(b);
    self->tid = thread_id_x_32;
    rocke_value_t* lane{};
    rocke_value_t* const_i32_33 = rocke_b_const_i32(b, 64);
    rocke_value_t* mod_34 = rocke_b_mod(b, self->tid, const_i32_33);
    self->lane = (mod_34);
    lane = (mod_34);
    rocke_value_t* const_i32_35 = rocke_b_const_i32(b, 32);
    rocke_value_t* mod_36 = rocke_b_mod(b, lane, const_i32_35);
    self->lane_m = mod_36;
    rocke_value_t* lane_h{};
    rocke_value_t* const_i32_37 = rocke_b_const_i32(b, 32);
    rocke_value_t* div_38 = rocke_b_div(b, lane, const_i32_37);
    self->lane_h = (div_38);
    lane_h = (div_38);
    rocke_value_t* const_i32_39 = rocke_b_const_i32(b, 8);
    rocke_value_t* mul_40 = rocke_b_mul(b, lane_h, const_i32_39);
    self->frag_k_off = mul_40;
    rocke_value_t* const_f32_41 = rocke_b_const_f32(b, -126.0);
    self->c_clamp = const_f32_41;
    rocke_value_t* const_f32_42 = rocke_b_const_f32(b, 1.4426950408889634 /* LOG2E */);
    self->c_log2e = const_f32_42;
    rocke_value_t* const_f32_43 = rocke_b_const_f32(b, ROCKE_GFX950_KDA_EXP2_CLAMP);
    self->c_clamp_hi = const_f32_43;
}

/* py: _init_overlay_lds (kda_chunkwise.py:818) */
void py__ChunkCtx__init_overlay_lds(py_ChunkCtx_t* self)
{
    rocke_ir_builder_t* b = self->b;
    rocke_gfx950_kda_chunk_prep_spec_t spec = self->spec;
    rocke_gfx950_kda_tile_spec_t t = self->spec.tile;
    int64_t C = self->C;
    int64_t DK = self->DK;
    int EV = spec.head_v;
    const rocke_type_t* ELEM = self->ELEM;
    py::dict<std::string, int64_t> lay = py__fused_lds_layout(DK, EV, &t);
    const auto& seq_3 = std::vector<int64_t>{lay.at(std::string("pool"))};
    std::vector<int> ints_2(seq_3.begin(), seq_3.end());
    rocke_value_t* pool
        = rocke_b_smem_alloc(b,
                             rocke_i8(),
                             ints_2.data(),
                             (int)py::len(std::vector<int64_t>{lay.at(std::string("pool"))}),
                             "lds_pool");
    auto view
        = [&](const char* key, const rocke_type_t* elem, py::tuple<int64_t> shape) -> py_LdsTile_t {
        py_LdsTile_t ldstile_5{};
        py__LdsTile___init__(&ldstile_5, pool, lay.at(std::string(key)), elem, shape);
        return ldstile_5;
    };
    py_LdsTile_t view_6 = view("g", rocke_f32(), py::tuple<int64_t>{C, DK});
    self->g_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_6);
    py_LdsTile_t view_7 = view("k", ELEM, py::tuple<int64_t>{C, DK});
    self->k_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_7);
    py_LdsTile_t view_8 = view("q", ELEM, py::tuple<int64_t>{C, DK});
    self->q_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_8);
    py_LdsTile_t view_9 = view("y", ELEM, py::tuple<int64_t>{C, self->PDK});
    self->y_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_9);
    py_LdsTile_t view_10 = view("m", rocke_f32(), py::tuple<int64_t>{C, self->PC});
    self->m_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_10);
    py_LdsTile_t view_11 = view("a", rocke_f32(), py::tuple<int64_t>{C, self->PC});
    self->a_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_11);
    py_LdsTile_t view_12 = view("qk", rocke_f32(), py::tuple<int64_t>{C, self->PC});
    self->qk_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_12);
    py_LdsTile_t view_13 = view("beta", rocke_f32(), py::tuple<int64_t>{C});
    self->beta_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_13);
    py_LdsTile_t view_14 = view("x", ELEM, py::tuple<int64_t>{C, self->PDK});
    self->x_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_14);
    py_LdsTile_t view_15 = view("xq", ELEM, py::tuple<int64_t>{C, self->PDK});
    self->xq_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_15);
    py_LdsTile_t view_16 = view("tb", ELEM, py::tuple<int64_t>{C, self->PCB});
    self->tb_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_16);
    py_LdsTile_t view_17 = view("zs", ELEM, py::tuple<int64_t>{C, self->PCB});
    self->zs_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_17);
    py_LdsTile_t view_18 = view("gl", rocke_f32(), py::tuple<int64_t>{DK});
    self->gl_lds = std::variant<py_LdsTile_t, rocke_value_t*>(view_18);
    py_LdsTile_t view_19 = view("stb", ELEM, py::tuple<int64_t>{EV, self->PDK});
    self->stb_lds = std::optional<py_LdsTile_t>(view_19);
    py_LdsTile_t view_20 = view("kt", ELEM, py::tuple<int64_t>{DK, self->PCB});
    self->kt_lds = std::optional<py_LdsTile_t>(view_20);
    py_LdsTile_t view_21 = view("vn", ELEM, py::tuple<int64_t>{EV, self->PCB});
    self->vn_lds = std::optional<py_LdsTile_t>(view_21);
}

/* py: ex2 (kda_chunkwise.py:846) */
rocke_value_t* py__ChunkCtx_ex2(const py_ChunkCtx_t* self, rocke_value_t* x)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* fmax_1 = rocke_b_fmax(b, x, self->c_clamp);
    rocke_value_t* fmin_2 = rocke_b_fmin(b, fmax_1, self->c_clamp_hi);
    return rocke_b_exp2(b, fmin_2);
}

/* py: lds_get (kda_chunkwise.py:856) */
rocke_value_t* py__ChunkCtx_lds_get(const py_ChunkCtx_t* self,
                                    std::variant<py_LdsTile_t, rocke_value_t*> smem,
                                    const std::vector<rocke_value_t*>& idx,
                                    const rocke_type_t* dtype)
{
    std::vector<rocke_value_t*> idx_1;
    idx_1.insert(idx_1.end(), idx.begin(), idx.end());
    rocke_value_t* ld_2
        = py__ld(self->b, smem, dtype, 1, py::tuple<rocke_value_t*>(idx_1.begin(), idx_1.end()));
    return rocke_b_vec_extract(self->b, ld_2, 0);
}

/* py: lds_get8_f32 (kda_chunkwise.py:860) */
std::vector<rocke_value_t*>
    py__ChunkCtx_lds_get8_f32(const py_ChunkCtx_t* self,
                              std::variant<py_LdsTile_t, rocke_value_t*> smem,
                              rocke_value_t* row,
                              rocke_value_t* col)
{
    rocke_ir_builder_t* b = self->b;
    std::vector<rocke_value_t*> out;
    for(int64_t h : py::range(2))
    {
        rocke_value_t* const_i32_2 = rocke_b_const_i32(b, (4 * h));
        rocke_value_t* add_3 = rocke_b_add(b, col, const_i32_2);
        std::vector<rocke_value_t*> idx_1;
        idx_1.push_back(row);
        idx_1.push_back(add_3);
        rocke_value_t* v = py__ld(
            b, smem, rocke_f32(), 4, py::tuple<rocke_value_t*>(idx_1.begin(), idx_1.end()));
        std::vector<rocke_value_t*> lst_5;
        for(int64_t j : py::range(4))
        {
            rocke_value_t* vec_extract_6 = rocke_b_vec_extract(b, v, (int)j);
            lst_5.push_back(vec_extract_6);
        }
        out.insert(out.end(), lst_5.begin(), lst_5.end());
    }
    return out;
}

/* py: lds_get8_elem (kda_chunkwise.py:869) */
std::vector<rocke_value_t*>
    py__ChunkCtx_lds_get8_elem(const py_ChunkCtx_t* self,
                               std::variant<py_LdsTile_t, rocke_value_t*> smem,
                               rocke_value_t* row,
                               rocke_value_t* col)
{
    rocke_ir_builder_t* b = self->b;
    std::vector<rocke_value_t*> idx_1;
    idx_1.push_back(row);
    idx_1.push_back(col);
    rocke_value_t* v
        = py__ld(b, smem, self->ELEM, 8, py::tuple<rocke_value_t*>(idx_1.begin(), idx_1.end()));
    std::vector<rocke_value_t*> lst_3;
    for(int64_t j : py::range(8))
    {
        rocke_value_t* vec_extract_4 = rocke_b_vec_extract(b, v, (int)j);
        rocke_value_t* cast_to_f32_5 = rocke_b_cast_to_f32(b, vec_extract_4);
        lst_3.push_back(cast_to_f32_5);
    }
    return lst_3;
}

/* py: lds_put8 (kda_chunkwise.py:875) */
void py__ChunkCtx_lds_put8(const py_ChunkCtx_t* self,
                           std::variant<py_LdsTile_t, rocke_value_t*> smem,
                           rocke_value_t* row,
                           rocke_value_t* col,
                           const std::vector<rocke_value_t*>& vals_f32)
{
    rocke_ir_builder_t* b = self->b;
    std::vector<rocke_value_t*> idx_1;
    idx_1.push_back(row);
    idx_1.push_back(col);
    std::vector<rocke_value_t*> lst_2;
    for(rocke_value_t* const& v : vals_f32)
    {
        rocke_value_t* cast_f32_to_3 = rocke_b_cast_f32_to(b, v, self->ELEM);
        lst_2.push_back(cast_f32_to_3);
    }
    rocke_value_t* vec_pack_4 = rocke_b_vec_pack(b, lst_2.data(), (int)py::len(lst_2), self->ELEM);
    py__st(b, smem, vec_pack_4, 8, py::tuple<rocke_value_t*>(idx_1.begin(), idx_1.end()));
}

/* py: __init__ (kda_chunkwise.py:893) */
void py__ChunkOffsets___init__(py_ChunkOffsets_t* self,
                               const py_ChunkCtx_t* ctx,
                               rocke_value_t* tile)
{
    rocke_ir_builder_t* b = ctx->b;
    int64_t C = ctx->C;
    int64_t DK = ctx->DK;
    self->tile = tile;
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, ctx->N_CD);
    rocke_value_t* mul_2 = rocke_b_mul(b, tile, const_i32_1);
    self->cd = mul_2;
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, (C * C));
    rocke_value_t* mul_4 = rocke_b_mul(b, tile, const_i32_3);
    self->cc = mul_4;
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, C);
    rocke_value_t* mul_6 = rocke_b_mul(b, tile, const_i32_5);
    self->c = mul_6;
    rocke_value_t* const_i32_7 = rocke_b_const_i32(b, DK);
    rocke_value_t* mul_8 = rocke_b_mul(b, tile, const_i32_7);
    self->dk = mul_8;
}

/* py: __init__ (kda_chunkwise.py:913) */
void py__GlobalTileSink___init__(py_GlobalTileSink_t* self,
                                 rocke_value_t* a_ptr,
                                 rocke_value_t* gk_ptr,
                                 rocke_value_t* gq_ptr,
                                 rocke_value_t* aqk_ptr,
                                 rocke_value_t* kt_ptr,
                                 rocke_value_t* dec_ptr)
{
    self->a_ptr = a_ptr;
    self->gk_ptr = gk_ptr;
    self->gq_ptr = gq_ptr;
    self->aqk_ptr = aqk_ptr;
    self->kt_ptr = kt_ptr;
    self->dec_ptr = dec_ptr;
}

/* py: dec (kda_chunkwise.py:921) */
void py__GlobalTileSink_dec(const py_GlobalTileSink_t* self,
                            const py_ChunkCtx_t* ctx,
                            const py_ChunkOffsets_t* ch,
                            rocke_value_t* col4,
                            const std::vector<rocke_value_t*>& dec4)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* add_1 = rocke_b_add(b, ch->dk, col4);
    rocke_value_t* vec_pack_2 = rocke_b_vec_pack(b, dec4.data(), (int)py::len(dec4), rocke_f32());
    rocke_b_global_store_vN(b, self->dec_ptr, add_1, vec_pack_2, 4, 0);
}

/* py: gk_gq (kda_chunkwise.py:925) */
void py__GlobalTileSink_gk_gq(const py_GlobalTileSink_t* self,
                              const py_ChunkCtx_t* ctx,
                              const py_ChunkOffsets_t* ch,
                              [[maybe_unused]] rocke_value_t* row,
                              [[maybe_unused]] rocke_value_t* col,
                              rocke_value_t* off,
                              const std::vector<rocke_value_t*>& gk8,
                              const std::vector<rocke_value_t*>& gq8)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_type_t* ELEM = ctx->ELEM;
    rocke_value_t* gidx = rocke_b_add(b, ch->cd, off);
    std::vector<rocke_value_t*> lst_2;
    for(rocke_value_t* const& v : gk8)
    {
        rocke_value_t* cast_f32_to_3 = rocke_b_cast_f32_to(b, v, ELEM);
        lst_2.push_back(cast_f32_to_3);
    }
    rocke_value_t* vec_pack_4 = rocke_b_vec_pack(b, lst_2.data(), (int)py::len(lst_2), ELEM);
    rocke_b_global_store_vN(b, self->gk_ptr, gidx, vec_pack_4, 8, 0);
    std::vector<rocke_value_t*> lst_5;
    for(rocke_value_t* const& v : gq8)
    {
        rocke_value_t* cast_f32_to_6 = rocke_b_cast_f32_to(b, v, ELEM);
        lst_5.push_back(cast_f32_to_6);
    }
    rocke_value_t* vec_pack_7 = rocke_b_vec_pack(b, lst_5.data(), (int)py::len(lst_5), ELEM);
    rocke_b_global_store_vN(b, self->gq_ptr, gidx, vec_pack_7, 8, 0);
}

/* py: _cxc (kda_chunkwise.py:941) */
void py__GlobalTileSink__cxc([[maybe_unused]] const py_GlobalTileSink_t* self,
                             const py_ChunkCtx_t* ctx,
                             const py_ChunkOffsets_t* ch,
                             rocke_value_t* out_ptr,
                             rocke_value_t* off,
                             [[maybe_unused]] rocke_value_t* row,
                             [[maybe_unused]] rocke_value_t* col,
                             const std::vector<rocke_value_t*>& vals)
{
    rocke_ir_builder_t* b = ctx->b;
    const rocke_type_t* ELEM = ctx->ELEM;
    rocke_value_t* add_1 = rocke_b_add(b, ch->cc, off);
    std::vector<rocke_value_t*> lst_2;
    for(rocke_value_t* const& v : vals)
    {
        rocke_value_t* cast_f32_to_3 = rocke_b_cast_f32_to(b, v, ELEM);
        lst_2.push_back(cast_f32_to_3);
    }
    rocke_value_t* vec_pack_4 = rocke_b_vec_pack(b, lst_2.data(), (int)py::len(lst_2), ELEM);
    rocke_b_global_store_vN(b, out_ptr, add_1, vec_pack_4, 8, 0);
}

/* py: a (kda_chunkwise.py:950) */
void py__GlobalTileSink_a(const py_GlobalTileSink_t* self,
                          const py_ChunkCtx_t* ctx,
                          const py_ChunkOffsets_t* ch,
                          rocke_value_t* off,
                          rocke_value_t* row,
                          rocke_value_t* col,
                          const std::vector<rocke_value_t*>& vals)
{
    py__GlobalTileSink__cxc(self, ctx, ch, self->a_ptr, off, row, col, vals);
}

/* py: aqk (kda_chunkwise.py:953) */
void py__GlobalTileSink_aqk(const py_GlobalTileSink_t* self,
                            const py_ChunkCtx_t* ctx,
                            const py_ChunkOffsets_t* ch,
                            rocke_value_t* off,
                            rocke_value_t* row,
                            rocke_value_t* col,
                            const std::vector<rocke_value_t*>& vals)
{
    py__GlobalTileSink__cxc(self, ctx, ch, self->aqk_ptr, off, row, col, vals);
}

/* py: kt (kda_chunkwise.py:956) */
void py__GlobalTileSink_kt(const py_GlobalTileSink_t* self,
                           const py_ChunkCtx_t* ctx,
                           const py_ChunkOffsets_t* ch,
                           rocke_value_t* off,
                           [[maybe_unused]] rocke_value_t* dch,
                           [[maybe_unused]] rocke_value_t* r8,
                           const std::vector<rocke_value_t*>& vals)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* add_1 = rocke_b_add(b, ch->cd, off);
    rocke_value_t* vec_pack_2 = rocke_b_vec_pack(b, vals.data(), (int)py::len(vals), ctx->ELEM);
    rocke_b_global_store_vN(b, self->kt_ptr, add_1, vec_pack_2, 8, 0);
}

/* py: __init__ (kda_chunkwise.py:1190) */
void py__InputPrefetch___init__(py_InputPrefetch_t* self,
                                const py_ChunkCtx_t* ctx,
                                const py_ChunkOffsets_t* ch_next)
{
    self->ctx = *(ctx);
    self->ch = *(ch_next);
}

/* py: issue (kda_chunkwise.py:1194) */
std::tuple<std::vector<std::tuple<rocke_value_t*,
                                  rocke_value_t*,
                                  rocke_value_t*,
                                  rocke_value_t*,
                                  int64_t,
                                  rocke_value_t*,
                                  const char*>>,
           rocke_value_t*,
           rocke_value_t*>
    py__InputPrefetch_issue(const py_InputPrefetch_t* self)
{
    py_ChunkCtx_t arg_1 = self->ctx;
    py_ChunkOffsets_t arg_2 = self->ch;
    std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      int64_t,
                                      rocke_value_t*,
                                      const char*>>,
               rocke_value_t*,
               rocke_value_t*>
        emit_stage_issue_3 = py__emit_stage_issue(&arg_1, &arg_2);
    const auto& seq_5 = std::get<0>(emit_stage_issue_3);
    std::vector<std::tuple<rocke_value_t*,
                           rocke_value_t*,
                           rocke_value_t*,
                           rocke_value_t*,
                           int64_t,
                           rocke_value_t*,
                           const char*>>
        seq_4;
    for(const auto& x_ : seq_5)
        seq_4.push_back(std::tuple<rocke_value_t*,
                                   rocke_value_t*,
                                   rocke_value_t*,
                                   rocke_value_t*,
                                   int64_t,
                                   rocke_value_t*,
                                   const char*>{std::get<rocke_value_t*>(std::get<0>(x_)),
                                                std::get<1>(x_),
                                                std::get<2>(x_),
                                                std::get<3>(x_),
                                                std::get<4>(x_),
                                                std::get<5>(x_),
                                                std::get<6>(x_)});
    return std::tuple<std::vector<std::tuple<rocke_value_t*,
                                             rocke_value_t*,
                                             rocke_value_t*,
                                             rocke_value_t*,
                                             int64_t,
                                             rocke_value_t*,
                                             const char*>>,
                      rocke_value_t*,
                      rocke_value_t*>{
        seq_4, std::get<1>(emit_stage_issue_3), std::get<2>(emit_stage_issue_3)};
}

/* py: commit (kda_chunkwise.py:1197) */
void py__InputPrefetch_commit(const py_InputPrefetch_t* self,
                              std::tuple<std::vector<std::tuple<rocke_value_t*,
                                                                rocke_value_t*,
                                                                rocke_value_t*,
                                                                rocke_value_t*,
                                                                int64_t,
                                                                rocke_value_t*,
                                                                const char*>>,
                                         rocke_value_t*,
                                         rocke_value_t*> issued)
{
    py_ChunkCtx_t arg_1 = self->ctx;
    const auto& seq_3 = std::get<0>(issued);
    std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                           rocke_value_t*,
                           rocke_value_t*,
                           rocke_value_t*,
                           int64_t,
                           rocke_value_t*,
                           const char*>>
        seq_2;
    for(const auto& x_ : seq_3)
        seq_2.push_back(
            std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                       rocke_value_t*,
                       rocke_value_t*,
                       rocke_value_t*,
                       int64_t,
                       rocke_value_t*,
                       const char*>{std::variant<py_LdsTile_t, rocke_value_t*>(std::get<0>(x_)),
                                    std::get<1>(x_),
                                    std::get<2>(x_),
                                    std::get<3>(x_),
                                    std::get<4>(x_),
                                    std::get<5>(x_),
                                    std::get<6>(x_)});
    py__emit_stage_commit(
        &arg_1,
        std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                          rocke_value_t*,
                                          rocke_value_t*,
                                          rocke_value_t*,
                                          int64_t,
                                          rocke_value_t*,
                                          const char*>>,
                   rocke_value_t*,
                   rocke_value_t*>{seq_2, std::get<1>(issued), std::get<2>(issued)});
}

/* py: prep (kda_chunkwise.py:1871) */
rocke_gfx950_kda_chunk_prep_spec_t
    py_KdaChunkFusedSpec_prep(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    return rocke_gfx950_kda_chunk_prep_spec_t{.head_k = self->head_k,
                                              .head_v = self->head_v,
                                              .dtype = self->dtype,
                                              .tile = self->tile,
                                              .name = "rocke_kda_chunk_prep",
                                              .raw_inputs = false,
                                              .fuse_qk_l2norm = false,
                                              .fuse_gate = false,
                                              .fuse_beta_sigmoid = false,
                                              .has_dt_bias = false,
                                              .lower_bound = -5.0,
                                              .gate_kind = "kda",
                                              .kv_group = 1};
}

/* py: atom (kda_chunkwise.py:1881) */
const rocke_mfma_atom_t* py_KdaChunkFusedSpec_atom(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    rocke_gfx950_kda_chunk_prep_spec_t prep_1 = py_KdaChunkFusedSpec_prep(self);
    return py_KdaChunkPrepSpec_atom(&prep_1);
}

/* py: scan_atom (kda_chunkwise.py:1885) */
const rocke_mfma_atom_t*
    py_KdaChunkFusedSpec_scan_atom(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    const rocke_mfma_atom_t* atom_1 = py_KdaChunkFusedSpec_atom(self);
    rocke_gfx950_kda_tile_spec_t arg_2 = self->tile;
    return py__scan_atom(&arg_2, atom_1);
}

/* py: state_tiles (kda_chunkwise.py:1890) */
int64_t py_KdaChunkFusedSpec_state_tiles(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    const rocke_mfma_atom_t* scan_atom_1 = py_KdaChunkFusedSpec_scan_atom(self);
    return py::floordiv(self->head_k, scan_atom_1->n);
}

/* py: lds_bytes (kda_chunkwise.py:1899) */
int64_t py_KdaChunkFusedSpec_lds_bytes(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    rocke_gfx950_kda_tile_spec_t t = self->tile;
    const int64_t C = t.chunk;
    const int64_t DK = self->head_k;
    const int64_t EV = self->head_v;
    if(self->overlay_lds)
    {
        py::dict<std::string, int64_t> fused_lds_layout_1 = py__fused_lds_layout(DK, EV, &t);
        return fused_lds_layout_1.at(std::string("pool"));
    }
    rocke_gfx950_kda_chunk_prep_spec_t prep_2 = py_KdaChunkFusedSpec_prep(self);
    int64_t total = py_KdaChunkPrepSpec_lds_bytes(&prep_2);
    const int64_t pcb = checked_add64(C, t.pad_cb);
    const int64_t pdk = checked_add64(DK, t.pad_dk);
    total = checked_add64(total, checked_mul64(checked_mul64(2, DK), pcb));
    total = checked_add64(total, checked_mul64(checked_mul64(2, EV), pdk));
    total = checked_add64(total, checked_mul64(checked_mul64(2, EV), pcb));
    return total;
}

/* py: kernel_name (kda_chunkwise.py:1917) */
std::string py_KdaChunkFusedSpec_kernel_name(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    if(self == nullptr || self->dtype == nullptr || self->name == nullptr)
        throw ckc::ValueError("kda_chunk_fused spec has NULL field");
    std::string e_1 = std::string("dk") + py::str(self->head_k);
    std::string e_2 = std::string("dv") + py::str(self->head_v);
    std::vector<std::string> parts = std::vector<std::string>{e_1, e_2, std::string(self->dtype)};
    rocke_gfx950_kda_tile_spec_t arg_3 = self->tile;
    py::tuple<std::string> name_parts_4 = py_KdaTileSpec_name_parts(&arg_3);
    parts.insert(parts.end(), name_parts_4.begin(), name_parts_4.end());
    if(self->has_initial_state)
    {
        const auto& seq_5 = std::array<const char*, 1>{"h0"};
        parts.insert(parts.end(), seq_5.begin(), seq_5.end());
    }
    if(!self->store_final_state)
    {
        const auto& seq_6 = std::array<const char*, 1>{"noht"};
        parts.insert(parts.end(), seq_6.begin(), seq_6.end());
    }
    if(!self->prefetch_inputs)
    {
        const auto& seq_7 = std::array<const char*, 1>{"nopf"};
        parts.insert(parts.end(), seq_7.begin(), seq_7.end());
    }
    if(self->overlay_lds)
    {
        const auto& seq_8 = std::array<const char*, 1>{"ovl"};
        parts.insert(parts.end(), seq_8.begin(), seq_8.end());
    }
    std::vector<std::string> parts_9;
    parts_9.insert(parts_9.end(), parts.begin(), parts.end());
    std::vector<const char*> cstrs_10;
    for(const auto& s_ : parts_9)
        cstrs_10.push_back(s_.c_str());
    char buf_11[1024] = "";
    [[maybe_unused]] const rocke_status_t ok_12 = rocke_kernel_name_join(self->name,
                                                                         cstrs_10.data(),
                                                                         (int)py::len(parts_9),
                                                                         nullptr,
                                                                         nullptr,
                                                                         0,
                                                                         buf_11,
                                                                         sizeof(buf_11),
                                                                         nullptr);
    if(ok_12 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_11);
}

/* py: __init__ (kda_chunkwise.py:2007) */
void py__LdsTileSink___init__(py_LdsTileSink_t* self,
                              std::variant<py_LdsTile_t, rocke_value_t*> gk_lds,
                              std::variant<py_LdsTile_t, rocke_value_t*> gq_lds,
                              std::variant<py_LdsTile_t, rocke_value_t*> ab_lds,
                              std::variant<py_LdsTile_t, rocke_value_t*> aqb_lds,
                              std::variant<py_LdsTile_t, rocke_value_t*> kt_lds)
{
    self->gk_lds = gk_lds;
    self->gq_lds = gq_lds;
    self->ab_lds = ab_lds;
    self->aqb_lds = aqb_lds;
    self->kt_lds = kt_lds;
}

/* py: dec (kda_chunkwise.py:2014) */
void py__LdsTileSink_dec([[maybe_unused]] const py_LdsTileSink_t* self,
                         [[maybe_unused]] const py_ChunkCtx_t* ctx,
                         [[maybe_unused]] const py_ChunkOffsets_t* ch,
                         [[maybe_unused]] rocke_value_t* col4,
                         [[maybe_unused]] const std::vector<rocke_value_t*>& dec4)
{
}

/* py: gk_gq (kda_chunkwise.py:2017) */
void py__LdsTileSink_gk_gq(const py_LdsTileSink_t* self,
                           const py_ChunkCtx_t* ctx,
                           [[maybe_unused]] const py_ChunkOffsets_t* ch,
                           rocke_value_t* row,
                           rocke_value_t* col,
                           [[maybe_unused]] rocke_value_t* off,
                           const std::vector<rocke_value_t*>& gk8,
                           const std::vector<rocke_value_t*>& gq8)
{
    py__ChunkCtx_lds_put8(ctx, self->gk_lds, row, col, gk8);
    py__ChunkCtx_lds_put8(ctx, self->gq_lds, row, col, gq8);
}

/* py: a (kda_chunkwise.py:2021) */
void py__LdsTileSink_a(const py_LdsTileSink_t* self,
                       const py_ChunkCtx_t* ctx,
                       [[maybe_unused]] const py_ChunkOffsets_t* ch,
                       [[maybe_unused]] rocke_value_t* off,
                       rocke_value_t* row,
                       rocke_value_t* col,
                       const std::vector<rocke_value_t*>& vals)
{
    py__ChunkCtx_lds_put8(ctx, self->ab_lds, row, col, vals);
}

/* py: aqk (kda_chunkwise.py:2024) */
void py__LdsTileSink_aqk(const py_LdsTileSink_t* self,
                         const py_ChunkCtx_t* ctx,
                         [[maybe_unused]] const py_ChunkOffsets_t* ch,
                         [[maybe_unused]] rocke_value_t* off,
                         rocke_value_t* row,
                         rocke_value_t* col,
                         const std::vector<rocke_value_t*>& vals)
{
    py__ChunkCtx_lds_put8(ctx, self->aqb_lds, row, col, vals);
}

/* py: kt (kda_chunkwise.py:2027) */
void py__LdsTileSink_kt(const py_LdsTileSink_t* self,
                        const py_ChunkCtx_t* ctx,
                        [[maybe_unused]] const py_ChunkOffsets_t* ch,
                        [[maybe_unused]] rocke_value_t* off,
                        rocke_value_t* dch,
                        rocke_value_t* r8,
                        const std::vector<rocke_value_t*>& vals)
{
    std::vector<rocke_value_t*> idx_1;
    idx_1.push_back(dch);
    idx_1.push_back(r8);
    rocke_value_t* vec_pack_2
        = rocke_b_vec_pack(ctx->b, vals.data(), (int)py::len(vals), ctx->ELEM);
    py__st(
        ctx->b, self->kt_lds, vec_pack_2, 8, py::tuple<rocke_value_t*>(idx_1.begin(), idx_1.end()));
}

/* py: __init__ (kda_chunkwise.py:2053) */
void py__ScanCtx___init__(py_ScanCtx_t* self,
                          rocke_ir_builder_t* b,
                          const rocke_mfma_atom_t* atom,
                          int64_t chunk,
                          int64_t head_k,
                          int64_t head_v,
                          int64_t block_size,
                          const rocke_type_t* elem,
                          const std::array<std::variant<py_LdsTile_t, rocke_value_t*>, 6>& tiles,
                          std::variant<py_LdsTile_t, rocke_value_t*> stb_lds,
                          std::variant<py_LdsTile_t, rocke_value_t*> vn_lds,
                          rocke_value_t* v_ptr,
                          rocke_value_t* o_ptr,
                          rocke_value_t* tid,
                          rocke_value_t* lane,
                          bool dec_is_log,
                          std::function<rocke_value_t*(rocke_value_t*)> ex2,
                          std::optional<std::variant<py_LdsTile_t, rocke_value_t*>> v_lds,
                          rocke_gfx950_kda_iv_t v_row_base,
                          std::optional<int64_t> ev_stride,
                          const py_RawTokenAddr_t* io)
{
    self->b = b;
    self->ex2 = ex2;
    self->atom = atom;
    self->C = chunk;
    self->DK = head_k;
    self->EV = head_v;
    self->EV_stride = ((!ev_stride.has_value()) ? head_v : (*ev_stride));
    self->v_row_base = v_row_base;
    self->io = (io != nullptr ? std::optional<py_RawTokenAddr_t>(*io)
                              : std::optional<py_RawTokenAddr_t>());
    self->BLOCK = block_size;
    self->ELEM = elem;
    self->gk_lds = tiles[0];
    self->gq_lds = tiles[1];
    self->ab_lds = tiles[2];
    self->aqb_lds = tiles[3];
    self->kt_lds = tiles[4];
    self->dec_lds = tiles[5];
    self->stb_lds = stb_lds;
    self->vn_lds = vn_lds;
    self->v_ptr = v_ptr;
    self->o_ptr = o_ptr;
    self->v_lds = v_lds;
    self->tid = tid;
    self->lane = lane;
    self->dec_is_log = dec_is_log;
    self->NS = py::floordiv(head_k, atom->n);
    self->KS_DK = py::floordiv(head_k, atom->k);
    self->KS_C = py::floordiv(((chunk + atom->k) - 1), atom->k);
    self->CPL = atom->c_per_lane;
    self->N_CV = (chunk * head_v);
    self->NC_T = py::floordiv(chunk, atom->m);
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, atom->m);
    rocke_value_t* mod_2 = rocke_b_mod(b, lane, const_i32_1);
    self->lane_m = mod_2;
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, atom->m);
    rocke_value_t* div_4 = rocke_b_div(b, lane, const_i32_3);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, atom->a_per_lane);
    rocke_value_t* mul_6 = rocke_b_mul(b, div_4, const_i32_5);
    self->frag_k_off = mul_6;
    rocke_value_t* const_i32_7 = rocke_b_const_i32(b, 64);
    rocke_value_t* div_8 = rocke_b_div(b, tid, const_i32_7);
    rocke_value_t* const_i32_9 = rocke_b_const_i32(b, atom->m);
    rocke_value_t* mul_10 = rocke_b_mul(b, div_8, const_i32_9);
    self->wrow = mul_10;
}

/* py: cv_base (kda_chunkwise.py:2124) */
rocke_value_t* py__ScanCtx_cv_base(const py_ScanCtx_t* self, rocke_value_t* tile)
{
    rocke_value_t* const_i32_1 = rocke_b_const_i32(self->b, (self->C * self->EV_stride));
    return rocke_b_mul(self->b, tile, const_i32_1);
}

/* py: global_ev (kda_chunkwise.py:2128) */
rocke_value_t* py__ScanCtx_global_ev(const py_ScanCtx_t* self, rocke_value_t* local_ev)
{
    rocke_ir_builder_t* b = self->b;
    if((self->v_row_base).v == nullptr)
    {
        if((self->v_row_base).i == 0)
        {
            return local_ev;
        }
        rocke_value_t* const_i32_1 = rocke_b_const_i32(b, (self->v_row_base).i);
        return rocke_b_add(b, const_i32_1, local_ev);
    }
    return rocke_b_add(b, (self->v_row_base).v, local_ev);
}

/* py: v_global (kda_chunkwise.py:2136) */
rocke_value_t* py__ScanCtx_v_global(const py_ScanCtx_t* self,
                                    rocke_value_t* tile,
                                    rocke_value_t* chunk_row,
                                    rocke_value_t* local_ev)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* gev = py__ScanCtx_global_ev(self, local_ev);
    if(!(!self->io.has_value()))
    {
        py_RawTokenAddr_t arg_2 = (*self->io);
        return py__RawTokenAddr_v_off(&arg_2, tile, chunk_row, gev, self->EV_stride);
    }
    rocke_value_t* cv_base_4 = py__ScanCtx_cv_base(self, tile);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, self->EV_stride);
    rocke_value_t* mul_6 = rocke_b_mul(b, chunk_row, const_i32_5);
    rocke_value_t* add_7 = rocke_b_add(b, mul_6, gev);
    return rocke_b_add(b, cv_base_4, add_7);
}

/* py: o_global (kda_chunkwise.py:2147) */
rocke_value_t* py__ScanCtx_o_global(const py_ScanCtx_t* self,
                                    rocke_value_t* tile,
                                    rocke_value_t* chunk_row,
                                    rocke_value_t* ev_col,
                                    rocke_value_t* v_row)
{
    rocke_ir_builder_t* b = self->b;
    rocke_value_t* local_ev = rocke_b_add(b, v_row, ev_col);
    return py__ScanCtx_v_global(self, tile, chunk_row, local_ev);
}

/* py: slot (kda_chunkwise.py:2153) */
std::array<rocke_value_t*, 2> py__ScanCtx_slot(const py_ScanCtx_t* self, int64_t i)
{
    return py_adapt::mfma_lane_to_output(self->atom, self->b, self->lane, i);
}

/* py: gemm (kda_chunkwise.py:2163) */
rocke_value_t* py__ScanCtx_gemm(const py_ScanCtx_t* self,
                                std::variant<py_LdsTile_t, rocke_value_t*> a_smem,
                                rocke_value_t* a_row,
                                std::variant<py_LdsTile_t, rocke_value_t*> b_smem,
                                rocke_value_t* b_row,
                                int64_t ksteps,
                                rocke_value_t* acc)
{
    rocke_ir_builder_t* b = self->b;
    int apl = self->atom->a_per_lane;
    for(int64_t ks : py::range(ksteps))
    {
        rocke_value_t* const_i32_1 = rocke_b_const_i32(b, (ks * self->atom->k));
        rocke_value_t* kb = rocke_b_add(b, const_i32_1, self->frag_k_off);
        std::vector<rocke_value_t*> idx_3;
        idx_3.push_back(a_row);
        idx_3.push_back(kb);
        rocke_value_t* av = py__ld(
            b, a_smem, self->ELEM, apl, py::tuple<rocke_value_t*>(idx_3.begin(), idx_3.end()));
        std::vector<rocke_value_t*> idx_5;
        idx_5.push_back(b_row);
        idx_5.push_back(kb);
        rocke_value_t* bv = py__ld(
            b, b_smem, self->ELEM, apl, py::tuple<rocke_value_t*>(idx_5.begin(), idx_5.end()));
        acc = py_adapt::mfma_emit(self->atom, b, av, bv, acc);
    }
    return acc;
}

/* py: crow (kda_chunkwise.py:2174) */
rocke_value_t*
    py__ScanCtx_crow(const py_ScanCtx_t* self, int64_t j, [[maybe_unused]] std::nullptr_t off)
{
    int64_t base = (j * self->atom->m);
    rocke_value_t* const_i32_1 = rocke_b_const_i32(self->b, base);
    return rocke_b_add(self->b, const_i32_1, self->lane_m);
}

/* py: state_idx (kda_chunkwise.py:2183) */
rocke_value_t*
    py__ScanCtx_state_idx(const py_ScanCtx_t* self, rocke_value_t* base, int64_t i, int64_t ti)
{
    rocke_ir_builder_t* b = self->b;
    std::array<rocke_value_t*, 2> slot_1 = py__ScanCtx_slot(self, i);
    rocke_value_t* row = slot_1[0];
    rocke_value_t* col = slot_1[1];
    rocke_value_t* ev = rocke_b_add(b, self->wrow, row);
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, (ti * self->atom->n));
    rocke_value_t* dk = rocke_b_add(b, const_i32_3, col);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, self->DK);
    rocke_value_t* mul_6 = rocke_b_mul(b, ev, const_i32_5);
    rocke_value_t* add_7 = rocke_b_add(b, mul_6, dk);
    return rocke_b_add(b, base, add_7);
}

/* py: publish_state (kda_chunkwise.py:2191) */
void py__ScanCtx_publish_state(const py_ScanCtx_t* self, const std::vector<rocke_value_t*>& state)
{
    rocke_ir_builder_t* b = self->b;
    for(int64_t ti : py::range(self->NS))
    {
        for(int64_t i : py::range(self->CPL))
        {
            std::array<rocke_value_t*, 2> slot_1 = py__ScanCtx_slot(self, i);
            rocke_value_t* row = slot_1[0];
            rocke_value_t* col = slot_1[1];
            rocke_value_t* add_3 = rocke_b_add(b, self->wrow, row);
            rocke_value_t* const_i32_4 = rocke_b_const_i32(b, (ti * self->atom->n));
            rocke_value_t* add_5 = rocke_b_add(b, const_i32_4, col);
            std::vector<rocke_value_t*> idx_2;
            idx_2.push_back(add_3);
            idx_2.push_back(add_5);
            rocke_value_t* vec_extract_6 = rocke_b_vec_extract(b, py::at(state, ti), (int)i);
            rocke_value_t* cast_f32_to_7 = rocke_b_cast_f32_to(b, vec_extract_6, self->ELEM);
            py__st(b,
                   self->stb_lds,
                   cast_f32_to_7,
                   1,
                   py::tuple<rocke_value_t*>(idx_2.begin(), idx_2.end()));
        }
    }
}

/* py: tiles_for_sink (kda_chunkwise.py:2213) */
std::array<std::variant<py_LdsTile_t, rocke_value_t*>, 5>
    py__ScanCtx_tiles_for_sink(const py_ScanCtx_t* self)
{
    return std::array<std::variant<py_LdsTile_t, rocke_value_t*>, 5>{
        self->gk_lds, self->gq_lds, self->ab_lds, self->aqb_lds, self->kt_lds};
}

/* py: zero_state (kda_chunkwise.py:2221) */
std::vector<rocke_value_t*> py__ScanCtx_zero_state(const py_ScanCtx_t* self)
{
    std::vector<rocke_value_t*> lst_1;
    for([[maybe_unused]] int64_t _ : py::range(self->NS))
    {
        rocke_value_t* e_2 = py_adapt::mfma_zero_acc(self->atom, self->b);
        lst_1.push_back(e_2);
    }
    return lst_1;
}

/* py: load_state (kda_chunkwise.py:2224) */
std::vector<rocke_value_t*>
    py__ScanCtx_load_state(const py_ScanCtx_t* self, rocke_value_t* ptr, rocke_value_t* base)
{
    rocke_ir_builder_t* b = self->b;
    std::vector<rocke_value_t*> out;
    for(int64_t ti : py::range(self->NS))
    {
        std::vector<rocke_value_t*> lst_1;
        for(int64_t i : py::range(self->CPL))
        {
            rocke_value_t* state_idx_2 = py__ScanCtx_state_idx(self, base, i, ti);
            rocke_value_t* global_load_f32_3 = rocke_b_global_load_f32(b, ptr, state_idx_2, 4);
            lst_1.push_back(global_load_f32_3);
        }
        std::vector<rocke_value_t*> vals = lst_1;
        rocke_value_t* vec_pack_4
            = rocke_b_vec_pack(b, vals.data(), (int)py::len(vals), rocke_f32());
        out.push_back(vec_pack_4);
    }
    return out;
}

/* py: store_state (kda_chunkwise.py:2236) */
void py__ScanCtx_store_state(const py_ScanCtx_t* self,
                             rocke_value_t* ptr,
                             rocke_value_t* base,
                             const std::vector<rocke_value_t*>& state)
{
    rocke_ir_builder_t* b = self->b;
    for(int64_t ti : py::range(self->NS))
    {
        for(int64_t i : py::range(self->CPL))
        {
            rocke_value_t* state_idx_1 = py__ScanCtx_state_idx(self, base, i, ti);
            rocke_value_t* vec_extract_2 = rocke_b_vec_extract(b, py::at(state, ti), (int)i);
            rocke_b_global_store_vN(b, ptr, state_idx_1, vec_extract_2, 1, 0);
        }
    }
}

/* py: prep (kda_chunkwise.py:2660) */
rocke_gfx950_kda_chunk_prep_spec_t
    py_KdaChunkScanSpec_prep(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    return rocke_gfx950_kda_chunk_prep_spec_t{.head_k = self->head_k,
                                              .head_v = self->head_v,
                                              .dtype = self->dtype,
                                              .tile = self->tile,
                                              .name = "rocke_kda_chunk_prep",
                                              .raw_inputs = false,
                                              .fuse_qk_l2norm = false,
                                              .fuse_gate = false,
                                              .fuse_beta_sigmoid = false,
                                              .has_dt_bias = false,
                                              .lower_bound = -5.0,
                                              .gate_kind = "kda",
                                              .kv_group = 1};
}

/* py: atom (kda_chunkwise.py:2675) */
const rocke_mfma_atom_t* py_KdaChunkScanSpec_atom(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    rocke_gfx950_kda_chunk_prep_spec_t prep_1 = py_KdaChunkScanSpec_prep(self);
    return py_KdaChunkPrepSpec_atom(&prep_1);
}

/* py: scan_atom (kda_chunkwise.py:2679) */
const rocke_mfma_atom_t*
    py_KdaChunkScanSpec_scan_atom(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    const rocke_mfma_atom_t* atom_1 = py_KdaChunkScanSpec_atom(self);
    rocke_gfx950_kda_tile_spec_t arg_2 = self->tile;
    return py__scan_atom(&arg_2, atom_1);
}

/* py: state_tiles (kda_chunkwise.py:2684) */
int64_t py_KdaChunkScanSpec_state_tiles(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    const rocke_mfma_atom_t* scan_atom_1 = py_KdaChunkScanSpec_scan_atom(self);
    return py::floordiv(self->head_k, scan_atom_1->n);
}

/* py: lds_bytes (kda_chunkwise.py:2688) */
int64_t py_KdaChunkScanSpec_lds_bytes(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    rocke_gfx950_kda_tile_spec_t t = self->tile;
    const int64_t C = t.chunk;
    const int64_t DK = self->head_k;
    const int64_t EV = self->head_v;
    const int64_t ev = py::floordiv(EV, self->value_splits);
    const int64_t PDK = checked_add64(DK, t.pad_dk);
    const int64_t PCB = checked_add64(C, t.pad_cb);
    int64_t total = checked_mul64(checked_mul64(2, C), PDK);
    total = checked_add64(total, checked_mul64(checked_mul64(2, C), PDK));
    total = checked_add64(total, checked_mul64(checked_mul64(2, C), PCB));
    total = checked_add64(total, checked_mul64(checked_mul64(2, C), PCB));
    total = checked_add64(total, checked_mul64(checked_mul64(2, DK), PCB));
    total = checked_add64(total, checked_mul64(checked_mul64(2, ev), PDK));
    total = checked_add64(total, checked_mul64(checked_mul64(2, ev), PCB));
    total = checked_add64(total, checked_mul64(4, DK));
    return total;
}

/* py: kernel_name (kda_chunkwise.py:2712) */
std::string py_KdaChunkScanSpec_kernel_name(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    if(self == nullptr || self->dtype == nullptr || self->name == nullptr)
        throw ckc::ValueError("kda_chunk_scan spec has NULL field");
    std::string e_1 = std::string("dk") + py::str(self->head_k);
    std::string e_2 = std::string("dv") + py::str(self->head_v);
    std::vector<std::string> parts = std::vector<std::string>{e_1, e_2, std::string(self->dtype)};
    rocke_gfx950_kda_tile_spec_t arg_3 = self->tile;
    py::tuple<std::string> name_parts_4 = py_KdaTileSpec_name_parts(&arg_3);
    parts.insert(parts.end(), name_parts_4.begin(), name_parts_4.end());
    if(self->has_initial_state)
    {
        const auto& seq_5 = std::array<const char*, 1>{"h0"};
        parts.insert(parts.end(), seq_5.begin(), seq_5.end());
    }
    if(!self->store_final_state)
    {
        const auto& seq_6 = std::array<const char*, 1>{"noht"};
        parts.insert(parts.end(), seq_6.begin(), seq_6.end());
    }
    if(self->value_splits != 1)
    {
        std::string e_7 = std::string("vs") + py::str(self->value_splits);
        const auto& seq_8 = std::array<std::string, 1>{e_7};
        parts.insert(parts.end(), seq_8.begin(), seq_8.end());
    }
    if(self->token_major_io)
    {
        const auto& seq_9 = std::array<const char*, 1>{"tm"};
        parts.insert(parts.end(), seq_9.begin(), seq_9.end());
    }
    std::vector<std::string> parts_10;
    parts_10.insert(parts_10.end(), parts.begin(), parts.end());
    std::vector<const char*> cstrs_11;
    for(const auto& s_ : parts_10)
        cstrs_11.push_back(s_.c_str());
    char buf_12[1024] = "";
    [[maybe_unused]] const rocke_status_t ok_13 = rocke_kernel_name_join(self->name,
                                                                         cstrs_11.data(),
                                                                         (int)py::len(parts_10),
                                                                         nullptr,
                                                                         nullptr,
                                                                         0,
                                                                         buf_12,
                                                                         sizeof(buf_12),
                                                                         nullptr);
    if(ok_13 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_12);
}

/* py: _check_prep_geometry (kda_chunkwise.py:497): tile/LDS rules shared by prep and fused */
std::tuple<bool, const char*>
    py__check_prep_geometry(const rocke_gfx950_kda_chunk_prep_spec_t* spec, const char* arch)
{
    if(spec == nullptr)
        return std::tuple<bool, const char*>{false, "kda_chunk_prep spec is NULL"};
    if(!py::eq(arch, "gfx950"))
    {
        std::string e_1 = std::string("kda_chunk_prep is gfx950-only (got ") + py::str(arch) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_1)};
    }
    if(spec->dtype == nullptr || !py::eq(spec->dtype, "bf16"))
    {
        std::string e_2
            = std::string("unsupported dtype ") + py::repr(spec->dtype) + " (bf16 only)";
        return std::tuple<bool, const char*>{false, py::keep(e_2)};
    }
    if(spec->gate_kind == nullptr
       || !(py::eq(spec->gate_kind, "kda") || py::eq(spec->gate_kind, "gdn")))
    {
        std::string e_3 = std::string("gate_kind must be 'kda' or 'gdn' (got ")
                          + py::repr(spec->gate_kind) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_3)};
    }
    if(py::eq(spec->gate_kind, "gdn"))
    {
        if(!spec->raw_inputs)
        {
            std::string e_4 = std::string("gate_kind='gdn' requires raw_inputs=True: the GDN "
                                          "gate is emitted only on the raw fused path");
            return std::tuple<bool, const char*>{false, py::keep(e_4)};
        }
        if(!spec->fuse_gate)
        {
            std::string e_5 = std::string("gate_kind='gdn' requires fuse_gate=True: the GDN "
                                          "gate is emitted only on the raw fused path");
            return std::tuple<bool, const char*>{false, py::keep(e_5)};
        }
        if(!spec->fuse_qk_l2norm)
        {
            std::string e_6 = std::string(
                "gate_kind='gdn' requires fuse_qk_l2norm=True today -- NOT a hardware limit: "
                "this flag is emitted independently of gate_kind, so the unfused variant is "
                "buildable but has no numeric coverage");
            return std::tuple<bool, const char*>{false, py::keep(e_6)};
        }
        if(!spec->fuse_beta_sigmoid)
        {
            std::string e_7 = std::string(
                "gate_kind='gdn' requires fuse_beta_sigmoid=True today -- NOT a hardware "
                "limit: this flag is emitted independently of gate_kind, so the unfused "
                "variant is buildable but has no numeric coverage");
            return std::tuple<bool, const char*>{false, py::keep(e_7)};
        }
    }
    if(spec->kv_group < 1)
    {
        std::string e_8
            = std::string("kv_group must be >= 1 (got ") + py::str(spec->kv_group) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_8)};
    }
    if((spec->kv_group & (spec->kv_group - 1)) != 0)
    {
        std::string e_9
            = std::string("kv_group must be a power of two (got ") + py::str(spec->kv_group)
              + "): the per-element key-head divide lowers to a shift only for powers of two";
        return std::tuple<bool, const char*>{false, py::keep(e_9)};
    }
    if((spec->kv_group > 1) && (!py::eq(spec->gate_kind, "gdn")))
    {
        return std::tuple<bool, const char*>{
            false,
            "kv_group>1 (GQA) requires gate_kind='gdn' today -- NOT a hardware limit: the gather "
            "is gate-independent, but the KDA path has no numeric coverage for it"};
    }
    if(spec->has_dt_bias && (!spec->fuse_gate))
    {
        return std::tuple<bool, const char*>{false, "has_dt_bias requires fuse_gate"};
    }
    {
        bool flag = spec->fuse_qk_l2norm;
        const char* name = "fuse_qk_l2norm";
        if(flag && (!spec->raw_inputs))
        {
            std::string e_10 = py::str(name) + std::string(" requires raw_inputs=True");
            return std::tuple<bool, const char*>{false, py::keep(e_10)};
        }
    }
    {
        bool flag = spec->fuse_gate;
        const char* name = "fuse_gate";
        if(flag && (!spec->raw_inputs))
        {
            std::string e_11 = py::str(name) + std::string(" requires raw_inputs=True");
            return std::tuple<bool, const char*>{false, py::keep(e_11)};
        }
    }
    {
        bool flag = spec->fuse_beta_sigmoid;
        const char* name = "fuse_beta_sigmoid";
        if(flag && (!spec->raw_inputs))
        {
            std::string e_12 = py::str(name) + std::string(" requires raw_inputs=True");
            return std::tuple<bool, const char*>{false, py::keep(e_12)};
        }
    }
    if(spec->fuse_qk_l2norm && (spec->head_k != 128))
    {
        std::string e_13 = std::string("fuse_qk_l2norm reduces a fixed 16-lane x 8 = 128-element "
                                       "row, so it requires head_k == 128 (got ")
                           + py::str(spec->head_k) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_13)};
    }
    if(spec->raw_inputs)
    {
        if(!(spec->fuse_qk_l2norm || spec->fuse_gate || spec->fuse_beta_sigmoid))
        {
            return std::tuple<bool, const char*>{
                false,
                "raw_inputs requires at least one fused preprocessing flag (fuse_qk_l2norm, "
                "fuse_gate, fuse_beta_sigmoid)"};
        }
    }
    if(py::eq(spec->gate_kind, "kda") && spec->fuse_gate
       && ((!std::isfinite(spec->lower_bound)) || (spec->lower_bound >= 0.0)))
    {
        std::string e_lb
            = std::string("lower_bound must be finite negative for the fused KDA gate, got ")
              + py::str(spec->lower_bound);
        return std::tuple<bool, const char*>{false, py::keep(e_lb)};
    }
    rocke_gfx950_kda_tile_spec_t t = spec->tile;
    if(!(t.tile_atom_m == 32 || t.tile_atom_m == 16))
    {
        std::string e_14
            = std::string("unsupported tile_atom_m ") + py::str(t.tile_atom_m) + "; have [16, 32]";
        return std::tuple<bool, const char*>{false, py::keep(e_14)};
    }
    const rocke_mfma_atom_t* atom = py_KdaChunkPrepSpec_atom(spec);
    if(!(t.chunk == 16 || t.chunk == 32))
    {
        std::string e_16
            = std::string("chunk must be one of [16, 32] for the emitted tile-atom schedules");
        return std::tuple<bool, const char*>{false, py::keep(e_16)};
    }
    if(((py::mod(t.chunk, atom->m) != 0) ? py::mod(t.chunk, atom->m) : py::mod(t.chunk, atom->n))
       != 0)
    {
        std::string e_17 = std::string("tile atom (") + py::str(atom->m) + "x" + py::str(atom->n)
                           + ") must divide chunk (" + py::str(t.chunk) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_17)};
    }
    int64_t panels = (py::floordiv(t.chunk, atom->m) * py::floordiv(t.chunk, atom->n));
    int64_t num_waves_18 = py_KdaTileSpec_num_waves(&t);
    if(py::mod(num_waves_18, panels) != 0)
    {
        int64_t num_waves_19 = py_KdaTileSpec_num_waves(&t);
        std::string e_20 = std::string("waves (") + py::str(num_waves_19)
                           + ") must be a multiple of C x C panels (" + py::str(panels)
                           + ") so every panel has equal wave coverage";
        return std::tuple<bool, const char*>{false, py::keep(e_20)};
    }
    if(py::mod(spec->head_k, atom->k) != 0)
    {
        std::string e_21 = std::string("head_k (") + py::str(spec->head_k)
                           + ") must be a multiple of the MFMA K step (" + py::str(atom->k) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_21)};
    }
    const rocke_mfma_atom_t* solve_atom = ((t.chunk == 16) ? rocke_mfma_atom("bf16", 16, 16, 32)
                                                           : rocke_mfma_atom("bf16", 32, 32, 16));
    const int64_t chunk_plus_pad_cb = checked_add64((int64_t)t.chunk, (int64_t)t.pad_cb);
    if(chunk_plus_pad_cb < solve_atom->k)
    {
        std::string e_22 = std::string("chunk + pad_cb (") + py::str(chunk_plus_pad_cb)
                           + ") must cover solve MFMA K (" + py::str(solve_atom->k)
                           + ") so the C=16 tail can be zero padded";
        return std::tuple<bool, const char*>{false, py::keep(e_22)};
    }
    if(spec->head_k <= 0 || (py::mod(t.block_size, spec->head_k) != 0)
       || ((int64_t)t.block_size < checked_mul64(2, (int64_t)spec->head_k)))
    {
        std::string e_23 = std::string("block_size (") + py::str(t.block_size)
                           + ") must be a multiple of head_k (" + py::str(spec->head_k)
                           + "), at least 2x, for the grouped cumulative sum";
        return std::tuple<bool, const char*>{false, py::keep(e_23)};
    }
    int64_t n_groups = py::floordiv(t.block_size, spec->head_k);
    if(py::mod(t.chunk, n_groups) != 0)
    {
        std::string e_24 = std::string("chunk (") + py::str(t.chunk)
                           + ") must split evenly into the " + py::str(n_groups)
                           + " cumsum row groups implied by block_size/head_k";
        return std::tuple<bool, const char*>{false, py::keep(e_24)};
    }
    if(py::mod(py::floordiv(t.chunk, n_groups), n_groups) != 0)
    {
        std::string e_25 = std::string("cumsum group height (")
                           + py::str(py::floordiv(t.chunk, n_groups))
                           + ") must be a multiple of the group count (" + py::str(n_groups)
                           + ") so the fold's offsets stay uniform";
        return std::tuple<bool, const char*>{false, py::keep(e_25)};
    }
    if(t.solve_block <= 0)
    {
        std::string e_sb
            = std::string("solve_block (") + py::str(t.solve_block) + ") must be positive";
        return std::tuple<bool, const char*>{false, py::keep(e_sb)};
    }
    if(((py::mod(t.solve_block, 8) != 0) ? py::mod(t.solve_block, 8)
                                         : py::mod(t.chunk, t.solve_block))
       != 0)
    {
        std::string e_26 = std::string("solve_block (") + py::str(t.solve_block)
                           + ") must be a multiple of 8 and divide chunk (" + py::str(t.chunk)
                           + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_26)};
    }
    int64_t wave_size_27 = py_KdaTileSpec_wave_size(&t);
    if(py::mod(t.block_size, wave_size_27) != 0)
    {
        std::string e_28
            = std::string("block_size (") + py::str(t.block_size) + ") must be a wave multiple";
        return std::tuple<bool, const char*>{false, py::keep(e_28)};
    }
    if(((py::mod(spec->head_k, 8) != 0) ? py::mod(spec->head_k, 8) : py::mod(t.chunk, 8)) != 0)
    {
        return std::tuple<bool, const char*>{
            false, "head_k and chunk must be multiples of 8 for 128-bit access"};
    }
    if(py::mod(t.pad_dk, 8) != 0)
    {
        std::string e_29
            = std::string("pad_dk (") + py::str(t.pad_dk)
              + ") must be a multiple of 8 so the padded row pitch keeps ds_read_b128 alignment";
        return std::tuple<bool, const char*>{false, py::keep(e_29)};
    }
    if(py::mod(t.pad_c, 4) != 0)
    {
        std::string e_30 = std::string("pad_c (") + py::str(t.pad_c) + ") must be a multiple of 4";
        return std::tuple<bool, const char*>{false, py::keep(e_30)};
    }
    if(py::mod(chunk_plus_pad_cb, 8) != 0)
    {
        std::string e_31 = std::string("chunk + pad_cb (") + py::str(chunk_plus_pad_cb)
                           + ") must be a multiple of 8 so the bf16 C x C row pitch keeps "
                             "ds_read_b128 alignment";
        return std::tuple<bool, const char*>{false, py::keep(e_31)};
    }
    int64_t lds = py_KdaChunkPrepSpec_lds_bytes(spec);
    if(lds > LDS_LIMIT)
    {
        std::string e_33
            = std::string("LDS request ") + py::str(lds) + " B exceeds the 163840 B budget";
        return std::tuple<bool, const char*>{false, py::keep(e_33)};
    }
    return std::tuple<bool, const char*>{true, "ok"};
}

/* py: is_valid_spec (kda_chunkwise.py:480) */
std::tuple<bool, const char*> py_is_valid_spec(const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                                               const char* arch)
{
    std::tuple<bool, const char*> geometry = py__check_prep_geometry(spec, arch);
    if(!std::get<0>(geometry))
        return geometry;
    /* The prep kernel always overlaps Kt with the wave-0 solve on the threads outside
     * wave 0 (BLOCK - 64 workers); a single-wave block has none. The fused kernel only
     * overlaps at block_size >= 512, so it validates the geometry alone. */
    if(spec->tile.block_size <= 64)
    {
        std::string e_b64 = std::string("block_size (") + py::str(spec->tile.block_size)
                            + ") must exceed 64 so the prep kernel has threads outside wave 0 to "
                              "overlap Kt with the solve";
        return std::tuple<bool, const char*>{false, py::keep(e_b64)};
    }
    return std::tuple<bool, const char*>{true, "ok"};
}

/* py: _emit_gk_gq_pass (kda_chunkwise.py:961) */
void py__emit_gk_gq_pass(const py_ChunkCtx_t* ctx,
                         const py_ChunkOffsets_t* ch,
                         const py_LdsTileSink_t* sink)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* tid = ctx->tid;
    rocke_value_t* scale = ctx->scale;
    int64_t DK = ctx->DK;
    int64_t BLOCK = ctx->BLOCK;
    int64_t N_CD = ctx->N_CD;
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, 8);
    rocke_value_t* mul_2 = rocke_b_mul(b, tid, const_i32_1);
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, DK);
    rocke_value_t* ew_col = rocke_b_mod(b, mul_2, const_i32_3);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, 8);
    rocke_value_t* mul_6 = rocke_b_mul(b, tid, const_i32_5);
    rocke_value_t* const_i32_7 = rocke_b_const_i32(b, DK);
    rocke_value_t* ew_row = rocke_b_div(b, mul_6, const_i32_7);
    int64_t ew_rstep = py::floordiv((BLOCK * 8), DK);
    for(int64_t p : py::range(py::floordiv(((N_CD + (8 * BLOCK)) - 1), (8 * BLOCK))))
    {
        rocke_value_t* const_i32_9 = rocke_b_const_i32(b, (p * BLOCK));
        rocke_value_t* vidx = rocke_b_add(b, tid, const_i32_9);
        rocke_region_t* sel_14{};
        if(py::mod(N_CD, (8 * BLOCK)) != 0)
        {
            rocke_value_t* const_i32_15 = rocke_b_const_i32(b, py::floordiv(N_CD, 8));
            rocke_value_t* cmp_gt_16 = rocke_b_cmp_gt(b, const_i32_15, vidx);
            rocke_if_t scf_if_17 = rocke_b_scf_if(b, cmp_gt_16);
            sel_14 = scf_if_17.then_region;
        }
        else
        {
            sel_14 = nullptr;
        }
        rocke_region_t* guard = sel_14;
        if(guard != nullptr)
            rocke_b_region_enter(b, guard);
        {
            rocke_value_t* const_i32_18 = rocke_b_const_i32(b, (p * ew_rstep));
            rocke_value_t* row = rocke_b_add(b, ew_row, const_i32_18);
            rocke_value_t* const_i32_20 = rocke_b_const_i32(b, 8);
            rocke_value_t* off = rocke_b_mul(b, vidx, const_i32_20);
            std::vector<rocke_value_t*> g8
                = py__ChunkCtx_lds_get8_f32(ctx, ctx->g_lds, row, ew_col);
            std::vector<rocke_value_t*> k8
                = py__ChunkCtx_lds_get8_elem(ctx, ctx->k_lds, row, ew_col);
            std::vector<rocke_value_t*> q8
                = py__ChunkCtx_lds_get8_elem(ctx, ctx->q_lds, row, ew_col);
            std::vector<rocke_value_t*> gk8 = std::vector<rocke_value_t*>{};
            std::vector<rocke_value_t*> gq8 = std::vector<rocke_value_t*>{};
            for(int64_t j : py::range(8))
            {
                rocke_value_t* eg = py__ChunkCtx_ex2(ctx, py::at(g8, j));
                rocke_value_t* fmul_26 = rocke_b_fmul(b, py::at(k8, j), eg);
                gk8.push_back(fmul_26);
                rocke_value_t* fmul_27 = rocke_b_fmul(b, py::at(q8, j), scale);
                rocke_value_t* fmul_28 = rocke_b_fmul(b, fmul_27, eg);
                gq8.push_back(fmul_28);
            }
            py__LdsTileSink_gk_gq(sink, ctx, ch, row, ew_col, off, gk8, gq8);
        }
        if(guard != nullptr)
            rocke_b_region_leave(b);
    }
}

/* py: _emit_kt_slot (kda_chunkwise.py:996) */
void py__emit_kt_slot(const py_ChunkCtx_t* ctx,
                      const py_ChunkOffsets_t* ch,
                      std::variant<py_GlobalTileSink_t, py_LdsTileSink_t> sink,
                      rocke_value_t* vidx)
{
    rocke_ir_builder_t* b = ctx->b;
    int64_t C = ctx->C;
    const rocke_type_t* ELEM = ctx->ELEM;
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, 8);
    rocke_value_t* off = rocke_b_mul(b, vidx, const_i32_1);
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, C);
    rocke_value_t* dch = rocke_b_div(b, off, const_i32_3);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, C);
    rocke_value_t* r8 = rocke_b_mod(b, off, const_i32_5);
    rocke_value_t* glc
        = py__ChunkCtx_lds_get(ctx, ctx->gl_lds, std::vector<rocke_value_t*>{dch}, rocke_f32());
    std::vector<rocke_value_t*> vals;
    for(int64_t j : py::range(8))
    {
        rocke_value_t* const_i32_8 = rocke_b_const_i32(b, j);
        rocke_value_t* rj = rocke_b_add(b, r8, const_i32_8);
        rocke_value_t* lds_get_10
            = py__ChunkCtx_lds_get(ctx, ctx->k_lds, std::vector<rocke_value_t*>{rj, dch}, ELEM);
        rocke_value_t* kv = rocke_b_cast_to_f32(b, lds_get_10);
        rocke_value_t* gc = py__ChunkCtx_lds_get(
            ctx, ctx->g_lds, std::vector<rocke_value_t*>{rj, dch}, rocke_f32());
        rocke_value_t* fsub_13 = rocke_b_fsub(b, glc, gc);
        rocke_value_t* ex2_14 = py__ChunkCtx_ex2(ctx, fsub_13);
        rocke_value_t* fmul_15 = rocke_b_fmul(b, kv, ex2_14);
        rocke_value_t* cast_f32_to_16 = rocke_b_cast_f32_to(b, fmul_15, ELEM);
        vals.push_back(cast_f32_to_16);
    }
    if(std::holds_alternative<py_GlobalTileSink_t>(sink))
    {
        py_GlobalTileSink_t arg_17 = std::get<py_GlobalTileSink_t>(sink);
        py__GlobalTileSink_kt(&arg_17, ctx, ch, off, dch, r8, vals);
    }
    else if(std::holds_alternative<py_LdsTileSink_t>(sink))
    {
        py_LdsTileSink_t arg_18 = std::get<py_LdsTileSink_t>(sink);
        py__LdsTileSink_kt(&arg_18, ctx, ch, off, dch, r8, vals);
    }
}

/* py: _emit_idle_during_solve (kda_chunkwise.py:1245) */
void py__emit_idle_during_solve(const py_ChunkCtx_t* ctx,
                                const py_ChunkOffsets_t* ch,
                                std::variant<py_GlobalTileSink_t, py_LdsTileSink_t> sink)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* tid = ctx->tid;
    int64_t BLOCK = ctx->BLOCK;
    int64_t N_CD = ctx->N_CD;
    int64_t workers = (BLOCK - 64);
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, 64);
    rocke_value_t* wid = rocke_b_sub(b, tid, const_i32_1);
    int64_t n_kt = py::floordiv(N_CD, 8);
    for(int64_t i : py::range(py::floordiv(((n_kt + workers) - 1), workers)))
    {
        rocke_value_t* const_i32_3 = rocke_b_const_i32(b, (i * workers));
        rocke_value_t* vidx = rocke_b_add(b, wid, const_i32_3);
        rocke_value_t* const_i32_5 = rocke_b_const_i32(b, n_kt);
        rocke_value_t* cmp_gt_6 = rocke_b_cmp_gt(b, const_i32_5, vidx);
        rocke_if_t if_7 = rocke_b_scf_if(b, cmp_gt_6);
        rocke_b_region_enter(b, if_7.then_region);
        {
            py__emit_kt_slot(ctx, ch, sink, vidx);
        }
        rocke_b_region_leave(b);
    }
}

/* py: _emit_kt_all_waves (kda_chunkwise.py:1012) */
void py__emit_kt_all_waves(const py_ChunkCtx_t* ctx,
                           const py_ChunkOffsets_t* ch,
                           const py_LdsTileSink_t* sink)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_value_t* tid = ctx->tid;
    int64_t BLOCK = ctx->BLOCK;
    int64_t N_CD = ctx->N_CD;
    for(int64_t i : py::range(py::floordiv(N_CD, (8 * BLOCK))))
    {
        rocke_value_t* const_i32_1 = rocke_b_const_i32(b, (i * BLOCK));
        rocke_value_t* add_2 = rocke_b_add(b, tid, const_i32_1);
        py__emit_kt_slot(
            ctx, ch, std::variant<py_GlobalTileSink_t, py_LdsTileSink_t>(*(sink)), add_2);
    }
}

/* py: _apply_gate_fused (kda_chunkwise.py:630) */
rocke_value_t* py__apply_gate_fused(rocke_ir_builder_t* b,
                                    rocke_value_t* raw_g,
                                    rocke_value_t* a_log,
                                    rocke_value_t* dt_bias,
                                    rocke_value_t* head,
                                    rocke_value_t* col,
                                    double lower_bound,
                                    bool has_dt_bias,
                                    int64_t dk,
                                    const char* gate_kind)
{
    rocke_value_t* g = rocke_b_cast_to_f32(b, raw_g);
    rocke_value_t* x{};
    rocke_value_t* a{};
    if(py::eq(gate_kind, "gdn"))
    {
        x = g;
        if(has_dt_bias)
        {
            rocke_value_t* global_load_f32_2 = rocke_b_global_load_f32(b, dt_bias, head, 4);
            x = rocke_b_fadd(b, x, global_load_f32_2);
        }
        rocke_value_t* const_f32_4 = rocke_b_const_f32(b, 1.4426950408889634 /* LOG2E */);
        rocke_value_t* fmul_5 = rocke_b_fmul(b, x, const_f32_4);
        rocke_value_t* ex = rocke_b_exp2(b, fmul_5);
        rocke_value_t* const_f32_7 = rocke_b_const_f32(b, 1.0);
        rocke_value_t* fadd_8 = rocke_b_fadd(b, const_f32_7, ex);
        rocke_value_t* log2_9 = rocke_b_log2(b, fadd_8);
        rocke_value_t* const_f32_10 = rocke_b_const_f32(b, 0.6931471805599453 /* LN2 */);
        rocke_value_t* sp_small = rocke_b_fmul(b, log2_9, const_f32_10);
        rocke_value_t* const_f32_12 = rocke_b_const_f32(b, 20.0 /* SOFTPLUS_THRESHOLD */);
        rocke_value_t* fcmp_13 = rocke_b_fcmp(b, "ogt", x, const_f32_12);
        rocke_value_t* sp = rocke_b_select(b, fcmp_13, x, sp_small);
        a = rocke_b_global_load_f32(b, a_log, head, 4);
        rocke_value_t* const_f32_16 = rocke_b_const_f32(b, 1.4426950408889634 /* LOG2E */);
        rocke_value_t* fmul_17 = rocke_b_fmul(b, a, const_f32_16);
        rocke_value_t* exp2_18 = rocke_b_exp2(b, fmul_17);
        rocke_value_t* neg_expalog = rocke_b_fneg(b, exp2_18);
        return rocke_b_fmul(b, neg_expalog, sp);
    }
    if(has_dt_bias)
    {
        rocke_value_t* const_i32_21 = rocke_b_const_i32(b, dk);
        rocke_value_t* mul_22 = rocke_b_mul(b, head, const_i32_21);
        rocke_value_t* add_23 = rocke_b_add(b, mul_22, col);
        rocke_value_t* global_load_f32_24 = rocke_b_global_load_f32(b, dt_bias, add_23, 4);
        g = rocke_b_fadd(b, g, global_load_f32_24);
    }
    a = rocke_b_global_load_f32(b, a_log, head, 4);
    rocke_value_t* const_f32_27 = rocke_b_const_f32(b, 1.4426950408889634 /* LOG2E */);
    rocke_value_t* fmul_28 = rocke_b_fmul(b, const_f32_27, a);
    rocke_value_t* exp2_29 = rocke_b_exp2(b, fmul_28);
    x = rocke_b_fmul(b, exp2_29, g);
    rocke_value_t* const_f32_31 = rocke_b_const_f32(b, lower_bound);
    rocke_value_t* sigmoid_via_exp2_32 = rocke_sigmoid_via_exp2(b, x);
    return rocke_b_fmul(b, const_f32_31, sigmoid_via_exp2_32);
}

/* py: _reduce16_fadd (kda_chunkwise.py:614) */
rocke_value_t* py__reduce16_fadd(rocke_ir_builder_t* b, rocke_value_t* v)
{
    return rocke_butterfly_allreduce(
        b,
        v,
        [](rocke_ir_builder_t* b_, rocke_value_t* x_, rocke_value_t* y_, void*) -> rocke_value_t* {
            return rocke_b_fadd(b_, x_, y_);
        },
        nullptr,
        4);
}

/* py: _l2norm_scale8 (kda_chunkwise.py:621) */
rocke_value_t* py__l2norm_scale8(rocke_ir_builder_t* b, const std::vector<rocke_value_t*>& vals8)
{
    rocke_value_t* ss = rocke_b_const_f32(b, 0.0);
    for(rocke_value_t* x : vals8)
    {
        rocke_value_t* fmul_2 = rocke_b_fmul(b, x, x);
        ss = rocke_b_fadd(b, ss, fmul_2);
    }
    ss = py__reduce16_fadd(b, ss);
    rocke_value_t* const_f32_5 = rocke_b_const_f32(b, 1e-06);
    rocke_value_t* fadd_6 = rocke_b_fadd(b, ss, const_f32_5);
    return rocke_b_rsqrt(b, fadd_6);
}

/* py: _st (kda_chunkwise.py:174) */
void py__st(rocke_ir_builder_t* b,
            std::variant<py_LdsTile_t, rocke_value_t*> smem,
            rocke_value_t* value,
            int64_t n,
            const py::tuple<rocke_value_t*>& idx)
{
    if(std::holds_alternative<py_LdsTile_t>(smem))
    {
        std::vector<rocke_value_t*> idx_1;
        idx_1.insert(idx_1.end(), idx.begin(), idx.end());
        py_LdsTile_t arg_2 = std::get<py_LdsTile_t>(smem);
        rocke_value_t* index_3
            = py__LdsTile_index(&arg_2, b, py::tuple<rocke_value_t*>(idx_1.begin(), idx_1.end()));
        rocke_b_smem_store_vN(b,
                              std::get<py_LdsTile_t>(smem).pool,
                              std::vector<rocke_value_t*>{index_3}.data(),
                              (int)py::len(std::vector<rocke_value_t*>{index_3}),
                              value,
                              (int)n);
    }
    else
    {
        std::vector<rocke_value_t*> list_4 = std::vector<rocke_value_t*>(idx.begin(), idx.end());
        rocke_b_smem_store_vN(
            b, std::get<rocke_value_t*>(smem), list_4.data(), (int)py::len(list_4), value, (int)n);
    }
}

/* py: _emit_stage_commit (kda_chunkwise.py:1099) */
void py__emit_stage_commit(
    const py_ChunkCtx_t* ctx,
    std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      int64_t,
                                      rocke_value_t*,
                                      const char*>>,
               rocke_value_t*,
               rocke_value_t*> issued)
{
    rocke_ir_builder_t* b = ctx->b;
    std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                           rocke_value_t*,
                           rocke_value_t*,
                           rocke_value_t*,
                           int64_t,
                           rocke_value_t*,
                           const char*>>
        staged = std::get<0>(issued);
    rocke_value_t* beta = std::get<1>(issued);
    rocke_value_t* tile = std::get<2>(issued);
    rocke_gfx950_kda_chunk_prep_spec_t spec = ctx->spec;
    std::optional<py_RawTokenAddr_t> raw = ctx->raw;
    rocke_value_t* bh = nullptr;
    rocke_value_t* head = nullptr;
    if(!(!raw.has_value()))
    {
        bh = rocke_b_div(b, tile, (*raw).nc);
        head = rocke_b_mod(b, bh, (*raw).H);
    }
    for(const auto& item_3 : staged)
    {
        std::variant<py_LdsTile_t, rocke_value_t*> lds = std::get<0>(item_3);
        rocke_value_t* row = std::get<1>(item_3);
        rocke_value_t* col = std::get<2>(item_3);
        rocke_value_t* value = std::get<3>(item_3);
        int64_t n = std::get<4>(item_3);
        rocke_value_t* valid = std::get<5>(item_3);
        const char* kind = std::get<6>(item_3);
        rocke_region_t* sel_5{};
        if(valid != nullptr)
        {
            rocke_if_t scf_if_6 = rocke_b_scf_if(b, valid);
            sel_5 = scf_if_6.then_region;
        }
        else
        {
            sel_5 = nullptr;
        }
        if(sel_5 != nullptr)
            rocke_b_region_enter(b, sel_5);
        {
            if(py::eq(kind, "g") && (!(!raw.has_value())) && spec.fuse_gate)
            {
                rocke_value_t* gate{};
                int64_t j{};
                if(py::eq(spec.gate_kind, "gdn"))
                {
                    rocke_value_t* const_i32_7 = rocke_b_const_i32(b, 0);
                    gate = py__apply_gate_fused(b,
                                                value,
                                                (*raw).a_log,
                                                (*raw).dt_bias,
                                                head,
                                                const_i32_7,
                                                spec.lower_bound,
                                                spec.has_dt_bias,
                                                ctx->DK,
                                                "gdn");
                    for(int64_t j_9 : py::range(4))
                    {
                        j = j_9;
                        rocke_value_t* const_i32_11 = rocke_b_const_i32(b, j);
                        rocke_value_t* add_12 = rocke_b_add(b, col, const_i32_11);
                        std::vector<rocke_value_t*> idx_10;
                        idx_10.push_back(row);
                        idx_10.push_back(add_12);
                        py__st(b,
                               lds,
                               gate,
                               1,
                               py::tuple<rocke_value_t*>(idx_10.begin(), idx_10.end()));
                    }
                }
                else
                {
                    for(int64_t j_13 : py::range(4))
                    {
                        j = j_13;
                        rocke_value_t* raw_g = rocke_b_vec_extract(b, value, (int)j);
                        rocke_value_t* const_i32_15 = rocke_b_const_i32(b, j);
                        rocke_value_t* col_j = rocke_b_add(b, col, const_i32_15);
                        gate = py__apply_gate_fused(b,
                                                    raw_g,
                                                    (*raw).a_log,
                                                    (*raw).dt_bias,
                                                    head,
                                                    col_j,
                                                    spec.lower_bound,
                                                    spec.has_dt_bias,
                                                    ctx->DK,
                                                    spec.gate_kind);
                        std::vector<rocke_value_t*> idx_18;
                        idx_18.push_back(row);
                        idx_18.push_back(col_j);
                        py__st(b,
                               lds,
                               gate,
                               1,
                               py::tuple<rocke_value_t*>(idx_18.begin(), idx_18.end()));
                    }
                }
            }
            else if((py::eq(kind, "k") || py::eq(kind, "q")) && (!(!raw.has_value()))
                    && spec.fuse_qk_l2norm)
            {
                std::vector<rocke_value_t*> lst_19;
                for(int64_t j : py::range(8))
                {
                    rocke_value_t* vec_extract_20 = rocke_b_vec_extract(b, value, (int)j);
                    rocke_value_t* cast_to_f32_21 = rocke_b_cast_to_f32(b, vec_extract_20);
                    lst_19.push_back(cast_to_f32_21);
                }
                std::vector<rocke_value_t*> vals = lst_19;
                rocke_value_t* inv = py__l2norm_scale8(b, vals);
                std::vector<rocke_value_t*> lst_23;
                for(rocke_value_t* const& v : vals)
                {
                    rocke_value_t* fmul_24 = rocke_b_fmul(b, v, inv);
                    lst_23.push_back(fmul_24);
                }
                vals = lst_23;
                std::vector<rocke_value_t*> idx_25;
                idx_25.push_back(row);
                idx_25.push_back(col);
                std::vector<rocke_value_t*> lst_26;
                for(rocke_value_t* const& v : vals)
                {
                    rocke_value_t* cast_f32_to_27 = rocke_b_cast_f32_to(b, v, ctx->ELEM);
                    lst_26.push_back(cast_f32_to_27);
                }
                rocke_value_t* vec_pack_28
                    = rocke_b_vec_pack(b, lst_26.data(), (int)py::len(lst_26), ctx->ELEM);
                py__st(b,
                       lds,
                       vec_pack_28,
                       8,
                       py::tuple<rocke_value_t*>(idx_25.begin(), idx_25.end()));
            }
            else
            {
                std::vector<rocke_value_t*> idx_29;
                idx_29.push_back(row);
                idx_29.push_back(col);
                py__st(b, lds, value, n, py::tuple<rocke_value_t*>(idx_29.begin(), idx_29.end()));
            }
        }
        if(sel_5 != nullptr)
            rocke_b_region_leave(b);
    }
    if(spec.fuse_beta_sigmoid && (!(!raw.has_value())))
    {
        beta = rocke_sigmoid_via_exp2(b, beta);
    }
    rocke_value_t* const_i32_31 = rocke_b_const_i32(b, ctx->C);
    rocke_value_t* cmp_gt_32 = rocke_b_cmp_gt(b, const_i32_31, ctx->tid);
    rocke_if_t if_33 = rocke_b_scf_if(b, cmp_gt_32);
    rocke_b_region_enter(b, if_33.then_region);
    {
        std::vector<rocke_value_t*> idx_34;
        idx_34.push_back(ctx->tid);
        py__st(b, ctx->beta_lds, beta, 1, py::tuple<rocke_value_t*>(idx_34.begin(), idx_34.end()));
    }
    rocke_b_region_leave(b);
}

/* py: _emit_stage_issue (kda_chunkwise.py:1019) */
std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                  rocke_value_t*,
                                  rocke_value_t*,
                                  rocke_value_t*,
                                  int64_t,
                                  rocke_value_t*,
                                  const char*>>,
           rocke_value_t*,
           rocke_value_t*>
    py__emit_stage_issue(const py_ChunkCtx_t* ctx, const py_ChunkOffsets_t* ch)
{
    rocke_ir_builder_t* b = ctx->b;
    int64_t C = ctx->C;
    int64_t DK = ctx->DK;
    int64_t BLOCK = ctx->BLOCK;
    int64_t N_CD = ctx->N_CD;
    const rocke_type_t* ELEM = ctx->ELEM;
    rocke_value_t* tid = ctx->tid;
    rocke_value_t* tile_cd = ch->cd;
    rocke_value_t* tile_c = ch->c;
    rocke_value_t* tile = ch->tile;
    std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                           rocke_value_t*,
                           rocke_value_t*,
                           rocke_value_t*,
                           int64_t,
                           rocke_value_t*,
                           const char*>>
        staged;
    std::optional<py_RawTokenAddr_t> raw = ctx->raw;
    int64_t i{};
    rocke_value_t* vidx{};
    rocke_value_t* valid{};
    rocke_value_t* safe{};
    rocke_value_t* off{};
    rocke_value_t* row{};
    rocke_value_t* gidx{};
    for(int64_t i_1 : py::range(py::floordiv(((N_CD + (4 * BLOCK)) - 1), (4 * BLOCK))))
    {
        i = i_1;
        rocke_value_t* const_i32_2 = rocke_b_const_i32(b, (i * BLOCK));
        vidx = rocke_b_add(b, tid, const_i32_2);
        valid = nullptr;
        safe = vidx;
        if(py::mod(N_CD, (4 * BLOCK)) != 0)
        {
            rocke_value_t* const_i32_4 = rocke_b_const_i32(b, py::floordiv(N_CD, 4));
            valid = rocke_b_cmp_gt(b, const_i32_4, vidx);
            rocke_value_t* const_i32_6 = rocke_b_const_i32(b, (py::floordiv(N_CD, 4) - 1));
            safe = rocke_b_select(b, valid, vidx, const_i32_6);
        }
        rocke_value_t* const_i32_8 = rocke_b_const_i32(b, 4);
        off = rocke_b_mul(b, safe, const_i32_8);
        rocke_value_t* const_i32_10 = rocke_b_const_i32(b, DK);
        row = rocke_b_div(b, off, const_i32_10);
        rocke_value_t* const_i32_12 = rocke_b_const_i32(b, DK);
        rocke_value_t* col4 = rocke_b_mod(b, off, const_i32_12);
        if(!(!raw.has_value()))
        {
            rocke_value_t* gval{};
            if(py::eq(ctx->spec.gate_kind, "gdn"))
            {
                py_RawTokenAddr_t arg_14 = (*raw);
                rocke_value_t* a_off_15 = py__RawTokenAddr_a_off(&arg_14, tile, row);
                gval = rocke_b_global_load_f32(b, ctx->g_ptr, a_off_15, 4);
            }
            else
            {
                py_RawTokenAddr_t arg_17 = (*raw);
                gidx = py__RawTokenAddr_qk_off(&arg_17, tile, row, col4);
                gval = rocke_b_global_load_vN(b, ctx->g_ptr, gidx, ELEM, 4, 0);
            }
            staged.push_back(std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                        rocke_value_t*,
                                        rocke_value_t*,
                                        rocke_value_t*,
                                        int64_t,
                                        rocke_value_t*,
                                        const char*>{ctx->g_lds, row, col4, gval, 4, valid, "g"});
        }
        else
        {
            rocke_value_t* add_20 = rocke_b_add(b, tile_cd, off);
            rocke_value_t* global_load_vN_21
                = rocke_b_global_load_vN(b, ctx->g_ptr, add_20, rocke_f32(), 4, 0);
            staged.push_back(std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                        rocke_value_t*,
                                        rocke_value_t*,
                                        rocke_value_t*,
                                        int64_t,
                                        rocke_value_t*,
                                        const char*>{
                ctx->g_lds, row, col4, global_load_vN_21, 4, valid, nullptr});
        }
    }
    for(int64_t i_22 : py::range(py::floordiv(((N_CD + (8 * BLOCK)) - 1), (8 * BLOCK))))
    {
        i = i_22;
        rocke_value_t* const_i32_23 = rocke_b_const_i32(b, (i * BLOCK));
        vidx = rocke_b_add(b, tid, const_i32_23);
        valid = nullptr;
        safe = vidx;
        if(py::mod(N_CD, (8 * BLOCK)) != 0)
        {
            rocke_value_t* const_i32_25 = rocke_b_const_i32(b, py::floordiv(N_CD, 8));
            valid = rocke_b_cmp_gt(b, const_i32_25, vidx);
            rocke_value_t* const_i32_27 = rocke_b_const_i32(b, (py::floordiv(N_CD, 8) - 1));
            safe = rocke_b_select(b, valid, vidx, const_i32_27);
        }
        rocke_value_t* const_i32_29 = rocke_b_const_i32(b, 8);
        off = rocke_b_mul(b, safe, const_i32_29);
        rocke_value_t* const_i32_31 = rocke_b_const_i32(b, DK);
        row = rocke_b_div(b, off, const_i32_31);
        rocke_value_t* const_i32_33 = rocke_b_const_i32(b, DK);
        rocke_value_t* col = rocke_b_mod(b, off, const_i32_33);
        rocke_value_t* kval{};
        rocke_value_t* qval{};
        if(!(!raw.has_value()))
        {
            py_RawTokenAddr_t arg_35 = (*raw);
            gidx = py__RawTokenAddr_qk_off(&arg_35, tile, row, col);
            kval = rocke_b_global_load_vN(b, ctx->k_ptr, gidx, ELEM, 8, 0);
            qval = rocke_b_global_load_vN(b, ctx->q_ptr, gidx, ELEM, 8, 0);
        }
        else
        {
            gidx = rocke_b_add(b, tile_cd, off);
            kval = rocke_b_global_load_vN(b, ctx->k_ptr, gidx, ELEM, 8, 0);
            qval = rocke_b_global_load_vN(b, ctx->q_ptr, gidx, ELEM, 8, 0);
        }
        staged.push_back(std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    int64_t,
                                    rocke_value_t*,
                                    const char*>{ctx->k_lds, row, col, kval, 8, valid, "k"});
        staged.push_back(std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    int64_t,
                                    rocke_value_t*,
                                    const char*>{ctx->q_lds, row, col, qval, 8, valid, "q"});
    }
    rocke_value_t* bcol{};
    rocke_value_t* beta{};
    if(!(!raw.has_value()))
    {
        rocke_value_t* const_i32_42 = rocke_b_const_i32(b, C);
        rocke_value_t* cmp_gt_43 = rocke_b_cmp_gt(b, const_i32_42, tid);
        rocke_value_t* const_i32_44 = rocke_b_const_i32(b, (C - 1));
        bcol = rocke_b_select(b, cmp_gt_43, tid, const_i32_44);
        py_RawTokenAddr_t arg_46 = (*raw);
        rocke_value_t* beta_off_47 = py__RawTokenAddr_beta_off(&arg_46, tile, bcol);
        beta = rocke_b_global_load_f32(b, ctx->beta_ptr, beta_off_47, 4);
    }
    else
    {
        rocke_value_t* const_i32_49 = rocke_b_const_i32(b, C);
        rocke_value_t* cmp_gt_50 = rocke_b_cmp_gt(b, const_i32_49, tid);
        rocke_value_t* const_i32_51 = rocke_b_const_i32(b, (C - 1));
        bcol = rocke_b_select(b, cmp_gt_50, tid, const_i32_51);
        rocke_value_t* add_53 = rocke_b_add(b, tile_c, bcol);
        beta = rocke_b_global_load_f32(b, ctx->beta_ptr, add_53, 4);
    }
    return std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                             rocke_value_t*,
                                             rocke_value_t*,
                                             rocke_value_t*,
                                             int64_t,
                                             rocke_value_t*,
                                             const char*>>,
                      rocke_value_t*,
                      rocke_value_t*>{staged, beta, tile};
}

/* py: _emit_stage_inputs (kda_chunkwise.py:1169) */
void py__emit_stage_inputs(const py_ChunkCtx_t* ctx, const py_ChunkOffsets_t* ch)
{
    std::tuple<std::vector<std::tuple<std::variant<py_LdsTile_t, rocke_value_t*>,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      rocke_value_t*,
                                      int64_t,
                                      rocke_value_t*,
                                      const char*>>,
               rocke_value_t*,
               rocke_value_t*>
        emit_stage_issue_1 = py__emit_stage_issue(ctx, ch);
    py__emit_stage_commit(ctx, emit_stage_issue_1);
}

/* py: _emit_v_commit (kda_chunkwise.py:1228) */
void py__emit_v_commit(const py_ChunkCtx_t* ctx,
                       std::variant<py_LdsTile_t, rocke_value_t*> v_lds,
                       const std::vector<std::array<rocke_value_t*, 3>>& issued)
{
    rocke_ir_builder_t* b = ctx->b;
    int EV = ctx->spec.head_v;
    int64_t n_v = py::floordiv((ctx->C * EV), 8);
    for(const auto& item_1 : issued)
    {
        rocke_value_t* vidx = item_1[0];
        rocke_value_t* off = item_1[1];
        rocke_value_t* value = item_1[2];
        rocke_value_t* const_i32_2 = rocke_b_const_i32(b, n_v);
        rocke_value_t* cmp_gt_3 = rocke_b_cmp_gt(b, const_i32_2, vidx);
        rocke_if_t if_4 = rocke_b_scf_if(b, cmp_gt_3);
        rocke_b_region_enter(b, if_4.then_region);
        {
            rocke_value_t* const_i32_6 = rocke_b_const_i32(b, EV);
            rocke_value_t* div_7 = rocke_b_div(b, off, const_i32_6);
            rocke_value_t* const_i32_8 = rocke_b_const_i32(b, EV);
            rocke_value_t* mod_9 = rocke_b_mod(b, off, const_i32_8);
            std::vector<rocke_value_t*> idx_5;
            idx_5.push_back(div_7);
            idx_5.push_back(mod_9);
            py__st(b, v_lds, value, 8, py::tuple<rocke_value_t*>(idx_5.begin(), idx_5.end()));
        }
        rocke_b_region_leave(b);
    }
}

/* py: _emit_v_issue (kda_chunkwise.py:1201) */
std::vector<std::array<rocke_value_t*, 3>>
    py__emit_v_issue(const py_ChunkCtx_t* ctx, const py_ChunkOffsets_t* ch, rocke_value_t* v_ptr)
{
    rocke_ir_builder_t* b = ctx->b;
    int64_t C = ctx->C;
    int EV = ctx->spec.head_v;
    int64_t BLOCK = ctx->BLOCK;
    int64_t n_v = py::floordiv((C * EV), 8);
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, (C * EV));
    rocke_value_t* cv = rocke_b_mul(b, ch->tile, const_i32_1);
    std::vector<std::array<rocke_value_t*, 3>> issued;
    for(int64_t i : py::range(py::floordiv(((n_v + BLOCK) - 1), BLOCK)))
    {
        rocke_value_t* const_i32_3 = rocke_b_const_i32(b, (i * BLOCK));
        rocke_value_t* vidx = rocke_b_add(b, ctx->tid, const_i32_3);
        rocke_value_t* const_i32_5 = rocke_b_const_i32(b, n_v);
        rocke_value_t* cmp_gt_6 = rocke_b_cmp_gt(b, const_i32_5, vidx);
        rocke_value_t* const_i32_7 = rocke_b_const_i32(b, (n_v - 1));
        rocke_value_t* safe = rocke_b_select(b, cmp_gt_6, vidx, const_i32_7);
        rocke_value_t* const_i32_9 = rocke_b_const_i32(b, 8);
        rocke_value_t* off = rocke_b_mul(b, safe, const_i32_9);
        rocke_value_t* add_11 = rocke_b_add(b, cv, off);
        rocke_value_t* global_load_vN_12
            = rocke_b_global_load_vN(b, v_ptr, add_11, ctx->ELEM, 8, 0);
        issued.push_back(std::array<rocke_value_t*, 3>{vidx, off, global_load_vN_12});
    }
    return issued;
}

/* py: _ld (kda_chunkwise.py:167) */
rocke_value_t* py__ld(rocke_ir_builder_t* b,
                      std::variant<py_LdsTile_t, rocke_value_t*> smem,
                      const rocke_type_t* dtype,
                      int64_t n,
                      const py::tuple<rocke_value_t*>& idx)
{
    if(std::holds_alternative<py_LdsTile_t>(smem))
    {
        std::vector<rocke_value_t*> idx_2;
        idx_2.insert(idx_2.end(), idx.begin(), idx.end());
        py_LdsTile_t arg_3 = std::get<py_LdsTile_t>(smem);
        rocke_value_t* index_4
            = py__LdsTile_index(&arg_3, b, py::tuple<rocke_value_t*>(idx_2.begin(), idx_2.end()));
        std::vector<rocke_value_t*> indices_1;
        indices_1.push_back(index_4);
        return rocke_b_smem_load_vN(b,
                                    std::get<py_LdsTile_t>(smem).pool,
                                    indices_1.data(),
                                    (int)py::len(indices_1),
                                    dtype,
                                    (int)n);
    }
    std::vector<rocke_value_t*> indices_6;
    indices_6.insert(indices_6.end(), idx.begin(), idx.end());
    return rocke_b_smem_load_vN(b,
                                std::get<rocke_value_t*>(smem),
                                indices_6.data(),
                                (int)py::len(indices_6),
                                dtype,
                                (int)n);
}

/* py: _emit_chunk_tiles (kda_chunkwise.py:1272) */
void py__emit_chunk_tiles(const py_ChunkCtx_t* ctx,
                          rocke_value_t* tile,
                          std::variant<py_GlobalTileSink_t, py_LdsTileSink_t> sink,
                          rocke_value_t* v_ptr,
                          std::optional<std::variant<py_LdsTile_t, rocke_value_t*>> v_lds,
                          bool overlap_solve,
                          bool stage_inputs,
                          const char* fence)
{
    rocke_ir_builder_t* b = ctx->b;
    rocke_gfx950_kda_chunk_prep_spec_t spec = ctx->spec;
    int64_t C = ctx->C;
    int64_t DK = ctx->DK;
    int64_t BLOCK = ctx->BLOCK;
    int64_t CREF = ctx->CREF;
    [[maybe_unused]] int64_t HALF = ctx->HALF;
    int64_t N_CD = ctx->N_CD;
    const rocke_type_t* ELEM = ctx->ELEM;
    const rocke_mfma_atom_t* atom = ctx->atom;
    rocke_value_t* scale = ctx->scale;
    rocke_value_t* tid = ctx->tid;
    rocke_value_t* lane = ctx->lane;
    [[maybe_unused]] rocke_value_t* lane_m = ctx->lane_m;
    [[maybe_unused]] rocke_value_t* frag_k_off = ctx->frag_k_off;
    const rocke_mfma_atom_t* solve_atom
        = ((C == 16) ? rocke_mfma_atom("bf16", 16, 16, 32) : rocke_mfma_atom("bf16", 32, 32, 16));
    rocke_value_t* const_i32_1 = rocke_b_const_i32(b, solve_atom->m);
    rocke_value_t* solve_lane_m = rocke_b_mod(b, lane, const_i32_1);
    rocke_value_t* const_i32_3 = rocke_b_const_i32(b, solve_atom->m);
    rocke_value_t* div_4 = rocke_b_div(b, lane, const_i32_3);
    rocke_value_t* const_i32_5 = rocke_b_const_i32(b, solve_atom->a_per_lane);
    rocke_value_t* solve_frag_k_off = rocke_b_mul(b, div_4, const_i32_5);
    std::variant<py_LdsTile_t, rocke_value_t*> g_lds = ctx->g_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> k_lds = ctx->k_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> q_lds = ctx->q_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> x_lds = ctx->x_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> y_lds = ctx->y_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> xq_lds = ctx->xq_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> m_lds = ctx->m_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> a_lds = ctx->a_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> qk_lds = ctx->qk_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> tb_lds = ctx->tb_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> zs_lds = ctx->zs_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> beta_lds = ctx->beta_lds;
    std::variant<py_LdsTile_t, rocke_value_t*> gl_lds = ctx->gl_lds;
    rocke_value_t* c_log2e = ctx->c_log2e;
    py_ChunkOffsets_t chunkoffsets_7{};
    py__ChunkOffsets___init__(&chunkoffsets_7, ctx, tile);
    py_ChunkOffsets_t ch = chunkoffsets_7;
    std::optional<std::vector<std::array<rocke_value_t*, 3>>> v_issued
        = std::optional<std::vector<std::array<rocke_value_t*, 3>>>();
    if(stage_inputs)
    {
        py__emit_stage_inputs(ctx, &ch);
        rocke_b_sync_lds_only_fence(b, fence);
    }
    int64_t NG = ctx->NG;
    int64_t GROUP = ctx->GROUP;
    rocke_value_t* const_i32_8 = rocke_b_const_i32(b, DK);
    rocke_value_t* d_ch = rocke_b_mod(b, tid, const_i32_8);
    rocke_value_t* const_i32_10 = rocke_b_const_i32(b, DK);
    rocke_value_t* grp = rocke_b_div(b, tid, const_i32_10);
    rocke_value_t* const_i32_12 = rocke_b_const_i32(b, GROUP);
    rocke_value_t* row0 = rocke_b_mul(b, grp, const_i32_12);
    rocke_value_t* acc = rocke_b_const_f32(b, 0.0);
    int64_t i{};
    rocke_value_t* rr{};
    for(int64_t i_15 : py::range(GROUP))
    {
        i = i_15;
        rocke_value_t* const_i32_16 = rocke_b_const_i32(b, i);
        rr = rocke_b_add(b, row0, const_i32_16);
        rocke_value_t* lds_get_18
            = py__ChunkCtx_lds_get(ctx, g_lds, std::vector<rocke_value_t*>{rr, d_ch}, rocke_f32());
        acc = rocke_b_fadd(b, acc, lds_get_18);
        std::vector<rocke_value_t*> idx_20;
        idx_20.push_back(rr);
        idx_20.push_back(d_ch);
        rocke_value_t* fmul_21 = rocke_b_fmul(b, acc, c_log2e);
        py__st(b, g_lds, fmul_21, 1, py::tuple<rocke_value_t*>(idx_20.begin(), idx_20.end()));
    }
    rocke_b_sync_lds_only_fence(b, fence);
    std::vector<rocke_value_t*> lst_22;
    for(int64_t j : py::range((NG - 1)))
    {
        rocke_value_t* const_i32_23 = rocke_b_const_i32(b, (((j + 1) * GROUP) - 1));
        rocke_value_t* lds_get_24 = py__ChunkCtx_lds_get(
            ctx, g_lds, std::vector<rocke_value_t*>{const_i32_23, d_ch}, rocke_f32());
        lst_22.push_back(lds_get_24);
    }
    std::vector<rocke_value_t*> totals = lst_22;
    if(NG > 2)
    {
        rocke_b_sync_lds_only_fence(b, fence);
    }
    rocke_value_t* off{};
    int64_t j{};
    for(int64_t i_25 : py::range(py::floordiv((C - GROUP), NG)))
    {
        i = i_25;
        int64_t base = (GROUP + (i * NG));
        rocke_value_t* const_i32_26 = rocke_b_const_i32(b, base);
        rr = rocke_b_add(b, const_i32_26, grp);
        off = py::at(totals, 0);
        for(int64_t j_28 : py::range(1, py::floordiv(base, GROUP)))
        {
            j = j_28;
            off = rocke_b_fadd(b, off, py::at(totals, j));
        }
        std::vector<rocke_value_t*> idx_30;
        idx_30.push_back(rr);
        idx_30.push_back(d_ch);
        rocke_value_t* lds_get_31
            = py__ChunkCtx_lds_get(ctx, g_lds, std::vector<rocke_value_t*>{rr, d_ch}, rocke_f32());
        rocke_value_t* fadd_32 = rocke_b_fadd(b, lds_get_31, off);
        py__st(b, g_lds, fadd_32, 1, py::tuple<rocke_value_t*>(idx_30.begin(), idx_30.end()));
    }
    rocke_b_sync_lds_only_fence(b, fence);
    rocke_value_t* const_i32_33 = rocke_b_const_i32(b, py::floordiv(DK, 4));
    rocke_value_t* cmp_gt_34 = rocke_b_cmp_gt(b, const_i32_33, tid);
    rocke_if_t if_35 = rocke_b_scf_if(b, cmp_gt_34);
    rocke_b_region_enter(b, if_35.then_region);
    {
        rocke_value_t* const_i32_36 = rocke_b_const_i32(b, 4);
        rocke_value_t* col4 = rocke_b_mul(b, tid, const_i32_36);
        std::vector<rocke_value_t*> lst_38;
        for(int64_t j : py::range(4))
        {
            rocke_value_t* const_i32_39 = rocke_b_const_i32(b, (C - 1));
            rocke_value_t* const_i32_40 = rocke_b_const_i32(b, j);
            rocke_value_t* add_41 = rocke_b_add(b, col4, const_i32_40);
            rocke_value_t* lds_get_42 = py__ChunkCtx_lds_get(
                ctx, g_lds, std::vector<rocke_value_t*>{const_i32_39, add_41}, rocke_f32());
            lst_38.push_back(lds_get_42);
        }
        std::vector<rocke_value_t*> gl = lst_38;
        std::vector<rocke_value_t*> idx_43;
        idx_43.push_back(col4);
        rocke_value_t* vec_pack_44 = rocke_b_vec_pack(b, gl.data(), (int)py::len(gl), rocke_f32());
        py__st(b, gl_lds, vec_pack_44, 4, py::tuple<rocke_value_t*>(idx_43.begin(), idx_43.end()));
        if(std::holds_alternative<py_GlobalTileSink_t>(sink))
        {
            std::vector<rocke_value_t*> lst_45;
            for(rocke_value_t* const& v : gl)
            {
                rocke_value_t* ex2_46 = py__ChunkCtx_ex2(ctx, v);
                lst_45.push_back(ex2_46);
            }
            py_GlobalTileSink_t arg_47 = std::get<py_GlobalTileSink_t>(sink);
            py__GlobalTileSink_dec(&arg_47, ctx, &ch, col4, lst_45);
        }
        else if(std::holds_alternative<py_LdsTileSink_t>(sink))
        {
            std::vector<rocke_value_t*> lst_48;
            for(rocke_value_t* const& v : gl)
            {
                rocke_value_t* ex2_49 = py__ChunkCtx_ex2(ctx, v);
                lst_48.push_back(ex2_49);
            }
            py_LdsTileSink_t arg_50 = std::get<py_LdsTileSink_t>(sink);
            py__LdsTileSink_dec(&arg_50, ctx, &ch, col4, lst_48);
        }
    }
    rocke_b_region_leave(b);
    if((v_ptr != nullptr) && (!(!v_lds.has_value())))
    {
        std::vector<std::array<rocke_value_t*, 3>> emit_v_issue_51
            = py__emit_v_issue(ctx, &ch, v_ptr);
        v_issued = std::optional<std::vector<std::array<rocke_value_t*, 3>>>(emit_v_issue_51);
    }
    rocke_value_t* const_i32_52 = rocke_b_const_i32(b, 8);
    rocke_value_t* mul_53 = rocke_b_mul(b, tid, const_i32_52);
    rocke_value_t* const_i32_54 = rocke_b_const_i32(b, DK);
    rocke_value_t* ew_col = rocke_b_mod(b, mul_53, const_i32_54);
    rocke_value_t* const_i32_56 = rocke_b_const_i32(b, 8);
    rocke_value_t* mul_57 = rocke_b_mul(b, tid, const_i32_56);
    rocke_value_t* const_i32_58 = rocke_b_const_i32(b, DK);
    rocke_value_t* ew_row = rocke_b_div(b, mul_57, const_i32_58);
    int64_t ew_rstep = py::floordiv((BLOCK * 8), DK);
    rocke_value_t* const_i32_60 = rocke_b_const_i32(b, CREF);
    std::vector<rocke_value_t*> gref8 = py__ChunkCtx_lds_get8_f32(ctx, g_lds, const_i32_60, ew_col);
    rocke_value_t* vidx{};
    rocke_value_t* row{};
    for(int64_t p : py::range(py::floordiv(((N_CD + (8 * BLOCK)) - 1), (8 * BLOCK))))
    {
        rocke_value_t* const_i32_62 = rocke_b_const_i32(b, (p * BLOCK));
        vidx = rocke_b_add(b, tid, const_i32_62);
        rocke_region_t* sel_67{};
        if(py::mod(N_CD, (8 * BLOCK)) != 0)
        {
            rocke_value_t* const_i32_68 = rocke_b_const_i32(b, py::floordiv(N_CD, 8));
            rocke_value_t* cmp_gt_69 = rocke_b_cmp_gt(b, const_i32_68, vidx);
            rocke_if_t scf_if_70 = rocke_b_scf_if(b, cmp_gt_69);
            sel_67 = scf_if_70.then_region;
        }
        else
        {
            sel_67 = nullptr;
        }
        rocke_region_t* guard = sel_67;
        if(guard != nullptr)
            rocke_b_region_enter(b, guard);
        {
            rocke_value_t* const_i32_71 = rocke_b_const_i32(b, (p * ew_rstep));
            row = rocke_b_add(b, ew_row, const_i32_71);
            rocke_value_t* const_i32_73 = rocke_b_const_i32(b, 8);
            off = rocke_b_mul(b, vidx, const_i32_73);
            std::vector<rocke_value_t*> g8 = py__ChunkCtx_lds_get8_f32(ctx, g_lds, row, ew_col);
            std::vector<rocke_value_t*> k8 = py__ChunkCtx_lds_get8_elem(ctx, k_lds, row, ew_col);
            std::vector<rocke_value_t*> q8 = py__ChunkCtx_lds_get8_elem(ctx, q_lds, row, ew_col);
            std::vector<rocke_value_t*> gk8 = std::vector<rocke_value_t*>{};
            std::vector<rocke_value_t*> gq8 = std::vector<rocke_value_t*>{};
            std::vector<rocke_value_t*> x8 = std::vector<rocke_value_t*>{};
            std::vector<rocke_value_t*> y8 = std::vector<rocke_value_t*>{};
            std::vector<rocke_value_t*> xq8 = std::vector<rocke_value_t*>{};
            for(int64_t j_78 : py::range(8))
            {
                j = j_78;
                rocke_value_t* gc = py::at(g8, j);
                rocke_value_t* kv = py::at(k8, j);
                rocke_value_t* qv = rocke_b_fmul(b, py::at(q8, j), scale);
                rocke_value_t* dref = rocke_b_fsub(b, gc, py::at(gref8, j));
                rocke_value_t* emr = py__ChunkCtx_ex2(ctx, dref);
                rocke_value_t* fsub_82 = rocke_b_fsub(b, py::at(gref8, j), gc);
                rocke_value_t* erm = py__ChunkCtx_ex2(ctx, fsub_82);
                if(!(std::holds_alternative<py_GlobalTileSink_t>(sink) ? false : true))
                {
                    rocke_value_t* eg = py__ChunkCtx_ex2(ctx, gc);
                    rocke_value_t* fmul_85 = rocke_b_fmul(b, kv, eg);
                    gk8.push_back(fmul_85);
                    rocke_value_t* fmul_86 = rocke_b_fmul(b, qv, eg);
                    gq8.push_back(fmul_86);
                }
                rocke_value_t* fmul_87 = rocke_b_fmul(b, kv, emr);
                x8.push_back(fmul_87);
                rocke_value_t* fmul_88 = rocke_b_fmul(b, kv, erm);
                y8.push_back(fmul_88);
                rocke_value_t* fmul_89 = rocke_b_fmul(b, qv, emr);
                xq8.push_back(fmul_89);
            }
            if(!(std::holds_alternative<py_GlobalTileSink_t>(sink) ? false : true))
            {
                if(std::holds_alternative<py_GlobalTileSink_t>(sink))
                {
                    py_GlobalTileSink_t arg_90 = std::get<py_GlobalTileSink_t>(sink);
                    py__GlobalTileSink_gk_gq(&arg_90, ctx, &ch, row, ew_col, off, gk8, gq8);
                }
                else if(std::holds_alternative<py_LdsTileSink_t>(sink))
                {
                    py_LdsTileSink_t arg_91 = std::get<py_LdsTileSink_t>(sink);
                    py__LdsTileSink_gk_gq(&arg_91, ctx, &ch, row, ew_col, off, gk8, gq8);
                }
            }
            py__ChunkCtx_lds_put8(ctx, x_lds, row, ew_col, x8);
            py__ChunkCtx_lds_put8(ctx, y_lds, row, ew_col, y8);
            py__ChunkCtx_lds_put8(ctx, xq_lds, row, ew_col, xq8);
        }
        if(guard != nullptr)
            rocke_b_region_leave(b);
    }
    rocke_b_sync_lds_only_fence(b, fence);
    bool panelized = atom->m < C;
    rocke_value_t* panel_row{};
    rocke_value_t* panel_col{};
    rocke_value_t* tile_lane_m{};
    rocke_value_t* tile_frag_k_off{};
    if(panelized)
    {
        rocke_value_t* const_i32_92 = rocke_b_const_i32(b, 64);
        rocke_value_t* wave = rocke_b_div(b, tid, const_i32_92);
        rocke_value_t* const_i32_94 = rocke_b_const_i32(b, py::ipow(py::floordiv(C, atom->m), 2));
        rocke_value_t* panel = rocke_b_mod(b, wave, const_i32_94);
        rocke_value_t* const_i32_96 = rocke_b_const_i32(b, py::floordiv(C, atom->n));
        rocke_value_t* panel_m = rocke_b_div(b, panel, const_i32_96);
        rocke_value_t* const_i32_98 = rocke_b_const_i32(b, py::floordiv(C, atom->n));
        rocke_value_t* panel_n = rocke_b_mod(b, panel, const_i32_98);
        rocke_value_t* const_i32_100 = rocke_b_const_i32(b, atom->m);
        panel_row = rocke_b_mul(b, panel_m, const_i32_100);
        rocke_value_t* const_i32_102 = rocke_b_const_i32(b, atom->n);
        panel_col = rocke_b_mul(b, panel_n, const_i32_102);
        rocke_value_t* const_i32_104 = rocke_b_const_i32(b, atom->m);
        tile_lane_m = rocke_b_mod(b, lane, const_i32_104);
        rocke_value_t* const_i32_106 = rocke_b_const_i32(b, atom->m);
        rocke_value_t* div_107 = rocke_b_div(b, lane, const_i32_106);
        rocke_value_t* const_i32_108 = rocke_b_const_i32(b, atom->a_per_lane);
        tile_frag_k_off = rocke_b_mul(b, div_107, const_i32_108);
    }
    else
    {
        rocke_value_t* const_i32_110 = rocke_b_const_i32(b, 0);
        panel_row = (const_i32_110);
        panel_col = (const_i32_110);
        rocke_value_t* const_i32_111 = rocke_b_const_i32(b, atom->m);
        tile_lane_m = rocke_b_mod(b, lane, const_i32_111);
        rocke_value_t* const_i32_113 = rocke_b_const_i32(b, atom->m);
        rocke_value_t* div_114 = rocke_b_div(b, lane, const_i32_113);
        rocke_value_t* const_i32_115 = rocke_b_const_i32(b, atom->a_per_lane);
        tile_frag_k_off = rocke_b_mul(b, div_114, const_i32_115);
    }
    rocke_value_t* col{};
    auto tile_output = [&](int64_t i) -> std::array<rocke_value_t*, 2> {
        const auto unpack_117 = py_adapt::mfma_lane_to_output(atom, b, lane, i);
        rocke_value_t* row = unpack_117[0];
        rocke_value_t* col = unpack_117[1];
        rocke_value_t* add_118 = rocke_b_add(b, panel_row, row);
        rocke_value_t* add_119 = rocke_b_add(b, panel_col, col);
        return std::array<rocke_value_t*, 2>{add_118, add_119};
    };
    rocke_value_t* kb{};
    int64_t ks{};
    auto cxc_mfma = [&](std::variant<py_LdsTile_t, rocke_value_t*> a_smem,
                        std::variant<py_LdsTile_t, rocke_value_t*> b_smem) -> rocke_value_t* {
        rocke_value_t* acc = py_adapt::mfma_zero_acc(atom, b);
        int64_t k_steps_120 = py_KdaChunkPrepSpec_k_steps(&spec);
        for(int64_t ks : py::range(k_steps_120))
        {
            rocke_value_t* const_i32_121 = rocke_b_const_i32(b, (ks * atom->k));
            rocke_value_t* kb = rocke_b_add(b, const_i32_121, tile_frag_k_off);
            rocke_value_t* add_124 = rocke_b_add(b, panel_row, tile_lane_m);
            std::vector<rocke_value_t*> idx_123;
            idx_123.push_back(add_124);
            idx_123.push_back(kb);
            rocke_value_t* av = py__ld(
                b, a_smem, ELEM, 8, py::tuple<rocke_value_t*>(idx_123.begin(), idx_123.end()));
            rocke_value_t* add_127 = rocke_b_add(b, panel_col, tile_lane_m);
            std::vector<rocke_value_t*> idx_126;
            idx_126.push_back(add_127);
            idx_126.push_back(kb);
            rocke_value_t* bv = py__ld(
                b, b_smem, ELEM, 8, py::tuple<rocke_value_t*>(idx_126.begin(), idx_126.end()));
            acc = py_adapt::mfma_emit(atom, b, av, bv, acc);
        }
        return acc;
    };
    rocke_value_t* acc_kk = cxc_mfma(x_lds, y_lds);
    rocke_value_t* acc_qk = cxc_mfma(xq_lds, y_lds);
    if((std::holds_alternative<py_GlobalTileSink_t>(sink) ? false : true))
    {
        rocke_b_sync_lds_only_fence(b, fence);
        py__emit_gk_gq_pass(ctx, &ch, &std::get<py_LdsTileSink_t>(sink));
    }
    if(!(!v_issued.has_value()))
    {
        py__emit_v_commit(ctx, (*v_lds), (*v_issued));
    }
    int64_t zs_zero_cols = ((C < solve_atom->k) ? ctx->PCB : C);
    int64_t n_vec_zs = py::floordiv((C * zs_zero_cols), 8);
    rocke_value_t* const_f32_131 = rocke_b_const_f32(b, 0.0);
    rocke_value_t* cast_f32_to_132 = rocke_b_cast_f32_to(b, const_f32_131, ELEM);
    rocke_value_t* zero8 = rocke_b_vec_pack(
        b,
        std::vector<rocke_value_t*>((size_t)std::max<int64_t>(0, 8), cast_f32_to_132).data(),
        (int)py::len(std::vector<rocke_value_t*>((size_t)std::max<int64_t>(0, 8), cast_f32_to_132)),
        ELEM);
    rocke_value_t* const_i32_134 = rocke_b_const_i32(b, n_vec_zs);
    rocke_value_t* cmp_gt_135 = rocke_b_cmp_gt(b, const_i32_134, tid);
    rocke_if_t if_136 = rocke_b_scf_if(b, cmp_gt_135);
    rocke_b_region_enter(b, if_136.then_region);
    {
        rocke_value_t* const_i32_137 = rocke_b_const_i32(b, 8);
        rocke_value_t* zoff = rocke_b_mul(b, tid, const_i32_137);
        rocke_value_t* const_i32_140 = rocke_b_const_i32(b, zs_zero_cols);
        rocke_value_t* div_141 = rocke_b_div(b, zoff, const_i32_140);
        rocke_value_t* const_i32_142 = rocke_b_const_i32(b, zs_zero_cols);
        rocke_value_t* mod_143 = rocke_b_mod(b, zoff, const_i32_142);
        std::vector<rocke_value_t*> idx_139;
        idx_139.push_back(div_141);
        idx_139.push_back(mod_143);
        py__st(b, zs_lds, zero8, 8, py::tuple<rocke_value_t*>(idx_139.begin(), idx_139.end()));
    }
    rocke_b_region_leave(b);
    if(ctx->PCB > C)
    {
        int64_t n_pad = py::floordiv((C * (ctx->PCB - C)), 8);
        rocke_value_t* poff{};
        rocke_value_t* const_i32_144 = rocke_b_const_i32(b, n_pad);
        rocke_value_t* cmp_gt_145 = rocke_b_cmp_gt(b, const_i32_144, tid);
        rocke_if_t if_146 = rocke_b_scf_if(b, cmp_gt_145);
        rocke_b_region_enter(b, if_146.then_region);
        {
            rocke_value_t* const_i32_147 = rocke_b_const_i32(b, 8);
            poff = rocke_b_mul(b, tid, const_i32_147);
            rocke_value_t* const_i32_150 = rocke_b_const_i32(b, (ctx->PCB - C));
            rocke_value_t* div_151 = rocke_b_div(b, poff, const_i32_150);
            rocke_value_t* const_i32_152 = rocke_b_const_i32(b, C);
            rocke_value_t* const_i32_153 = rocke_b_const_i32(b, (ctx->PCB - C));
            rocke_value_t* mod_154 = rocke_b_mod(b, poff, const_i32_153);
            rocke_value_t* add_155 = rocke_b_add(b, const_i32_152, mod_154);
            std::vector<rocke_value_t*> idx_149;
            idx_149.push_back(div_151);
            idx_149.push_back(add_155);
            py__st(b, tb_lds, zero8, 8, py::tuple<rocke_value_t*>(idx_149.begin(), idx_149.end()));
        }
        rocke_b_region_leave(b);
        if((std::holds_alternative<py_LdsTileSink_t>(sink)))
        {
            int64_t n_kt_pad = py::floordiv((DK * (ctx->PCB - C)), 8);
            for(int64_t i_156 : py::range(py::floordiv(((n_kt_pad + BLOCK) - 1), BLOCK)))
            {
                i = i_156;
                rocke_value_t* const_i32_157 = rocke_b_const_i32(b, (i * BLOCK));
                vidx = rocke_b_add(b, tid, const_i32_157);
                rocke_value_t* const_i32_159 = rocke_b_const_i32(b, n_kt_pad);
                rocke_value_t* cmp_gt_160 = rocke_b_cmp_gt(b, const_i32_159, vidx);
                rocke_if_t if_161 = rocke_b_scf_if(b, cmp_gt_160);
                rocke_b_region_enter(b, if_161.then_region);
                {
                    rocke_value_t* const_i32_162 = rocke_b_const_i32(b, 8);
                    poff = rocke_b_mul(b, vidx, const_i32_162);
                    rocke_value_t* const_i32_165 = rocke_b_const_i32(b, (ctx->PCB - C));
                    rocke_value_t* div_166 = rocke_b_div(b, poff, const_i32_165);
                    rocke_value_t* const_i32_167 = rocke_b_const_i32(b, C);
                    rocke_value_t* const_i32_168 = rocke_b_const_i32(b, (ctx->PCB - C));
                    rocke_value_t* mod_169 = rocke_b_mod(b, poff, const_i32_168);
                    rocke_value_t* add_170 = rocke_b_add(b, const_i32_167, mod_169);
                    std::vector<rocke_value_t*> idx_164;
                    idx_164.push_back(div_166);
                    idx_164.push_back(add_170);
                    py__st(b,
                           std::get<py_LdsTileSink_t>(sink).kt_lds,
                           zero8,
                           8,
                           py::tuple<rocke_value_t*>(idx_164.begin(), idx_164.end()));
                }
                rocke_b_region_leave(b);
            }
        }
    }
    rocke_region_t* sel_174{};
    if(panelized)
    {
        sel_174 = nullptr;
    }
    else
    {
        rocke_value_t* const_i32_175 = rocke_b_const_i32(b, 64);
        rocke_value_t* cmp_gt_176 = rocke_b_cmp_gt(b, const_i32_175, tid);
        rocke_if_t scf_if_177 = rocke_b_scf_if(b, cmp_gt_176);
        sel_174 = scf_if_177.then_region;
    }
    rocke_region_t* writer = sel_174;
    if(writer != nullptr)
        rocke_b_region_enter(b, writer);
    {
        for(int64_t i_178 : py::range(atom->c_per_lane))
        {
            i = i_178;
            std::array<rocke_value_t*, 2> tile_output_179 = tile_output(i);
            row = tile_output_179[0];
            col = tile_output_179[1];
            rocke_value_t* bet = py__ChunkCtx_lds_get(
                ctx, beta_lds, std::vector<rocke_value_t*>{row}, rocke_f32());
            rocke_value_t* cmp_gt_181 = rocke_b_cmp_gt(b, row, col);
            rocke_value_t* vec_extract_182 = rocke_b_vec_extract(b, acc_kk, (int)i);
            rocke_value_t* fmul_183 = rocke_b_fmul(b, bet, vec_extract_182);
            rocke_value_t* const_f32_184 = rocke_b_const_f32(b, 0.0);
            rocke_value_t* tp = rocke_b_select(b, cmp_gt_181, fmul_183, const_f32_184);
            std::vector<rocke_value_t*> idx_186;
            idx_186.push_back(row);
            idx_186.push_back(col);
            py__st(b, m_lds, tp, 1, py::tuple<rocke_value_t*>(idx_186.begin(), idx_186.end()));
            std::vector<rocke_value_t*> idx_187;
            idx_187.push_back(row);
            idx_187.push_back(col);
            rocke_value_t* cast_f32_to_188 = rocke_b_cast_f32_to(b, tp, ELEM);
            py__st(b,
                   tb_lds,
                   cast_f32_to_188,
                   1,
                   py::tuple<rocke_value_t*>(idx_187.begin(), idx_187.end()));
            std::vector<rocke_value_t*> idx_189;
            idx_189.push_back(row);
            idx_189.push_back(col);
            rocke_value_t* cmp_eq_190 = rocke_b_cmp_eq(b, row, col);
            rocke_value_t* const_f32_191 = rocke_b_const_f32(b, 0.0);
            rocke_value_t* select_192 = rocke_b_select(b, cmp_eq_190, bet, const_f32_191);
            py__st(
                b, a_lds, select_192, 1, py::tuple<rocke_value_t*>(idx_189.begin(), idx_189.end()));
            std::vector<rocke_value_t*> idx_193;
            idx_193.push_back(row);
            idx_193.push_back(col);
            rocke_value_t* const_i32_194 = rocke_b_const_i32(b, 1);
            rocke_value_t* add_195 = rocke_b_add(b, row, const_i32_194);
            rocke_value_t* cmp_gt_196 = rocke_b_cmp_gt(b, add_195, col);
            rocke_value_t* vec_extract_197 = rocke_b_vec_extract(b, acc_qk, (int)i);
            rocke_value_t* const_f32_198 = rocke_b_const_f32(b, 0.0);
            rocke_value_t* select_199
                = rocke_b_select(b, cmp_gt_196, vec_extract_197, const_f32_198);
            py__st(b,
                   qk_lds,
                   select_199,
                   1,
                   py::tuple<rocke_value_t*>(idx_193.begin(), idx_193.end()));
        }
    }
    if(writer != nullptr)
        rocke_b_region_leave(b);
    rocke_b_sync_lds_only_fence(b, fence);
    int BS = spec.tile.solve_block;
    int64_t NB = py::floordiv(C, BS);
    int64_t ks_solve = py::floordiv(((C + solve_atom->k) - 1), solve_atom->k);
    rocke_value_t* const_i32_200 = rocke_b_const_i32(b, 64);
    rocke_value_t* cmp_gt_201 = rocke_b_cmp_gt(b, const_i32_200, tid);
    rocke_if_t if_202 = rocke_b_scf_if(b, cmp_gt_201);
    rocke_b_region_enter(b, if_202.then_region);
    {
        for(int64_t bi : py::range(NB))
        {
            if(bi > 0)
            {
                rocke_b_s_waitcnt(b, -1, 0, -1);
                rocke_value_t* accu = py_adapt::mfma_zero_acc(solve_atom, b);
                for(int64_t ks_203 : py::range(ks_solve))
                {
                    ks = ks_203;
                    rocke_value_t* const_i32_204 = rocke_b_const_i32(b, (ks * solve_atom->k));
                    kb = rocke_b_add(b, const_i32_204, solve_frag_k_off);
                    std::vector<rocke_value_t*> idx_206;
                    idx_206.push_back(solve_lane_m);
                    idx_206.push_back(kb);
                    rocke_value_t* ld_207
                        = py__ld(b,
                                 tb_lds,
                                 ELEM,
                                 8,
                                 py::tuple<rocke_value_t*>(idx_206.begin(), idx_206.end()));
                    std::vector<rocke_value_t*> idx_208;
                    idx_208.push_back(solve_lane_m);
                    idx_208.push_back(kb);
                    rocke_value_t* ld_209
                        = py__ld(b,
                                 zs_lds,
                                 ELEM,
                                 8,
                                 py::tuple<rocke_value_t*>(idx_208.begin(), idx_208.end()));
                    accu = py_adapt::mfma_emit(solve_atom, b, ld_207, ld_209, accu);
                }
                if(solve_atom->m == 32)
                {
                    std::vector<int64_t> update_slots = py::range_list(
                        ((bi * 4) * py::floordiv(BS, 8)), (((bi + 1) * 4) * py::floordiv(BS, 8)));
                    for(int64_t i_210 : update_slots)
                    {
                        i = i_210;
                        const auto unpack_211
                            = py_adapt::mfma_lane_to_output(solve_atom, b, lane, i);
                        row = unpack_211[0];
                        col = unpack_211[1];
                        std::vector<rocke_value_t*> idx_212;
                        idx_212.push_back(row);
                        idx_212.push_back(col);
                        rocke_value_t* lds_get_213 = py__ChunkCtx_lds_get(
                            ctx, a_lds, std::vector<rocke_value_t*>{row, col}, rocke_f32());
                        rocke_value_t* vec_extract_214 = rocke_b_vec_extract(b, accu, (int)i);
                        rocke_value_t* fsub_215 = rocke_b_fsub(b, lds_get_213, vec_extract_214);
                        py__st(b,
                               a_lds,
                               fsub_215,
                               1,
                               py::tuple<rocke_value_t*>(idx_212.begin(), idx_212.end()));
                    }
                }
                else
                {
                    for(int64_t i_216 : py::range(solve_atom->c_per_lane))
                    {
                        i = i_216;
                        const auto unpack_217
                            = py_adapt::mfma_lane_to_output(solve_atom, b, lane, i);
                        row = unpack_217[0];
                        col = unpack_217[1];
                        rocke_value_t* const_i32_218 = rocke_b_const_i32(b, (bi * BS));
                        rocke_value_t* cmp_ge_219 = rocke_b_cmp_ge(b, row, const_i32_218);
                        rocke_if_t if_220 = rocke_b_scf_if(b, cmp_ge_219);
                        rocke_b_region_enter(b, if_220.then_region);
                        {
                            rocke_value_t* const_i32_221 = rocke_b_const_i32(b, ((bi + 1) * BS));
                            rocke_value_t* cmp_lt_222 = rocke_b_cmp_lt(b, row, const_i32_221);
                            rocke_if_t if_223 = rocke_b_scf_if(b, cmp_lt_222);
                            rocke_b_region_enter(b, if_223.then_region);
                            {
                                std::vector<rocke_value_t*> idx_224;
                                idx_224.push_back(row);
                                idx_224.push_back(col);
                                rocke_value_t* lds_get_225 = py__ChunkCtx_lds_get(
                                    ctx, a_lds, std::vector<rocke_value_t*>{row, col}, rocke_f32());
                                rocke_value_t* vec_extract_226
                                    = rocke_b_vec_extract(b, accu, (int)i);
                                rocke_value_t* fsub_227
                                    = rocke_b_fsub(b, lds_get_225, vec_extract_226);
                                py__st(b,
                                       a_lds,
                                       fsub_227,
                                       1,
                                       py::tuple<rocke_value_t*>(idx_224.begin(), idx_224.end()));
                            }
                            rocke_b_region_leave(b);
                        }
                        rocke_b_region_leave(b);
                    }
                }
                rocke_b_s_waitcnt(b, -1, 0, -1);
            }
            rocke_value_t* const_i32_228 = rocke_b_const_i32(b, C);
            rocke_value_t* cmp_gt_229 = rocke_b_cmp_gt(b, const_i32_228, lane);
            rocke_if_t if_230 = rocke_b_scf_if(b, cmp_gt_229);
            rocke_b_region_enter(b, if_230.then_region);
            {
                std::vector<rocke_value_t*> zblk;
                for(int64_t r : py::range((bi * BS), ((bi + 1) * BS)))
                {
                    rocke_value_t* cr = rocke_b_const_i32(b, r);
                    rocke_value_t* val = py__ChunkCtx_lds_get(
                        ctx, a_lds, std::vector<rocke_value_t*>{cr, lane}, rocke_f32());
                    for(int64_t j_233 : py::range((bi * BS), r))
                    {
                        j = j_233;
                        rocke_value_t* const_i32_234 = rocke_b_const_i32(b, j);
                        rocke_value_t* lds_get_235
                            = py__ChunkCtx_lds_get(ctx,
                                                   m_lds,
                                                   std::vector<rocke_value_t*>{cr, const_i32_234},
                                                   rocke_f32());
                        rocke_value_t* fmul_236
                            = rocke_b_fmul(b, lds_get_235, py::at(zblk, (j - (bi * BS))));
                        val = rocke_b_fsub(b, val, fmul_236);
                    }
                    zblk.push_back(val);
                    std::vector<rocke_value_t*> idx_238;
                    idx_238.push_back(cr);
                    idx_238.push_back(lane);
                    py__st(b,
                           a_lds,
                           val,
                           1,
                           py::tuple<rocke_value_t*>(idx_238.begin(), idx_238.end()));
                }
                if((bi + 1) < NB)
                {
                    for(int64_t h : py::range(py::floordiv(BS, 8)))
                    {
                        rocke_value_t* const_i32_239 = rocke_b_const_i32(b, ((bi * BS) + (h * 8)));
                        py__ChunkCtx_lds_put8(ctx,
                                              zs_lds,
                                              lane,
                                              const_i32_239,
                                              py::slice(zblk, (h * 8), ((h * 8) + 8)));
                    }
                }
            }
            rocke_b_region_leave(b);
        }
    }
    rocke_b_region_leave(b);
    if(overlap_solve)
    {
        rocke_value_t* const_i32_240 = rocke_b_const_i32(b, 64);
        rocke_value_t* cmp_ge_241 = rocke_b_cmp_ge(b, tid, const_i32_240);
        rocke_if_t if_242 = rocke_b_scf_if(b, cmp_ge_241);
        rocke_b_region_enter(b, if_242.then_region);
        {
            py__emit_idle_during_solve(ctx, &ch, sink);
        }
        rocke_b_region_leave(b);
    }
    rocke_b_sync_lds_only_fence(b, fence);
    int64_t n_vec_cc = py::floordiv((C * C), 8);
    auto store_cxc = [&](std::variant<py_LdsTile_t, rocke_value_t*> src,
                         std::function<void(const py_ChunkCtx_t*,
                                            const py_ChunkOffsets_t*,
                                            rocke_value_t*,
                                            rocke_value_t*,
                                            rocke_value_t*,
                                            std::vector<rocke_value_t*>)> hook) -> void {
        for(int64_t i : py::range(std::max<int64_t>(1, py::floordiv(n_vec_cc, BLOCK))))
        {
            rocke_value_t* const_i32_243 = rocke_b_const_i32(b, (i * BLOCK));
            rocke_value_t* vidx = rocke_b_add(b, tid, const_i32_243);
            rocke_value_t* const_i32_245 = rocke_b_const_i32(b, n_vec_cc);
            rocke_value_t* cmp_gt_246 = rocke_b_cmp_gt(b, const_i32_245, vidx);
            rocke_if_t if_247 = rocke_b_scf_if(b, cmp_gt_246);
            rocke_b_region_enter(b, if_247.then_region);
            {
                rocke_value_t* const_i32_248 = rocke_b_const_i32(b, 8);
                rocke_value_t* off = rocke_b_mul(b, vidx, const_i32_248);
                rocke_value_t* const_i32_250 = rocke_b_const_i32(b, C);
                rocke_value_t* row = rocke_b_div(b, off, const_i32_250);
                rocke_value_t* const_i32_252 = rocke_b_const_i32(b, C);
                rocke_value_t* col = rocke_b_mod(b, off, const_i32_252);
                std::vector<rocke_value_t*> lst_254;
                for(int64_t j : py::range(8))
                {
                    rocke_value_t* const_i32_255 = rocke_b_const_i32(b, j);
                    rocke_value_t* add_256 = rocke_b_add(b, col, const_i32_255);
                    rocke_value_t* lds_get_257 = py__ChunkCtx_lds_get(
                        ctx, src, std::vector<rocke_value_t*>{row, add_256}, rocke_f32());
                    lst_254.push_back(lds_get_257);
                }
                std::vector<rocke_value_t*> vals = lst_254;
                hook(ctx, &ch, off, row, col, vals);
            }
            rocke_b_region_leave(b);
        }
    };
    std::function<void(const py_ChunkCtx_t*,
                       const py_ChunkOffsets_t*,
                       rocke_value_t*,
                       rocke_value_t*,
                       rocke_value_t*,
                       std::vector<rocke_value_t*>)>
        hook_258
        = (std::holds_alternative<py_GlobalTileSink_t>(sink)
               ? std::function<void(const py_ChunkCtx_t*,
                                    const py_ChunkOffsets_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    std::vector<rocke_value_t*>)>(
                     [recv_ = &std::get<py_GlobalTileSink_t>(sink)](const py_ChunkCtx_t* a0_,
                                                                    const py_ChunkOffsets_t* a1_,
                                                                    rocke_value_t* a2_,
                                                                    rocke_value_t* a3_,
                                                                    rocke_value_t* a4_,
                                                                    std::vector<rocke_value_t*> a5_)
                         -> void { py__GlobalTileSink_a(recv_, a0_, a1_, a2_, a3_, a4_, a5_); })
               : std::function<void(const py_ChunkCtx_t*,
                                    const py_ChunkOffsets_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    std::vector<rocke_value_t*>)>(
                     [recv_ = &std::get<py_LdsTileSink_t>(sink)](const py_ChunkCtx_t* a0_,
                                                                 const py_ChunkOffsets_t* a1_,
                                                                 rocke_value_t* a2_,
                                                                 rocke_value_t* a3_,
                                                                 rocke_value_t* a4_,
                                                                 std::vector<rocke_value_t*> a5_)
                         -> void { py__LdsTileSink_a(recv_, a0_, a1_, a2_, a3_, a4_, a5_); }));
    store_cxc(a_lds, hook_258);
    std::function<void(const py_ChunkCtx_t*,
                       const py_ChunkOffsets_t*,
                       rocke_value_t*,
                       rocke_value_t*,
                       rocke_value_t*,
                       std::vector<rocke_value_t*>)>
        hook_259
        = (std::holds_alternative<py_GlobalTileSink_t>(sink)
               ? std::function<void(const py_ChunkCtx_t*,
                                    const py_ChunkOffsets_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    std::vector<rocke_value_t*>)>(
                     [recv_ = &std::get<py_GlobalTileSink_t>(sink)](const py_ChunkCtx_t* a0_,
                                                                    const py_ChunkOffsets_t* a1_,
                                                                    rocke_value_t* a2_,
                                                                    rocke_value_t* a3_,
                                                                    rocke_value_t* a4_,
                                                                    std::vector<rocke_value_t*> a5_)
                         -> void { py__GlobalTileSink_aqk(recv_, a0_, a1_, a2_, a3_, a4_, a5_); })
               : std::function<void(const py_ChunkCtx_t*,
                                    const py_ChunkOffsets_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    rocke_value_t*,
                                    std::vector<rocke_value_t*>)>(
                     [recv_ = &std::get<py_LdsTileSink_t>(sink)](const py_ChunkCtx_t* a0_,
                                                                 const py_ChunkOffsets_t* a1_,
                                                                 rocke_value_t* a2_,
                                                                 rocke_value_t* a3_,
                                                                 rocke_value_t* a4_,
                                                                 std::vector<rocke_value_t*> a5_)
                         -> void { py__LdsTileSink_aqk(recv_, a0_, a1_, a2_, a3_, a4_, a5_); }));
    store_cxc(qk_lds, hook_259);
    if(!overlap_solve)
    {
        py__emit_kt_all_waves(ctx, &ch, &std::get<py_LdsTileSink_t>(sink));
    }
}

/* py: g_elem_dtype (kda_chunkwise.py:438) */
std::string py_g_elem_dtype(const rocke_gfx950_kda_chunk_prep_spec_t* spec)
{
    if(py::eq(spec->gate_kind, "gdn"))
    {
        return std::string("f32");
    }
    return std::string(((spec->raw_inputs) ? spec->dtype : "f32"));
}

/* py: build_kda_chunk_prep (kda_chunkwise.py:1743) */
rocke_kernel_def_t* py_build_kda_chunk_prep(rocke_ir_builder_t* b,
                                            const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                                            const char* arch)
{
    std::tuple<bool, const char*> is_valid_spec_1 = py_is_valid_spec(spec, arch);
    bool ok = std::get<0>(is_valid_spec_1);
    const char* why = std::get<1>(is_valid_spec_1);
    if(!ok)
    {
        throw ckc::ValueError(std::string("invalid kda_chunk_prep spec for ") + py::str(arch) + ": "
                              + py::str(why));
    }
    const rocke_type_t* ELEM = DTYPE_IR_at(spec->dtype);
    rocke_gfx950_kda_tile_spec_t t = spec->tile;
    std::string kernel_name_2 = py_KdaChunkPrepSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_2).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", t.block_size);
    if(t.waves_per_eu != 0)
    {
        const auto& seq_4 = std::array<int, 2>{t.waves_per_eu, t.waves_per_eu};
        std::vector<int64_t> ints_3(seq_4.begin(), seq_4.end());
        rocke_attr_set_int_list(b,
                                &rocke_ir_builder_kernel(b)->attrs,
                                "waves_per_eu",
                                ints_3.data(),
                                (int)ints_3.size());
    }
    rocke_param_opts_t opts_5{};
    opts_5.readonly = true;
    opts_5.readonly_set = true;
    opts_5.align = 16;
    opts_5.align_set = true;
    rocke_value_t* q_ptr = rocke_b_param(b, "q_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_5);
    rocke_param_opts_t opts_7{};
    opts_7.readonly = true;
    opts_7.readonly_set = true;
    opts_7.align = 16;
    opts_7.align_set = true;
    rocke_value_t* k_ptr = rocke_b_param(b, "k_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_7);
    std::string _g_name = py_g_elem_dtype(spec);
    const rocke_type_t* g_elem
        = ((py::eq(_g_name, "f32")) ? rocke_f32() : DTYPE_IR_at((_g_name).c_str()));
    rocke_param_opts_t opts_10{};
    opts_10.readonly = true;
    opts_10.readonly_set = true;
    opts_10.align = 16;
    opts_10.align_set = true;
    rocke_value_t* g_ptr = rocke_b_param(b, "g_ptr", rocke_ptr_type(b, g_elem, "global"), &opts_10);
    rocke_param_opts_t opts_12{};
    opts_12.readonly = true;
    opts_12.readonly_set = true;
    opts_12.align = 4;
    opts_12.align_set = true;
    rocke_value_t* beta_ptr
        = rocke_b_param(b, "beta_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_12);
    rocke_param_opts_t opts_14{};
    opts_14.writeonly = true;
    opts_14.writeonly_set = true;
    opts_14.align = 16;
    opts_14.align_set = true;
    rocke_value_t* a_ptr = rocke_b_param(b, "a_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_14);
    rocke_param_opts_t opts_16{};
    opts_16.writeonly = true;
    opts_16.writeonly_set = true;
    opts_16.align = 16;
    opts_16.align_set = true;
    rocke_value_t* gk_ptr = rocke_b_param(b, "gk_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_16);
    rocke_param_opts_t opts_18{};
    opts_18.writeonly = true;
    opts_18.writeonly_set = true;
    opts_18.align = 16;
    opts_18.align_set = true;
    rocke_value_t* gq_ptr = rocke_b_param(b, "gq_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_18);
    rocke_param_opts_t opts_20{};
    opts_20.writeonly = true;
    opts_20.writeonly_set = true;
    opts_20.align = 16;
    opts_20.align_set = true;
    rocke_value_t* aqk_ptr
        = rocke_b_param(b, "aqk_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_20);
    rocke_param_opts_t opts_22{};
    opts_22.writeonly = true;
    opts_22.writeonly_set = true;
    opts_22.align = 16;
    opts_22.align_set = true;
    rocke_value_t* kt_ptr = rocke_b_param(b, "kt_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_22);
    rocke_param_opts_t opts_24{};
    opts_24.writeonly = true;
    opts_24.writeonly_set = true;
    opts_24.align = 16;
    opts_24.align_set = true;
    rocke_value_t* dec_ptr
        = rocke_b_param(b, "dec_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_24);
    rocke_param_opts_t opts_26 = {};
    rocke_value_t* scale = rocke_b_param(b, "scale", rocke_f32(), &opts_26);
    std::optional<py_RawTokenAddr_t> raw = std::optional<py_RawTokenAddr_t>();
    if(spec->raw_inputs)
    {
        rocke_param_opts_t opts_28{};
        opts_28.readonly = true;
        opts_28.readonly_set = true;
        opts_28.align = 4;
        opts_28.align_set = true;
        rocke_value_t* a_log_ptr
            = rocke_b_param(b, "a_log_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_28);
        rocke_param_opts_t opts_30{};
        opts_30.readonly = true;
        opts_30.readonly_set = true;
        opts_30.align = 4;
        opts_30.align_set = true;
        rocke_value_t* dt_bias_ptr
            = rocke_b_param(b, "dt_bias_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_30);
        rocke_param_opts_t opts_32 = {};
        [[maybe_unused]] rocke_value_t* batch = rocke_b_param(b, "batch", rocke_i32(), &opts_32);
        rocke_param_opts_t opts_34 = {};
        rocke_value_t* heads = rocke_b_param(b, "heads", rocke_i32(), &opts_34);
        rocke_param_opts_t opts_36 = {};
        rocke_value_t* tseq = rocke_b_param(b, "tseq", rocke_i32(), &opts_36);
        rocke_param_opts_t opts_38 = {};
        rocke_value_t* nc = rocke_b_param(b, "nc", rocke_i32(), &opts_38);
        py_RawTokenAddr_t rawtokenaddr_40{};
        py__RawTokenAddr___init__(&rawtokenaddr_40,
                                  b,
                                  heads,
                                  tseq,
                                  nc,
                                  t.chunk,
                                  spec->head_k,
                                  a_log_ptr,
                                  dt_bias_ptr,
                                  spec->kv_group);
        raw = std::optional<py_RawTokenAddr_t>(rawtokenaddr_40);
    }
    py_ChunkCtx_t chunkctx_41{};
    py__ChunkCtx___init__(&chunkctx_41,
                          b,
                          spec,
                          std::variant<std::array<rocke_value_t*, 5>,
                                       std::tuple<rocke_value_t*,
                                                  rocke_value_t*,
                                                  rocke_value_t*,
                                                  rocke_value_t*,
                                                  rocke_value_t*,
                                                  std::optional<py_RawTokenAddr_t>>>(
                              std::tuple<rocke_value_t*,
                                         rocke_value_t*,
                                         rocke_value_t*,
                                         rocke_value_t*,
                                         rocke_value_t*,
                                         std::optional<py_RawTokenAddr_t>>{
                                  q_ptr, k_ptr, g_ptr, beta_ptr, scale, raw}),
                          false);
    py_ChunkCtx_t ctx = chunkctx_41;
    py_GlobalTileSink_t globaltilesink_42{};
    py__GlobalTileSink___init__(
        &globaltilesink_42, a_ptr, gk_ptr, gq_ptr, aqk_ptr, kt_ptr, dec_ptr);
    py_GlobalTileSink_t sink = globaltilesink_42;
    rocke_value_t* block_id_x_43 = rocke_b_block_id_x(b);
    py__emit_chunk_tiles(&ctx,
                         block_id_x_43,
                         std::variant<py_GlobalTileSink_t, py_LdsTileSink_t>(sink),
                         nullptr,
                         std::optional<std::variant<py_LdsTile_t, rocke_value_t*>>(),
                         true,
                         true,
                         fence);
    rocke_b_ret(b);
    return rocke_ir_builder_kernel(b);
}

/* py: _check_scan_partition (kda_chunkwise.py:1956) */
std::tuple<bool, const char*> py__check_scan_partition(const rocke_mfma_atom_t* atom,
                                                       const rocke_gfx950_kda_tile_spec_t* t,
                                                       int64_t head_k,
                                                       int64_t head_v)
{
    int64_t waves = py_KdaTileSpec_num_waves(t);
    const int64_t expected_head_v = checked_mul64((int64_t)atom->m, waves);
    if(head_v != expected_head_v)
    {
        std::string e_2 = std::string("head_v (") + py::str(head_v)
                          + ") must equal scan atom.m * waves (" + py::str(atom->m) + " * "
                          + py::str(waves) + " = " + py::str(expected_head_v)
                          + "); each wave owns one row band of the state";
        return std::tuple<bool, const char*>{false, py::keep(e_2)};
    }
    if(py::mod(head_k, atom->n) != 0)
    {
        std::string e_3 = std::string("head_k (") + py::str(head_k)
                          + ") must be a multiple of the atom N extent (" + py::str(atom->n) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_3)};
    }
    const int64_t scan_chunk_plus_pad_cb = checked_add64((int64_t)t->chunk, (int64_t)t->pad_cb);
    if((t->chunk < atom->k) && (scan_chunk_plus_pad_cb < atom->k))
    {
        std::string e_4 = std::string("chunk + pad_cb (") + py::str(scan_chunk_plus_pad_cb)
                          + ") must cover scan MFMA K (" + py::str(atom->k) + ") for zero padding";
        return std::tuple<bool, const char*>{false, py::keep(e_4)};
    }
    if((atom->m != atom->n) || (py::mod(t->chunk, atom->m) != 0))
    {
        std::string e_5 = std::string("scan atom (") + py::str(atom->m) + "x" + py::str(atom->n)
                          + ") must be square and divide chunk (" + py::str(t->chunk)
                          + "); the chunk extent is tiled on both operand sides";
        return std::tuple<bool, const char*>{false, py::keep(e_5)};
    }
    return std::tuple<bool, const char*>{true, "ok"};
}

/* py: is_valid_fused_spec (kda_chunkwise.py:1931) */
std::tuple<bool, const char*>
    py_is_valid_fused_spec(const rocke_gfx950_kda_chunk_fused_spec_t* spec, const char* arch)
{
    if(spec == nullptr)
        return std::tuple<bool, const char*>{false, "kda_chunk_fused spec is NULL"};
    rocke_gfx950_kda_chunk_prep_spec_t prep_1 = py_KdaChunkFusedSpec_prep(spec);
    std::tuple<bool, const char*> is_valid_spec_2 = py__check_prep_geometry(&prep_1, arch);
    bool ok = std::get<0>(is_valid_spec_2);
    const char* why = std::get<1>(is_valid_spec_2);
    if(!ok)
    {
        return std::tuple<bool, const char*>{false, why};
    }
    rocke_gfx950_kda_tile_spec_t t = spec->tile;
    if(spec->overlay_lds && spec->prefetch_inputs)
    {
        return std::tuple<bool, const char*>{
            false,
            "overlay_lds aliases g/k/q/beta with live scan extras; set prefetch_inputs=False"};
    }
    if(spec->overlay_lds && (t.chunk != 32))
    {
        return std::tuple<bool, const char*>{
            false, "overlay_lds is only modeled for the C32 fused layout"};
    }
    const rocke_mfma_atom_t* scan_atom_3 = py_KdaChunkFusedSpec_scan_atom(spec);
    std::tuple<bool, const char*> check_scan_partition_4
        = py__check_scan_partition(scan_atom_3, &t, spec->head_k, spec->head_v);
    ok = std::get<0>(check_scan_partition_4);
    why = std::get<1>(check_scan_partition_4);
    if(!ok)
    {
        return std::tuple<bool, const char*>{false, why};
    }
    int64_t lds = py_KdaChunkFusedSpec_lds_bytes(spec);
    if(lds > LDS_LIMIT)
    {
        std::string e_6
            = std::string("LDS request ") + py::str(lds) + " B exceeds the 163840 B budget";
        return std::tuple<bool, const char*>{false, py::keep(e_6)};
    }
    return std::tuple<bool, const char*>{true, "ok"};
}

/* py: _emit_scan_body (kda_chunkwise.py:2245) */
std::vector<rocke_value_t*> py__emit_scan_body(const py_ScanCtx_t* sc,
                                               const std::vector<rocke_value_t*>& state,
                                               rocke_value_t* tile,
                                               const py_InputPrefetch_t* prefetch,
                                               const char* fence)
{
    rocke_ir_builder_t* b = sc->b;
    const rocke_mfma_atom_t* atom = sc->atom;
    rocke_value_t* lane_m = sc->lane_m;
    rocke_value_t* wrow = sc->wrow;
    int64_t CPL = sc->CPL;
    const rocke_type_t* ELEM = sc->ELEM;
    int64_t NC_T = sc->NC_T;
    rocke_value_t* srow = rocke_b_add(b, wrow, lane_m);
    std::optional<std::tuple<std::vector<std::tuple<rocke_value_t*,
                                                    rocke_value_t*,
                                                    rocke_value_t*,
                                                    rocke_value_t*,
                                                    int64_t,
                                                    rocke_value_t*,
                                                    const char*>>,
                             rocke_value_t*,
                             rocke_value_t*>>
        sel_3{};
    if(prefetch != nullptr)
    {
        std::tuple<std::vector<std::tuple<rocke_value_t*,
                                          rocke_value_t*,
                                          rocke_value_t*,
                                          rocke_value_t*,
                                          int64_t,
                                          rocke_value_t*,
                                          const char*>>,
                   rocke_value_t*,
                   rocke_value_t*>
            issue_4 = py__InputPrefetch_issue(prefetch);
        sel_3 = std::optional<std::tuple<std::vector<std::tuple<rocke_value_t*,
                                                                rocke_value_t*,
                                                                rocke_value_t*,
                                                                rocke_value_t*,
                                                                int64_t,
                                                                rocke_value_t*,
                                                                const char*>>,
                                         rocke_value_t*,
                                         rocke_value_t*>>(issue_4);
    }
    else
    {
        sel_3 = std::optional<std::tuple<std::vector<std::tuple<rocke_value_t*,
                                                                rocke_value_t*,
                                                                rocke_value_t*,
                                                                rocke_value_t*,
                                                                int64_t,
                                                                rocke_value_t*,
                                                                const char*>>,
                                         rocke_value_t*,
                                         rocke_value_t*>>();
    }
    std::optional<std::tuple<std::vector<std::tuple<rocke_value_t*,
                                                    rocke_value_t*,
                                                    rocke_value_t*,
                                                    rocke_value_t*,
                                                    int64_t,
                                                    rocke_value_t*,
                                                    const char*>>,
                             rocke_value_t*,
                             rocke_value_t*>>
        issued = sel_3;
    if(sc->C < atom->k)
    {
        int64_t pad = (atom->k - sc->C);
        int64_t n_pad = py::floordiv((sc->EV * pad), 8);
        for(int64_t p : py::range(py::floordiv(((n_pad + sc->BLOCK) - 1), sc->BLOCK)))
        {
            rocke_value_t* const_i32_5 = rocke_b_const_i32(b, (p * sc->BLOCK));
            rocke_value_t* vidx = rocke_b_add(b, sc->tid, const_i32_5);
            rocke_value_t* const_i32_7 = rocke_b_const_i32(b, n_pad);
            rocke_value_t* cmp_gt_8 = rocke_b_cmp_gt(b, const_i32_7, vidx);
            rocke_if_t if_9 = rocke_b_scf_if(b, cmp_gt_8);
            rocke_b_region_enter(b, if_9.then_region);
            {
                rocke_value_t* const_i32_10 = rocke_b_const_i32(b, 8);
                rocke_value_t* poff = rocke_b_mul(b, vidx, const_i32_10);
                rocke_value_t* const_i32_13 = rocke_b_const_i32(b, pad);
                rocke_value_t* div_14 = rocke_b_div(b, poff, const_i32_13);
                rocke_value_t* const_i32_15 = rocke_b_const_i32(b, sc->C);
                rocke_value_t* const_i32_16 = rocke_b_const_i32(b, pad);
                rocke_value_t* mod_17 = rocke_b_mod(b, poff, const_i32_16);
                rocke_value_t* add_18 = rocke_b_add(b, const_i32_15, mod_17);
                std::vector<rocke_value_t*> idx_12;
                idx_12.push_back(div_14);
                idx_12.push_back(add_18);
                rocke_value_t* const_f32_19 = rocke_b_const_f32(b, 0.0);
                rocke_value_t* cast_f32_to_20 = rocke_b_cast_f32_to(b, const_f32_19, ELEM);
                rocke_value_t* vec_pack_21 = rocke_b_vec_pack(
                    b,
                    std::vector<rocke_value_t*>((size_t)std::max<int64_t>(0, 8), cast_f32_to_20)
                        .data(),
                    (int)py::len(std::vector<rocke_value_t*>((size_t)std::max<int64_t>(0, 8),
                                                             cast_f32_to_20)),
                    ELEM);
                py__st(b,
                       sc->vn_lds,
                       vec_pack_21,
                       8,
                       py::tuple<rocke_value_t*>(idx_12.begin(), idx_12.end()));
            }
            rocke_b_region_leave(b);
        }
    }
    py__ScanCtx_publish_state(sc, state);
    rocke_b_sync_lds_only_fence(b, fence);
    if(!(atom->m == atom->n))
        throw ckc::ValueError(std::string("chunk-extent tiling needs a square atom"));
    auto cidx = [&](int64_t jt, rocke_value_t* col) -> rocke_value_t* {
        rocke_value_t* sel_24{};
        if(jt == 0)
        {
            sel_24 = col;
        }
        else
        {
            rocke_value_t* const_i32_25 = rocke_b_const_i32(b, (jt * atom->m));
            rocke_value_t* add_26 = rocke_b_add(b, const_i32_25, col);
            sel_24 = add_26;
        }
        return sel_24;
    };
    std::vector<rocke_value_t*> lst_27;
    for(int64_t jt : py::range(NC_T))
    {
        rocke_value_t* crow_28 = py__ScanCtx_crow(sc, jt, nullptr);
        rocke_value_t* acc_29 = py_adapt::mfma_zero_acc(atom, b);
        rocke_value_t* gemm_30
            = py__ScanCtx_gemm(sc, sc->stb_lds, srow, sc->gk_lds, crow_28, sc->KS_DK, acc_29);
        lst_27.push_back(gemm_30);
    }
    std::vector<rocke_value_t*> acc_z = lst_27;
    int64_t jt{};
    rocke_value_t* col{};
    rocke_value_t* row{};
    [[maybe_unused]] rocke_value_t* _{};
    for(int64_t jt_31 : py::range(NC_T))
    {
        jt = jt_31;
        for(int64_t grp : py::range(py::floordiv(CPL, 4)))
        {
            std::array<rocke_value_t*, 2> slot_32 = py__ScanCtx_slot(sc, (4 * grp));
            rocke_value_t* row0 = slot_32[0];
            col = slot_32[1];
            rocke_value_t* cg = cidx(jt, col);
            rocke_value_t* vvec{};
            if(!(!sc->v_lds.has_value()))
            {
                rocke_value_t* add_35 = rocke_b_add(b, wrow, row0);
                std::vector<rocke_value_t*> idx_34;
                idx_34.push_back(cg);
                idx_34.push_back(add_35);
                vvec = py__ld(b,
                              (*sc->v_lds),
                              ELEM,
                              4,
                              py::tuple<rocke_value_t*>(idx_34.begin(), idx_34.end()));
            }
            else
            {
                rocke_value_t* add_37 = rocke_b_add(b, wrow, row0);
                rocke_value_t* v_global_38 = py__ScanCtx_v_global(sc, tile, cg, add_37);
                vvec = rocke_b_global_load_vN(b, sc->v_ptr, v_global_38, ELEM, 4, 0);
            }
            for(int64_t j : py::range(4))
            {
                std::array<rocke_value_t*, 2> slot_40 = py__ScanCtx_slot(sc, ((4 * grp) + j));
                row = slot_40[0];
                _ = slot_40[1];
                rocke_value_t* vec_extract_41 = rocke_b_vec_extract(b, vvec, (int)j);
                rocke_value_t* cast_to_f32_42 = rocke_b_cast_to_f32(b, vec_extract_41);
                rocke_value_t* vec_extract_43
                    = rocke_b_vec_extract(b, py::at(acc_z, jt), (int)((4 * grp) + j));
                rocke_value_t* res = rocke_b_fsub(b, cast_to_f32_42, vec_extract_43);
                rocke_value_t* add_46 = rocke_b_add(b, wrow, row);
                std::vector<rocke_value_t*> idx_45;
                idx_45.push_back(add_46);
                idx_45.push_back(cg);
                rocke_value_t* cast_f32_to_47 = rocke_b_cast_f32_to(b, res, ELEM);
                py__st(b,
                       sc->vn_lds,
                       cast_f32_to_47,
                       1,
                       py::tuple<rocke_value_t*>(idx_45.begin(), idx_45.end()));
            }
        }
    }
    rocke_b_sync_lds_only_fence(b, fence);
    std::vector<rocke_value_t*> lst_48;
    for(int64_t jt : py::range(NC_T))
    {
        rocke_value_t* crow_49 = py__ScanCtx_crow(sc, jt, nullptr);
        rocke_value_t* acc_50 = py_adapt::mfma_zero_acc(atom, b);
        rocke_value_t* gemm_51
            = py__ScanCtx_gemm(sc, sc->vn_lds, srow, sc->ab_lds, crow_49, sc->KS_C, acc_50);
        lst_48.push_back(gemm_51);
    }
    std::vector<rocke_value_t*> acc_v = lst_48;
    rocke_b_sync_lds_only_fence(b, fence);
    int64_t i{};
    for(int64_t jt_52 : py::range(NC_T))
    {
        jt = jt_52;
        for(int64_t i_53 : py::range(CPL))
        {
            i = i_53;
            std::array<rocke_value_t*, 2> slot_54 = py__ScanCtx_slot(sc, i);
            row = slot_54[0];
            col = slot_54[1];
            rocke_value_t* add_56 = rocke_b_add(b, wrow, row);
            rocke_value_t* cidx_57 = cidx(jt, col);
            std::vector<rocke_value_t*> idx_55;
            idx_55.push_back(add_56);
            idx_55.push_back(cidx_57);
            rocke_value_t* vec_extract_58 = rocke_b_vec_extract(b, py::at(acc_v, jt), (int)i);
            rocke_value_t* cast_f32_to_59 = rocke_b_cast_f32_to(b, vec_extract_58, ELEM);
            py__st(b,
                   sc->vn_lds,
                   cast_f32_to_59,
                   1,
                   py::tuple<rocke_value_t*>(idx_55.begin(), idx_55.end()));
        }
    }
    rocke_b_sync_lds_only_fence(b, fence);
    if(prefetch != nullptr)
    {
        py__InputPrefetch_commit(prefetch, issued.value());
    }
    for(int64_t jt_60 : py::range(NC_T))
    {
        jt = jt_60;
        rocke_value_t* crow_61 = py__ScanCtx_crow(sc, jt, nullptr);
        rocke_value_t* acc_62 = py_adapt::mfma_zero_acc(atom, b);
        rocke_value_t* acc_o
            = py__ScanCtx_gemm(sc, sc->gq_lds, crow_61, sc->stb_lds, srow, sc->KS_DK, acc_62);
        rocke_value_t* crow_64 = py__ScanCtx_crow(sc, jt, nullptr);
        acc_o = py__ScanCtx_gemm(sc, sc->aqb_lds, crow_64, sc->vn_lds, srow, sc->KS_C, acc_o);
        for(int64_t i_66 : py::range(CPL))
        {
            i = i_66;
            std::array<rocke_value_t*, 2> slot_67 = py__ScanCtx_slot(sc, i);
            row = slot_67[0];
            col = slot_67[1];
            rocke_value_t* cidx_68 = cidx(jt, row);
            rocke_value_t* o_global_69 = py__ScanCtx_o_global(sc, tile, cidx_68, col, wrow);
            rocke_value_t* vec_extract_70 = rocke_b_vec_extract(b, acc_o, (int)i);
            rocke_value_t* cast_f32_to_71 = rocke_b_cast_f32_to(b, vec_extract_70, ELEM);
            rocke_b_global_store_vN(b, sc->o_ptr, o_global_69, cast_f32_to_71, 1, 0);
        }
    }
    std::vector<rocke_value_t*> new_state;
    for(int64_t ti : py::range(sc->NS))
    {
        std::vector<rocke_value_t*> scaled;
        for(int64_t i_72 : py::range(CPL))
        {
            i = i_72;
            std::array<rocke_value_t*, 2> slot_73 = py__ScanCtx_slot(sc, i);
            _ = slot_73[0];
            col = slot_73[1];
            rocke_value_t* const_i32_75 = rocke_b_const_i32(b, (ti * atom->n));
            rocke_value_t* add_76 = rocke_b_add(b, const_i32_75, col);
            std::vector<rocke_value_t*> idx_74;
            idx_74.push_back(add_76);
            rocke_value_t* ld_77 = py__ld(b,
                                          sc->dec_lds,
                                          rocke_f32(),
                                          1,
                                          py::tuple<rocke_value_t*>(idx_74.begin(), idx_74.end()));
            rocke_value_t* d = rocke_b_vec_extract(b, ld_77, 0);
            if(sc->dec_is_log)
            {
                d = sc->ex2(d);
            }
            rocke_value_t* vec_extract_80 = rocke_b_vec_extract(b, py::at(state, ti), (int)i);
            rocke_value_t* fmul_81 = rocke_b_fmul(b, vec_extract_80, d);
            scaled.push_back(fmul_81);
        }
        rocke_value_t* add_82 = rocke_b_add(b, wrow, lane_m);
        rocke_value_t* const_i32_83 = rocke_b_const_i32(b, (ti * atom->n));
        rocke_value_t* add_84 = rocke_b_add(b, const_i32_83, lane_m);
        rocke_value_t* vec_pack_85
            = rocke_b_vec_pack(b, scaled.data(), (int)py::len(scaled), rocke_f32());
        rocke_value_t* acc
            = py__ScanCtx_gemm(sc, sc->vn_lds, add_82, sc->kt_lds, add_84, sc->KS_C, vec_pack_85);
        new_state.push_back(acc);
    }
    rocke_b_sync_lds_only_fence(b, fence);
    return new_state;
}

/* py: build_kda_chunk_fused (kda_chunkwise.py:2437) */
rocke_kernel_def_t* py_build_kda_chunk_fused(rocke_ir_builder_t* b,
                                             const rocke_gfx950_kda_chunk_fused_spec_t* spec,
                                             const char* arch)
{
    std::tuple<bool, const char*> is_valid_fused_spec_1 = py_is_valid_fused_spec(spec, arch);
    bool ok = std::get<0>(is_valid_fused_spec_1);
    const char* why = std::get<1>(is_valid_fused_spec_1);
    if(!ok)
    {
        throw ckc::ValueError(std::string("invalid kda_chunk_fused spec for ") + py::str(arch)
                              + ": " + py::str(why));
    }
    rocke_gfx950_kda_chunk_prep_spec_t prep = py_KdaChunkFusedSpec_prep(spec);
    rocke_gfx950_kda_tile_spec_t t = spec->tile;
    int C = t.chunk;
    int DK = spec->head_k;
    int EV = spec->head_v;
    int BLOCK = t.block_size;
    const rocke_type_t* ELEM = DTYPE_IR_at(spec->dtype);
    const rocke_mfma_atom_t* atom = py_KdaChunkFusedSpec_scan_atom(spec);
    std::string kernel_name_4 = py_KdaChunkFusedSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_4).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", BLOCK);
    if(t.waves_per_eu != 0)
    {
        const auto& seq_6 = std::array<int, 2>{t.waves_per_eu, t.waves_per_eu};
        std::vector<int64_t> ints_5(seq_6.begin(), seq_6.end());
        rocke_attr_set_int_list(b,
                                &rocke_ir_builder_kernel(b)->attrs,
                                "waves_per_eu",
                                ints_5.data(),
                                (int)ints_5.size());
    }
    rocke_param_opts_t opts_7{};
    opts_7.readonly = true;
    opts_7.readonly_set = true;
    opts_7.align = 16;
    opts_7.align_set = true;
    rocke_value_t* q_ptr = rocke_b_param(b, "q_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_7);
    rocke_param_opts_t opts_9{};
    opts_9.readonly = true;
    opts_9.readonly_set = true;
    opts_9.align = 16;
    opts_9.align_set = true;
    rocke_value_t* k_ptr = rocke_b_param(b, "k_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_9);
    rocke_param_opts_t opts_11{};
    opts_11.readonly = true;
    opts_11.readonly_set = true;
    opts_11.align = 16;
    opts_11.align_set = true;
    rocke_value_t* g_ptr
        = rocke_b_param(b, "g_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_11);
    rocke_param_opts_t opts_13{};
    opts_13.readonly = true;
    opts_13.readonly_set = true;
    opts_13.align = 4;
    opts_13.align_set = true;
    rocke_value_t* beta_ptr
        = rocke_b_param(b, "beta_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_13);
    rocke_param_opts_t opts_15{};
    opts_15.readonly = true;
    opts_15.readonly_set = true;
    opts_15.align = 16;
    opts_15.align_set = true;
    rocke_value_t* v_ptr = rocke_b_param(b, "v_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_15);
    rocke_param_opts_t opts_17{};
    opts_17.writeonly = true;
    opts_17.writeonly_set = true;
    opts_17.align = 16;
    opts_17.align_set = true;
    rocke_value_t* o_ptr = rocke_b_param(b, "o_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_17);
    rocke_param_opts_t opts_19{};
    opts_19.readonly = true;
    opts_19.readonly_set = true;
    opts_19.align = 16;
    opts_19.align_set = true;
    rocke_value_t* h0_ptr
        = rocke_b_param(b, "h0_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_19);
    rocke_param_opts_t opts_21{};
    opts_21.writeonly = true;
    opts_21.writeonly_set = true;
    opts_21.align = 16;
    opts_21.align_set = true;
    rocke_value_t* ht_ptr
        = rocke_b_param(b, "ht_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_21);
    rocke_param_opts_t opts_23 = {};
    rocke_value_t* scale = rocke_b_param(b, "scale", rocke_f32(), &opts_23);
    rocke_param_opts_t opts_25 = {};
    rocke_value_t* nc = rocke_b_param(b, "nc", rocke_i32(), &opts_25);
    py_ChunkCtx_t chunkctx_27{};
    py__ChunkCtx___init__(&chunkctx_27,
                          b,
                          &prep,
                          std::variant<std::array<rocke_value_t*, 5>,
                                       std::tuple<rocke_value_t*,
                                                  rocke_value_t*,
                                                  rocke_value_t*,
                                                  rocke_value_t*,
                                                  rocke_value_t*,
                                                  std::optional<py_RawTokenAddr_t>>>(
                              std::array<rocke_value_t*, 5>{q_ptr, k_ptr, g_ptr, beta_ptr, scale}),
                          spec->overlay_lds);
    py_ChunkCtx_t ctx = chunkctx_27;
    std::variant<py_LdsTile_t, rocke_value_t*> kt_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> stb_lds{};
    std::variant<py_LdsTile_t, rocke_value_t*> vn_lds{};
    if(spec->overlay_lds)
    {
        kt_lds = std::variant<py_LdsTile_t, rocke_value_t*>((*ctx.kt_lds));
        stb_lds = std::variant<py_LdsTile_t, rocke_value_t*>((*ctx.stb_lds));
        vn_lds = std::variant<py_LdsTile_t, rocke_value_t*>((*ctx.vn_lds));
    }
    else
    {
        const auto& seq_29 = std::vector<int64_t>{DK, ((int64_t)C + t.pad_cb)};
        std::vector<int> ints_28(seq_29.begin(), seq_29.end());
        rocke_value_t* smem_alloc_30
            = rocke_b_smem_alloc(b,
                                 ELEM,
                                 ints_28.data(),
                                 (int)py::len(std::vector<int64_t>{DK, ((int64_t)C + t.pad_cb)}),
                                 "kt_s");
        kt_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_30);
        const auto& seq_32 = std::vector<int64_t>{EV, ((int64_t)DK + t.pad_dk)};
        std::vector<int> ints_31(seq_32.begin(), seq_32.end());
        rocke_value_t* smem_alloc_33
            = rocke_b_smem_alloc(b,
                                 ELEM,
                                 ints_31.data(),
                                 (int)py::len(std::vector<int64_t>{EV, ((int64_t)DK + t.pad_dk)}),
                                 "stb_s");
        stb_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_33);
        const auto& seq_35 = std::vector<int64_t>{EV, ((int64_t)C + t.pad_cb)};
        std::vector<int> ints_34(seq_35.begin(), seq_35.end());
        rocke_value_t* smem_alloc_36
            = rocke_b_smem_alloc(b,
                                 ELEM,
                                 ints_34.data(),
                                 (int)py::len(std::vector<int64_t>{EV, ((int64_t)C + t.pad_cb)}),
                                 "vn_s");
        vn_lds = std::variant<py_LdsTile_t, rocke_value_t*>(smem_alloc_36);
    }
    std::function<rocke_value_t*(rocke_value_t*)> ex2_37
        = std::function<rocke_value_t*(rocke_value_t*)>(
            [recv_ = &ctx](rocke_value_t* a0_) -> rocke_value_t* {
                return py__ChunkCtx_ex2(recv_, a0_);
            });
    py_ScanCtx_t scanctx_38{};
    py__ScanCtx___init__(&scanctx_38,
                         b,
                         atom,
                         C,
                         DK,
                         EV,
                         BLOCK,
                         ELEM,
                         std::array<std::variant<py_LdsTile_t, rocke_value_t*>, 6>{
                             ctx.x_lds, ctx.xq_lds, ctx.tb_lds, ctx.zs_lds, kt_lds, ctx.gl_lds},
                         stb_lds,
                         vn_lds,
                         v_ptr,
                         o_ptr,
                         ctx.tid,
                         ctx.lane,
                         true,
                         ex2_37,
                         (((ctx.PDK >= EV) && (BLOCK >= 512))
                              ? std::optional<std::variant<py_LdsTile_t, rocke_value_t*>>(ctx.y_lds)
                              : std::optional<std::variant<py_LdsTile_t, rocke_value_t*>>()),
                         rocke_gfx950_kda_iv_int(0),
                         std::optional<int64_t>(),
                         nullptr);
    py_ScanCtx_t sc = scanctx_38;
    std::array<std::variant<py_LdsTile_t, rocke_value_t*>, 5> tiles_for_sink_39
        = py__ScanCtx_tiles_for_sink(&sc);
    py_LdsTileSink_t ldstilesink_40{};
    py__LdsTileSink___init__(&ldstilesink_40,
                             tiles_for_sink_39[0],
                             tiles_for_sink_39[1],
                             tiles_for_sink_39[2],
                             tiles_for_sink_39[3],
                             tiles_for_sink_39[4]);
    py_LdsTileSink_t sink = ldstilesink_40;
    rocke_value_t* bh = rocke_b_block_id_x(b);
    rocke_value_t* const_i32_42 = rocke_b_const_i32(b, ((int64_t)EV * DK));
    rocke_value_t* state_base = rocke_b_mul(b, bh, const_i32_42);
    std::vector<rocke_value_t*> sel_46{};
    if(spec->has_initial_state)
    {
        std::vector<rocke_value_t*> load_state_47 = py__ScanCtx_load_state(&sc, h0_ptr, state_base);
        sel_46 = load_state_47;
    }
    else
    {
        std::vector<rocke_value_t*> zero_state_48 = py__ScanCtx_zero_state(&sc);
        sel_46 = zero_state_48;
    }
    std::vector<rocke_value_t*> s_init = sel_46;
    bool pf = spec->prefetch_inputs;
    if(pf)
    {
        rocke_value_t* mul_49 = rocke_b_mul(b, bh, nc);
        py_ChunkOffsets_t chunkoffsets_50{};
        py__ChunkOffsets___init__(&chunkoffsets_50, &ctx, mul_49);
        py__emit_stage_inputs(&ctx, &chunkoffsets_50);
        rocke_b_sync_lds_only_fence(b, fence);
    }
    rocke_value_t* const_i32_51 = rocke_b_const_i32(b, 0);
    rocke_value_t* const_i32_52 = rocke_b_const_i32(b, 1);
    std::vector<std::tuple<std::string, rocke_value_t*>> lst_53;
    for(int64_t ti : py::range(sc.NS))
    {
        std::string e_54 = std::string("s") + py::str(ti);
        lst_53.push_back(std::tuple<std::string, rocke_value_t*>{e_54, py::at(s_init, ti)});
    }
    std::vector<rocke_iter_arg_t> iter_args_55 = py_adapt::iter_args(lst_53);
    rocke_for_t loop = rocke_b_scf_for_iter(b,
                                            const_i32_51,
                                            nc,
                                            const_i32_52,
                                            iter_args_55.data(),
                                            (int)iter_args_55.size(),
                                            "chunk",
                                            false,
                                            false);
    rocke_b_region_enter(b, loop.body);
    {
        rocke_value_t* n = loop.iv;
        std::vector<rocke_value_t*> carried(loop.iter_vars, loop.iter_vars + loop.num_iter_vars);
        {
            rocke_value_t* mul_56 = rocke_b_mul(b, bh, nc);
            rocke_value_t* tile = rocke_b_add(b, mul_56, n);
            bool overlap = BLOCK >= 512;
            py__emit_chunk_tiles(&ctx,
                                 tile,
                                 std::variant<py_GlobalTileSink_t, py_LdsTileSink_t>(sink),
                                 ((!(!sc.v_lds.has_value())) ? v_ptr : nullptr),
                                 sc.v_lds,
                                 overlap,
                                 !pf,
                                 fence);
            if(spec->overlay_lds)
            {
                rocke_b_sync_lds_only_fence(b, fence);
            }
            std::optional<py_InputPrefetch_t> prefetch = std::optional<py_InputPrefetch_t>();
            if(pf)
            {
                rocke_value_t* const_i32_58 = rocke_b_const_i32(b, 1);
                rocke_value_t* nxt = rocke_b_add(b, n, const_i32_58);
                rocke_value_t* cmp_gt_60 = rocke_b_cmp_gt(b, nc, nxt);
                nxt = rocke_b_select(b, cmp_gt_60, nxt, n);
                rocke_value_t* mul_62 = rocke_b_mul(b, bh, nc);
                rocke_value_t* add_63 = rocke_b_add(b, mul_62, nxt);
                py_ChunkOffsets_t chunkoffsets_64{};
                py__ChunkOffsets___init__(&chunkoffsets_64, &ctx, add_63);
                py_InputPrefetch_t inputprefetch_65{};
                py__InputPrefetch___init__(&inputprefetch_65, &ctx, &chunkoffsets_64);
                prefetch = std::optional<py_InputPrefetch_t>(inputprefetch_65);
            }
            std::vector<rocke_value_t*> list_67
                = std::vector<rocke_value_t*>(carried.begin(), carried.end());
            std::vector<rocke_value_t*> emit_scan_body_68 = py__emit_scan_body(
                &sc, list_67, tile, (prefetch.has_value() ? &(*prefetch) : nullptr), fence);
            std::vector<rocke_value_t*> values_66;
            values_66.insert(values_66.end(), emit_scan_body_68.begin(), emit_scan_body_68.end());
            rocke_b_scf_yield(b, values_66.data(), (int)values_66.size());
        }
    }
    rocke_b_region_leave(b);
    if(spec->store_final_state)
    {
        py__ScanCtx_store_state(
            &sc,
            ht_ptr,
            state_base,
            std::vector<rocke_value_t*>(loop.op->results, loop.op->results + loop.op->num_results));
    }
    rocke_b_ret(b);
    return rocke_ir_builder_kernel(b);
}

/* py: kda_chunk_fused_grid (kda_chunkwise.py:2603) */
std::array<int64_t, 3>
    py_kda_chunk_fused_grid([[maybe_unused]] const rocke_gfx950_kda_chunk_fused_spec_t* spec,
                            int bh)
{
    return std::array<int64_t, 3>{(int64_t)bh, 1, 1};
}

/* py: is_valid_scan_spec (kda_chunkwise.py:2726) */
std::tuple<bool, const char*> py_is_valid_scan_spec(const rocke_gfx950_kda_chunk_scan_spec_t* spec,
                                                    const char* arch)
{
    if(spec == nullptr)
        return std::tuple<bool, const char*>{false, "kda_chunk_scan spec is NULL"};
    if(!py::eq(arch, "gfx950"))
    {
        std::string e_1 = std::string("unsupported arch ") + py::str(arch);
        return std::tuple<bool, const char*>{false, py::keep(e_1)};
    }
    if(spec->dtype == nullptr || !py::eq(spec->dtype, "bf16"))
    {
        std::string e_2 = std::string("unsupported dtype ") + py::str(spec->dtype);
        return std::tuple<bool, const char*>{false, py::keep(e_2)};
    }
    if(spec->head_k <= 0)
    {
        std::string e_head_k
            = std::string("head_k (") + py::str(spec->head_k) + ") must be positive";
        return std::tuple<bool, const char*>{false, py::keep(e_head_k)};
    }
    if(!(spec->value_splits == 1 || spec->value_splits == 2 || spec->value_splits == 4
         || spec->value_splits == 8))
    {
        std::string e_3 = std::string("value_splits must be one of (1, 2, 4, 8), got ")
                          + py::str(spec->value_splits);
        return std::tuple<bool, const char*>{false, py::keep(e_3)};
    }
    if(py::mod(spec->head_v, spec->value_splits) != 0)
    {
        std::string e_4 = std::string("head_v (") + py::str(spec->head_v)
                          + ") must divide evenly by value_splits (" + py::str(spec->value_splits)
                          + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_4)};
    }
    int64_t ev_slice = py::floordiv(spec->head_v, spec->value_splits);
    const rocke_mfma_atom_t* scan_atom_5 = py_KdaChunkScanSpec_scan_atom(spec);
    if(py::mod(ev_slice, scan_atom_5->n) != 0)
    {
        const rocke_mfma_atom_t* scan_atom_6 = py_KdaChunkScanSpec_scan_atom(spec);
        std::string e_7 = std::string("v slice (") + py::str(ev_slice)
                          + ") must divide scan atom n (" + py::str(scan_atom_6->n) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_7)};
    }
    rocke_gfx950_kda_tile_spec_t arg_8 = spec->tile;
    int64_t num_waves = py_KdaTileSpec_num_waves(&arg_8);
    const rocke_mfma_atom_t* scan_atom_10 = py_KdaChunkScanSpec_scan_atom(spec);
    const int64_t expected_ev = checked_mul64(num_waves, (int64_t)scan_atom_10->m);
    if(ev_slice != expected_ev)
    {
        const rocke_mfma_atom_t* scan_atom_11 = py_KdaChunkScanSpec_scan_atom(spec);
        std::string e_12 = std::string("v slice (") + py::str(ev_slice) + ") must equal waves ("
                           + py::str(num_waves) + ") * scan atom m (" + py::str(scan_atom_11->m)
                           + "); adjust block_size, scan_atom_m, or value_splits";
        return std::tuple<bool, const char*>{false, py::keep(e_12)};
    }
    rocke_gfx950_kda_tile_spec_t t = spec->tile;
    const rocke_mfma_atom_t* scan_atom_13 = py_KdaChunkScanSpec_scan_atom(spec);
    std::tuple<bool, const char*> check_scan_partition_14
        = py__check_scan_partition(scan_atom_13, &t, spec->head_k, ev_slice);
    bool ok = std::get<0>(check_scan_partition_14);
    const char* why = std::get<1>(check_scan_partition_14);
    if(!ok)
    {
        return std::tuple<bool, const char*>{false, why};
    }
    const int64_t scan_pdk = checked_add64((int64_t)spec->head_k, (int64_t)t.pad_dk);
    if(py::mod(scan_pdk, 8) != 0)
    {
        std::string e_15
            = std::string("padded head_k pitch (") + py::str(scan_pdk)
              + ") must be a multiple of 8 elements; the staging copies are ds_write_b128";
        return std::tuple<bool, const char*>{false, py::keep(e_15)};
    }
    const int64_t scan_pcb = checked_add64((int64_t)t.chunk, (int64_t)t.pad_cb);
    if(py::mod(scan_pcb, 8) != 0)
    {
        std::string e_16
            = std::string("padded chunk pitch (") + py::str(scan_pcb)
              + ") must be a multiple of 8 elements; the staging copies are ds_write_b128";
        return std::tuple<bool, const char*>{false, py::keep(e_16)};
    }
    // Zero waves make the v-slice equality hold for head_v == 0, and the slot
    // checks below take n_slot % block_size: refuse here, with the text of the
    // final head_v check, rather than divide by zero.
    if(t.block_size == 0)
    {
        std::string e_zero = std::string("head_v (") + py::str(spec->head_v)
                             + ") must be positive; block_size (" + py::str(t.block_size)
                             + ") must hold at least one wave of "
                             + py::str(py_KdaTileSpec_wave_size(&t)) + " threads";
        return std::tuple<bool, const char*>{false, py::keep(e_zero)};
    }
    {
        int rows = t.chunk;
        int cols = spec->head_k;
        int64_t n_slot = py::floordiv(checked_mul64((int64_t)rows, (int64_t)cols), 8);
        if((n_slot > t.block_size) && (py::mod(n_slot, t.block_size) != 0))
        {
            std::string e_17 = std::string("tile ") + py::str(rows) + "x" + py::str(cols)
                               + " needs " + py::str(n_slot) + " slots, not a multiple of "
                               + py::str(t.block_size);
            return std::tuple<bool, const char*>{false, py::keep(e_17)};
        }
    }
    {
        int rows = t.chunk;
        int cols = t.chunk;
        int64_t n_slot = py::floordiv(checked_mul64((int64_t)rows, (int64_t)cols), 8);
        if((n_slot > t.block_size) && (py::mod(n_slot, t.block_size) != 0))
        {
            std::string e_18 = std::string("tile ") + py::str(rows) + "x" + py::str(cols)
                               + " needs " + py::str(n_slot) + " slots, not a multiple of "
                               + py::str(t.block_size);
            return std::tuple<bool, const char*>{false, py::keep(e_18)};
        }
    }
    {
        int rows = spec->head_k;
        int cols = t.chunk;
        int64_t n_slot = py::floordiv(checked_mul64((int64_t)rows, (int64_t)cols), 8);
        if((n_slot > t.block_size) && (py::mod(n_slot, t.block_size) != 0))
        {
            std::string e_19 = std::string("tile ") + py::str(rows) + "x" + py::str(cols)
                               + " needs " + py::str(n_slot) + " slots, not a multiple of "
                               + py::str(t.block_size);
            return std::tuple<bool, const char*>{false, py::keep(e_19)};
        }
    }
    {
        const char* what = "C x DK";
        int64_t n = checked_mul64((int64_t)t.chunk, (int64_t)spec->head_k);
        if(py::mod(n, 8) != 0)
        {
            std::string e_20
                = py::str(what) + std::string(" tile (") + py::str(n)
                  + " elements) must be a multiple of 8; staging moves one 128-bit slot per thread";
            return std::tuple<bool, const char*>{false, py::keep(e_20)};
        }
    }
    {
        const char* what = "C x C";
        int64_t n = checked_mul64((int64_t)t.chunk, (int64_t)t.chunk);
        if(py::mod(n, 8) != 0)
        {
            std::string e_21
                = py::str(what) + std::string(" tile (") + py::str(n)
                  + " elements) must be a multiple of 8; staging moves one 128-bit slot per thread";
            return std::tuple<bool, const char*>{false, py::keep(e_21)};
        }
    }
    {
        const char* what = "DK x C";
        int64_t n = checked_mul64((int64_t)spec->head_k, (int64_t)t.chunk);
        if(py::mod(n, 8) != 0)
        {
            std::string e_22
                = py::str(what) + std::string(" tile (") + py::str(n)
                  + " elements) must be a multiple of 8; staging moves one 128-bit slot per thread";
            return std::tuple<bool, const char*>{false, py::keep(e_22)};
        }
    }
    if(py::mod(spec->head_k, 4) != 0)
    {
        std::string e_23
            = std::string("dec tile (") + py::str(spec->head_k)
              + ") must be a multiple of 4; it is staged as one fp32 4-vector per thread";
        return std::tuple<bool, const char*>{false, py::keep(e_23)};
    }
    const int64_t max_dec_elems = checked_mul64(4, (int64_t)t.block_size);
    if((int64_t)spec->head_k > max_dec_elems)
    {
        std::string e_24 = std::string("dec tile (") + py::str(spec->head_k)
                           + ") exceeds one guarded pass of " + py::str(max_dec_elems)
                           + " elements for block_size (" + py::str(t.block_size) + ")";
        return std::tuple<bool, const char*>{false, py::keep(e_24)};
    }
    if(spec->min_occupancy <= 0)
    {
        std::string e_25
            = std::string("min_occupancy (") + py::str(spec->min_occupancy) + ") must be positive";
        return std::tuple<bool, const char*>{false, py::keep(e_25)};
    }
    int64_t lds = py_KdaChunkScanSpec_lds_bytes(spec);
    int64_t budget = py::floordiv(LDS_LIMIT, spec->min_occupancy);
    if(lds > budget)
    {
        std::string e_27 = std::string("LDS request ") + py::str(lds) + " B exceeds the "
                           + py::str(budget) + " B budget for " + py::str(spec->min_occupancy)
                           + " workgroups per CU; the split path only pays for its tile traffic if "
                             "it keeps that occupancy";
        return std::tuple<bool, const char*>{false, py::keep(e_27)};
    }
    // The partition equality holds for head_v == 0 with zero waves (and for a
    // negative head_v with a negative block_size). Last, so every refusal a spec
    // already had keeps its text; same text as the Python validator.
    if(spec->head_v <= 0)
    {
        std::string e_pos = std::string("head_v (") + py::str(spec->head_v)
                            + ") must be positive; block_size (" + py::str(t.block_size)
                            + ") must hold at least one wave of "
                            + py::str(py_KdaTileSpec_wave_size(&t)) + " threads";
        return std::tuple<bool, const char*>{false, py::keep(e_pos)};
    }
    return std::tuple<bool, const char*>{true, "ok"};
}

/* py: build_kda_chunk_scan (kda_chunkwise.py:2819) */
rocke_kernel_def_t* py_build_kda_chunk_scan(rocke_ir_builder_t* b,
                                            const rocke_gfx950_kda_chunk_scan_spec_t* spec,
                                            const char* arch)
{
    std::tuple<bool, const char*> is_valid_scan_spec_1 = py_is_valid_scan_spec(spec, arch);
    bool ok = std::get<0>(is_valid_scan_spec_1);
    const char* why = std::get<1>(is_valid_scan_spec_1);
    if(!ok)
    {
        throw ckc::ValueError(std::string("invalid kda_chunk_scan spec for ") + py::str(arch) + ": "
                              + py::str(why));
    }
    rocke_gfx950_kda_tile_spec_t t = spec->tile;
    int C = t.chunk;
    int DK = spec->head_k;
    int EV = spec->head_v;
    int64_t ev_slice = py::floordiv(EV, spec->value_splits);
    int BLOCK = t.block_size;
    int64_t PDK = ((int64_t)DK + t.pad_dk);
    int64_t PCB = ((int64_t)C + t.pad_cb);
    const rocke_type_t* ELEM = DTYPE_IR_at(spec->dtype);
    const rocke_mfma_atom_t* atom = py_KdaChunkScanSpec_scan_atom(spec);
    std::string kernel_name_3 = py_KdaChunkScanSpec_kernel_name(spec);
    py_adapt::init_builder(b, (kernel_name_3).c_str());
    [[maybe_unused]] const char* fence = nullptr;
    int seq_guards_count = 0;
    [[maybe_unused]] int* seq_guards = &seq_guards_count;
    rocke_attr_set_int(b, &rocke_ir_builder_kernel(b)->attrs, "max_workgroup_size", BLOCK);
    if(t.waves_per_eu != 0)
    {
        const auto& seq_5 = std::array<int, 2>{t.waves_per_eu, t.waves_per_eu};
        std::vector<int64_t> ints_4(seq_5.begin(), seq_5.end());
        rocke_attr_set_int_list(b,
                                &rocke_ir_builder_kernel(b)->attrs,
                                "waves_per_eu",
                                ints_4.data(),
                                (int)ints_4.size());
    }
    rocke_param_opts_t opts_6{};
    opts_6.readonly = true;
    opts_6.readonly_set = true;
    opts_6.align = 16;
    opts_6.align_set = true;
    rocke_value_t* a_ptr = rocke_b_param(b, "a_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_6);
    rocke_param_opts_t opts_8{};
    opts_8.readonly = true;
    opts_8.readonly_set = true;
    opts_8.align = 16;
    opts_8.align_set = true;
    rocke_value_t* gk_ptr = rocke_b_param(b, "gk_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_8);
    rocke_param_opts_t opts_10{};
    opts_10.readonly = true;
    opts_10.readonly_set = true;
    opts_10.align = 16;
    opts_10.align_set = true;
    rocke_value_t* gq_ptr = rocke_b_param(b, "gq_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_10);
    rocke_param_opts_t opts_12{};
    opts_12.readonly = true;
    opts_12.readonly_set = true;
    opts_12.align = 16;
    opts_12.align_set = true;
    rocke_value_t* aqk_ptr
        = rocke_b_param(b, "aqk_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_12);
    rocke_param_opts_t opts_14{};
    opts_14.readonly = true;
    opts_14.readonly_set = true;
    opts_14.align = 16;
    opts_14.align_set = true;
    rocke_value_t* kt_ptr = rocke_b_param(b, "kt_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_14);
    rocke_param_opts_t opts_16{};
    opts_16.readonly = true;
    opts_16.readonly_set = true;
    opts_16.align = 16;
    opts_16.align_set = true;
    rocke_value_t* dec_ptr
        = rocke_b_param(b, "dec_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_16);
    rocke_param_opts_t opts_18{};
    opts_18.readonly = true;
    opts_18.readonly_set = true;
    opts_18.align = 16;
    opts_18.align_set = true;
    rocke_value_t* v_ptr = rocke_b_param(b, "v_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_18);
    rocke_param_opts_t opts_20{};
    opts_20.writeonly = true;
    opts_20.writeonly_set = true;
    opts_20.align = 16;
    opts_20.align_set = true;
    rocke_value_t* o_ptr = rocke_b_param(b, "o_ptr", rocke_ptr_type(b, ELEM, "global"), &opts_20);
    rocke_param_opts_t opts_22{};
    opts_22.readonly = true;
    opts_22.readonly_set = true;
    opts_22.align = 16;
    opts_22.align_set = true;
    rocke_value_t* h0_ptr
        = rocke_b_param(b, "h0_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_22);
    rocke_param_opts_t opts_24{};
    opts_24.writeonly = true;
    opts_24.writeonly_set = true;
    opts_24.align = 16;
    opts_24.align_set = true;
    rocke_value_t* ht_ptr
        = rocke_b_param(b, "ht_ptr", rocke_ptr_type(b, rocke_f32(), "global"), &opts_24);
    rocke_param_opts_t opts_26 = {};
    rocke_value_t* nc = rocke_b_param(b, "nc", rocke_i32(), &opts_26);
    std::optional<py_RawTokenAddr_t> io = std::optional<py_RawTokenAddr_t>();
    if(spec->token_major_io)
    {
        rocke_param_opts_t opts_28 = {};
        [[maybe_unused]] rocke_value_t* batch = rocke_b_param(b, "batch", rocke_i32(), &opts_28);
        rocke_param_opts_t opts_30 = {};
        rocke_value_t* heads = rocke_b_param(b, "heads", rocke_i32(), &opts_30);
        rocke_param_opts_t opts_32 = {};
        rocke_value_t* tseq = rocke_b_param(b, "tseq", rocke_i32(), &opts_32);
        py_RawTokenAddr_t rawtokenaddr_34{};
        py__RawTokenAddr___init__(&rawtokenaddr_34, b, heads, tseq, nc, C, DK, nullptr, nullptr, 1);
        io = std::optional<py_RawTokenAddr_t>(rawtokenaddr_34);
    }
    const auto& seq_36 = std::vector<int64_t>{C, PDK};
    std::vector<int> ints_35(seq_36.begin(), seq_36.end());
    rocke_value_t* gk_lds = rocke_b_smem_alloc(
        b, ELEM, ints_35.data(), (int)py::len(std::vector<int64_t>{C, PDK}), "gk_s");
    const auto& seq_39 = std::vector<int64_t>{C, PDK};
    std::vector<int> ints_38(seq_39.begin(), seq_39.end());
    rocke_value_t* gq_lds = rocke_b_smem_alloc(
        b, ELEM, ints_38.data(), (int)py::len(std::vector<int64_t>{C, PDK}), "gq_s");
    const auto& seq_42 = std::vector<int64_t>{C, PCB};
    std::vector<int> ints_41(seq_42.begin(), seq_42.end());
    rocke_value_t* ab_lds = rocke_b_smem_alloc(
        b, ELEM, ints_41.data(), (int)py::len(std::vector<int64_t>{C, PCB}), "a_s");
    const auto& seq_45 = std::vector<int64_t>{C, PCB};
    std::vector<int> ints_44(seq_45.begin(), seq_45.end());
    rocke_value_t* aqb_lds = rocke_b_smem_alloc(
        b, ELEM, ints_44.data(), (int)py::len(std::vector<int64_t>{C, PCB}), "aqk_s");
    const auto& seq_48 = std::vector<int64_t>{DK, PCB};
    std::vector<int> ints_47(seq_48.begin(), seq_48.end());
    rocke_value_t* kt_lds = rocke_b_smem_alloc(
        b, ELEM, ints_47.data(), (int)py::len(std::vector<int64_t>{DK, PCB}), "kt_s");
    rocke_value_t* dec_lds = rocke_b_smem_alloc(
        b, rocke_f32(), std::vector<int>{DK}.data(), (int)py::len(std::vector<int>{DK}), "dec_s");
    const auto& seq_52 = std::vector<int64_t>{ev_slice, PDK};
    std::vector<int> ints_51(seq_52.begin(), seq_52.end());
    rocke_value_t* stb_lds = rocke_b_smem_alloc(
        b, ELEM, ints_51.data(), (int)py::len(std::vector<int64_t>{ev_slice, PDK}), "stb_s");
    const auto& seq_55 = std::vector<int64_t>{ev_slice, PCB};
    std::vector<int> ints_54(seq_55.begin(), seq_55.end());
    rocke_value_t* vn_lds = rocke_b_smem_alloc(
        b, ELEM, ints_54.data(), (int)py::len(std::vector<int64_t>{ev_slice, PCB}), "vn_s");
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* const_i32_58 = rocke_b_const_i32(b, 64);
    rocke_value_t* lane = rocke_b_mod(b, tid, const_i32_58);
    rocke_value_t* wg = rocke_b_block_id_x(b);
    rocke_value_t* bh{};
    rocke_value_t* v_row_base{};
    if(spec->value_splits == 1)
    {
        bh = wg;
        v_row_base = rocke_b_const_i32(b, 0);
    }
    else
    {
        rocke_value_t* const_i32_62 = rocke_b_const_i32(b, spec->value_splits);
        bh = rocke_b_div(b, wg, const_i32_62);
        rocke_value_t* const_i32_64 = rocke_b_const_i32(b, spec->value_splits);
        rocke_value_t* v_split = rocke_b_mod(b, wg, const_i32_64);
        rocke_value_t* const_i32_66 = rocke_b_const_i32(b, ev_slice);
        v_row_base = rocke_b_mul(b, v_split, const_i32_66);
    }
    py_ScanCtx_t scanctx_68{};
    py__ScanCtx___init__(&scanctx_68,
                         b,
                         atom,
                         C,
                         DK,
                         ev_slice,
                         BLOCK,
                         ELEM,
                         std::array<std::variant<py_LdsTile_t, rocke_value_t*>, 6>{
                             gk_lds, gq_lds, ab_lds, aqb_lds, kt_lds, dec_lds},
                         std::variant<py_LdsTile_t, rocke_value_t*>(stb_lds),
                         std::variant<py_LdsTile_t, rocke_value_t*>(vn_lds),
                         v_ptr,
                         o_ptr,
                         tid,
                         lane,
                         false,
                         nullptr,
                         std::optional<std::variant<py_LdsTile_t, rocke_value_t*>>(),
                         rocke_gfx950_kda_iv_val(v_row_base),
                         std::optional<int64_t>(EV),
                         (io.has_value() ? &(*io) : nullptr));
    py_ScanCtx_t sc = scanctx_68;
    rocke_value_t* const_i32_69 = rocke_b_const_i32(b, ((int64_t)EV * DK));
    rocke_value_t* mul_70 = rocke_b_mul(b, bh, const_i32_69);
    rocke_value_t* const_i32_71 = rocke_b_const_i32(b, DK);
    rocke_value_t* mul_72 = rocke_b_mul(b, v_row_base, const_i32_71);
    rocke_value_t* state_base = rocke_b_add(b, mul_70, mul_72);
    std::vector<rocke_value_t*> sel_76{};
    if(spec->has_initial_state)
    {
        std::vector<rocke_value_t*> load_state_77 = py__ScanCtx_load_state(&sc, h0_ptr, state_base);
        sel_76 = load_state_77;
    }
    else
    {
        std::vector<rocke_value_t*> zero_state_78 = py__ScanCtx_zero_state(&sc);
        sel_76 = zero_state_78;
    }
    std::vector<rocke_value_t*> s_init = sel_76;
    auto stage = [&](rocke_value_t* src,
                     rocke_value_t* dst,
                     int64_t rows,
                     int64_t cols,
                     rocke_value_t* base) -> void {
        int64_t n_slot = py::floordiv((rows * cols), 8);
        for(int64_t i : py::range(std::max<int64_t>(1, py::floordiv(n_slot, BLOCK))))
        {
            rocke_value_t* const_i32_79 = rocke_b_const_i32(b, (i * BLOCK));
            rocke_value_t* vidx = rocke_b_add(b, tid, const_i32_79);
            rocke_region_t* sel_84{};
            if(n_slot >= BLOCK)
            {
                sel_84 = nullptr;
            }
            else
            {
                rocke_value_t* const_i32_85 = rocke_b_const_i32(b, n_slot);
                rocke_value_t* cmp_gt_86 = rocke_b_cmp_gt(b, const_i32_85, vidx);
                rocke_if_t scf_if_87 = rocke_b_scf_if(b, cmp_gt_86);
                sel_84 = scf_if_87.then_region;
            }
            rocke_region_t* guard = sel_84;
            if(guard != nullptr)
                rocke_b_region_enter(b, guard);
            {
                rocke_value_t* const_i32_88 = rocke_b_const_i32(b, 8);
                rocke_value_t* off = rocke_b_mul(b, vidx, const_i32_88);
                rocke_value_t* const_i32_90 = rocke_b_const_i32(b, cols);
                rocke_value_t* div_91 = rocke_b_div(b, off, const_i32_90);
                rocke_value_t* const_i32_92 = rocke_b_const_i32(b, cols);
                rocke_value_t* mod_93 = rocke_b_mod(b, off, const_i32_92);
                rocke_value_t* add_94 = rocke_b_add(b, base, off);
                rocke_value_t* global_load_vN_95
                    = rocke_b_global_load_vN(b, src, add_94, ELEM, 8, 0);
                rocke_b_smem_store_vN(b,
                                      dst,
                                      std::vector<rocke_value_t*>{div_91, mod_93}.data(),
                                      (int)py::len(std::vector<rocke_value_t*>{div_91, mod_93}),
                                      global_load_vN_95,
                                      8);
            }
            if(guard != nullptr)
                rocke_b_region_leave(b);
        }
    };
    rocke_value_t* const_i32_96 = rocke_b_const_i32(b, 0);
    rocke_value_t* const_i32_97 = rocke_b_const_i32(b, 1);
    std::vector<std::tuple<std::string, rocke_value_t*>> lst_98;
    for(int64_t ti : py::range(sc.NS))
    {
        std::string e_99 = std::string("s") + py::str(ti);
        lst_98.push_back(std::tuple<std::string, rocke_value_t*>{e_99, py::at(s_init, ti)});
    }
    std::vector<rocke_iter_arg_t> iter_args_100 = py_adapt::iter_args(lst_98);
    rocke_for_t loop = rocke_b_scf_for_iter(b,
                                            const_i32_96,
                                            nc,
                                            const_i32_97,
                                            iter_args_100.data(),
                                            (int)iter_args_100.size(),
                                            "chunk",
                                            false,
                                            false);
    rocke_b_region_enter(b, loop.body);
    {
        rocke_value_t* n = loop.iv;
        std::vector<rocke_value_t*> carried(loop.iter_vars, loop.iter_vars + loop.num_iter_vars);
        {
            rocke_value_t* mul_101 = rocke_b_mul(b, bh, nc);
            rocke_value_t* tile = rocke_b_add(b, mul_101, n);
            rocke_value_t* const_i32_103 = rocke_b_const_i32(b, ((int64_t)C * DK));
            rocke_value_t* cd = rocke_b_mul(b, tile, const_i32_103);
            rocke_value_t* const_i32_105 = rocke_b_const_i32(b, ((int64_t)C * C));
            rocke_value_t* cc = rocke_b_mul(b, tile, const_i32_105);
            stage(gk_ptr, gk_lds, C, DK, cd);
            stage(gq_ptr, gq_lds, C, DK, cd);
            stage(kt_ptr, kt_lds, DK, C, cd);
            stage(a_ptr, ab_lds, C, C, cc);
            stage(aqk_ptr, aqb_lds, C, C, cc);
            rocke_value_t* const_i32_107 = rocke_b_const_i32(b, py::floordiv(DK, 4));
            rocke_value_t* cmp_gt_108 = rocke_b_cmp_gt(b, const_i32_107, tid);
            rocke_if_t if_109 = rocke_b_scf_if(b, cmp_gt_108);
            rocke_b_region_enter(b, if_109.then_region);
            {
                rocke_value_t* const_i32_110 = rocke_b_const_i32(b, 4);
                rocke_value_t* col4 = rocke_b_mul(b, tid, const_i32_110);
                rocke_value_t* const_i32_112 = rocke_b_const_i32(b, DK);
                rocke_value_t* mul_113 = rocke_b_mul(b, tile, const_i32_112);
                rocke_value_t* add_114 = rocke_b_add(b, mul_113, col4);
                rocke_value_t* global_load_vN_115
                    = rocke_b_global_load_vN(b, dec_ptr, add_114, rocke_f32(), 4, 0);
                rocke_b_smem_store_vN(b,
                                      dec_lds,
                                      std::vector<rocke_value_t*>{col4}.data(),
                                      (int)py::len(std::vector<rocke_value_t*>{col4}),
                                      global_load_vN_115,
                                      4);
            }
            rocke_b_region_leave(b);
            rocke_b_sync_lds_only_fence(b, fence);
            std::vector<rocke_value_t*> list_117
                = std::vector<rocke_value_t*>(carried.begin(), carried.end());
            std::vector<rocke_value_t*> emit_scan_body_118
                = py__emit_scan_body(&sc, list_117, tile, nullptr, fence);
            std::vector<rocke_value_t*> values_116;
            values_116.insert(
                values_116.end(), emit_scan_body_118.begin(), emit_scan_body_118.end());
            rocke_b_scf_yield(b, values_116.data(), (int)values_116.size());
        }
    }
    rocke_b_region_leave(b);
    if(spec->store_final_state)
    {
        py__ScanCtx_store_state(
            &sc,
            ht_ptr,
            state_base,
            std::vector<rocke_value_t*>(loop.op->results, loop.op->results + loop.op->num_results));
    }
    rocke_b_ret(b);
    return rocke_ir_builder_kernel(b);
}

/* py: kda_chunk_scan_grid (kda_chunkwise.py:2996) */
std::array<int64_t, 3> py_kda_chunk_scan_grid(const rocke_gfx950_kda_chunk_scan_spec_t* spec,
                                              int bh)
{
    return std::array<int64_t, 3>{checked_mul64((int64_t)bh, (int64_t)spec->value_splits), 1, 1};
}

/* py: kda_chunk_prep_grid (kda_chunkwise.py:3021) */
std::array<int64_t, 3>
    py_kda_chunk_prep_grid([[maybe_unused]] const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                           int num_tiles)
{
    return std::array<int64_t, 3>{(int64_t)num_tiles, 1, 1};
}

/* py: _fused_lds_layout (kda_chunkwise.py:182) */
py::dict<std::string, int64_t>
    py__fused_lds_layout(int64_t head_k, int64_t head_v, const rocke_gfx950_kda_tile_spec_t* tile)
{
    const int64_t C = tile->chunk;
    const int64_t DK = head_k;
    const int64_t EV = head_v;
    const int64_t pdk = checked_add64(DK, tile->pad_dk);
    const int64_t pc = checked_add64(C, tile->pad_c);
    const int64_t pcb = checked_add64(C, tile->pad_cb);
    int64_t off = 0;
    auto take = [&](int64_t n) -> int64_t {
        int64_t o = off;
        off = checked_add64(off, n);
        return o;
    };
    py::dict<std::string, int64_t> dct_1;
    int64_t take_2 = take(checked_mul64(checked_mul64(2, C), pdk));
    dct_1.set(std::string("y"), take_2);
    int64_t take_3 = take(checked_mul64(checked_mul64(2, DK), pcb));
    dct_1.set(std::string("kt"), take_3);
    int64_t take_4 = take(checked_mul64(checked_mul64(2, C), pdk));
    dct_1.set(std::string("x"), take_4);
    int64_t take_5 = take(checked_mul64(checked_mul64(2, C), pdk));
    dct_1.set(std::string("xq"), take_5);
    int64_t take_6 = take(checked_mul64(checked_mul64(2, C), pcb));
    dct_1.set(std::string("tb"), take_6);
    int64_t take_7 = take(checked_mul64(checked_mul64(2, C), pcb));
    dct_1.set(std::string("zs"), take_7);
    int64_t take_8 = take(checked_mul64(4, DK));
    dct_1.set(std::string("gl"), take_8);
    py::dict<std::string, int64_t> lay = dct_1;
    int64_t tile_only = off;
    py::dict<std::string, int64_t> dct_9;
    int64_t take_10 = take(checked_mul64(checked_mul64(4, C), DK));
    dct_9.set(std::string("g"), take_10);
    int64_t take_11 = take(checked_mul64(checked_mul64(2, C), DK));
    dct_9.set(std::string("k"), take_11);
    int64_t take_12 = take(checked_mul64(checked_mul64(2, C), DK));
    dct_9.set(std::string("q"), take_12);
    int64_t take_13 = take(checked_mul64(checked_mul64(4, C), pc));
    dct_9.set(std::string("m"), take_13);
    int64_t take_14 = take(checked_mul64(checked_mul64(4, C), pc));
    dct_9.set(std::string("a"), take_14);
    int64_t take_15 = take(checked_mul64(checked_mul64(4, C), pc));
    dct_9.set(std::string("qk"), take_15);
    int64_t take_16 = take(checked_mul64(4, C));
    dct_9.set(std::string("beta"), take_16);
    for(const auto& kv_ : dct_9)
        lay.set(kv_.first, kv_.second);
    int64_t pool_end = off;
    int64_t stb_n = checked_mul64(checked_mul64(2, EV), pdk);
    int64_t vn_n = checked_mul64(checked_mul64(2, EV), pcb);
    lay.set(std::string("stb"), tile_only);
    lay.set(std::string("vn"), checked_add64(tile_only, stb_n));
    if(checked_add64(lay.at(std::string("vn")), vn_n) > pool_end)
    {
        throw ckc::ValueError(std::string("scan-only tiles (") + py::str(checked_add64(stb_n, vn_n))
                              + " B) exceed reusable tile-only region ("
                              + py::str((pool_end - tile_only)) + " B)");
    }
    off = pool_end;
    lay.set(std::string("pool"), off);
    return lay;
}

/* py: _scan_atom (kda_chunkwise.py:425) */
const rocke_mfma_atom_t* py__scan_atom(const rocke_gfx950_kda_tile_spec_t* tile,
                                       const rocke_mfma_atom_t* default_)
{
    if(tile->scan_atom_m == 0)
    {
        return default_;
    }
    py_adapt::mfma_atom_fn_t make = SCAN_ATOMS_get(tile->scan_atom_m, nullptr);
    if(make == nullptr)
    {
        throw ckc::ValueError(std::string("no bf16 atom with M/N extent ")
                              + py::str(tile->scan_atom_m) + "; have [16, 32]");
    }
    return make();
}

} // namespace

int rocke_gfx950_kda_tile_spec_wave_size(const rocke_gfx950_kda_tile_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return (int)py_KdaTileSpec_wave_size(self);
    });
}

int rocke_gfx950_kda_tile_spec_num_waves(const rocke_gfx950_kda_tile_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return (int)py_KdaTileSpec_num_waves(self);
    });
}

bool rocke_gfx950_kda_tile_spec_name_parts(const rocke_gfx950_kda_tile_spec_t* self,
                                           const char*** out,
                                           int* n_out)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(self == nullptr || out == nullptr || n_out == nullptr)
            return false;
        const auto res_ = py_KdaTileSpec_name_parts(self);
        py_adapt::own_out(res_, out, [](const auto& x) { return py_adapt::own_str(x); });
        *n_out = (int)res_.size();
        return true;
    });
}

const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_prep_spec_atom(const rocke_gfx950_kda_chunk_prep_spec_t* self)
{
    return py_adapt::no_throw<const rocke_mfma_atom_t*>(nullptr, [&]() -> const rocke_mfma_atom_t* {
        if(self == nullptr)
            return nullptr;
        return py_KdaChunkPrepSpec_atom(self);
    });
}

int rocke_gfx950_kda_chunk_prep_spec_k_steps(const rocke_gfx950_kda_chunk_prep_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return (int)py_KdaChunkPrepSpec_k_steps(self);
    });
}

int rocke_gfx950_kda_chunk_prep_spec_lds_bytes(const rocke_gfx950_kda_chunk_prep_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return checked_narrow_lds_int(py_KdaChunkPrepSpec_lds_bytes(self));
    });
}

rocke_status_t rocke_gfx950_kda_chunk_prep_spec_kernel_name(
    const rocke_gfx950_kda_chunk_prep_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(
        out, out_cap, [&]() -> std::string { return py_KdaChunkPrepSpec_kernel_name(self); });
}

rocke_gfx950_kda_chunk_prep_spec_t
    rocke_gfx950_kda_chunk_fused_spec_prep(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    return py_adapt::no_throw<rocke_gfx950_kda_chunk_prep_spec_t>(
        rocke_gfx950_kda_chunk_prep_spec_default(), [&]() -> rocke_gfx950_kda_chunk_prep_spec_t {
            if(self == nullptr)
                return rocke_gfx950_kda_chunk_prep_spec_default();
            return py_KdaChunkFusedSpec_prep(self);
        });
}

const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_fused_spec_atom(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    return py_adapt::no_throw<const rocke_mfma_atom_t*>(nullptr, [&]() -> const rocke_mfma_atom_t* {
        if(self == nullptr)
            return nullptr;
        return py_KdaChunkFusedSpec_atom(self);
    });
}

const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_fused_spec_scan_atom(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    return py_adapt::no_throw<const rocke_mfma_atom_t*>(nullptr, [&]() -> const rocke_mfma_atom_t* {
        if(self == nullptr)
            return nullptr;
        return py_KdaChunkFusedSpec_scan_atom(self);
    });
}

int rocke_gfx950_kda_chunk_fused_spec_state_tiles(const rocke_gfx950_kda_chunk_fused_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return (int)py_KdaChunkFusedSpec_state_tiles(self);
    });
}

int rocke_gfx950_kda_chunk_fused_spec_lds_bytes(const rocke_gfx950_kda_chunk_fused_spec_t* self,
                                                char* reason,
                                                size_t reason_cap)
{
    return py_adapt::with_reason<int>(reason, reason_cap, -1, [&]() -> int {
        if(self == nullptr)
            throw ckc::ValueError("kda_chunk_fused spec is NULL");
        return checked_narrow_lds_int(py_KdaChunkFusedSpec_lds_bytes(self));
    });
}

rocke_status_t rocke_gfx950_kda_chunk_fused_spec_kernel_name(
    const rocke_gfx950_kda_chunk_fused_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(
        out, out_cap, [&]() -> std::string { return py_KdaChunkFusedSpec_kernel_name(self); });
}

rocke_gfx950_kda_chunk_prep_spec_t
    rocke_gfx950_kda_chunk_scan_spec_prep(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    return py_adapt::no_throw<rocke_gfx950_kda_chunk_prep_spec_t>(
        rocke_gfx950_kda_chunk_prep_spec_default(), [&]() -> rocke_gfx950_kda_chunk_prep_spec_t {
            if(self == nullptr)
                return rocke_gfx950_kda_chunk_prep_spec_default();
            return py_KdaChunkScanSpec_prep(self);
        });
}

const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_scan_spec_atom(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    return py_adapt::no_throw<const rocke_mfma_atom_t*>(nullptr, [&]() -> const rocke_mfma_atom_t* {
        if(self == nullptr)
            return nullptr;
        return py_KdaChunkScanSpec_atom(self);
    });
}

const rocke_mfma_atom_t*
    rocke_gfx950_kda_chunk_scan_spec_scan_atom(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    return py_adapt::no_throw<const rocke_mfma_atom_t*>(nullptr, [&]() -> const rocke_mfma_atom_t* {
        if(self == nullptr)
            return nullptr;
        return py_KdaChunkScanSpec_scan_atom(self);
    });
}

int rocke_gfx950_kda_chunk_scan_spec_state_tiles(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return (int)py_KdaChunkScanSpec_state_tiles(self);
    });
}

int rocke_gfx950_kda_chunk_scan_spec_lds_bytes(const rocke_gfx950_kda_chunk_scan_spec_t* self)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(self == nullptr)
            return -1;
        return checked_narrow_lds_int(py_KdaChunkScanSpec_lds_bytes(self));
    });
}

rocke_status_t rocke_gfx950_kda_chunk_scan_spec_kernel_name(
    const rocke_gfx950_kda_chunk_scan_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(
        out, out_cap, [&]() -> std::string { return py_KdaChunkScanSpec_kernel_name(self); });
}

bool rocke_gfx950_kda_is_valid_spec(const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                                    const char* arch,
                                    char* reason,
                                    size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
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

rocke_kernel_def_t* rocke_build_gfx950_kda_chunk_prep_new(
    rocke_ir_builder_t* b, const rocke_gfx950_kda_chunk_prep_spec_t* spec, const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        return py_build_kda_chunk_prep(b, spec, arch != nullptr ? arch : "gfx950");
    });
}

bool rocke_gfx950_kda_is_valid_fused_spec(const rocke_gfx950_kda_chunk_fused_spec_t* spec,
                                          const char* arch,
                                          char* reason,
                                          size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        const auto res_ = py_is_valid_fused_spec(spec, arch != nullptr ? arch : "gfx950");
        if(reason != nullptr && reason_cap > 0)
        {
            const std::string why_(std::get<1>(res_));
            strncpy(reason, why_.c_str(), reason_cap - 1);
            reason[reason_cap - 1] = '\0';
        }
        return std::get<0>(res_);
    });
}

rocke_kernel_def_t* rocke_build_gfx950_kda_chunk_fused_new(
    rocke_ir_builder_t* b, const rocke_gfx950_kda_chunk_fused_spec_t* spec, const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        return py_build_kda_chunk_fused(b, spec, arch != nullptr ? arch : "gfx950");
    });
}

bool rocke_gfx950_kda_chunk_fused_grid(const rocke_gfx950_kda_chunk_fused_spec_t* spec,
                                       int bh,
                                       int* out)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr || out == nullptr)
            return false;
        const auto res_ = py_kda_chunk_fused_grid(spec, bh);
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

bool rocke_gfx950_kda_is_valid_scan_spec(const rocke_gfx950_kda_chunk_scan_spec_t* spec,
                                         const char* arch,
                                         char* reason,
                                         size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        const auto res_ = py_is_valid_scan_spec(spec, arch != nullptr ? arch : "gfx950");
        if(reason != nullptr && reason_cap > 0)
        {
            const std::string why_(std::get<1>(res_));
            strncpy(reason, why_.c_str(), reason_cap - 1);
            reason[reason_cap - 1] = '\0';
        }
        return std::get<0>(res_);
    });
}

rocke_kernel_def_t* rocke_build_gfx950_kda_chunk_scan_new(
    rocke_ir_builder_t* b, const rocke_gfx950_kda_chunk_scan_spec_t* spec, const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        return py_build_kda_chunk_scan(b, spec, arch != nullptr ? arch : "gfx950");
    });
}

bool rocke_gfx950_kda_chunk_scan_grid(const rocke_gfx950_kda_chunk_scan_spec_t* spec,
                                      int bh,
                                      int* out)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr || out == nullptr)
            return false;
        const auto res_ = py_kda_chunk_scan_grid(spec, bh);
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

bool rocke_gfx950_kda_chunk_prep_grid(const rocke_gfx950_kda_chunk_prep_spec_t* spec,
                                      int num_tiles,
                                      int* out)
{
    return py_adapt::no_throw<bool>(false, [&]() -> bool {
        if(spec == nullptr || out == nullptr)
            return false;
        const auto res_ = py_kda_chunk_prep_grid(spec, num_tiles);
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

rocke_gfx950_kda_chunk_fused_spec_t rocke_gfx950_kda_chunk_fused_spec_default(void)
{
    rocke_gfx950_kda_chunk_fused_spec_t s;
    memset(&s, 0, sizeof(s));
    s.head_k = 128;
    s.head_v = 128;
    s.dtype = "bf16";
    s.tile = rocke_gfx950_kda_tile_spec_default();
    s.tile.block_size = 512;
    s.tile.pad_dk = 16;
    s.tile.pad_cb = 16;
    s.tile.tile_atom_m = 16;
    s.tile.scan_atom_m = 16;
    s.has_initial_state = false;
    s.store_final_state = true;
    s.prefetch_inputs = true;
    s.overlay_lds = false;
    s.name = "rocke_kda_chunk_fused";
    return s;
}

rocke_gfx950_kda_chunk_prep_spec_t rocke_gfx950_kda_chunk_prep_spec_default(void)
{
    rocke_gfx950_kda_chunk_prep_spec_t s;
    memset(&s, 0, sizeof(s));
    s.head_k = 128;
    s.head_v = 128;
    s.dtype = "bf16";
    s.tile = rocke_gfx950_kda_tile_spec_default();
    s.name = "rocke_kda_chunk_prep";
    s.raw_inputs = false;
    s.fuse_qk_l2norm = false;
    s.fuse_gate = false;
    s.fuse_beta_sigmoid = false;
    s.has_dt_bias = false;
    s.lower_bound = -5.0;
    s.gate_kind = "kda";
    s.kv_group = 1;
    return s;
}

rocke_gfx950_kda_chunk_scan_spec_t rocke_gfx950_kda_chunk_scan_spec_default(void)
{
    rocke_gfx950_kda_chunk_scan_spec_t s;
    memset(&s, 0, sizeof(s));
    s.head_k = 128;
    s.head_v = 128;
    s.dtype = "bf16";
    s.tile = rocke_gfx950_kda_tile_spec_default();
    s.has_initial_state = false;
    s.store_final_state = true;
    s.min_occupancy = 2;
    s.value_splits = 1;
    s.token_major_io = false;
    s.name = "rocke_kda_chunk_scan";
    return s;
}

rocke_gfx950_kda_tile_spec_t rocke_gfx950_kda_tile_spec_default(void)
{
    rocke_gfx950_kda_tile_spec_t s;
    memset(&s, 0, sizeof(s));
    s.chunk = 32;
    s.block_size = 256;
    s.pad_dk = 8;
    s.pad_c = 4;
    s.pad_cb = 8;
    s.tile_atom_m = 32;
    s.solve_block = 8;
    s.scan_atom_m = 0;
    s.waves_per_eu = 0;
    return s;
}
