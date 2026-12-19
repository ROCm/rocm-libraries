// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// C++ twin of platform/python/rocke/instances/common/batched_contraction.py; keep byte-identical with the Python builder (checked by the parity emitter and the bridge tests).

#include "rocke/checked_arith.h"
#include "rocke/exact_int.h"
#include "rocke/instance_batched_contraction.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "rocke/error.hpp"
#include "rocke/helper_rocke.helpers.spec.h"
#include "rocke/instance_batched_gemm.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir_internal.h"
#include "rocke_py.hpp"
#include "rocke_py_adapters.hpp"

namespace
{

int64_t py__flatten_batch(const std::vector<int64_t>& shape);

/* py: __post_init__ (batched_contraction.py:128) */
void py_BatchedContractionSpec___post_init__(rocke_batched_contraction_spec_t* self)
{
    const bool derive = self->block_size == 0;
    self->block_size = rocke_warp_tile_init_block_size(
        self->block_size, self->tile.warp_m, self->tile.warp_n, self->tile.warp_k, self->wave_size);
    if(derive)
    {
        /* The derived product is an unbounded Python int; block_size holds its
         * clamp and block_size_exact its exact text when it leaves a C int. */
        bool in_range = true;
        (void)rocke_product4_clamped_i32(
            self->tile.warp_m, self->tile.warp_n, self->tile.warp_k, self->wave_size, &in_range);
        self->block_size_exact = nullptr;
        if(!in_range)
        {
            char text[48];
            rocke_exact::I128 p
                = rocke_exact::mul(rocke_exact::mul(rocke_exact::from_i64((int64_t)self->tile.warp_m
                                                                          * self->tile.warp_n),
                                                    self->tile.warp_k),
                                   self->wave_size);
            self->block_size_exact = py::keep(std::string(rocke_exact::to_str(p, text)));
        }
    }
}

/* py: batch_count (batched_contraction.py:132) */
int64_t py_BatchedContractionSpec_batch_count(const rocke_batched_contraction_spec_t* self)
{
    return py__flatten_batch(
        std::vector<int64_t>(py::span<int>{self->batch_shape, self->n_batch_shape}.begin(),
                             py::span<int>{self->batch_shape, self->n_batch_shape}.end()));
}

/* py: to_batched_spec (batched_contraction.py:135) */
rocke_batched_gemm_spec_t
    py_BatchedContractionSpec_to_batched_spec(const rocke_batched_contraction_spec_t* self)
{
    std::vector<std::string> lst_2;
    for(const int& d : py::span<int>{self->batch_shape, self->n_batch_shape})
    {
        lst_2.push_back(py::str(d));
    }
    std::string val_3 = py::join("x", lst_2);
    if(!(!(val_3).empty()))
    {
        val_3 = std::string("scalar");
    }
    std::string shape_tag = val_3;
    std::string prefix = py::str(self->name) + std::string("_b") + py::str(shape_tag);
    int64_t batch_count_4 = py_BatchedContractionSpec_batch_count(self);
    /* HAND EDIT (generated: `(int)batch_count_4`, a silent wrap). The flattened
     * batch count is an unbounded Python int and BatchedGemmSpec.batch_size a C
     * int. batch_size is informational (nothing the builder, the validator or
     * kernel_name reads depends on it), so a count outside a C int saturates
     * instead of wrapping to a wrong or negative value; the launch grid, which
     * does carry the count, refuses it (rocke_batched_contraction_grid). */
    const int batch_size_5 = batch_count_4 > (int64_t)INT_MAX   ? INT_MAX
                             : batch_count_4 < (int64_t)INT_MIN ? INT_MIN
                                                                : (int)batch_count_4;
    return rocke_batched_gemm_spec_t{.name = py::keep(prefix),
                                     .tile = self->tile,
                                     .trait = self->trait,
                                     .wave_size = self->wave_size,
                                     .block_size = self->block_size,
                                     .batch_size = batch_size_5};
}

/* py: kernel_name (batched_contraction.py:151) */
std::string py_BatchedContractionSpec_kernel_name(const rocke_batched_contraction_spec_t* self)
{
    rocke_batched_gemm_spec_t to_batched_spec_1 = py_BatchedContractionSpec_to_batched_spec(self);
    size_t cap_2 = 1024;
    std::vector<char> buf_3(cap_2, '\0');
    [[maybe_unused]] rocke_status_t ok_4;
    for(;;)
    {
        ok_4 = rocke_batched_gemm_kernel_name(&to_batched_spec_1, buf_3.data(), buf_3.size());
        if(ok_4 != ROCKE_ERR_VALUE || buf_3.size() > ((size_t)1 << 26))
            break;
        buf_3.assign(buf_3.size() * 2, '\0');
    }
    if(ok_4 != ROCKE_OK)
        throw ckc::ValueError("string result does not fit");
    return std::string(buf_3.data());
}

/* py: is_valid_spec (batched_contraction.py:155) */
std::tuple<bool, const char*> py_is_valid_spec(const rocke_batched_contraction_spec_t* spec,
                                               const char* arch)
{
    bool any_1 = false;
    for(const int& d : py::span<int>{spec->batch_shape, spec->n_batch_shape})
    {
        if(d <= 0)
        {
            any_1 = true;
            break;
        }
    }
    if(any_1)
    {
        std::vector<int> list_2
            = std::vector<int>(spec->batch_shape, spec->batch_shape + spec->n_batch_shape);
        std::string e_3 = std::string("batch_shape must be all positive, got ") + py::str(list_2);
        return std::tuple<bool, const char*>{false, py::keep(e_3)};
    }
    rocke_batched_gemm_spec_t to_batched_spec_4 = py_BatchedContractionSpec_to_batched_spec(spec);
    /* HAND EDIT (generated: `char reason_5[512]`, which cut a longer reason,
     * e.g. the unknown-arch list around a long arch string): the buffer grows
     * until the sibling's validator fits its whole reason. */
    std::vector<char> reason_5(512, '\0');
    bool ok_6;
    for(;;)
    {
        reason_5.assign(reason_5.size(), '\0');
        ok_6 = rocke_batched_gemm_is_valid_spec_wide(
            &to_batched_spec_4, arch, reason_5.data(), reason_5.size(), spec->block_size_exact);
        if(strlen(reason_5.data()) + 1 < reason_5.size() || reason_5.size() > ((size_t)1 << 28))
            break;
        reason_5.assign(reason_5.size() * 2, '\0');
    }
    bool ok = ok_6;
    std::string why = std::string(reason_5.data());
    if(!ok)
    {
        /* HAND EDIT: Python's ZeroDivisionError escapes is_valid_spec unwrapped
         * (not as a "base batched_gemm spec invalid: ..." verdict); the sibling
         * carries it as this exact reason text and the caller raises the type. */
        if(why == "integer modulo by zero")
            return std::tuple<bool, const char*>{false, "integer modulo by zero"};
        std::string e_8 = std::string("base batched_gemm spec invalid: ") + py::str(why);
        return std::tuple<bool, const char*>{false, py::keep(e_8)};
    }
    return std::tuple<bool, const char*>{true, "ok"};
}

/* py: build_batched_contraction (batched_contraction.py:180) */
rocke_kernel_def_t* py_build_batched_contraction(rocke_ir_builder_t* b,
                                                 const rocke_batched_contraction_spec_t* spec,
                                                 const char* arch)
{
    std::tuple<bool, const char*> is_valid_spec_1 = py_is_valid_spec(spec, arch);
    bool ok = std::get<0>(is_valid_spec_1);
    const char* why = std::get<1>(is_valid_spec_1);
    if(!ok)
    {
        throw ckc::ValueError(std::string("invalid batched_contraction spec for ") + py::str(arch)
                              + ": " + py::str(why));
    }
    rocke_batched_gemm_spec_t to_batched_spec_2 = py_BatchedContractionSpec_to_batched_spec(spec);
    return rocke_build_batched_gemm_new(b, &to_batched_spec_2, arch);
}

/* py: batched_contraction_grid (batched_contraction.py:203) */
std::array<int64_t, 3>
    py_batched_contraction_grid(const rocke_batched_contraction_spec_t* spec, int m, int n)
{
    int64_t batch_count_1 = py_BatchedContractionSpec_batch_count(spec);
    /* HAND EDIT: ceil_div_grid's `if int(tile) <= 0: raise ValueError(f"tile must
     * be positive, got {tile}")`, in its order (tile_n, then tile_m); the sibling's
     * status cannot say which tile or its value. */
    if(spec->tile.tile_n <= 0)
        throw ckc::ValueError("tile must be positive, got " + std::to_string(spec->tile.tile_n));
    if(spec->tile.tile_m <= 0)
        throw ckc::ValueError("tile must be positive, got " + std::to_string(spec->tile.tile_m));
    /* HAND EDIT (generated: `(int)batch_count_1`, a silent wrap): the grid's z
     * extent is the flattened batch count, which the C int[3] cannot carry when
     * it is out of range. */
    if(batch_count_1 > (int64_t)INT_MAX || batch_count_1 < (int64_t)INT_MIN)
        throw ckc::ValueError("result does not fit in C int");
    rocke_batched_gemm_spec_t to_batched_spec_2 = py_BatchedContractionSpec_to_batched_spec(spec);
    int fix_3[3] = {};
    [[maybe_unused]] const rocke_status_t ok_4
        = rocke_batched_gemm_grid((int)batch_count_1, m, n, &to_batched_spec_2, fix_3);
    if(ok_4 != ROCKE_OK)
        throw ckc::ValueError("batched_gemm_grid failed");
    return std::array<int64_t, 3>{(int64_t)fix_3[0], (int64_t)fix_3[1], (int64_t)fix_3[2]};
}

/* py: flatten_batch_strides (batched_contraction.py:215) */
int64_t py_flatten_batch_strides(const std::vector<int>& batch_shape, int inner_size)
{
    if(!(!(batch_shape).empty()))
    {
        return (int64_t)inner_size;
    }
    bool any_1 = false;
    for(const int& d : batch_shape)
    {
        if((int64_t)d <= 0)
        {
            any_1 = true;
            break;
        }
    }
    if(any_1)
    {
        return 0;
    }
    return (int64_t)inner_size;
}

/* py: _flatten_batch (batched_contraction.py:92) */
int64_t py__flatten_batch(const std::vector<int64_t>& shape)
{
    /* HAND EDIT (generated: py::prod, a signed int64 product that overflows for
     * many large dims). Python's product is unbounded; here it saturates at the
     * int64 limits (with the true sign; a zero dim makes it 0), which every use
     * treats as "past a C int" (batch_size saturates, batch_count and the grid
     * refuse). */
    bool neg = false;
    for(const int64_t d : shape)
    {
        if(d == 0)
            return 0;
        neg = neg != (d < 0);
    }
    int64_t acc = 1;
    for(const int64_t d : shape)
    {
        if(rocke_mul_overflow_i64(acc, d, &acc))
            return neg ? INT64_MIN : INT64_MAX;
    }
    return acc;
}

} // namespace

void rocke_batched_contraction_spec_validate(rocke_batched_contraction_spec_t* self)
{
    py_adapt::no_throw<int>(0, [&]() -> int {
        if(self == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        py_BatchedContractionSpec___post_init__(self);
        return 0;
    });
}

int rocke_batched_contraction_spec_batch_count(const rocke_batched_contraction_spec_t* self,
                                               char* reason,
                                               size_t reason_cap)
{
    return py_adapt::with_reason<int>(reason, reason_cap, -1, [&]() -> int {
        if(self == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        const int64_t count = py_BatchedContractionSpec_batch_count(self);
        /* HAND EDIT: the lambda's `-> int` narrowed an int64 silently. */
        if(count > (int64_t)INT_MAX || count < (int64_t)INT_MIN)
            throw ckc::ValueError(std::string("result does not fit in C int"));
        return (int)count;
    });
}

rocke_batched_gemm_spec_t
    rocke_batched_contraction_spec_to_batched_spec(const rocke_batched_contraction_spec_t* self)
{
    return py_adapt::no_throw<rocke_batched_gemm_spec_t>(
        rocke_batched_gemm_spec_t{}, [&]() -> rocke_batched_gemm_spec_t {
            if(self == nullptr)
                throw ckc::ValueError(std::string("NULL spec"));
            return py_BatchedContractionSpec_to_batched_spec(self);
        });
}

rocke_status_t rocke_batched_contraction_spec_kernel_name(
    const rocke_batched_contraction_spec_t* self, char* out, size_t out_cap)
{
    return py_adapt::str_out(out, out_cap, [&]() -> std::string {
        if(self == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        return py_BatchedContractionSpec_kernel_name(self);
    });
}

bool rocke_batched_contraction_is_valid_spec(const rocke_batched_contraction_spec_t* spec,
                                             const char* arch,
                                             char* reason,
                                             size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        if(spec == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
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

rocke_kernel_def_t* rocke_build_batched_contraction_new(
    rocke_ir_builder_t* b, const rocke_batched_contraction_spec_t* spec, const char* arch)
{
    return py_adapt::kernel_entry(b, [&]() -> rocke_kernel_def_t* {
        if(spec == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        rocke_batched_contraction_spec_t spec_final = *spec;
        py_BatchedContractionSpec___post_init__(&spec_final);
        rocke_kernel_def_t* k
            = py_build_batched_contraction(b, &spec_final, arch != nullptr ? arch : "gfx950");
        /* An op the builder refused (its sticky error) is no kernel: NULL, as the
         * header says. */
        return rocke_ir_builder_ok(b) ? k : nullptr;
    });
}

bool rocke_batched_contraction_grid(const rocke_batched_contraction_spec_t* spec,
                                    int m,
                                    int n,
                                    int* out,
                                    char* reason,
                                    size_t reason_cap)
{
    return py_adapt::with_reason<bool>(reason, reason_cap, false, [&]() -> bool {
        if(spec == nullptr)
            throw ckc::ValueError(std::string("NULL spec"));
        if(out == nullptr)
            throw ckc::ValueError(std::string("NULL out"));
        const auto res_ = py_batched_contraction_grid(spec, m, n);
        for(int i = 0; i < 3; ++i)
            if((int64_t)(int)res_[(size_t)i] != (int64_t)res_[(size_t)i])
                throw ckc::ValueError("result does not fit in C int");
        for(int i = 0; i < 3; ++i)
            out[i] = (int)res_[(size_t)i];
        return true;
    });
}

int rocke_batched_contraction_flatten_batch_strides(const int* batch_shape,
                                                    int n_batch_shape,
                                                    int inner_size)
{
    return py_adapt::no_throw<int>(-1, [&]() -> int {
        if(batch_shape == nullptr && n_batch_shape > 0)
            throw ckc::ValueError(std::string("NULL batch_shape"));
        const std::vector<int> batch_shape_v(batch_shape, batch_shape + n_batch_shape);
        return py_flatten_batch_strides(batch_shape_v, inner_size);
    });
}

void rocke_batched_contraction_spec_free(rocke_batched_contraction_spec_t* self)
{
    if(self == NULL)
        return;
    free(self->batch_shape);
    self->batch_shape = NULL;
    self->n_batch_shape = 0;
    self->cap_batch_shape = 0;
}

/* hand fill: rocke_batched_contraction_spec_default (C-only ABI companion).
 *
 * Python:
 *     @dataclass(frozen=True)
 *     class BatchedContractionSpec(WarpTileBlockSizeMixin):
 *         tile: TileSpec                       # required, no default
 *         batch_shape: Tuple[int, ...] = field(default_factory=tuple)
 *         trait: TraitSpec = field(default_factory=TraitSpec)
 *         wave_size: int = 64
 *         block_size: int = 0
 *         name: str = "rocke_batched_contraction"
 *
 * The generated default cannot be derived: `tile` has no default and `trait`
 * is a default_factory whose C default lives in the gemm_universal header.
 * batch_shape's empty tuple is the memset (NULL, 0, 0). `tile` is required in
 * Python; like rocke_batched_gemm_spec_default() it is seeded from the
 * TileSpec() dataclass defaults so an unset C tile is a defined value. */
rocke_batched_contraction_spec_t rocke_batched_contraction_spec_default(void)
{
    rocke_batched_contraction_spec_t s;
    rocke_gemm_universal_spec_t base = rocke_gemm_universal_spec_default();
    memset(&s, 0, sizeof(s));
    s.tile = base.tile;
    s.trait = base.trait;
    s.wave_size = 64;
    s.name = "rocke_batched_contraction";
    return s;
}
