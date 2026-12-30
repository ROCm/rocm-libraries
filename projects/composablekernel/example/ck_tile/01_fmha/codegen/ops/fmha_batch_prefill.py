# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# generate kernel instances to speed up compilation
import copy
from dataclasses import dataclass, field
import fnmatch
import itertools
from pathlib import Path
from typing import List, Optional, Tuple

from codegen.cmake_config import GEN_DIR
from codegen.cpp_symbol_map import (
    MODE_MAP,
    LAYOUT_MAP,
    BIAS_CHECK_MAP,
    get_mask_cpp_check_expr,
    get_mask_cpp_type,
    get_mask_map,
    BIAS_MAP,
    FWD_DTYPE_MAP,
    BOOL_MAP,
    PIPELINE_ENUM_MAP,
    QSCALE_CHECK_MAP,
    QSCALE_MAP,
)
from codegen.arch import ArchTrait
from codegen.utils import update_file

# Architecture trait for kernels requiring global_load_lds (CDNA3+).
# Only used for GLOBAL_LOAD_LDS variants; all other kernels are arch-agnostic.
CDNA3_PLUS_ARCH = ArchTrait(
    "cdna3_plus",
    preprocessor_check="defined(__gfx94__) || defined(__gfx950__)",
)

# Architecture trait for tiles that are only valid / only wanted on gfx942
# (e.g. MI308). Used to gate a tile's device-side compilation so it is skipped
# on other archs
GFX942_ARCH = ArchTrait(
    "gfx942",
    preprocessor_check="defined(__gfx942__)",
)

# gfx1250 uses the TDM page-tile kernel (FmhaBatchPrefillQrTdmPageTileKernel) instead of the
# gfx9 async pipeline. Later TDM-capable gfx12 parts (such as gfx1251 or gfx1250-strict) are added
# only after their own hardware and compiler validation.
GFX1250_ARCH = ArchTrait(
    "gfx1250",
    preprocessor_check="defined(__gfx1250__) && !defined(__gfx1250_strict__)",
    device_name_check='device_name == "gfx1250"',
)

DTYPE_BITS = {
    "fp32": 32,
    "fp16": 16,
    "bf16": 16,
    "fp8": 8,
    "fp8bf16": 8,
    "bf8": 8,
}

# Element size in bytes per dtype, used by the auto-generated dispatcher to
# decide kv_load_mode per-arm (total KV cache bytes vs INT32_MAX).
DTYPE_BYTES = {k: v // 8 for k, v in DTYPE_BITS.items()}

K0_MAX_SUBMAX_MAP = {32: 32, 64: 64, 96: 128, 128: 128, 256: 256}

SUPPORTED_PAGE_SIZE = [1, 16, 1024]
PAGE_TILE_SUPPORTED_PAGE_SIZE = [16, 64, 128]
SUPPORTED_KV_MEMORY_LAYOUT = ["vectorized", "linear"]
SUPPORTED_KV_LOOKUP_TABLE = ["vllm", "sglang"]
KV_MEMORY_LAYOUT_ENUM_MAP = {
    "vectorized": "ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT",
    "linear": "ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT",
}
KV_LOOKUP_TABLE_ENUM_MAP = {
    "vllm": "ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D",
    "sglang": "ck_tile::BlockAttentionKVCacheLookupTableEnum::SGLANG_PAGE_TABLE_1D",
}
KV_LOAD_MODE_ENUM_MAP = {
    False: "ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD",
    True: "ck_tile::BlockAttentionKVCacheLoadModeEnum::GLOBAL_LOAD_LDS",
}


FMHA_BATCH_PREFILL_PIPELINE_MAP = {
    "qr_async": "ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSAsync",
    "qr_tdm_sched": "ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedPageTile",
    "qr_tdm_fp8_sched": "ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedFp8PageTile",
}

FMHA_BATCH_PREFILL_KERNEL_MAP = {
    "qr_async": "ck_tile::FmhaBatchPrefillWithPagedKVCacheKernel",
    "qr_tdm_sched": "ck_tile::FmhaBatchPrefillQrTdmPageTileKernel",
    "qr_tdm_fp8_sched": "ck_tile::FmhaBatchPrefillQrTdmPageTileKernel",
}

# Pipeline tags of the gfx125x page-tile kernel (FmhaBatchPrefillQrTdmPageTileKernel): BF16 / FP16,
# and FP8 (fp8bf16). Their dispatch arms take no kv_load_mode selection (the kernel addresses the
# pool with 64-bit offsets), they check the exact head dimensions, and their instances launch
# through the kernel's checked launch.
PAGE_TILE_TAGS = ("qr_tdm_sched", "qr_tdm_fp8_sched")


def is_page_tile_tag(tag: str) -> bool:
    return tag in PAGE_TILE_TAGS


FMHA_BATCH_PREFILL_LAUNCH = """    if(a.batch <= 0 || a.max_seqlen_q <= 0 || a.seqlen_k < 0 ||
       a.nhead_q <= 0 || a.nhead_k <= 0 || a.nhead_q % a.nhead_k != 0)
        return -1.0f;
    try
    {
        auto [kargs, grids] = fmha_batch_prefill_create_kargs_and_grids<k_>(a);
        const dim3 blocks                      = k_::BlockSize();
        constexpr ck_tile::index_t kBlockPerCu = k_::kBlockPerCu;
        return ck_tile::launch_kernel(s, ck_tile::make_kernel<kBlockPerCu>(k_{}, grids, blocks, 0, kargs));
    }
    catch(const std::invalid_argument& e)
    {
        ck_tile::CK_TILE_ERROR(e.what());
        return -1.0f;
    }"""

# MakeCheckedKernel owns the dynamic LDS request (P16 residency limit) and checks the launch contract;
# a violation is reported as unsupported arguments are (CK_TILE_ERROR, then -1).
FMHA_BATCH_PREFILL_PAGE_TILE_LAUNCH = """    try
    {
        if(a.batch <= 0 || a.max_seqlen_q <= 0 || a.seqlen_k < 0)
            throw std::invalid_argument(
                "qr_tdm_page_tile launch contract: batch/max_seqlen_q must be positive and seqlen_k non-negative");
        if constexpr(k_::kUseAsmD64M256N64)
        {
            if(a.q_prescaled && a.guarded_max)
                throw std::invalid_argument(
                    "fmha_batch_prefill: q_prescaled and guarded_max are mutually exclusive");
            if(a.q_prescaled)
            {
                if(s.log_level_ > 0)
                    std::cout << "[asm_qpre]" << std::flush;
                using qp_k_ = typename k_::QPrescaledKernel;
                auto [qp_kargs, qp_grids] =
                    fmha_batch_prefill_create_kargs_and_grids<qp_k_>(a, s.stream_id_);
                if(qp_k_::ShouldLaunchRuntimeSplit(
                       qp_kargs, a.batch, a.max_seqlen_q, a.seqlen_k, s.stream_id_))
                    return qp_k_::LaunchRuntimeSplitEntry(s,
                                                          qp_kargs,
                                                          qp_grids,
                                                          a.batch,
                                                          a.max_seqlen_q,
                                                          a.seqlen_k,
                                                          a.o_acc_ptr,
                                                          a.o_acc_bytes);
                return ck_tile::launch_kernel(
                    s, qp_k_::MakeCheckedKernel(qp_kargs, qp_grids, s.stream_id_));
            }
            if(a.guarded_max)
            {
                if(s.log_level_ > 0)
                    std::cout << "[asm_guarded_max]" << std::flush;
                using gm_k_ = typename k_::GuardedMaxKernel;
                auto [gm_kargs, gm_grids] =
                    fmha_batch_prefill_create_kargs_and_grids<gm_k_>(a, s.stream_id_);
                if(gm_k_::ShouldLaunchRuntimeSplit(
                       gm_kargs, a.batch, a.max_seqlen_q, a.seqlen_k, s.stream_id_))
                    return gm_k_::LaunchRuntimeSplitEntry(s,
                                                          gm_kargs,
                                                          gm_grids,
                                                          a.batch,
                                                          a.max_seqlen_q,
                                                          a.seqlen_k,
                                                          a.o_acc_ptr,
                                                          a.o_acc_bytes);
                return ck_tile::launch_kernel(
                    s, gm_k_::MakeCheckedKernel(gm_kargs, gm_grids, s.stream_id_));
            }
            if(s.log_level_ > 0)
                std::cout << "[asm_nolm]" << std::flush;
        }
        auto [kargs, grids] = fmha_batch_prefill_create_kargs_and_grids<k_>(a, s.stream_id_);
        if(k_::ShouldLaunchRuntimeSplit(kargs, a.batch, a.max_seqlen_q, a.seqlen_k, s.stream_id_))
            return k_::LaunchRuntimeSplitEntry(
                s, kargs, grids, a.batch, a.max_seqlen_q, a.seqlen_k, a.o_acc_ptr, a.o_acc_bytes);
        return ck_tile::launch_kernel(s, k_::MakeCheckedKernel(kargs, grids, s.stream_id_));
    }
    catch(const std::invalid_argument& e)
    {
        ck_tile::CK_TILE_ERROR(e.what());
        return -1;
    }"""

FMHA_BATCH_PREFILL_WS_BYTES = """    (void)a;
    (void)s;
    return 0;"""

FMHA_BATCH_PREFILL_PAGE_TILE_WS_BYTES = """    try
    {{
        using k_            = fmha_kernel_{F_idx};
        auto [kargs, grids] = fmha_batch_prefill_create_kargs_and_grids<k_>(a, s.stream_id_);
        (void)grids;
        return k_::GetRuntimeSplitWorkspaceBytes(kargs, a.batch, a.max_seqlen_q, a.seqlen_k, s.stream_id_);
    }}
    catch(const std::invalid_argument&)
    {{
        return 0;
    }}"""

FMHA_BATCH_PREFILL_PAGE_TILE_INCLUDE = '#include "ck_tile/ops/fmha/kernel/fmha_batch_prefill_qr_tdm_page_tile_kernel.hpp"\n'

# Same RDNA float->bf16 rounding as the CMake targets, for builds that only run generate.py.
FMHA_FWD_BF16_ROUNDING = """#if !defined(CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT) && (defined(__GFX11__) || defined(__GFX12__))
#define CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT 5 // CK_TILE_FLOAT_TO_BFLOAT16_STANDARD_CNAN
#endif
"""

FMHA_FWD_KERNEL_HEADER = (
    """// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2024, Advanced Micro Devices, Inc. All rights reserved.\n
// auto generated by generate.py
"""
    + FMHA_FWD_BF16_ROUNDING
    + """#include "ck_tile/ops/fmha/block/variants.hpp"
#include "fmha_fwd.hpp"
"""
)

# Types of one kernel instance (a query-tail instance also renders its main kernel, F_idx 1).
FMHA_FWD_KERNEL_TYPES = """
using fmha_dtype_{F_idx} = {F_dtype};

using fmha_block_tile_{F_idx} = ck_tile::sequence<{F_bm0}, {F_bn0}, {F_bk0}, {F_bn1}, {F_bk1}, {F_bk0max}>;

using fmha_shape_{F_idx} = ck_tile::TileFmhaShape<fmha_block_tile_{F_idx},
                                      ck_tile::sequence<{F_rm0}, {F_rn0}, {F_rk0}>,
                                      ck_tile::sequence<{F_wm0}, {F_wn0}, {F_wk0}>,
                                      ck_tile::sequence<{F_rm1}, {F_rn1}, {F_rk1}>,
                                      ck_tile::sequence<{F_wm1}, {F_wn1}, {F_wk1}>,
                                      {F_vlayout}>;

using fmha_trait_{F_idx} = ck_tile::TileFmhaBatchPrefillTraits<{F_spad},
                                                    {F_skpad},
                                                    {F_dpad},
                                                    {F_dvpad},
                                                    {F_logits},
                                                    {F_bias},
                                                    false,
                                                    {F_kernel_lse},
                                                    {F_dropout},
                                                    {F_qscale},
                                                    {F_occupancy},
                                                    false,
                                                    {F_sink},
                                                    {F_page_size},
                                                    {F_kv_memory_layout},
                                                    {F_kv_lookup_table},
                                                    {F_kv_load_mode}>;

using fmha_variant_{F_idx} = ck_tile::ComposedAttention<{F_logits} * ck_tile::LOGITS_SOFT_CAP, CK_TILE_FMHA_FWD_FAST_EXP2>;

using fmha_mask_{F_idx} = {F_mask};

using fmha_pipeline_problem_{F_idx} = ck_tile::BlockFmhaBatchPrefillPipelineProblem<
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::QDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::KDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::VDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::SaccDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::SMPLComputeDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::BiasDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::RandValOutputDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::LSEDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::PDataType,
    typename FmhaFwdTypeConfig<fmha_dtype_{F_idx}>::OaccDataType,
    {F_kernel_odata},
    fmha_shape_{F_idx},
    {F_mode},
    fmha_variant_{F_idx},
    fmha_mask_{F_idx},
    false,
    {F_page_size},
    fmha_trait_{F_idx}>;

using fmha_pipeline_{F_idx} = {F_pipeline}<
    fmha_pipeline_problem_{F_idx}>;

using fmha_epilogue_{F_idx} =
    ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<typename FmhaFwdTypeConfig<{F_dtype}>::OaccDataType,
                                           {F_epilogue_odata},
                                           {F_spad}, {F_dvpad}>>;

using fmha_kernel_{F_idx} =
    {F_kernel}<fmha_pipeline_{F_idx}, fmha_epilogue_{F_idx}>;

using trait_{F_idx} = fmha_fwd_batch_prefill_traits_<{F_hdim}, {F_dtype}, {F_mode},{F_bm0}, {F_bn0}, {F_bk0}, {F_bn1}, {F_bk1}, {F_bk0max}, {F_vlayout},
                        {F_pipeline_enum}, {F_logits}, fmha_mask_{F_idx}, {F_bias}, {F_lse}, {F_dropout}, {F_qscale}, {F_spad}, {F_skpad}, {F_dpad}, {F_dvpad}, false, false, {F_sink}, {F_occupancy}, {F_page_size}, {F_kv_memory_layout}, {F_kv_lookup_table}, {F_kv_load_mode}>;
"""

FMHA_FWD_KERNEL_FUNC = """
#include <iostream>

template<>
float fmha_batch_prefill_<trait_{F_idx}>(const ck_tile::stream_config& s, fmha_batch_prefill_args a)
{{
    using k_ = fmha_kernel_{F_idx};
    if(s.log_level_ > 0)
        std::cout << ", {F_kname}" << std::flush;
{F_launch}
}}

template<>
std::size_t fmha_batch_prefill_ws_bytes_<trait_{F_idx}>(const fmha_batch_prefill_args& a, const ck_tile::stream_config& s)
{{
{F_ws_bytes}
}}
"""

FMHA_FWD_KERNEL_BODY = """
#if !defined(__HIP_DEVICE_COMPILE__) || ({F_arch_check})
{F_types}{F_func}
#endif // !defined(__HIP_DEVICE_COMPILE__) || ({F_arch_check})
"""

FMHA_FWD_API_FILENAME = "fmha_batch_prefill_api.cpp"
FMHA_FWD_API = """
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

namespace {{
bool get_num_cus(unsigned& num_cu, hipStream_t stream) {{
    const auto [raw_cus, _xccs] = ck_tile::GetFmhaFwdCuXccTopology(stream);
    (void)_xccs;
    if(raw_cus == 0u) {{
        fprintf(stderr, "failed to get device properties");
        return false;
    }}

    num_cu = static_cast<unsigned>(raw_cus);
    return true;
}}

unsigned get_num_thread_blocks(unsigned batch, unsigned nheads, unsigned max_seqlen_q, unsigned kM0) {{
    const unsigned num_m_blocks = (max_seqlen_q + kM0 - 1) / kM0;
    const unsigned num_n_blocks = 1; // we assume that num_n_blocks is always 1

    return batch * nheads * num_m_blocks * num_n_blocks;
}}

template <bool kQueryWorkspaceOnly>
auto fmha_batch_prefill_dispatch_impl(fmha_batch_prefill_traits t,
                                      fmha_batch_prefill_args a,
                                      const ck_tile::stream_config& s) {{
    ck_tile::detail::ScopedStreamDevice stream_device_guard(s.stream_id_);

    const auto fail = []() {{
        if constexpr(kQueryWorkspaceOnly)
            return std::size_t{{0}};
        else
            return -1.0f;
    }};

    [[maybe_unused]] const float min_cu_util_rate = 0.8; // minimum CU utilization rate

    if (a.batch <= 0 || a.max_seqlen_q <= 0 || a.seqlen_k < 0 ||
        a.nhead_q <= 0 || a.nhead_k <= 0 || a.nhead_q % a.nhead_k != 0) {{
        return fail();
    }}
    if ((!t.has_sink || t.mask_type == mask_enum::no_mask) && (a.sink_size != 0 || a.sink_ptr != nullptr)) {{
        return fail();
    }}
    if constexpr(!kQueryWorkspaceOnly) {{
        if(a.o_acc_ptr != nullptr && (reinterpret_cast<std::uintptr_t>(a.o_acc_ptr) & 15u) != 0u) {{
            ck_tile::CK_TILE_ERROR("fmha_batch_prefill: o_acc_ptr must be 16-byte aligned");
            return fail();
        }}
    }}

    unsigned num_cus;
    if (!get_num_cus(num_cus, s.stream_id_)) {{
        return fail();
    }}

    // Host-side arch identity, used to mirror device-only arch gates (e.g. tiles
    // restricted via F_arch) in the host dispatch so we never select an
    // arm whose device image was elided for this arch.
    [[maybe_unused]] const std::string device_name = ck_tile::get_device_name(s.stream_id_);

{F_get_num_blocks}

{F_dispatch}
    return fail();
}}
}} // namespace

float fmha_batch_prefill(fmha_batch_prefill_traits t, fmha_batch_prefill_args a, const ck_tile::stream_config& s) {{
    return fmha_batch_prefill_dispatch_impl<false>(std::move(t), a, s);
}}

std::size_t fmha_batch_prefill_get_workspace_size(fmha_batch_prefill_traits t,
                                                  fmha_batch_prefill_args a,
                                                  const ck_tile::stream_config& s) {{
    return fmha_batch_prefill_dispatch_impl<true>(std::move(t), a, s);
}}

std::size_t fmha_batch_prefill_get_workspace_size(fmha_batch_prefill_traits t, fmha_batch_prefill_args a) {{
    return fmha_batch_prefill_get_workspace_size(std::move(t), a, ck_tile::stream_config{{}});
}}
"""

FMHA_FWD_API_PER_DTYPE = """    {F_if}(t.data_type.compare(\"{F_dtype}\") == 0){{
        constexpr int kElementBytes = {F_element_bytes};
{F_hdim_case}
    }}
"""
# Page-tile arms address the pool with 64-bit offsets and need no kv_load_mode selection.
FMHA_BATCH_PREFILL_PAGE_TILE_API_PER_DTYPE = """    {F_if}(t.data_type.compare(\"{F_dtype}\") == 0){{
{F_hdim_case}
    }}
"""
FMHA_FWD_API_PER_HDIM_CASE = """        {F_if} (t.hdim_q <= {F_hdim} && t.hdim_v <= {F_hdim_v}) {{
{F_inner_dispatch}
        }}
"""

FMHA_FWD_API_INNER_DISPATCH = """            {F_if}((t.is_group_mode == {F_mode}) && (t.is_v_rowmajor == {F_vlayout}) && (t.has_logits_soft_cap == {F_logits}) && ({F_mask_check}) && (t.bias_type == {F_bias_check}) && (t.has_lse == {F_lse})  && (t.has_dropout == {F_dropout}) && (t.qscale_type == {F_qscale_check}) && (t.has_sink == {F_sink}) &&
                        ({F_scheck}) && ({F_skcheck}) && ({F_dcheck}) && ({F_dvcheck}) && ({F_constraint}) && ({F_arch_host}) && (t.kv_memory_layout == {F_kv_memory_layout}) && (t.kv_lookup_table == {F_kv_lookup_table}) && (t.page_size == {F_page_size}) && ({F_kv_load_mode_check})) {{
                using trait_ = fmha_fwd_batch_prefill_traits_<{F_hdim}, {F_dtype}, {F_mode}, {F_bm0}, {F_bn0}, {F_bk0}, {F_bn1}, {F_bk1}, {F_bk0max}, {F_vlayout}, {F_pipeline_enum}, {F_logits}, {F_mask}, {F_bias}, {F_lse}, {F_dropout}, {F_qscale}, {F_spad}, {F_skpad}, {F_dpad}, {F_dvpad}, false, false, {F_sink}, {F_occupancy}, {F_page_size}, {F_kv_memory_layout}, {F_kv_lookup_table}, {F_kv_load_mode}>;
                if constexpr(kQueryWorkspaceOnly) {{
                    return fmha_batch_prefill_ws_bytes_<trait_>(a, s);
                }} else {{
                    return fmha_batch_prefill_<trait_>(s, a);
                }}
            }}
"""


@dataclass
class CppConstraint:
    bool_expr: str = None

    def __str__(self):
        if self.bool_expr is None:
            return "true"
        else:
            return f"{self.bool_expr}"

    def __and__(self, other):
        return CppConstraint(f"({str(self)}) && ({str(other)})")


@dataclass
class FmhaFwdApiTrait:
    pipeline_tag: str
    # sync with fmha_fwd_traits<>, to generate fallback calls
    hdim: str
    dtype: str  # data type
    mode: str  # value from MODE_MAP
    bm0: int  # tile size along q seqlen (block size)
    bn0: int  # tile size along qk seqlen
    bk0: int  # tile size along qk gemm unroll
    bn1: int  # tile size along v head_dim
    bk1: int  # tile size along kv gemm unroll
    bk0max: int
    vlayout: str
    logits: str
    mask: str
    bias: str  #
    lse: str  #
    dropout: str
    qscale: str  #
    spad: str
    skpad: str
    dpad: str
    dvpad: str
    sink: str  # t/f
    constraint: CppConstraint
    kv_memory_layout: str
    kv_lookup_table: str
    page_size: int = 1  # page block size
    use_global_load: bool = False  # use global_load_lds_* for >2GB KV cache
    # Host-side arch predicate mirroring a tile's device-only F_arch gate.
    # "true" means arch-agnostic (no host restriction).
    arch_host: str = "true"
    # Metadata-only hint mapped onto fmha_fwd_batch_prefill_traits_::kOccupancy;
    # keeps otherwise-identical traits DISTINCT to avoid linker collisions.
    occupancy: int = -1

    @property
    def name(self) -> str:
        return (
            f"{self.hdim}-{self.dtype}-{self.mode}-{self.bm0}-{self.bn0}-{self.bk0}-{self.bn0}-{self.bk1}-{self.bk0max}-"
            + f"{self.vlayout}-{self.logits}-{self.mask}-{self.bias}-{self.lse}-{self.dropout}-{self.qscale}-{self.spad}-{self.skpad}-{self.dpad}-{self.dvpad}-{self.kv_memory_layout}-{self.kv_lookup_table}-ps{self.page_size}"
            + ("-gload" if self.use_global_load else "-bload")
        )

    @property
    def kv_load_mode_check(self) -> str:
        if is_page_tile_tag(self.pipeline_tag):
            return "true"
        return (
            f"fmha_batch_prefill_select_kv_load_mode(a.page_block_size, {self.bn0}, a.num_total_pages, "
            + "a.batch_stride_k, a.batch_stride_v, kElementBytes, a.k_ptr, a.v_ptr) == "
            + KV_LOAD_MODE_ENUM_MAP[self.use_global_load]
        )

    @property
    def scheck(self) -> str:
        if self.mode == "group":
            return "true/*group mode spad always true*/"  # group mode only generate spad/skpad == true
        if self.pipeline_tag == "qr_async":
            if self.spad == "t":
                return "true"  # always support
            else:
                return "true"
        elif self.pipeline_tag in ["qr"]:
            if self.spad == "t":
                return f"true /*a.seqlen_q % {self.bm0} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.seqlen_q % {self.bm0} == 0"
        else:
            assert False

    @property
    def skcheck(self) -> str:
        if self.mode == "group":
            return "true/*group mode skpad always true*/"  # group mode only generate spad/skpad == true
        if self.pipeline_tag == "qr_async":
            if self.skpad == "t":
                return f"a.seqlen_k == 0 || a.seqlen_k % {self.bn0} != 0"
            else:
                return f"a.seqlen_k != 0 && a.seqlen_k % {self.bn0} == 0"
        elif self.pipeline_tag in ["qr", "qr_fp8"]:
            if self.skpad == "t":
                return f"true /*a.seqlen_k % {self.bn0} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.seqlen_k % {self.bn0} == 0"
        else:
            assert False

    @property
    def dcheck(self) -> str:
        if self.pipeline_tag == "qr_async":
            vec = int((32 * 4) / DTYPE_BITS[self.dtype])
            if self.dpad == "t":
                return f"a.hdim_q % {vec} == 0"
            else:
                assert False
        elif self.pipeline_tag in ["qr"]:
            bk0submax = K0_MAX_SUBMAX_MAP[self.bk0max]
            if self.dpad == "t":
                return f"true /*a.hdim_q % {bk0submax} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.hdim_q % {bk0submax} == 0"
        elif is_page_tile_tag(self.pipeline_tag):
            assert self.dpad == "f"
            return f"a.hdim_q == {self.bk0max}"
        else:
            assert False

    @property
    def dvcheck(self) -> str:
        if self.pipeline_tag == "qr_async":
            vec = int((32 * 4) / DTYPE_BITS[self.dtype])
            if self.dvpad == "t":
                return f"a.hdim_v % {vec} == 0"
            else:
                assert False
        elif self.pipeline_tag in ["qr"]:
            bk0submax = K0_MAX_SUBMAX_MAP[self.bk0max]
            if self.dvpad == "t":
                return f"true /*a.hdim_v % {bk0submax} != 0*/"  # TODO: order of get_pipelines() matters! (ugly)
            else:
                return f"a.hdim_v % {bk0submax} == 0"
        elif is_page_tile_tag(self.pipeline_tag):
            assert self.dvpad == "f"
            return f"a.hdim_v == {self.bn1}"
        else:
            assert False


@dataclass
class FmhaFwdPipeline:
    tag: str

    F_vlayout: str  # row/col
    F_spad: str  # true/false
    F_skpad: str  #
    F_dpad: str  #
    F_dvpad: str  #
    F_logits: str  # t/f
    F_bias: str  # true/false
    F_lse: str  #
    F_dropout: str  #
    F_qscale: str  # no/pertensor
    F_mask: str  # value from MASK_MAP
    F_sink: str  # t/f (StreamLLM sink tokens)
    F_kv_memory_layout: str  #
    F_kv_lookup_table: str  #
    F_constraint: CppConstraint = field(default_factory=lambda: CppConstraint())

    @property
    def name(self) -> str:
        def pad_name() -> str:
            n = ""
            if self.F_spad == "t":
                n += "s"
            if self.F_skpad == "t":
                n += "sk"
            if self.F_dpad == "t":
                n += "d"
            if self.F_dvpad == "t":
                n += "dv"
            if n != "":
                n = "p" + n
            return n

        pn = pad_name()
        n = f"{self.tag}_v{self.F_vlayout[0]}"
        if pn != "":
            n += f"_{pn}"
        else:
            n += "_npad"

        if self.F_logits == "t":
            n += "_logits"
        else:
            n += "_nlogits"

        if self.F_bias != "no":
            n += f"_{self.F_bias}"
        else:
            n += "_nbias"

        if self.F_mask[0:2] == "s_":
            if self.F_mask == "s_mask":
                n += "_mask"
            else:
                n += "_nmask"
        else:
            if self.F_mask != "no":
                n += f"_m{self.F_mask[0]}"
            else:
                n += "_nmask"

        if self.F_lse == "t":
            n += "_lse"
        else:
            n += "_nlse"

        if self.F_dropout == "t":
            n += "_dropout"
        else:
            n += "_ndropout"

        if self.F_qscale != "no":
            n += f"_{self.F_qscale}"
        else:
            n += "_nqscale"

        if self.F_sink == "t":
            n += "_sink"
        else:
            n += "_nsink"

        n += "_" + self.F_kv_memory_layout + "_" + self.F_kv_lookup_table
        return n


class FmhaFwdApiPool:
    def __init__(self, mask_impl):
        self.pool = dict()
        self.mask_impl = mask_impl

    def register_traits(self, trait: FmhaFwdApiTrait) -> None:
        # TODO: do we need to check duplication?
        if trait.dtype not in self.pool.keys():
            self.pool[trait.dtype] = dict()
        if trait.hdim not in self.pool[trait.dtype].keys():
            self.pool[trait.dtype][trait.hdim] = list()

        self.pool[trait.dtype][trait.hdim].append(copy.copy(trait))

    @property
    def api(self) -> str:
        per_dtypes = str()
        for i, dtype in enumerate(self.pool.keys()):
            per_hdim_case = str()
            for j, hdim in enumerate(self.pool[dtype].keys()):
                traits = self.pool[dtype][hdim]
                inners = str()
                for k, trait in enumerate(traits):
                    if_k = "if" if k == 0 else "else if"
                    inners = inners + FMHA_FWD_API_INNER_DISPATCH.format(
                        F_if=if_k,
                        F_mode=MODE_MAP[trait.mode],
                        F_vlayout=LAYOUT_MAP[trait.vlayout],
                        F_pipeline_enum=PIPELINE_ENUM_MAP[trait.pipeline_tag],
                        F_logits=BOOL_MAP[trait.logits],
                        F_mask=get_mask_cpp_type(trait.mask),
                        F_mask_check=get_mask_cpp_check_expr(trait.mask),
                        F_bias_check=BIAS_CHECK_MAP[trait.bias],
                        F_bias=BIAS_MAP[trait.bias],
                        F_lse=BOOL_MAP[trait.lse],
                        F_dropout=BOOL_MAP[trait.dropout],
                        F_qscale_check=QSCALE_CHECK_MAP[trait.qscale],
                        F_qscale=QSCALE_MAP[trait.qscale],
                        F_scheck=trait.scheck,
                        F_skcheck=trait.skcheck,
                        F_dcheck=trait.dcheck,
                        F_dvcheck=trait.dvcheck,
                        F_constraint=trait.constraint,
                        F_arch_host=trait.arch_host,
                        F_spad=BOOL_MAP[trait.spad],
                        F_skpad=BOOL_MAP[trait.skpad],
                        F_dpad=BOOL_MAP[trait.dpad],
                        F_dvpad=BOOL_MAP[trait.dvpad],
                        F_bm0=trait.bm0,
                        F_bn0=trait.bn0,
                        F_bk0=trait.bk0,
                        F_bn1=trait.bn1,
                        F_bk1=trait.bk1,
                        F_bk0max=trait.bk0max,
                        F_occupancy=trait.occupancy,
                        F_hdim=hdim,
                        F_dtype=FWD_DTYPE_MAP[dtype],
                        F_kv_memory_layout=KV_MEMORY_LAYOUT_ENUM_MAP[
                            trait.kv_memory_layout
                        ],
                        F_kv_lookup_table=KV_LOOKUP_TABLE_ENUM_MAP[
                            trait.kv_lookup_table
                        ],
                        F_page_size=trait.page_size,
                        F_sink=BOOL_MAP[trait.sink],
                        F_kv_load_mode=KV_LOAD_MODE_ENUM_MAP[trait.use_global_load],
                        F_kv_load_mode_check=trait.kv_load_mode_check,
                    )
                if_j = "if" if j == 0 else "else if"
                per_hdim_case = per_hdim_case + FMHA_FWD_API_PER_HDIM_CASE.format(
                    F_if=if_j, F_hdim=hdim, F_hdim_v=trait.bn1, F_inner_dispatch=inners
                )
            if_i = "if" if i == 0 else "else if"
            uses_kv_load_mode = any(
                not is_page_tile_tag(trait.pipeline_tag)
                for traits in self.pool[dtype].values()
                for trait in traits
            )
            per_dtype = (
                FMHA_FWD_API_PER_DTYPE
                if uses_kv_load_mode
                else FMHA_BATCH_PREFILL_PAGE_TILE_API_PER_DTYPE
            )
            per_dtypes = per_dtypes + per_dtype.format(
                F_if=if_i,
                F_dtype=dtype,
                F_element_bytes=DTYPE_BYTES[dtype],
                F_hdim_case=per_hdim_case,
            )
        if not per_dtypes:
            # empty string we add some ignore to suppress warning in api
            per_dtypes += "    (void)t; (void)s; (void)a;"
        has_page_tile = any(
            is_page_tile_tag(trait.pipeline_tag)
            for traits in self.pool.values()
            for h_traits in traits.values()
            for trait in h_traits
        )
        get_blocks_fn = (
            """    [[maybe_unused]] auto get_num_blocks = [&](unsigned kM0) {
        if (device_name != "gfx1250") {
            return get_num_thread_blocks(
                static_cast<unsigned>(a.batch),
                static_cast<unsigned>(a.nhead_q),
                static_cast<unsigned>(a.max_seqlen_q),
                kM0);
        }
        const bool can_pack = a.num_splits == 1 && !t.has_sink &&
                              t.bias_type == bias_enum::no_bias && !t.has_lse;
        const ck_tile::index_t q_align = (t.data_type == "fp8bf16") ? 16 : 8;
        return ck_tile::detail::ComputeFmhaPageTilePackedNumBlocks(
            can_pack,
            t.mask_type != mask_enum::no_mask,
            a.window_size_left,
            a.batch,
            a.max_seqlen_q,
            a.nhead_q,
            a.nhead_k,
            a.hdim_q,
            a.hdim_v,
            q_align,
            a.stride_q,
            a.nhead_stride_q,
            a.stride_o,
            a.nhead_stride_o,
            static_cast<ck_tile::index_t>(kM0));
    };
    [[maybe_unused]] auto can_use_m256_w8 = [&]() {
        const bool can_pack = device_name == "gfx1250" && a.num_splits == 1 && !t.has_sink &&
                              t.bias_type == bias_enum::no_bias && !t.has_lse;
        const bool is_bottom_right =
            (t.mask_type == mask_enum::mask_bottom_right ||
             t.mask_type == mask_enum::window_generic) &&
            a.mask_type != static_cast<ck_tile::index_t>(
                               ck_tile::GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT) &&
            a.mask_type !=
                static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::NO_MASK);
        return ck_tile::detail::CanUseFmhaPageTileM256W8(
            can_pack,
            is_bottom_right,
            a.window_size_left,
            a.window_size_right,
            num_cus,
            a.batch,
            a.max_seqlen_q,
            a.seqlen_k,
            a.nhead_q,
            a.nhead_k,
            a.hdim_q,
            a.hdim_v,
            a.stride_q,
            a.nhead_stride_q,
            a.stride_o,
            a.nhead_stride_o);
    };
    [[maybe_unused]] auto can_use_d128_m256_w8 = [&]() {
        const bool ok_base = device_name == "gfx1250" && a.num_splits == 1 && !t.has_sink &&
                             t.bias_type == bias_enum::no_bias && !t.has_logits_soft_cap;
        const bool is_unmasked = t.mask_type == mask_enum::no_mask;
        const bool is_causal_or_left =
            (t.mask_type == mask_enum::mask_top_left ||
             t.mask_type == mask_enum::mask_bottom_right ||
             t.mask_type == mask_enum::window_generic) &&
            a.mask_type !=
                static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::NO_MASK) &&
            a.mask_type !=
                static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::MASK_GENERIC);
        return ck_tile::detail::CanUseFmhaPageTileD128M256W8(
            ok_base,
            is_unmasked,
            is_causal_or_left,
            a.window_size_left,
            a.window_size_right,
            num_cus,
            a.batch,
            a.max_seqlen_q,
            a.seqlen_k,
            a.nhead_q);
    };
    [[maybe_unused]] auto can_use_d64_m128_n64 = [&]() {
        if(t.data_type == "bf16" && t.page_size == 64 &&
           t.kv_lookup_table ==
               ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D)
        {
            const bool ok_base = device_name == "gfx1250" && a.num_splits == 1 && !t.has_sink &&
                                 t.bias_type == bias_enum::no_bias && !t.has_lse &&
                                 !t.has_logits_soft_cap;
            const bool is_vec =
                t.kv_memory_layout ==
                ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
            const bool is_unmasked = t.mask_type == mask_enum::no_mask;
            const bool is_valid_mask =
                (t.mask_type == mask_enum::mask_top_left ||
                 t.mask_type == mask_enum::mask_bottom_right ||
                 t.mask_type == mask_enum::window_generic) &&
                a.mask_type !=
                    static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::NO_MASK) &&
                a.mask_type !=
                    static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::MASK_GENERIC);
            return ck_tile::detail::CanUseFmhaPageTileD64M128N64Asm(
                ok_base,
                is_vec,
                is_unmasked,
                is_valid_mask,
                a.window_size_left,
                num_cus,
                a.batch,
                a.max_seqlen_q,
                a.seqlen_k,
                a.nhead_q,
                a.nhead_k,
                a.hdim_q,
                a.hdim_v,
                a.q_ptr,
                a.k_ptr,
                a.v_ptr,
                a.o_ptr,
                a.stride_q,
                a.nhead_stride_q,
                a.stride_k,
                a.nhead_stride_k,
                a.stride_v,
                a.nhead_stride_v,
                a.stride_o,
                a.nhead_stride_o,
                a.batch_stride_k,
                a.batch_stride_v);
        }
        const bool can_pack = device_name == "gfx1250" && a.num_splits == 1 && !t.has_sink &&
                              t.bias_type == bias_enum::no_bias && !t.has_lse &&
                              !t.has_logits_soft_cap;
        const bool is_bottom_right =
            (t.mask_type == mask_enum::mask_bottom_right ||
             t.mask_type == mask_enum::window_generic) &&
            a.mask_type != static_cast<ck_tile::index_t>(
                               ck_tile::GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT) &&
            a.mask_type !=
                static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::NO_MASK);
        return ck_tile::detail::CanUseFmhaPageTileD64M128N64(
            can_pack,
            is_bottom_right,
            a.window_size_left,
            a.window_size_right,
            num_cus,
            a.batch,
            a.max_seqlen_q,
            a.seqlen_k,
            a.nhead_q,
            a.nhead_k,
            a.hdim_q,
            a.hdim_v,
            a.stride_q,
            a.nhead_stride_q,
            a.stride_o,
            a.nhead_stride_o);
    };
    [[maybe_unused]] auto can_use_d64_m256_n64_asm = [&]() {
        const bool ok_base =
            device_name == "gfx1250" && a.num_splits == 1 && t.data_type == "bf16" &&
            t.page_size == 64 &&
            t.kv_lookup_table ==
                ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D &&
            !t.has_sink && t.bias_type == bias_enum::no_bias && !t.has_lse &&
            !t.has_logits_soft_cap;
        const bool is_vec =
            t.kv_memory_layout ==
            ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;
        const bool is_unmasked = t.mask_type == mask_enum::no_mask;
        const bool is_valid_mask =
            (t.mask_type == mask_enum::mask_top_left ||
             t.mask_type == mask_enum::mask_bottom_right ||
             t.mask_type == mask_enum::window_generic) &&
            a.mask_type !=
                static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::NO_MASK) &&
            a.mask_type !=
                static_cast<ck_tile::index_t>(ck_tile::GenericAttentionMaskEnum::MASK_GENERIC);
        return ck_tile::detail::CanUseFmhaPageTileD64M256N64Asm(
            ok_base,
            is_vec,
            is_unmasked,
            is_valid_mask,
            a.window_size_left,
            num_cus,
            a.batch,
            a.max_seqlen_q,
            a.seqlen_k,
            a.nhead_q,
            a.nhead_k,
            a.hdim_q,
            a.hdim_v,
            a.q_ptr,
            a.k_ptr,
            a.v_ptr,
            a.o_ptr,
            a.stride_q,
            a.nhead_stride_q,
            a.stride_k,
            a.nhead_stride_k,
            a.stride_v,
            a.nhead_stride_v,
            a.stride_o,
            a.nhead_stride_o,
            a.batch_stride_k,
            a.batch_stride_v);
    };"""
            if has_page_tile
            else """    [[maybe_unused]] auto get_num_blocks = [&](unsigned kM0) {
        return get_num_thread_blocks(a.batch, a.nhead_q, a.max_seqlen_q, kM0);
    };"""
        )
        return FMHA_FWD_KERNEL_HEADER + FMHA_FWD_API.format(
            F_get_num_blocks=get_blocks_fn, F_dispatch=per_dtypes
        )


@dataclass
class FmhaFwdTileSize:
    F_bm0: int  # tile size along q seqlen (block size)
    F_bn0: int  # tile size along k seqlen
    F_bk0: int  # tile size along qk gemm unroll
    F_bn1: int  # tile size along v head_dim
    F_bk1: int  # tile size along kv gemm unroll
    F_bk0max: int  # total length of K0, used for pipeline that need load Q at once (or repeately load Q as a whole tile)
    F_rm0: int  # number of warps for gemm0 along q seqlen
    F_rn0: int  # number of warps for gemm0 along k seqlen
    F_rk0: int  # number of warps for gemm0 along head dim q (not used)
    F_rm1: int  # number of warps for gemm1 along q seqlen
    F_rn1: int  # number of warps for gemm1 along head dim v
    F_rk1: int  # number of warps for gemm1 along k seqlen (not used)
    F_wm0: int  # gemm0 warp size along m
    F_wn0: int  # gemm0 warp size along n
    F_wk0: int  # gemm0 warp size along k
    F_wm1: int  # gemm1 warp size along m
    F_wn1: int  # gemm1 warp size along n
    F_wk1: int  # gemm1 warp size along k
    F_occupancy: int  # occupancy, -1 will let pipeline decide the occupancy, other value will overwrite occupancy
    F_constraint: CppConstraint = field(default_factory=lambda: CppConstraint())
    # Optional compile-time arch guard for this tile's device code. When set,
    # the kernel body is only instantiated during the device pass for matching
    # archs (host pass always keeps it so the host symbol still exists). This is
    # independent from F_constraint, which is a runtime dispatch predicate.
    F_arch: Optional[ArchTrait] = None

    @property
    def name(self) -> str:
        return (
            f"b{self.F_bm0}x{self.F_bn0}x{self.F_bk0}x{self.F_bn1}x{self.F_bk1}x{self.F_bk0max}"
            + f"_r{self.F_rm0}x{self.F_rn0}x{self.F_rk0}_r{self.F_rm1}x{self.F_rn1}x{self.F_rk1}"
            + f"_w{self.F_wm0}x{self.F_wn0}x{self.F_wk0}_w{self.F_wm1}x{self.F_wn1}x{self.F_wk1}"
            + ("" if self.F_occupancy == -1 else f"_o{self.F_occupancy}")
        )


@dataclass
class FmhaFwdKernel:
    F_idx: int  # this is not a tunable, but a counter to differentiate symbol
    F_hdim: int  # hdim
    F_dtype: str  # data type
    F_mode: str  # value from MODE_MAP
    F_tile: FmhaFwdTileSize
    F_pipeline: FmhaFwdPipeline
    mask_impl: str
    F_page_size: int = 1  # page block size
    F_use_global_load: bool = False  # use global_load_lds_* for >2GB KV cache

    @property
    def template(self) -> str:
        page_tile = is_page_tile_tag(self.F_pipeline.tag)
        header = (
            FMHA_FWD_KERNEL_HEADER
            + (FMHA_BATCH_PREFILL_PAGE_TILE_INCLUDE if page_tile else "")
        )
        if page_tile:
            launch = FMHA_BATCH_PREFILL_PAGE_TILE_LAUNCH
            ws_bytes = FMHA_BATCH_PREFILL_PAGE_TILE_WS_BYTES.format(
                F_idx=self.F_idx
            )
        else:
            launch = FMHA_BATCH_PREFILL_LAUNCH
            ws_bytes = FMHA_BATCH_PREFILL_WS_BYTES
        fields = self._fields(launch, ws_bytes)
        types = FMHA_FWD_KERNEL_TYPES.format(**fields)
        return header + FMHA_FWD_KERNEL_BODY.format(
            F_arch_check=self._arch_check(),
            F_types=types,
            F_func=FMHA_FWD_KERNEL_FUNC.format(**fields),
        )

    def _fields(self, launch: str, ws_bytes: str) -> dict:
        dtype = FWD_DTYPE_MAP[self.F_dtype]
        kernel_odata = f"typename FmhaFwdTypeConfig<fmha_dtype_{self.F_idx}>::ODataType"
        epilogue_odata = f"typename FmhaFwdTypeConfig<{dtype}>::ODataType"
        return dict(
            F_kname=self.name,
            F_idx=self.F_idx,
            F_hdim=self.F_hdim,
            F_dtype=FWD_DTYPE_MAP[self.F_dtype],
            F_bm0=self.F_tile.F_bm0,
            F_bn0=self.F_tile.F_bn0,
            F_bk0=self.F_tile.F_bk0,
            F_bn1=self.F_tile.F_bn1,
            F_bk1=self.F_tile.F_bk1,
            F_bk0max=self.F_tile.F_bk0max,
            F_rm0=self.F_tile.F_rm0,
            F_rn0=self.F_tile.F_rn0,
            F_rk0=self.F_tile.F_rk0,
            F_rm1=self.F_tile.F_rm1,
            F_rn1=self.F_tile.F_rn1,
            F_rk1=self.F_tile.F_rk1,
            F_wm0=self.F_tile.F_wm0,
            F_wn0=self.F_tile.F_wn0,
            F_wk0=self.F_tile.F_wk0,
            F_wm1=self.F_tile.F_wm1,
            F_wn1=self.F_tile.F_wn1,
            F_wk1=self.F_tile.F_wk1,
            F_vlayout=LAYOUT_MAP[self.F_pipeline.F_vlayout],
            F_spad=BOOL_MAP[self.F_pipeline.F_spad],
            F_skpad=BOOL_MAP[self.F_pipeline.F_skpad],
            F_dpad=BOOL_MAP[self.F_pipeline.F_dpad],
            F_dvpad=BOOL_MAP[self.F_pipeline.F_dvpad],
            F_logits=BOOL_MAP[self.F_pipeline.F_logits],
            F_bias=BIAS_MAP[self.F_pipeline.F_bias],
            F_lse=BOOL_MAP[self.F_pipeline.F_lse],
            F_dropout=BOOL_MAP[self.F_pipeline.F_dropout],
            F_qscale=QSCALE_MAP[self.F_pipeline.F_qscale],
            F_occupancy=self.F_tile.F_occupancy,
            F_kv_memory_layout=KV_MEMORY_LAYOUT_ENUM_MAP[
                self.F_pipeline.F_kv_memory_layout
            ],
            F_kv_lookup_table=KV_LOOKUP_TABLE_ENUM_MAP[
                self.F_pipeline.F_kv_lookup_table
            ],
            F_pipeline_enum=PIPELINE_ENUM_MAP[self.F_pipeline.tag],
            F_mask=get_mask_cpp_type(self.F_pipeline.F_mask),
            F_mode=MODE_MAP[self.F_mode],
            F_pipeline=FMHA_BATCH_PREFILL_PIPELINE_MAP[self.F_pipeline.tag],
            F_kernel=FMHA_BATCH_PREFILL_KERNEL_MAP[self.F_pipeline.tag],
            F_launch=launch,
            F_ws_bytes=ws_bytes,
            F_kernel_odata=kernel_odata,
            F_epilogue_odata=epilogue_odata,
            F_kernel_lse=BOOL_MAP[self.F_pipeline.F_lse],
            F_page_size=self.F_page_size,
            F_sink=BOOL_MAP[self.F_pipeline.F_sink],
            F_kv_load_mode=KV_LOAD_MODE_ENUM_MAP[self.F_use_global_load],
        )

    def _arch_check(self) -> str:
        # Combine any arch guards that apply to this kernel.
        checks = []
        if self.F_use_global_load:
            checks.append(CDNA3_PLUS_ARCH.preprocessor_check)
        if self.F_tile.F_arch is not None:
            checks.append(self.F_tile.F_arch.preprocessor_check)
        if not checks:
            return "true"
        return " && ".join(f"({c})" for c in checks)

    @property
    def name(self) -> str:
        # TODO: we don't encode idx here
        load_tag = (
            ""
            if is_page_tile_tag(self.F_pipeline.tag)
            else ("gload_" if self.F_use_global_load else "bload_")
        )
        return (
            f"fmha_batch_prefill_d{self.F_hdim}_{self.F_dtype}_{self.F_mode}_ps{self.F_page_size}_"
            + load_tag
            + self.F_tile.name
            + "_"
            + self.F_pipeline.name
        )

    @property
    def filename(self) -> str:
        return self.name + ".cpp"

    def api_trait(self) -> FmhaFwdApiTrait:
        return FmhaFwdApiTrait(
            pipeline_tag=self.F_pipeline.tag,
            hdim=str(self.F_hdim),
            dtype=self.F_dtype,
            mode=self.F_mode,
            bm0=self.F_tile.F_bm0,
            bn0=self.F_tile.F_bn0,
            bk0=self.F_tile.F_bk0,
            bn1=self.F_tile.F_bn1,
            bk1=self.F_tile.F_bk1,
            bk0max=self.F_tile.F_bk0max,
            vlayout=self.F_pipeline.F_vlayout,
            mask=self.F_pipeline.F_mask,
            logits=self.F_pipeline.F_logits,
            bias=self.F_pipeline.F_bias,
            lse=self.F_pipeline.F_lse,
            dropout=self.F_pipeline.F_dropout,
            qscale=self.F_pipeline.F_qscale,
            spad=self.F_pipeline.F_spad,
            skpad=self.F_pipeline.F_skpad,
            dpad=self.F_pipeline.F_dpad,
            dvpad=self.F_pipeline.F_dvpad,
            sink=self.F_pipeline.F_sink,
            constraint=self.F_tile.F_constraint & self.F_pipeline.F_constraint,
            kv_memory_layout=self.F_pipeline.F_kv_memory_layout,
            kv_lookup_table=self.F_pipeline.F_kv_lookup_table,
            page_size=self.F_page_size,
            use_global_load=self.F_use_global_load,
            arch_host=(
                self.F_tile.F_arch.device_name_check
                if self.F_tile.F_arch is not None
                else "true"
            ),
            occupancy=int(self.F_tile.F_occupancy),
        )


class KernelComponentFactory:
    @staticmethod
    def get_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        unsplit = CppConstraint("a.num_splits == 1")
        if dtype in ["fp16", "bf16"]:
            return {
                128 : [FmhaFwdTileSize(128, 128, 32, 128, 32,  128,  4, 1, 1,  4, 1, 1,  32, 32, 16,  32, 32, 16,  -1, unsplit)],
                256 : [
                    FmhaFwdTileSize(128,  32, 16, 256, 16,  256,  4, 1, 1,  4, 1, 1,  32, 32, 16,  32, 32, 16, 2, unsplit & CppConstraint("num_cus < 128"), GFX942_ARCH),
                    FmhaFwdTileSize(128, 128, 32, 256, 32,  256,  4, 1, 1,  4, 1, 1,  32, 32, 16,  32, 32, 16,  -1, unsplit),
                ],
            }  # fmt: skip
        elif dtype in ["fp8bf16"]:
            return {
                128 : [FmhaFwdTileSize(128, 128, 32, 128, 32,  128,  4, 1, 1,  4, 1, 1,  32, 32, 32,  32, 32, 32,  -1, unsplit)],
                256 : [
                    FmhaFwdTileSize(128,  64, 32, 256, 32,  256,  4, 1, 1,  4, 1, 1,  32, 32, 32,  32, 32, 32,  2, unsplit & CppConstraint("num_cus < 128"), GFX942_ARCH),
                    FmhaFwdTileSize(128, 128, 32, 256, 32,  256,  4, 1, 1,  4, 1, 1,  32, 32, 32,  32, 32, 32,  -1, unsplit),
                ],
            }  # fmt: skip
        else:
            return None

    @staticmethod
    def get_pipelines(dtype, hdim, receipt, mask_impl) -> List[FmhaFwdPipeline]:
        # this function will populate a list possible pipelines
        # TODO: the order of List matters! the later in this list will be also be checked later
        # TODO: currently for qr pipeline, let 't' padding to appear later!!
        # TODO: how to design this more generic?
        pipelines = []
        if dtype in ["fp16", "bf16"]:
            qscale = "no"
            for (
                logits,
                mask,
                bias,
                lse,
                dropout,
                sink,
                kv_memory_layout,
                kv_lookup_table,
            ) in itertools.product(
                ["t", "f"],
                get_mask_map(mask_impl).keys(),
                BIAS_MAP.keys(),
                ["t", "f"],
                ["t", "f"],
                ["t", "f"],
                SUPPORTED_KV_MEMORY_LAYOUT,
                SUPPORTED_KV_LOOKUP_TABLE,
            ):
                # sink tokens are only meaningful when masking is enabled;
                # skip the sink="t" + nomask combinations to avoid emitting
                # kernels that can never be dispatched.
                if sink == "t" and mask in ("no", "s_no"):
                    continue
                pipelines.append(FmhaFwdPipeline("qr_async", "row", "t", "t", "t", "t", logits, bias, lse, dropout, qscale, mask, sink, kv_memory_layout, kv_lookup_table))  # fmt: skip
        elif dtype in ["fp8bf16"]:
            # no need lse/dropout kernels (sink is supported via kHasSink)
            for (
                logits,
                qscale,
                mask,
                bias,
                sink,
                kv_memory_layout,
                kv_lookup_table,
            ) in itertools.product(
                ["t", "f"],
                ["pertensor", "kv_blockscale"],
                get_mask_map(mask_impl).keys(),
                ["no"],
                ["t", "f"],
                SUPPORTED_KV_MEMORY_LAYOUT,
                SUPPORTED_KV_LOOKUP_TABLE,
            ):
                # sink tokens are only meaningful when masking is enabled;
                # skip the sink="t" + nomask combinations to avoid emitting
                # kernels that can never be dispatched.
                if sink == "t" and mask in ("no", "s_no"):
                    continue
                pipelines.append(FmhaFwdPipeline("qr_async", "row", "t", "t", "t", "t", logits, bias, "f", "f", qscale, mask, sink, kv_memory_layout, kv_lookup_table))  # fmt: skip
        else:
            assert False
        return pipelines


class CustomFactory(KernelComponentFactory):
    @staticmethod
    def get_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        result = KernelComponentFactory.get_hdim_tile_size_dict(dtype)
        if dtype in ["fp16", "bf16"]:
            if 128 in result.keys():
                result[128].insert(0, FmhaFwdTileSize( 64, 128, 64, 128, 64,  128,  4, 1, 1,  4, 1, 1,  16, 16, 16,  16, 16, 16,  -1, CppConstraint("a.num_splits == 1 && get_num_blocks(128) < num_cus * min_cu_util_rate")))  # fmt: skip
        return result


def receipt_accepts(receipt, dtype: str, mode: str, pipeline: FmhaFwdPipeline) -> bool:
    # 2 - Flash attention integration
    if receipt in (2, 3):
        cond = dtype in ["fp16", "bf16"]
        cond &= pipeline.F_vlayout == "row"
        cond &= pipeline.F_bias in ["no", "alibi"]
        cond &= pipeline.F_qscale == "no"
        if not cond:
            return False
    # PyTorch integration
    elif receipt == 4:
        cond = dtype in ["fp16", "bf16"]
        cond &= pipeline.F_vlayout == "row"
        cond &= pipeline.F_bias in ["no", "bias"]
        cond &= pipeline.F_qscale == "no"
        if not cond:
            return False
    # Aiter(mha_fwd) integration
    elif receipt == 100:
        cond = dtype in ["fp16", "bf16"]
        cond &= mode == "batch"
        cond &= pipeline.F_vlayout == "row"
        cond &= pipeline.F_qscale == "no"
        if not cond:
            return False
    # Aiter(mha_batch_prefill) integration
    elif receipt == 200:
        cond = dtype in ["fp16", "bf16", "fp8bf16"]
        cond &= mode == "group"
        cond &= pipeline.F_vlayout == "row"
        if not cond:
            return False
    # aiter::mha_batch_prefill C++ api integration
    elif receipt == 600:
        cond = dtype in ["fp16", "bf16", "fp8bf16"]
        cond &= mode == "group"
        cond &= pipeline.F_vlayout == "row"
        cond &= pipeline.F_qscale == "no"
        if not cond:
            return False
    elif receipt == 700:
        return False  # TE does not use this API

    # fp32 only
    if receipt == 800 or receipt == 801:
        return dtype == "fp32"
    return True


class PageTileFactoryGfx125:
    """gfx1250 (non-strict) page-tile kernel codegen factory.

    Generated BF16/FP16 coverage: D64 and D128, page sizes 16/64/128 (PAGE_TILE_SUPPORTED_PAGE_SIZE),
    group mode only, linear K/V pool with vLLM 2D or SGLang 1D page table, vectorized K/V pool
    restricted to BF16 + vLLM 2D (no FP16 or SGLang vectorized pools), no mask or simplified
    causal/sliding window from either corner, optional sink tokens + per-head sink logits (requires
    mask; excluded with ALiBi or LSE), optional tanh logits soft cap (unbiased only; excluded with
    LSE), optional ALiBi (no elementwise bias; excluded with sink or LSE), optional LSE (base
    unmodified combinations only).

    Generated FP8 (fp8bf16, per-tensor descales) coverage: D64 M128 and small-grid M64, page size
    64 only, linear or vectorized (x = 16) pool, vLLM 2D table, no mask or simplified window mask,
    no sink, bias, soft cap, or LSE."""

    # Unsplit arms: the caller asks for no KV split (num_splits 1). A problem that asks for a split
    # matches no arm: the dispatch returns -1 (runtime splits are planned inside LaunchRuntimeSplitEntry).
    UNSPLIT = CppConstraint("a.num_splits == 1")
    # 4-wave D64 BF16 M256xN64 (r4x1x1, o2) inline-ASM Exact Online Softmax arm (v5h0).
    M256_N64_ASM_D64 = CppConstraint("a.num_splits == 1 && can_use_d64_m256_n64_asm()")
    # 8-wave D64 M256xN128 (r8x1x1) arm for HBM-bound medium-small GQA>=8 full-causal grids.
    M256_D64 = CppConstraint("a.num_splits == 1 && can_use_m256_w8()")
    # 4-wave D64 M128xN64 (r4x1x1, o4) 16Qx8G specialist arm for short-KV causal grids.
    # On BF16 vLLM P=64 this routes to the inline-ASM Occ=4 Exact Online Softmax mainloop.
    M128_N64_D64 = CppConstraint("a.num_splits == 1 && can_use_d64_m128_n64()")
    # 8-wave D128 M256xN128 (r8x1x1) 3-slot 1-barrier anti-phase arm for long-sequence prefill.
    M256_D128 = CppConstraint("a.num_splits == 1 && can_use_d128_m256_w8()")

    # M64 tiles double the workgroups of grids that would place at most one M128
    # workgroup on each CU (measured on gfx1250 with 256 CUs: about 20 % less time on
    # such shapes). They come before M128, so the dispatch takes them while the constraint
    # holds and falls back to M128 otherwise. D64 M64 uses K64 PV stages (kK1 64, see
    # FmhaBatchPrefillPageTilePolicyFor).
    SMALL_GRID = CppConstraint("a.num_splits == 1 && get_num_blocks(128) <= num_cus")
    SMALL_GRID_D64 = CppConstraint(
        "a.num_splits == 1 && (get_num_blocks(128) <= num_cus || "
        "(t.page_size == 64 && 2 * get_num_blocks(128) <= 3 * num_cus))"
    )
    SMALL_GRID_FP8 = CppConstraint(
        "a.num_splits == 1 && get_num_blocks(128) <= 2 * num_cus"
    )

    @staticmethod
    def get_hdim_tile_size_dict(dtype: str) -> Optional[dict]:
        if dtype in ["fp16", "bf16"]:
            F = PageTileFactoryGfx125
            small = F.SMALL_GRID
            m128_d128 = FmhaFwdTileSize(128, 128, 32, 128, 32, 128,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  1, F.UNSPLIT, GFX1250_ARCH)  # fmt: skip
            return {
                64  : [FmhaFwdTileSize(256,  64, 32,  64, 32,  64,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  2, F.M256_N64_ASM_D64, GFX1250_ARCH),
                       FmhaFwdTileSize(128,  64, 32,  64, 32,  64,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  4, F.M128_N64_D64, GFX1250_ARCH),
                       FmhaFwdTileSize(256, 128, 32,  64, 32,  64,  8, 1, 1,  8, 1, 1,  16, 16, 32,  16, 16, 32,  1, F.M256_D64, GFX1250_ARCH),
                       FmhaFwdTileSize( 64, 128, 32,  64, 64,  64,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  1, F.SMALL_GRID_D64, GFX1250_ARCH),
                       FmhaFwdTileSize(128, 128, 32,  64, 32,  64,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  1, F.UNSPLIT, GFX1250_ARCH)],
                128 : [FmhaFwdTileSize(256, 128, 32, 128, 32, 128,  8, 1, 1,  8, 1, 1,  16, 16, 32,  16, 16, 32,  1, F.M256_D128, GFX1250_ARCH),
                       FmhaFwdTileSize( 64, 128, 32, 128, 32, 128,  4, 1, 1,  4, 1, 1,  16, 16, 32,  16, 16, 32,  1, small, GFX1250_ARCH),
                       m128_d128],
            }  # fmt: skip
        elif dtype == "fp8bf16":
            # FP8 WMMAs (16x16x64 QK, 16x16x128 PV): a full-head QK stage (bk0 = D) and one PV
            # stage over the KV tile (bk1 = 128). The M64 tile (64-key QK stages) comes first and
            # takes the grids of SMALL_GRID_FP8; the M128 tile takes the other unsplit grids.
            F = PageTileFactoryGfx125
            return {
                64 : [FmhaFwdTileSize( 64, 128, 64,  64, 128, 64,  4, 1, 1,  4, 1, 1,  16, 16, 64,  16, 16, 128,  1, F.SMALL_GRID_FP8, GFX1250_ARCH),
                      FmhaFwdTileSize(128, 128, 64,  64, 128, 64,  4, 1, 1,  4, 1, 1,  16, 16, 64,  16, 16, 128,  1, F.UNSPLIT, GFX1250_ARCH)],
            }  # fmt: skip
        else:
            return None

    @staticmethod
    def accepts(
        dtype: str, tile: FmhaFwdTileSize, pipeline: FmhaFwdPipeline, page_size: int
    ) -> bool:
        # FP8: 64-token pages only (the pipelines carry the rest of its scope).
        if dtype == "fp8bf16":
            return page_size == 64
        common_set = (
            dtype == "bf16"
            and page_size in (64, 128)
            and pipeline.F_kv_lookup_table == "vllm"
            and pipeline.F_sink == "f"
            and pipeline.F_bias == "no"
            and pipeline.F_logits == "f"
            and pipeline.F_lse == "f"
        )
        # M128xN128 covers all generated 16-bit pipelines; M128xN64, M64, and 8-wave M256 cover
        # the measured BF16 vLLM P64/P128 sets (without sink, bias, soft cap or LSE).
        if tile.F_bm0 == 128:
            if tile.F_bn0 == 64:
                return (
                    common_set
                    and tile.F_bn1 == 64
                    and (
                        pipeline.F_mask in ("s_no", "s_mask")
                        if page_size == 64
                        else pipeline.F_mask == "s_mask"
                    )
                )
            return True
        if tile.F_bm0 == 256:
            if tile.F_bn1 == 64:
                if tile.F_bn0 == 64:
                    return (
                        common_set
                        and page_size == 64
                        and pipeline.F_mask in ("s_no", "s_mask")
                    )
                return common_set and pipeline.F_mask == "s_mask"
            if tile.F_bn1 == 128:
                return (
                    dtype in ("bf16", "fp16")
                    and page_size in (64, 128)
                    and pipeline.F_kv_lookup_table == "vllm"
                    and pipeline.F_sink == "f"
                    and pipeline.F_bias == "no"
                    and pipeline.F_logits == "f"
                    and pipeline.F_mask in ("s_no", "s_mask")
                    and pipeline.F_lse in ("f", "t")
                )
            return False
        if tile.F_bm0 == 64:
            return common_set and (
                pipeline.F_kv_memory_layout == "vectorized" or tile.F_bn1 == 64
            )
        return False

    @staticmethod
    def get_pipelines(dtype, hdim, receipt, mask_impl) -> List[FmhaFwdPipeline]:
        # Simplified masks whatever mask_impl is: the kernel's stored-row mask predicate needs
        # them. The masked arm takes any window (causal, sliding, local) from either corner, like
        # the simplified-mask dispatch of the gfx9 kernels.
        pipelines = []
        if dtype == "fp8bf16":
            # Per-tensor descales; vectorized or linear K/V pool and the vLLM table; no sink,
            # bias, soft cap or LSE (the FP8 pipeline's scope).
            for mask, kv_memory_layout in itertools.product(
                ["s_no", "s_mask"], SUPPORTED_KV_MEMORY_LAYOUT
            ):
                pipelines.append(FmhaFwdPipeline("qr_tdm_fp8_sched", "row", "t", "t", "f", "f", "f", "no", "f", "f", "pertensor", mask, "f", kv_memory_layout, "vllm"))  # fmt: skip
            return pipelines
        for (
            logits,
            mask,
            bias,
            lse,
            sink,
            kv_memory_layout,
            kv_lookup_table,
        ) in itertools.product(
            ["t", "f"],
            ["s_no", "s_mask"],
            ["no", "alibi"],
            ["t", "f"],
            ["t", "f"],
            SUPPORTED_KV_MEMORY_LAYOUT,
            SUPPORTED_KV_LOOKUP_TABLE,
        ):
            # Sink tokens and sink logits share the sink instance and need a mask, as for gfx9.
            if sink == "t" and mask == "s_no":
                continue
            # The logits soft cap applies to unbiased scores, as for gfx9.
            if logits == "t" and bias != "no":
                continue
            # 5D vectorized K/V pools on gfx1250 are used with BF16/FP8 and the vLLM 2D block table.
            if kv_memory_layout == "vectorized" and (
                dtype != "bf16" or kv_lookup_table != "vllm"
            ):
                continue
            # StreamingLLM sink tokens (RoPE models) are not combined with ALiBi slopes.
            if bias == "alibi" and sink == "t":
                continue
            # Keep LSE instances for the base cascade/ring attention combinations without modifiers.
            if lse == "t" and (logits == "t" or bias != "no" or sink == "t"):
                continue
            pipelines.append(FmhaFwdPipeline("qr_tdm_sched", "row", "t", "t", "f", "f", logits, bias, lse, "f", "no", mask, sink, kv_memory_layout, kv_lookup_table))  # fmt: skip
        return pipelines


def get_fwd_blobs(
    kernel_filter: Optional[str],
    receipt,
    optdim_list,
    mask_impl,
    targets: Optional[List[str]] = None,
) -> Tuple[FmhaFwdApiPool, List[FmhaFwdKernel]]:
    filters = [p for p in (kernel_filter or "").split("|") if p]
    # The gfx9 batch_prefill pipeline uses gfx9-specific async scatter-gather buffer addressing
    # (amd_buffer_addressing.hpp raw buffer loads) that is not compatible with
    # non-gfx9 architectures (gfx11/gfx12/gfx10 are wave32 and use different
    # buffer instruction formats). gfx125x uses the TDM page-tile kernel instead; any other
    # target gets no batch_prefill kernels. gfx9 and gfx125x are not generated together: the
    # dispatch has one head-dim chain per data type, so a gfx9 request would stop at a head-dim
    # case only page-tile kernels serve.
    target_list = [t.split(":", 1)[0] for t in (targets if targets is not None else ["gfx9"])]
    has_gfx9 = any(t.startswith("gfx9") for t in target_list)
    has_page_tile = any(t == GFX1250_ARCH.name for t in target_list)
    has_unsupported = any(
        not (t.startswith("gfx9") or t == GFX1250_ARCH.name)
        for t in target_list
    )
    # TODO: we don't support tuning yet, so pick up one value for vlayout/pipeline/pad
    #       support this in future

    gen = list()
    api_pool = FmhaFwdApiPool(mask_impl)

    if has_unsupported:
        return api_pool, gen
    if has_gfx9 and has_page_tile:
        raise ValueError(
            "batch_prefill: generate the gfx9 and gfx125x targets in separate builds"
        )

    for dtype in FWD_DTYPE_MAP.keys() if has_gfx9 else []:
        d = CustomFactory.get_hdim_tile_size_dict(dtype)
        if d is None:
            continue
        # for hdim_str, mode, mask, bias, lse in itertools.product(d.keys(), MODE_MAP.keys(), MASK_MAP.keys(), ["t", "f"], ["t", "f"]):
        for (hdim, tiles), mode in itertools.product(d.items(), MODE_MAP.keys()):
            # batch_prefill pipeline requires group mode (static_assert in pipeline problem)
            if mode != "group":
                continue
            for tile, pipeline in itertools.product(
                tiles, CustomFactory.get_pipelines(dtype, hdim, receipt, mask_impl)
            ):
                if mode == "group":
                    if pipeline.F_spad != "t" or pipeline.F_skpad != "t":
                        # in group mode, spad/skpad must be true, since we can't predict if seqlen of current batch need pad or not
                        continue
                if hdim == 192 and tile.F_bn1 == 128:
                    # NOTE: this is used to speedup deepseek prefill case, we don't gen training
                    if (
                        pipeline.F_bias != "no"
                        or pipeline.F_lse == "t"
                        or pipeline.F_dropout == "t"
                    ):
                        continue
                # logits_soft_cap is only allowed if no bias
                if not (
                    (pipeline.F_logits == "t" and pipeline.F_bias == "no")
                    or pipeline.F_logits == "f"
                ):
                    continue

                # Generate kernels for both page_size=16 and page_size=1024
                for page_size in SUPPORTED_PAGE_SIZE:
                    if page_size == 1 and pipeline.F_kv_memory_layout != "linear":
                        continue
                    # kv_blockscale requires page_size >= kN0 (tile.F_bn0)
                    # This ensures all tokens in a main loop iteration belong to the same page
                    if pipeline.F_qscale == "kv_blockscale" and page_size < tile.F_bn0:
                        continue
                    k = FmhaFwdKernel(
                        F_idx=0,
                        F_hdim=hdim,
                        F_dtype=dtype,
                        F_mode=mode,
                        F_tile=tile,
                        F_pipeline=pipeline,
                        mask_impl=mask_impl,
                        F_page_size=page_size,
                    )
                    if kernel_filter != "":
                        if not any(fnmatch.fnmatch(k.name, pat) for pat in filters):
                            continue
                    if optdim_list != [-1]:
                        if hdim not in optdim_list:
                            continue
                    if not receipt_accepts(receipt, dtype, mode, pipeline):
                        continue

                    api_pool.register_traits(k.api_trait())
                    gen.append(k)

                    # For page_size < kN0 (tile.F_bn0), also generate a GLOBAL_LOAD_LDS
                    # variant for >2GB KV cache support. The default (BUFFER_LOAD) uses SRD
                    # buffer_load (fast, <2GB). GLOBAL_LOAD_LDS uses global_load_lds_*
                    # (slower, handles >2GB).
                    if page_size < tile.F_bn0:
                        k_global_load = FmhaFwdKernel(
                            F_idx=0,
                            F_hdim=hdim,
                            F_dtype=dtype,
                            F_mode=mode,
                            F_tile=tile,
                            F_pipeline=pipeline,
                            mask_impl=mask_impl,
                            F_page_size=page_size,
                            F_use_global_load=True,
                        )
                        api_pool.register_traits(k_global_load.api_trait())
                        gen.append(k_global_load)

    for dtype in FWD_DTYPE_MAP.keys() if has_page_tile else []:
        d = PageTileFactoryGfx125.get_hdim_tile_size_dict(dtype)
        if d is None:
            continue
        for hdim, tiles in d.items():
            pipelines = PageTileFactoryGfx125.get_pipelines(
                dtype, hdim, receipt, mask_impl
            )
            for tile, pipeline, page_size in itertools.product(
                tiles, pipelines, PAGE_TILE_SUPPORTED_PAGE_SIZE
            ):
                if not PageTileFactoryGfx125.accepts(dtype, tile, pipeline, page_size):
                    continue
                k = FmhaFwdKernel(
                    F_idx=0,
                    F_hdim=hdim,
                    F_dtype=dtype,
                    F_mode="group",
                    F_tile=tile,
                    F_pipeline=pipeline,
                    mask_impl=mask_impl,
                    F_page_size=page_size,
                )
                if kernel_filter != "":
                    if not any(fnmatch.fnmatch(k.name, pat) for pat in filters):
                        continue
                if optdim_list != [-1]:
                    if hdim not in optdim_list:
                        continue
                if not receipt_accepts(receipt, dtype, "group", pipeline):
                    continue
                api_pool.register_traits(k.api_trait())
                gen.append(k)

    return (api_pool, gen)


def write_single_fwd_kernel(kernel: FmhaFwdKernel, autogen_dir: Path) -> None:
    update_file(autogen_dir / kernel.filename, kernel.template)


def write_fwd_api(api_pool: FmhaFwdApiPool, autogen_dir: Path) -> None:
    update_file(autogen_dir / FMHA_FWD_API_FILENAME, api_pool.api)


def write_blobs(
    targets: List[str],
    output_dir: Path,
    kernel_filter: str,
    receipt,
    optdim_list,
    mask_impl,
) -> None:
    api_pool, kernels = get_fwd_blobs(
        kernel_filter, receipt, optdim_list, mask_impl, targets
    )
    for kernel in kernels:
        write_single_fwd_kernel(kernel, output_dir)
    write_fwd_api(api_pool, output_dir)


def list_blobs(
    targets: List[str],
    file_path: Path,
    kernel_filter: str,
    receipt,
    optdim_list,
    mask_impl,
) -> None:
    with file_path.open("a") as f:
        _, kernels = get_fwd_blobs(
            kernel_filter, receipt, optdim_list, mask_impl, targets
        )
        for kernel in kernels:
            f.write((file_path.parent / GEN_DIR / kernel.filename).as_posix() + "\n")
        f.write((file_path.parent / GEN_DIR / FMHA_FWD_API_FILENAME).as_posix() + "\n")
