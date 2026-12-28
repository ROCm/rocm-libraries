# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Batch prefill codegen: per-target kernel selection and the rendered dispatch (CPU only)."""

import ast
import itertools
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_CK_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_CK_ROOT / "example" / "ck_tile" / "01_fmha"))

from codegen.ops.fmha_batch_prefill import get_fwd_blobs, is_page_tile_tag  # noqa: E402

# 16-bit page-tile instances:
#   - 300 M128 instances: 5 (dtype, kv_memory_layout, kv_lookup_table) combinations
#     x 10 (mask, logits, bias, sink, lse) combinations x 2 head dims (64, 128)
#     x 3 page sizes (16, 64, 128)
#   - 12 M64 small-grid instances (BF16, vLLM, P64/P128, dense/masked, no sink/bias/soft cap/LSE:
#     vectorized D64/D128 + linear D64)
#   - 4 8-wave D64 M256 (r8x1x1) instances (BF16, D64, P64/P128, masked, vLLM, vec + lin, nlse)
#   - 4 4-wave D64 M256xN64 (r4x1x1, o2) ASM instances (BF16, D64, P64, dense + masked, vLLM,
#     vec + lin, nlse)
#   - 6 4-wave D64 M128xN64 (r4x1x1, o4) instances (4 P64 ASM dense+masked + 2 P128 C++ masked,
#     BF16, D64, vLLM, vec + lin, nlse)
#   - 24 8-wave D128 M256 (r8x1x1) 3-slot instances (16 BF16 vec/lin + 8 FP16 lin, P64/P128,
#     dense + masked, nlse + lse, vLLM, no sink/bias/soft cap)
_PAGE_TILE_KERNELS = 350
# FP8 (fp8bf16) page-tile instances: D64 M128 and M64 (small grids), P64, vectorized/linear + vLLM,
# dense/masked.
_FP8_PAGE_TILE_KERNELS = 8
_M64_SET = set(
    itertools.product(["bf16"], [64, 128], [64, 128], ["s_no", "s_mask"], ["vectorized"])
) | set(
    itertools.product(["bf16"], [64], [64, 128], ["s_no", "s_mask"], ["linear"])
)
_M256_SET = (
    set(itertools.product(["bf16"], [64], [64, 128], ["s_mask"], ["vectorized", "linear"], ["f"]))
    | set(itertools.product(["bf16"], [128], [64, 128], ["s_no", "s_mask"], ["vectorized", "linear"], ["f", "t"]))
    | set(itertools.product(["fp16"], [128], [64, 128], ["s_no", "s_mask"], ["linear"], ["f", "t"]))
)
# Dispatch order in a head-dim case: M256xN64 ASM, M128xN64 (ASM P64 / C++ P128), 8-wave M256,
# M64 small-grid, M128xN128.
_TILE_RANK = {
    (256, 64): 0,
    (128, 64): 1,
    (256, 128): 2,
    (64, 128): 3,
    (128, 128): 4,
}
_D64_M256_N64_SET = set(
    itertools.product(["bf16"], [64], [64], ["s_no", "s_mask"], ["vectorized", "linear"], ["f"])
)
_D64_M128_N64_SET = set(
    itertools.product(["bf16"], [64], [64], ["s_no", "s_mask"], ["vectorized", "linear"], ["f"])
) | set(
    itertools.product(["bf16"], [64], [128], ["s_mask"], ["vectorized", "linear"], ["f"])
)


def _can_use_m256_w8(
    num_cus,
    batch,
    q,
    kv,
    hq,
    hkv,
    mask="mask_bottom_right",
    window_left=-1,
    window_right=0,
    num_splits=1,
    runtime_mask=2,
):
    mask_ok = mask in ("mask_bottom_right", "window_generic") and runtime_mask not in (
        0,
        1,
    )
    if (
        num_splits != 1
        or not mask_ok
        or window_left >= 0
        or window_right != 0
        or batch <= 0
        or q <= 0
        or kv < 4096
        or hkv <= 0
        or hq <= hkv
        or hq % hkv != 0
        or hq % 8 != 0
    ):
        return False
    ratio = hq // hkv
    lowbit = ratio & -ratio
    if lowbit < 8:
        return False
    wgps = max(num_cus // 2, 1)
    m256_wgs = batch * (hq // 8) * -(-q // 32)
    prefix = kv - q
    return (16 <= m256_wgs <= wgps and prefix >= 12288) or (
        wgps < m256_wgs < 2 * wgps and prefix >= 49152
    )


def _can_use_d128_m256_w8(
    num_cus,
    batch,
    q,
    kv,
    hq,
    *,
    mask="mask_bottom_right",
    window_left=-1,
    window_right=0,
    num_splits=1,
    runtime_mask=2,
):
    if num_splits != 1 or num_cus <= 0 or batch <= 0 or hq <= 0 or q < 256 or kv <= 0:
        return False
    m256_wgs = batch * hq * -(-q // 256)
    if m256_wgs < num_cus:
        return False
    if mask == "no_mask":
        return kv >= 16384 or (kv >= 8192 and m256_wgs >= 2 * num_cus)
    if mask not in ("mask_top_left", "mask_bottom_right", "window_generic"):
        return False
    if runtime_mask in (0, 3) or window_right != 0:
        return False
    if window_left < 0 or window_left >= 16384:
        if q >= 32768 and kv >= 32768:
            return True
        if q >= 16384 and kv >= 16384 and m256_wgs >= 20 * num_cus:
            return True
    return (
        window_left < 0
        and q >= 2048
        and kv - q >= 24576
        and m256_wgs > 2 * num_cus
    )


def _can_use_d64_m128_n64(
    num_cus,
    batch,
    q,
    kv,
    hq,
    hkv,
    *,
    page=64,
    mask="mask_bottom_right",
    window_left=-1,
    window_right=0,
    num_splits=1,
    runtime_mask=2,
):
    if page == 64:
        is_unmasked = mask == "no_mask"
        is_valid_mask = mask in (
            "mask_top_left",
            "mask_bottom_right",
            "window_generic",
        ) and runtime_mask not in (0, 3)
        if (
            num_splits != 1
            or (not is_unmasked and not is_valid_mask)
            or num_cus <= 0
            or batch <= 0
            or q <= 0
            or kv <= 0
            or hkv <= 0
            or hq <= hkv
            or hq % hkv != 0
        ):
            return False
        ratio = hq // hkv
        pack_g = min(ratio & -ratio, 8)
        if pack_g <= 1:
            return False
        unp = -(-q // 128) * hq
        pkd = -(-q // (128 // pack_g)) * (hq // pack_g)
        return pkd <= unp
    mask_ok = mask in ("mask_bottom_right", "window_generic") and runtime_mask not in (
        0,
        1,
    )
    if (
        num_splits != 1
        or not mask_ok
        or window_right != 0
        or num_cus <= 0
        or batch <= 0
        or q < 64
        or q > 512
        or kv <= 0
        or kv > 512
        or kv - q > 128
        or hkv <= 0
        or hq <= hkv
        or hq % hkv != 0
        or hq % 8 != 0
    ):
        return False
    if window_left >= 0 and window_left + 1 < kv:
        return False
    ratio = hq // hkv
    if (ratio & -ratio) < 8:
        return False
    n64_wgs = batch * (hq // 8) * -(-q // 16)
    min_wgs = max(2 * num_cus, 512) if q <= 128 else max(3 * num_cus, 1024)
    return n64_wgs >= min_wgs


def _can_use_d64_m256_n64_asm(
    num_cus,
    batch,
    q,
    kv,
    hq,
    hkv,
    *,
    page=64,
    mask="mask_bottom_right",
    window_left=-1,
    num_splits=1,
    runtime_mask=2,
):
    is_unmasked = mask == "no_mask"
    is_valid_mask = mask in (
        "mask_top_left",
        "mask_bottom_right",
        "window_generic",
    ) and runtime_mask not in (0, 3)
    if (
        num_splits != 1
        or page != 64
        or (not is_unmasked and not is_valid_mask)
        or num_cus <= 0
        or batch <= 0
        or q <= 0
        or kv < 2048
        or hkv <= 0
        or hq <= hkv
        or hq % hkv != 0
    ):
        return False
    if kv - q <= 0 and kv <= 2048:
        return False
    ratio = hq // hkv
    pack_g = min(ratio & -ratio, 8)
    if pack_g <= 1:
        return False
    unp = -(-q // 256) * hq
    pkd = -(-q // (256 // pack_g)) * (hq // pack_g)
    if pkd > unp:
        return False
    m256_wgs = batch * pkd
    if m256_wgs < 16:
        return False
    if kv - q <= 0 and kv <= 4096 and (is_unmasked or window_left < 0) and m256_wgs <= 3 * num_cus:
        return False
    if not is_unmasked and window_left >= 0 and m256_wgs < 2 * num_cus:
        return False
    if (is_unmasked or window_left < 0) and kv <= 8192 and m256_wgs <= 2 * num_cus:
        return False
    return True


def _wg128(batch, q, hq, hkv):
    if batch <= 0 or q <= 0 or hq <= 0:
        return 0
    eff_heads = hq
    eff_km0 = 128
    if hkv > 0 and hq > hkv and hq % hkv == 0:
        ratio = hq // hkv
        lowbit = ratio & -ratio
        pack_g = min(lowbit, 32)
        if pack_g > 1:
            unp = -(-q // 128) * eff_heads
            pk_m = 128 // pack_g
            pkd = -(-q // pk_m) * (eff_heads // pack_g)
            if pkd < unp:
                eff_heads //= pack_g
                eff_km0 //= pack_g
    return batch * eff_heads * -(-q // eff_km0)


def _holds(
    constraint,
    wg,
    *,
    page,
    num_cus=256,
    num_splits=1,
    m256_ok=False,
    d128_m256_ok=False,
    d64_m256_n64_ok=False,
    d64_n64_ok=False,
):
    e = constraint
    for cpp, value in (
        ("t.page_size", str(page)),
        ("a.num_splits", str(num_splits)),
        ("can_use_m256_w8()", str(bool(m256_ok))),
        ("can_use_d128_m256_w8()", str(bool(d128_m256_ok))),
        ("can_use_d64_m256_n64_asm()", str(bool(d64_m256_n64_ok))),
        ("can_use_d64_m128_n64()", str(bool(d64_n64_ok))),
        ("get_num_blocks(128)", str(wg)),
        ("num_cus", str(num_cus)),
        ("&&", " and "),
        ("||", " or "),
        ("!(", " not ("),
        ("true", "True"),
    ):
        e = e.replace(cpp, value)
    return eval(e)


def _measured_arm(t, dim, page, mask):
    """Dispatch trait of the measured page-tile set: BF16, vectorized K/V + vLLM."""
    return (
        (t.dtype, int(t.hdim), t.page_size, t.mask) == ("bf16", dim, page, mask)
        and (t.kv_memory_layout, t.kv_lookup_table) == ("vectorized", "vllm")
        and (t.lse, t.sink, t.bias, t.logits) == ("f", "f", "no", "f")
    )


def _blobs(targets, receipt=600, kernel_filter="", mask_impl="simplified"):
    return get_fwd_blobs(kernel_filter, receipt, [-1], mask_impl, targets)


def _arms(api: str):
    """One entry per rendered dispatch arm: (condition, trait)."""
    return re.findall(
        r"if\((\(t\.is_group_mode.*?)\) \{\s*using trait_ = ([^;]+);", api, re.S
    )


class BatchPrefillCodegenTest(unittest.TestCase):
    def test_gfx9_targets_keep_only_the_async_pipeline(self):
        pool, kernels = _blobs(["gfx942", "gfx950"])
        self.assertTrue(kernels)
        self.assertFalse([k for k in kernels if is_page_tile_tag(k.F_pipeline.tag)])
        self.assertFalse([k for k in kernels if "__gfx9__" in k.template])
        self.assertNotIn("gfx125", pool.api)
        self.assertIn("a.nhead_q % a.nhead_k != 0", pool.api)
        for cond, _ in _arms(pool.api):
            self.assertIn("a.num_splits == 1", cond)

    def test_other_targets_generate_nothing(self):
        for targets in (
            ["gfx1100"],
            ["gfx1200"],
            ["gfx1251"],
            ["gfx1250-strict"],
            ["gfx1250", "gfx1251"],
            ["gfx1250", "gfx1100"],
        ):
            pool, kernels = _blobs(targets)
            self.assertEqual(kernels, [], targets)
            self.assertNotIn("fmha_batch_prefill_<", pool.api)
            self.assertNotIn("fmha_batch_prefill_ws_bytes_<", pool.api)

    def test_gfx125_generates_the_pruned_page_tile_product(self):
        pool, kernels = _blobs(["gfx1250"])
        self.assertTrue(all(is_page_tile_tag(k.F_pipeline.tag) for k in kernels))
        product = {
            (
                k.F_dtype,
                k.F_hdim,
                k.F_page_size,
                k.F_pipeline.F_mask,
                k.F_pipeline.F_lse,
                k.F_pipeline.F_sink,
                k.F_pipeline.F_logits,
                k.F_pipeline.F_bias,
                k.F_pipeline.F_kv_lookup_table,
                k.F_pipeline.F_kv_memory_layout,
            )
            for k in kernels
        }
        expected = {
            c
            for c in itertools.product(
                ["fp16", "bf16"],
                [64, 128],
                [16, 64, 128],
                ["s_no", "s_mask"],
                ["t", "f"],
                ["t", "f"],
                ["t", "f"],
                ["no", "alibi"],
                ["vllm", "sglang"],
                ["linear", "vectorized"],
            )
            if not (c[5] == "t" and c[3] == "s_no")
            and not (c[6] == "t" and c[7] != "no")
            and not (c[9] == "vectorized" and (c[0] != "bf16" or c[8] != "vllm"))
            and not (c[7] == "alibi" and c[5] == "t")
            and not (c[4] == "t" and (c[6] == "t" or c[7] != "no" or c[5] == "t"))
        }
        self.assertEqual(len(kernels), _PAGE_TILE_KERNELS)
        self.assertEqual(product, expected)
        for k in kernels:
            self.assertEqual(k.F_mode, "group")
            self.assertFalse(hasattr(k.F_tile, "F_kv_splits"))
            self.assertFalse(hasattr(k.F_tile, "F_query_tail_rows"))
            self.assertNotIn(k.F_page_size, (256, 1024))
            self.assertNotEqual(k.F_pipeline.F_bias, "bias")
            self.assertLessEqual(len(Path(k.filename).stem), 195, k.filename)
            body = k.template
            self.assertIn("ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<", body)
            self.assertIn("fmha_batch_prefill_create_kargs_and_grids<k_>(a, s.stream_id_)", body)
            self.assertIn("k_::MakeCheckedKernel(kargs, grids, s.stream_id_)", body)
            self.assertIn("a.o_acc_ptr", body)
            self.assertIn("a.o_acc_bytes", body)
            self.assertIn("k_::GetRuntimeSplitWorkspaceBytes(", body)
            self.assertIn("(defined(__gfx1250__) && !defined(__gfx1250_strict__))", body)

    def test_gfx125_dispatch_conditions(self):
        pool, kernels = _blobs(["gfx1250"])
        api = pool.api
        arms = _arms(api)
        self.assertEqual(len(arms), len(kernels))
        self.assertNotIn("kElementBytes", api)
        self.assertIn("auto can_use_m256_w8 =", api)
        self.assertIn("auto can_use_d128_m256_w8 =", api)
        self.assertIn("auto can_use_d64_m128_n64 =", api)
        self.assertIn("auto can_use_d64_m256_n64_asm =", api)
        self.assertIn("ComputeFmhaPageTilePackedNumBlocks", api)
        self.assertIn("CanUseFmhaPageTileM256W8", api)
        self.assertIn("CanUseFmhaPageTileD128M256W8", api)
        self.assertIn("CanUseFmhaPageTileD64M128N64", api)
        self.assertIn("CanUseFmhaPageTileD64M128N64Asm", api)
        self.assertIn("CanUseFmhaPageTileD64M256N64Asm", api)
        self.assertIn("std::size_t fmha_batch_prefill_get_workspace_size(", api)
        self.assertIn("fmha_batch_prefill_ws_bytes_<trait_>(a, s)", api)
        self.assertIn("ck_tile::get_device_name(s.stream_id_)", api)
        self.assertIn("ck_tile::GetFmhaFwdCuXccTopology(stream)", api)
        for cond, trait in arms:
            self.assertIn('device_name == "gfx1250"', cond)
            self.assertIn("a.num_splits == 1", cond)
            self.assertIn("BlockFmhaPipelineEnum::QRKSVS_TDM_SCHED", trait)
            hdim = int(trait.split("<", 1)[1].split(",", 1)[0])
            self.assertIn(f"(a.hdim_q == {hdim}) && (a.hdim_v == {hdim})", cond)
            if "SimplifiedGenericAttentionMask<true>" in trait:
                self.assertIn("t.mask_type != mask_enum::no_mask", cond)
            else:
                self.assertIn("t.mask_type == mask_enum::no_mask", cond)
        self.assertLess(api.index("t.hdim_q <= 64 "), api.index("t.hdim_q <= 128 "))

    def test_gfx125_m64_small_grid_tiles(self):
        pool, kernels = _blobs(["gfx1250"])
        m64 = [k for k in kernels if k.F_tile.F_bm0 == 64]
        self.assertEqual(
            {
                (
                    k.F_dtype,
                    k.F_hdim,
                    k.F_page_size,
                    k.F_pipeline.F_mask,
                    k.F_pipeline.F_kv_memory_layout,
                )
                for k in m64
            },
            _M64_SET,
        )
        self.assertEqual(len(m64), len(_M64_SET))
        for k in m64:
            p = k.F_pipeline
            self.assertIn(
                p.F_kv_memory_layout,
                ("vectorized", "linear") if k.F_hdim == 64 else ("vectorized",),
            )
            self.assertEqual(
                (
                    p.F_kv_lookup_table,
                    p.F_sink,
                    p.F_bias,
                    p.F_logits,
                    p.F_lse,
                ),
                ("vllm", "f", "no", "f", "f"),
            )
            self.assertEqual(k.F_tile.F_bk1, 64 if k.F_hdim == 64 else 32)
        arms = _arms(pool.api)
        for hdim in (64, 128):
            prefix = f"fmha_fwd_batch_prefill_traits_<{hdim}, FmhaFwdBf16, true, "
            pos = [
                i
                for i, (_, trait) in enumerate(arms)
                if trait.startswith(prefix)
            ]
            m256_arms = [i for i in pos if arms[i][1].startswith(prefix + "256, ")]
            m256_n64_arms = [
                i for i in pos if arms[i][1].startswith(prefix + "256, 64, ")
            ]
            m256_n128_arms = [
                i for i in pos if arms[i][1].startswith(prefix + "256, 128, ")
            ]
            m64_arms = [i for i in pos if arms[i][1].startswith(prefix + "64, ")]
            m128_n64_arms = [
                i for i in pos if arms[i][1].startswith(prefix + "128, 64, ")
            ]
            m128_n128_arms = [
                i for i in pos if arms[i][1].startswith(prefix + "128, 128, ")
            ]
            m128_arms = m128_n64_arms + m128_n128_arms
            self.assertEqual(len(m256_n64_arms), 4 if hdim == 64 else 0, hdim)
            self.assertEqual(len(m256_arms), 8 if hdim == 64 else 16, hdim)
            self.assertEqual(len(m64_arms), 8 if hdim == 64 else 4, hdim)
            self.assertEqual(len(m128_n64_arms), 6 if hdim == 64 else 0, hdim)
            self.assertEqual(
                pos,
                m256_n64_arms + m128_n64_arms + m256_n128_arms + m64_arms + m128_n128_arms,
                hdim,
            )
            if hdim == 64:
                for i in m256_n64_arms:
                    self.assertIn("can_use_d64_m256_n64_asm()", arms[i][0])
                for i in m128_n64_arms:
                    self.assertIn("can_use_d64_m128_n64()", arms[i][0])
            for i in m64_arms:
                self.assertIn("get_num_blocks(128) <= num_cus", arms[i][0])
            for i in m128_arms:
                self.assertNotIn("get_num_blocks(128)", arms[i][0])

    def test_gfx125_m256_w8_tiles_and_routing(self):
        pool, kernels = _blobs(["gfx1250"])
        m256 = [k for k in kernels if k.F_tile.F_bm0 == 256]
        m256_n64 = [k for k in m256 if k.F_tile.F_bn0 == 64]
        m256_w8 = [k for k in m256 if k.F_tile.F_bn0 == 128]
        self.assertEqual(
            {
                (
                    k.F_dtype,
                    k.F_hdim,
                    k.F_page_size,
                    k.F_pipeline.F_mask,
                    k.F_pipeline.F_kv_memory_layout,
                    k.F_pipeline.F_lse,
                )
                for k in m256_n64
            },
            _D64_M256_N64_SET,
        )
        self.assertEqual(len(m256_n64), 4)
        for k in m256_n64:
            self.assertEqual((k.F_tile.F_rm0, k.F_tile.F_rm1), (4, 4))
            self.assertEqual(k.F_tile.F_occupancy, 2)
            self.assertIn("b256x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o2_", k.filename)
            self.assertIn("can_use_d64_m256_n64_asm()", str(k.F_tile.F_constraint))
        self.assertEqual(
            {
                (
                    k.F_dtype,
                    k.F_hdim,
                    k.F_page_size,
                    k.F_pipeline.F_mask,
                    k.F_pipeline.F_kv_memory_layout,
                    k.F_pipeline.F_lse,
                )
                for k in m256_w8
            },
            _M256_SET,
        )
        self.assertEqual(len(m256_w8), 28)
        for k in m256_w8:
            self.assertEqual((k.F_tile.F_rm0, k.F_tile.F_rm1), (8, 8))
            if k.F_hdim == 64:
                self.assertIn("b256x128x32x64x32x64_r8x1x1_r8x1x1", k.filename)
                self.assertIn("can_use_m256_w8()", str(k.F_tile.F_constraint))
            else:
                self.assertIn("b256x128x32x128x32x128_r8x1x1_r8x1x1", k.filename)
                self.assertIn("can_use_d128_m256_w8()", str(k.F_tile.F_constraint))
        norm_api = " ".join(pool.api.split())
        self.assertIn(
            "const bool is_bottom_right = "
            "(t.mask_type == mask_enum::mask_bottom_right || "
            "t.mask_type == mask_enum::window_generic) && "
            "a.mask_type != static_cast<ck_tile::index_t>( "
            "ck_tile::GenericAttentionMaskEnum::MASK_FROM_TOP_LEFT) && "
            "a.mask_type != static_cast<ck_tile::index_t>("
            "ck_tile::GenericAttentionMaskEnum::NO_MASK);",
            norm_api,
        )

        traits = [k.api_trait() for k in kernels]
        n64_kernels = [k for k in kernels if k.F_tile.F_bm0 == 128 and k.F_tile.F_bn0 == 64]
        self.assertEqual(
            {
                (
                    k.F_dtype,
                    k.F_hdim,
                    k.F_page_size,
                    k.F_pipeline.F_mask,
                    k.F_pipeline.F_kv_memory_layout,
                    k.F_pipeline.F_lse,
                )
                for k in n64_kernels
            },
            _D64_M128_N64_SET,
        )
        for k in n64_kernels:
            self.assertEqual(k.F_tile.F_occupancy, 4)
            self.assertIn("b128x64x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o4_", k.filename)
        for dim, page, mask in itertools.product(
            (64, 128), (64, 128), ("s_no", "s_mask")
        ):
            arms = sorted(
                (t for t in traits if _measured_arm(t, dim, page, mask)),
                key=lambda t: _TILE_RANK[(t.bm0, t.bn0)],
            )

            def route(
                num_cus,
                batch,
                q,
                kv,
                hq,
                hkv,
                num_splits=1,
                prob_mask="mask_bottom_right",
                w_left=-1,
                runtime_mask=2,
            ):
                wg = _wg128(batch, q, hq, hkv)
                m256_ok = _can_use_m256_w8(
                    num_cus,
                    batch,
                    q,
                    kv,
                    hq,
                    hkv,
                    mask="no_mask" if mask == "s_no" else prob_mask,
                    window_left=w_left,
                    num_splits=num_splits,
                    runtime_mask=runtime_mask,
                )
                d128_m256_ok = _can_use_d128_m256_w8(
                    num_cus,
                    batch,
                    q,
                    kv,
                    hq,
                    mask="no_mask" if mask == "s_no" else prob_mask,
                    window_left=w_left,
                    num_splits=num_splits,
                    runtime_mask=runtime_mask,
                )
                d64_m256_n64_ok = dim == 64 and _can_use_d64_m256_n64_asm(
                    num_cus,
                    batch,
                    q,
                    kv,
                    hq,
                    hkv,
                    page=page,
                    mask="no_mask" if mask == "s_no" else prob_mask,
                    window_left=w_left,
                    num_splits=num_splits,
                    runtime_mask=runtime_mask,
                )
                d64_n64_ok = dim == 64 and _can_use_d64_m128_n64(
                    num_cus,
                    batch,
                    q,
                    kv,
                    hq,
                    hkv,
                    page=page,
                    mask="no_mask" if mask == "s_no" else prob_mask,
                    window_left=w_left,
                    num_splits=num_splits,
                    runtime_mask=runtime_mask,
                )
                arm = next(
                    (
                        t
                        for t in arms
                        if _holds(
                            str(t.constraint),
                            wg,
                            page=page,
                            num_cus=num_cus,
                            num_splits=num_splits,
                            m256_ok=m256_ok,
                            d128_m256_ok=d128_m256_ok,
                            d64_m256_n64_ok=d64_m256_n64_ok,
                            d64_n64_ok=d64_n64_ok,
                        )
                    ),
                    None,
                )
                if arm is None:
                    return None
                if arm.bn0 == 64:
                    return "m256n64" if arm.bm0 == 256 else "m128n64"
                return f"m{arm.bm0}"

            # Explicit num_splits=2 requests are cleanly refused (-1 -> None).
            self.assertIsNone(route(96, 1, 512, 16384, 16, 2, num_splits=2))

            # On 96-CU gfx1250 (48 WGPs), D64 masked GQA=8 (16/2) medium-small full-causal
            # grids select 4-wave M256xN64 ASM on P=64 and 8-wave M256xN128 on P=128.
            if dim == 64 and mask == "s_mask":
                want_m256 = "m256n64" if page == 64 else "m256"
                self.assertEqual(route(96, 1, 512, 16384, 16, 2), want_m256)
                self.assertEqual(
                    route(
                        96,
                        1,
                        512,
                        16384,
                        16,
                        2,
                        prob_mask="window_generic",
                        runtime_mask=2,
                    ),
                    want_m256,
                )
                self.assertEqual(
                    route(
                        96,
                        1,
                        512,
                        16384,
                        16,
                        2,
                        prob_mask="window_generic",
                        runtime_mask=1,
                    ),
                    "m256n64" if page == 64 else "m64",
                )
                self.assertEqual(
                    route(
                        96,
                        1,
                        512,
                        16384,
                        16,
                        2,
                        prob_mask="window_generic",
                        runtime_mask=0,
                    ),
                    "m64",
                )
                self.assertEqual(route(96, 16, 32, 16384, 16, 2), want_m256)
                self.assertEqual(route(96, 1, 1024, 65536, 16, 2), want_m256)
                # Small-grid SWA (m256_wgs < 2 * num_cus) routes to M128xN64 ASM on P=64 and falls
                # back to M64 on P=128; large-grid SWA selects M256xN64 ASM on P=64 and M128 on P=128.
                self.assertEqual(
                    route(96, 1, 512, 16384, 16, 2, w_left=2047),
                    "m128n64" if page == 64 else "m64",
                )
                self.assertEqual(
                    route(96, 8, 1024, 16384, 16, 2, w_left=2047),
                    "m256n64" if page == 64 else "m128",
                )
                # GQA=4 selects M256xN64 ASM on P=64 (pack_shift=2) and M64 on P=128.
                self.assertEqual(
                    route(96, 1, 512, 16384, 16, 4),
                    "m256n64" if page == 64 else "m64",
                )
                # Saturated compute grid (B=2, Q=4096) routes to M256xN64 ASM on P=64 and M128 on P=128.
                self.assertEqual(
                    route(96, 2, 4096, 16384, 16, 2),
                    "m256n64" if page == 64 else "m128",
                )
                # Top-left runtime_mask enters M256xN64 ASM on P=64 and falls back to M64 on P=128.
                self.assertEqual(
                    route(96, 1, 512, 16384, 16, 2, runtime_mask=1),
                    "m256n64" if page == 64 else "m64",
                )
                # Short P=0 (Q<=4096 small grid) routes to M128xN64 ASM on P=64 and M128 on P=128.
                self.assertEqual(
                    route(96, 4, 2048, 2048, 16, 2),
                    "m128n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(96, 1, 4096, 4096, 16, 2),
                    "m128n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(96, 2, 4096, 4096, 16, 2),
                    "m256n64" if page == 64 else "m128",
                )
                # Short-KV (KV <= 8192) small-grid (m256_wgs <= 2 * num_cus) non-SWA routes to
                # M128xN64 ASM on P=64 and C++ M64/M128 on P=128; longer KV (> 8192) stays M256 ASM.
                self.assertEqual(
                    route(96, 1, 512, 4608, 16, 2),
                    "m128n64" if page == 64 else "m64",
                )
                self.assertEqual(
                    route(96, 1, 2048, 6144, 16, 2),
                    "m128n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(256, 1, 8192, 8192, 16, 2),
                    "m128n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(96, 1, 4096, 8192, 16, 2),
                    "m256n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(96, 1, 512, 8256, 16, 2),
                    "m256n64" if page == 64 else "m64",
                )
                self.assertEqual(route(96, 1, 512, 16384, 12, 4), "m64")
                self.assertEqual(
                    route(96, 1, 128, 16384, 16, 2),
                    "m128n64" if page == 64 else "m64",
                )
                # Short-KV G3 specialist (M128xN64 Occ=4): on P=64 uses ASM across all GQA shapes;
                # on P=128 falls back to M128xN128 on narrow SWA, Q > 512, prefix > 128, or GQA < 8.
                self.assertEqual(route(96, 64, 128, 128, 16, 2), "m128n64")
                self.assertEqual(route(96, 64, 128, 128, 16, 2, w_left=2047), "m128n64")
                self.assertEqual(route(256, 64, 128, 128, 16, 2), "m128n64")
                self.assertEqual(route(96, 32, 256, 256, 16, 2), "m128n64")
                self.assertEqual(route(96, 16, 512, 512, 16, 2, w_left=2047), "m128n64")
                self.assertEqual(
                    route(96, 64, 128, 128, 16, 2, w_left=64),
                    "m128n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(96, 64, 128, 384, 16, 2),
                    "m128n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(96, 8, 1024, 1024, 16, 2),
                    "m128n64" if page == 64 else "m128",
                )
                self.assertEqual(
                    route(96, 64, 128, 128, 16, 4),
                    "m128n64" if page == 64 else "m128",
                )
            else:
                if dim == 64 and page == 64:
                    self.assertEqual(route(96, 1, 512, 16384, 16, 2), "m256n64")
                    self.assertEqual(route(96, 1, 512, 1024, 16, 2), "m128n64")
                else:
                    self.assertNotEqual(route(96, 1, 512, 16384, 16, 2), "m256")
                if dim == 128:
                    if mask == "s_no":
                        self.assertEqual(route(256, 2, 8192, 8192, 32, 4), "m256")
                        self.assertEqual(route(256, 1, 8192, 8192, 8, 2), "m128")
                        self.assertEqual(route(256, 1, 8192, 16384, 8, 2), "m256")
                    else:
                        self.assertEqual(route(256, 1, 32768, 32768, 32, 4), "m256")
                        self.assertEqual(route(256, 4, 2048, 32768, 32, 4), "m256")
                        self.assertEqual(route(256, 4, 4096, 4096, 32, 4), "m128")
                        self.assertEqual(route(256, 1, 32768, 32768, 32, 4, w_left=1024), "m128")
                        self.assertEqual(route(256, 1, 32768, 32768, 32, 4, w_left=16384), "m256")
            # SMALL_GRID_D64 boundary (num_cus=96 < wg=120 <= 144): P=64 selects M64, P=128 M128.
            if dim == 64:
                self.assertEqual(
                    route(96, 1, 1920, 256, 8, 8),
                    "m64" if page == 64 else "m128",
                )

    def test_generic_mask_impl_still_uses_simplified_page_tile_masks(self):
        pool, kernels = _blobs(["gfx1250"], mask_impl="generic")
        self.assertEqual(len(kernels), _PAGE_TILE_KERNELS)
        self.assertFalse([k for k in kernels if "FmhaMasks::" in k.template])

    def test_mixed_gfx9_and_gfx125_generation_is_refused(self):
        with self.assertRaisesRegex(ValueError, "separate builds"):
            _blobs(["gfx942", "gfx1250"])

    def test_aiter_receipts_and_filter_keep_the_page_tile_kernels(self):
        for receipt, fp8 in ((200, _FP8_PAGE_TILE_KERNELS), (600, 0)):
            _, kernels = _blobs(["gfx1250"], receipt, kernel_filter="*_ndropout_*")
            self.assertEqual(len(kernels), _PAGE_TILE_KERNELS + fp8, receipt)
        _, kernels = _blobs(["gfx1250"], 100)
        self.assertEqual(kernels, [])

    def test_fp8_page_tile_follows_the_receipt_rule(self):
        base = dict.fromkeys((0, 1, 2, 3, 5, 200, 600), _PAGE_TILE_KERNELS)
        base[4] = 290  # PyTorch receipt excludes ALiBi
        base.update(dict.fromkeys((100, 700, 800, 801), 0))
        admitted = (0, 1, 5, 200)
        for receipt, count in base.items():
            _, kernels = _blobs(["gfx1250"], receipt)
            fp8 = [k for k in kernels if k.F_dtype == "fp8bf16"]
            self.assertEqual(len(kernels) - len(fp8), count, receipt)
            expected = _FP8_PAGE_TILE_KERNELS if receipt in admitted else 0
            self.assertEqual(len(fp8), expected, receipt)

    def test_fp8_page_tile_instances_and_dispatch(self):
        for receipt in (0, 200):
            pool, kernels = _blobs(["gfx1250"], receipt)
            fp8 = [k for k in kernels if k.F_dtype == "fp8bf16"]
            self.assertEqual(
                {
                    (
                        k.F_hdim,
                        k.F_page_size,
                        k.F_pipeline.F_mask,
                        k.F_pipeline.F_kv_memory_layout,
                        k.F_tile.F_bm0,
                    )
                    for k in fp8
                },
                set(
                    itertools.product(
                        [64],
                        [64],
                        ["s_no", "s_mask"],
                        ["vectorized", "linear"],
                        [64, 128],
                    )
                ),
            )
            for k in fp8:
                self.assertLessEqual(len(Path(k.filename).stem), 195, k.filename)
                p = k.F_pipeline
                self.assertEqual(p.tag, "qr_tdm_fp8_sched")
                self.assertEqual((p.F_qscale, p.F_kv_lookup_table), ("pertensor", "vllm"))
                self.assertIn(p.F_kv_memory_layout, ("vectorized", "linear"))
                self.assertEqual(
                    (p.F_lse, p.F_sink, p.F_bias, p.F_logits), ("f", "f", "no", "f")
                )
                self.assertEqual(k.F_tile.F_bk1, 128)
                constraint = str(k.F_tile.F_constraint)
                for wg in (1, 511, 512, 513, 1024):
                    self.assertEqual(
                        _holds(constraint, wg, page=64),
                        k.F_tile.F_bm0 == 128 or wg <= 512,
                        (k.F_tile.F_bm0, wg),
                    )
                self.assertFalse(_holds(constraint, 1, num_splits=2, page=64))
                body = k.template
                self.assertIn(
                    "ck_tile::BlockFmhaBatchPrefillPipelineQRKSVSTdmSchedFp8PageTile<",
                    body,
                )
                self.assertIn("ck_tile::FmhaBatchPrefillQrTdmPageTileKernel<", body)
                self.assertIn("k_::MakeCheckedKernel(kargs, grids, s.stream_id_)", body)
                self.assertIn("(defined(__gfx1250__) && !defined(__gfx1250_strict__))", body)
            api = pool.api
            self.assertNotIn("kElementBytes", api)
            self.assertNotIn("select_kv_load_mode", api)
            start = api.index('t.data_type.compare("fp8bf16")')
            end = api.find("t.data_type.compare(", start + 1)
            arms = _arms(api[start : end if end >= 0 else len(api)])
            self.assertEqual(len(arms), _FP8_PAGE_TILE_KERNELS)
            prefix = "fmha_fwd_batch_prefill_traits_<64, FmhaFwdFp8Bf16, true, "
            self.assertEqual(
                sorted(
                    (
                        trait.startswith(prefix + "64, "),
                        "SimplifiedGenericAttentionMask<true>" in trait,
                        "t.mask_type != mask_enum::no_mask" in cond,
                        "VECTORIZED_LAYOUT" in trait,
                        "VECTORIZED_LAYOUT" in cond,
                    )
                    for cond, trait in arms
                ),
                sorted(
                    (m64, masked, masked, vec, vec)
                    for m64 in (False, True)
                    for masked in (False, True)
                    for vec in (False, True)
                ),
            )
            m64 = [i for i, (_, t) in enumerate(arms) if t.startswith(prefix + "64, ")]
            self.assertEqual(m64, [0, 1, 2, 3])
            for i, (cond, trait) in enumerate(arms):
                if i in m64:
                    self.assertIn("get_num_blocks(128) <= 2 * num_cus", cond)
                else:
                    self.assertTrue(trait.startswith(prefix + "128, "), trait)
                    self.assertNotIn("get_num_blocks", cond)
                for clause in (
                    "t.qscale_type == quant_scale_enum::pertensor",
                    "t.page_size == 64",
                    "(a.hdim_q == 64) && (a.hdim_v == 64)",
                    "a.num_splits == 1",
                    'device_name == "gfx1250"',
                    "t.has_lse == false",
                    "t.has_sink == false",
                    "VLLM_BLOCK_TABLE_2D",
                ):
                    self.assertIn(clause, cond)
                self.assertTrue(
                    ("VECTORIZED_LAYOUT" in cond and "VECTORIZED_LAYOUT" in trait)
                    or ("LINEAR_LAYOUT" in cond and "LINEAR_LAYOUT" in trait)
                )
                self.assertIn("BlockFmhaPipelineEnum::QRKSVS_TDM_SCHED_FP8", trait)

    def test_generate_py_per_api_filter_with_fwd_and_batch_prefill(self):
        gen_py = _CK_ROOT / "example" / "ck_tile" / "01_fmha" / "generate.py"
        with tempfile.TemporaryDirectory() as d:
            blob_list = Path(d) / "blobs.txt"
            subprocess.run(
                [
                    sys.executable,
                    str(gen_py),
                    "--targets",
                    "gfx1250",
                    "--api",
                    "fwd,batch_prefill",
                    "--optdim",
                    "64,128,192,256",
                    "--receipt",
                    "0",
                    "--filter",
                    "*_bf16_*_nlogits*_ndropout*_nskip*,*",
                    "--list_blobs",
                    str(blob_list),
                ],
                check=True,
            )
            blobs = [Path(ln).name for ln in blob_list.read_text().splitlines() if ln]
            bp_blobs = [b for b in blobs if b.startswith("fmha_batch_prefill_")]
            # 1 api file + 358 kernel files (350 16-bit + 8 FP8).
            self.assertEqual(
                len(bp_blobs), 1 + _PAGE_TILE_KERNELS + _FP8_PAGE_TILE_KERNELS
            )

    def test_generated_kernel_sources_set_rdna_bf16_rounding_before_includes(self):
        gen_py = _CK_ROOT / "example" / "ck_tile" / "01_fmha" / "generate.py"
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(
                [
                    sys.executable,
                    str(gen_py),
                    "--targets",
                    "gfx1250",
                    "--api",
                    "batch_prefill",
                    "--receipt",
                    "0",
                    "--filter",
                    "*_ps64_b256x128*_vectorized_vllm",
                    "--output_dir",
                    d,
                ],
                check=True,
            )
            kernels = [
                p for p in Path(d).glob("*.cpp") if not p.name.endswith("_api.cpp")
            ]
            self.assertTrue(kernels)
            for k in kernels:
                text = k.read_text()
                prologue = text[: text.index("#include")]
                self.assertIn(
                    "#define CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT 5",
                    prologue,
                )


    def test_bp_asm_headers_fresh_and_python38_guards(self):
        """Pure-Python BP ASM generator freshness (--check), Python 3.8 AST, guard & CLI checks."""
        asm_detail_dir = _CK_ROOT / "include" / "ck_tile" / "ops" / "fmha" / "detail"
        pipeline_hdr = (
            _CK_ROOT
            / "include"
            / "ck_tile"
            / "ops"
            / "fmha"
            / "pipeline"
            / "block_fmha_batch_prefill_pipeline_qr_ks_vs_tdm_sched_page_tile.hpp"
        )
        expected_guard = (
            "defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) && "
            "!defined(__gfx1250_strict__)"
        )

        generators = (
            (
                "gen_bp_d64_m256n64_occ2_asm.py",
                (
                    "block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_asm.hpp",
                    "block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_qpre_asm.hpp",
                ),
                True,
            ),
            (
                "gen_bp_d64_m256n64_occ2_nolm_asm.py",
                ("block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_nolm_asm.hpp",),
                False,
            ),
            (
                "gen_bp_d64_m128n64_occ4_asm.py",
                ("block_fmha_batch_prefill_pipeline_d64_m128n64_occ4_asm.hpp",),
                False,
            ),
        )

        for gen_name, hdr_names, has_qpre_out in generators:
            asm_gen = asm_detail_dir / gen_name
            # 1. Committed headers must match the generator byte-for-byte.
            subprocess.run(
                [sys.executable, str(asm_gen), "--check"],
                check=True,
                timeout=60,
            )

            # 2. Python 3.8 compatibility: no runtime PEP 585 generic subscripts outside annotations.
            tree = ast.parse(asm_gen.read_text(encoding="utf-8"), filename=gen_name)
            ann_nodes = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.returns:
                        ann_nodes.update(id(s) for s in ast.walk(node.returns))
                    for arg in (
                        node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    ):
                        if arg.annotation:
                            ann_nodes.update(id(s) for s in ast.walk(arg.annotation))
                elif isinstance(node, ast.AnnAssign):
                    ann_nodes.update(id(s) for s in ast.walk(node.annotation))
            runtime_pep585 = [
                (node.lineno, node.value.id)
                for node in ast.walk(tree)
                if isinstance(node, ast.Subscript)
                and id(node) not in ann_nodes
                and isinstance(node.value, ast.Name)
                and node.value.id
                in ("dict", "list", "tuple", "set", "frozenset", "type")
            ]
            self.assertEqual(
                runtime_pep585, [], f"{gen_name} runtime PEP 585 breaks Python 3.8"
            )

            # 3. Target-guard check on every generated header.
            for hdr_name in hdr_names:
                hdr_text = (asm_detail_dir / hdr_name).read_text(encoding="utf-8")
                self.assertIn(expected_guard, hdr_text, hdr_name)
                self.assertNotIn(
                    "defined(__gfx1250__) || defined(__gfx1250_strict__)",
                    hdr_text,
                    hdr_name,
                )

            # 4. Bad-CLI invocations must fail closed without touching committed headers.
            res = subprocess.run(
                [sys.executable, str(asm_gen), "--unknown-invalid-flag"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(res.returncode, 0, f"{gen_name} --unknown-invalid-flag")
            if not has_qpre_out and "m128n64" in gen_name:
                with tempfile.TemporaryDirectory() as d:
                    missing_hdr = Path(d) / "missing_header.hpp"
                    res2 = subprocess.run(
                        [sys.executable, str(asm_gen), "--check", "--output", str(missing_hdr)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertNotEqual(res2.returncode, 0, f"{gen_name} missing --output")

        # 5. PLAT-216123 LDS Write-Q flush-scratch contract across BP ASM headers & pipeline caller.
        for hdr_name in (
            "block_fmha_batch_prefill_pipeline_d64_m256n64_occ2_asm.hpp",
            "block_fmha_batch_prefill_pipeline_d64_m128n64_occ4_asm.hpp",
        ):
            hdr_text = (asm_detail_dir / hdr_name).read_text(encoding="utf-8")
            self.assertIn(
                "inline constexpr std::uint32_t kBridgeFlushScratch = 368u;",
                hdr_text,
                hdr_name,
            )
        pipeline_text = pipeline_hdr.read_text(encoding="utf-8")
        self.assertRegex(
            pipeline_text,
            r"amd_gfx1250_lds_flush_scratch_direct_copy\([^;]*kBridgeFlushScratch[^;]*\);\s*block_sync_lds<0>\(\);",
        )

if __name__ == "__main__":
    unittest.main()
