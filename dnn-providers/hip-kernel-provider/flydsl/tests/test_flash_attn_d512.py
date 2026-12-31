# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Device-free lane-map mathematical oracle and compile-only ABI/spill tests for flash_attn_d512."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_FLYDSL_DIR = Path(__file__).resolve().parent.parent
_NO_WINDOW = -(1 << 30)
_LOG2E = 1.4426950408889634


def _kernel_neg_floor() -> float:
    """Read ``_NEG_FLOOR`` directly from ``flash_attn_d512.py`` without importing MLIR."""
    import ast

    src = (
        _FLYDSL_DIR
        / "kernels_src"
        / "kernels"
        / "attention_cdna"
        / "flash_attn_d512.py"
    ).read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_NEG_FLOOR":
                    return float(ast.literal_eval(node.value))
    raise AssertionError("_NEG_FLOOR not found in flash_attn_d512.py")


def _mfma_16x16x16_emulate(
    a_lanes: torch.Tensor, b_lanes: torch.Tensor, c_lanes: torch.Tensor
) -> torch.Tensor:
    """Bit-accurate functional emulation of v_mfma_f32_16x16x16 across 64 lanes.

    a_lanes: [64, 4] f32 (lane l holds m = l%16, k = 4*(l//16) + r)
    b_lanes: [64, 4] f32 (lane l holds n = l%16, k = 4*(l//16) + r)
    c_lanes: [64, 4] f32 (lane l holds n = l%16, m = 4*(l//16) + r)
    Returns d_lanes: [64, 4] f32 in the same layout as c_lanes.
    """
    a_mat = a_lanes.reshape(4, 16, 4).permute(1, 0, 2).reshape(16, 16)
    b_mat = b_lanes.reshape(4, 16, 4).permute(0, 2, 1).reshape(16, 16)
    c_mat = c_lanes.reshape(4, 16, 4).permute(0, 2, 1).reshape(16, 16)
    d_mat = torch.matmul(a_mat, b_mat) + c_mat
    return d_mat.reshape(4, 4, 16).permute(0, 2, 1).reshape(64, 4)


def _emulate_flash_attn_d512(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    diag_offset: int,
    window_lo: int,
    sm_scale: float,
    block_m: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emulate flash_attn_d512's exact lane map, swizzles, and softmax."""
    assert block_m in (32, 64)
    num_warps = block_m // 16
    batch, sq, hq, hd = q.shape
    _, skv, hkv, _ = k.shape
    assert hd == 512
    assert hq % hkv == 0
    gqa = hq // hkv

    out = torch.zeros((batch, sq, hq, hd), dtype=torch.float32)
    lse = torch.full((batch, hq, sq), float("-inf"), dtype=torch.float32)

    num_q_tiles = (sq + block_m - 1) // block_m
    for b_idx in range(batch):
        for h_idx in range(hq):
            kv_h = h_idx // gqa
            q_bh = q[b_idx, :, h_idx, :].float()
            k_bh = k[b_idx, :, kv_h, :].float()
            v_bh = v[b_idx, :, kv_h, :].float()

            for qt in range(num_q_tiles):
                q_start = qt * block_m
                q_end = q_start + block_m
                if causal:
                    kv_end = max(0, min(skv, q_end + diag_offset))
                    lower_raw = max(0, q_start + window_lo)
                    kv_lower = (lower_raw // 32) * 32
                    live_end = min(q_end, sq)
                    v_end = min(skv, live_end + diag_offset)
                    v_lo = lower_raw
                    v_last = max(v_lo, v_end - 1)
                    if v_end <= v_lo:
                        kv_end = kv_lower
                else:
                    kv_lower = 0
                    kv_end = skv
                    v_lo = 0
                    v_last = max(0, skv - 1)

                # Per-wave state: num_warps waves x 64 lanes
                q_regs = torch.zeros((num_warps, 32, 64, 4), dtype=torch.float32)
                for w in range(num_warps):
                    for lane in range(64):
                        l16 = lane % 16
                        g = lane // 16
                        qr = q_start + w * 16 + l16
                        if qr < sq:
                            for kd in range(32):
                                q_regs[w, kd, lane, :] = q_bh[
                                    qr, kd * 16 + 4 * g : kd * 16 + 4 * g + 4
                                ]

                m_run = torch.full((num_warps, 64), float("-inf"), dtype=torch.float32)
                l_run = torch.zeros((num_warps, 64), dtype=torch.float32)
                o_acc = torch.zeros((num_warps, 32, 64, 4), dtype=torch.float32)

                lds_buf = torch.zeros((32 * 512,), dtype=torch.float32)

                l16_idx = torch.arange(64) % 16
                g_idx = torch.arange(64) // 16
                r_idx = torch.arange(4)

                for kv_start in range(kv_lower, kv_end, 32):
                    # 1. Coop load K into XOR-swizzled LDS
                    lds_buf.zero_()
                    for kr in range(32):
                        gk = kv_start + kr
                        if gk < skv:
                            d_cols = (
                                torch.arange(64)[:, None] * 8 + torch.arange(8)[None, :]
                            )
                            swiz = d_cols ^ ((kr & 0xF) * 8)
                            lds_buf[kr * 512 + swiz] = k_bh[gk].reshape(64, 8)

                    # 2. GEMM1: S^T = K @ Q^T per wave
                    p_waves = []
                    for w in range(num_warps):
                        s0 = torch.zeros((64, 4), dtype=torch.float32)
                        s1 = torch.zeros((64, 4), dtype=torch.float32)
                        for kd in range(32):
                            d_cols = kd * 16 + g_idx[:, None] * 4 + r_idx[None, :]
                            swiz0 = d_cols ^ ((l16_idx[:, None] & 0xF) * 8)
                            swiz1 = d_cols ^ (((16 + l16_idx[:, None]) & 0xF) * 8)
                            k0_lanes = lds_buf[l16_idx[:, None] * 512 + swiz0]
                            k1_lanes = lds_buf[(16 + l16_idx[:, None]) * 512 + swiz1]
                            s0 = _mfma_16x16x16_emulate(k0_lanes, q_regs[w, kd], s0)
                            s1 = _mfma_16x16x16_emulate(k1_lanes, q_regs[w, kd], s1)

                        # 3. Masking & Softmax (with lane^16 / lane^32 bpermute)
                        qr = q_start + w * 16 + l16_idx[:, None]
                        c0 = kv_start + g_idx[:, None] * 4 + r_idx[None, :]
                        c1 = c0 + 16
                        if causal:
                            limit = torch.clamp(qr + diag_offset, max=skv - 1)
                            win_lo = qr + window_lo
                            s0 = torch.where(
                                (c0 > limit) | (c0 < win_lo), float("-inf"), s0
                            )
                            s1 = torch.where(
                                (c1 > limit) | (c1 < win_lo), float("-inf"), s1
                            )
                        else:
                            s0 = torch.where(c0 >= skv, float("-inf"), s0)
                            s1 = torch.where(c1 >= skv, float("-inf"), s1)

                        local_max = torch.maximum(
                            s0.max(dim=1).values, s1.max(dim=1).values
                        )
                        local_max = torch.maximum(
                            local_max, local_max[torch.arange(64) ^ 16]
                        )
                        row_max = torch.maximum(
                            local_max, local_max[torch.arange(64) ^ 32]
                        )

                        neg_floor = torch.tensor(
                            _kernel_neg_floor(), dtype=torch.float32
                        )
                        c_sm_log2e = torch.tensor(
                            sm_scale * _LOG2E, dtype=torch.float32
                        )
                        m_new = torch.maximum(m_run[w], row_max)
                        if causal:
                            m_new = torch.maximum(m_new, neg_floor)

                        corr = torch.exp2((m_run[w] - m_new) * c_sm_log2e)
                        scaled_max = c_sm_log2e * m_new
                        neg_scaled_max = (
                            scaled_max.abs()
                            * torch.tensor(2.0**-23, dtype=torch.float32)
                            - scaled_max
                        )
                        p0 = torch.clamp(
                            torch.exp2(s0 * c_sm_log2e + neg_scaled_max[:, None]),
                            0.0,
                            1.0,
                        )
                        p1 = torch.clamp(
                            torch.exp2(s1 * c_sm_log2e + neg_scaled_max[:, None]),
                            0.0,
                            1.0,
                        )
                        local_sum = p0.sum(dim=1) + p1.sum(dim=1)
                        local_sum = local_sum + local_sum[torch.arange(64) ^ 16]
                        row_sum = local_sum + local_sum[torch.arange(64) ^ 32]
                        l_run[w] = corr * l_run[w] + row_sum
                        m_run[w] = m_new

                        o_acc[w] = o_acc[w] * corr[None, :, None]
                        p_waves.append((p0, p1))

                    # 4. Coop load V with v_row_clamp -> transpose into swizzled LDS
                    lds_buf.zero_()
                    d_all = torch.arange(512)
                    for kr0 in range(0, 32, 2):
                        gk0 = kv_start + kr0
                        gk1 = kv_start + kr0 + 1
                        if causal:
                            gk0 = max(v_lo, min(v_last, gk0))
                            gk1 = max(v_lo, min(v_last, gk1))
                        v0 = v_bh[gk0] if 0 <= gk0 < skv else torch.zeros(512)
                        v1 = v_bh[gk1] if 0 <= gk1 < skv else torch.zeros(512)
                        swiz_k = kr0 ^ ((d_all & 7) * 4)
                        lds_buf[d_all * 32 + swiz_k] = v0
                        lds_buf[d_all * 32 + swiz_k + 1] = v1

                    # 5. GEMM2: O^T += V^T @ P^T
                    for w in range(num_warps):
                        p0, p1 = p_waves[w]
                        for dc in range(32):
                            d = dc * 16 + l16_idx[:, None]
                            d_swiz = (d & 7) * 4
                            swiz0 = (g_idx[:, None] * 4 + r_idx[None, :]) ^ d_swiz
                            swiz1 = (16 + g_idx[:, None] * 4 + r_idx[None, :]) ^ d_swiz
                            v0_lanes = lds_buf[d * 32 + swiz0]
                            v1_lanes = lds_buf[d * 32 + swiz1]
                            o_acc[w, dc] = _mfma_16x16x16_emulate(
                                v0_lanes, p0, o_acc[w, dc]
                            )
                            o_acc[w, dc] = _mfma_16x16x16_emulate(
                                v1_lanes, p1, o_acc[w, dc]
                            )
                # Epilogue
                for w in range(num_warps):
                    for lane in range(64):
                        l16 = lane % 16
                        g = lane // 16
                        qr = q_start + w * 16 + l16
                        if qr >= sq:
                            continue
                        lv = l_run[w, lane]
                        no_keys = lv.view(torch.int32).item() == 0
                        if g == 0:
                            lse[b_idx, h_idx, qr] = (
                                float("-inf")
                                if no_keys
                                else (m_run[w, lane] * sm_scale + torch.log(lv)).item()
                            )
                        inv_l = 0.0 if no_keys else (1.0 / lv.item())
                        for dc in range(32):
                            d_base = dc * 16 + 4 * g
                            out[b_idx, qr, h_idx, d_base : d_base + 4] = (
                                o_acc[w, dc, lane] * inv_l
                            )

    return out, lse


def _reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    diag_offset: int,
    window_lo: int,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, sq, hq, _ = q.shape
    _, skv, hkv, _ = k.shape
    gqa = hq // hkv
    out = torch.zeros_like(q, dtype=torch.float32)
    lse = torch.full((batch, hq, sq), float("-inf"), dtype=torch.float32)
    if skv == 0:
        return out, lse
    q_idx = torch.arange(sq)[:, None]
    k_idx = torch.arange(skv)[None, :]
    for b in range(batch):
        for h in range(hq):
            scores = (
                torch.matmul(q[b, :, h, :].float(), k[b, :, h // gqa, :].float().T)
                * sm_scale
            )
            if causal:
                mask = (k_idx <= q_idx + diag_offset) & (k_idx >= q_idx + window_lo)
            else:
                mask = torch.ones((sq, skv), dtype=torch.bool)
            scores = scores.masked_fill(~mask, float("-inf"))
            row_has_keys = mask.any(dim=1)
            row_max = scores.max(dim=1, keepdim=True).values
            row_max = torch.where(
                row_has_keys[:, None], row_max, torch.zeros_like(row_max)
            )
            exp_s = torch.exp(scores - row_max) * mask.float()
            denom = exp_s.sum(dim=1, keepdim=True)
            probs = torch.where(
                row_has_keys[:, None], exp_s / denom, torch.zeros_like(exp_s)
            )
            # Zero-out unseen V rows before matmul to match v_row_clamp NaN safety
            v_h = v[b, :, h // gqa, :].float()
            out[b, :, h, :] = torch.where(
                row_has_keys[:, None],
                torch.matmul(probs, torch.nan_to_num(v_h, 0.0)),
                0.0,
            )
            # Re-enable NaN propagation for seen V rows
            for r in range(sq):
                seen = mask[r]
                if seen.any():
                    out[b, r, h, :] = torch.matmul(probs[r, seen], v_h[seen])
                    lse[b, h, r] = row_max[r, 0] + torch.log(denom[r, 0])
    return out, lse


@pytest.mark.parametrize(
    "batch,sq,skv,hq,hkv,causal,diag_mode,window_lo,nan_unseen,sm_scale",
    [
        (1, 37, 53, 4, 4, False, "none", _NO_WINDOW, False, None),
        (2, 70, 45, 8, 2, False, "none", _NO_WINDOW, False, None),
        (1, 37, 53, 4, 2, True, "bottom_right", _NO_WINDOW, False, None),
        (1, 70, 45, 4, 4, True, "top_left", _NO_WINDOW, False, None),
        (1, 45, 70, 4, 2, True, "bottom_right", -10, True, None),
        (1, 45, 10, 4, 4, True, "top_left", -4, False, None),  # includes keyless rows
        # Regression: sm_scale >= 1.0 with causal1 + sliding window where rows have
        # all-masked first KV tile (e.g. s=159 in DeepSeekV4 Sq=Skv=256 window=128)
        # and keyless rows entering the KV loop (VaeMidBlock bottom-right Sq>Skv).
        (1, 256, 256, 2, 1, True, "top_left", -127, False, 1.0),
        (1, 256, 33, 2, 1, True, "bottom_right", _NO_WINDOW, False, 1.0),
        (1, 128, 128, 2, 1, True, "top_left", -31, False, 1.2),
    ],
)
def test_lane_map_matches_reference(
    batch: int,
    sq: int,
    skv: int,
    hq: int,
    hkv: int,
    causal: bool,
    diag_mode: str,
    window_lo: int,
    nan_unseen: bool,
    sm_scale: float | None,
):
    torch.manual_seed(42)
    q = torch.randn((batch, sq, hq, 512), dtype=torch.float32) * 0.25
    k = torch.randn((batch, skv, hkv, 512), dtype=torch.float32) * 0.25
    v = torch.randn((batch, skv, hkv, 512), dtype=torch.float32) * 0.25

    diag_offset = (skv - sq) if diag_mode == "bottom_right" else 0
    if nan_unseen:
        # Inject NaNs in keys that no query row sees (must be skipped by v_row_clamp).
        for kv_j in range(skv):
            if kv_j > (sq - 1) + diag_offset or kv_j < 0 + window_lo:
                v[:, kv_j, :, :] = float("nan")

    eff_scale = (1.0 / math.sqrt(512.0)) if sm_scale is None else sm_scale
    out_emu, lse_emu = _emulate_flash_attn_d512(
        q,
        k,
        v,
        causal=causal,
        diag_offset=diag_offset,
        window_lo=window_lo,
        sm_scale=eff_scale,
    )
    out_ref, lse_ref = _reference_attention(
        q,
        k,
        v,
        causal=causal,
        diag_offset=diag_offset,
        window_lo=window_lo,
        sm_scale=eff_scale,
    )

    assert not torch.isnan(out_emu).any(), "Unexpected NaN in emulated O"
    assert (out_emu - out_ref).abs().max().item() < 1e-4

    finite_mask = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse_emu), finite_mask)
    if finite_mask.any():
        assert (lse_emu[finite_mask] - lse_ref[finite_mask]).abs().max().item() < 1e-4


@pytest.mark.parametrize(
    "batch,sq,skv,hq,hkv,causal,diag_mode,window_lo,nan_unseen,sm_scale",
    [
        (1, 37, 53, 4, 4, False, "none", _NO_WINDOW, False, None),
        (1, 45, 70, 4, 2, True, "bottom_right", -10, True, None),
        (1, 45, 10, 4, 4, True, "top_left", -4, False, None),
    ],
)
def test_lane_map_bm32_matches_reference(
    batch: int,
    sq: int,
    skv: int,
    hq: int,
    hkv: int,
    causal: bool,
    diag_mode: str,
    window_lo: int,
    nan_unseen: bool,
    sm_scale: float | None,
):
    torch.manual_seed(42)
    q = torch.randn((batch, sq, hq, 512), dtype=torch.float32) * 0.25
    k = torch.randn((batch, skv, hkv, 512), dtype=torch.float32) * 0.25
    v = torch.randn((batch, skv, hkv, 512), dtype=torch.float32) * 0.25

    diag_offset = (skv - sq) if diag_mode == "bottom_right" else 0
    if nan_unseen:
        for kv_j in range(skv):
            if kv_j > (sq - 1) + diag_offset or kv_j < 0 + window_lo:
                v[:, kv_j, :, :] = float("nan")

    eff_scale = (1.0 / math.sqrt(512.0)) if sm_scale is None else sm_scale
    out_emu, lse_emu = _emulate_flash_attn_d512(
        q,
        k,
        v,
        causal=causal,
        diag_offset=diag_offset,
        window_lo=window_lo,
        sm_scale=eff_scale,
        block_m=32,
    )
    out_ref, lse_ref = _reference_attention(
        q,
        k,
        v,
        causal=causal,
        diag_offset=diag_offset,
        window_lo=window_lo,
        sm_scale=eff_scale,
    )

    assert not torch.isnan(out_emu).any(), "Unexpected NaN in emulated O"
    assert (out_emu - out_ref).abs().max().item() < 1e-4
    finite_mask = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse_emu), finite_mask)
    if finite_mask.any():
        assert (lse_emu[finite_mask] - lse_ref[finite_mask]).abs().max().item() < 1e-4


@pytest.mark.parametrize("arch", ["gfx942", "gfx90a", "gfx950"])
def test_compile_abi_and_zero_spills(arch: str):
    """Compile D=512 objects (bm=64/32 x bf16/f16 x causal=0/1) for @p arch and assert ABI/spills/LDS/pipeline."""
    pytest.importorskip("flydsl")
    script = f"""
import os, re, shutil, subprocess, tempfile, torch
from generators import _flydsl_env as env
from generators._extract_hsaco import hsaco_from_compiled
from generators._codeobject import describe, hkp_pack_module
from generators._sdpa_cdna_build import _PARAMS, _signature

env.prepare({arch!r})
from kernels.attention_cdna.flash_attn_d512 import build_flash_attn_d512_module

expected_sig, _ = _signature(_PARAMS["generic"])
expected_size = expected_sig[-1][2] + expected_sig[-1][1]

for bm in (64, 32):
    for dtype_str, td in (("bf16", torch.bfloat16), ("f16", torch.float16)):
        for causal in (0, 1):
            kv_aligned_opts = (False, True) if (bm == 64 and causal == 0) else (False,)
            for kv_aligned in kv_aligned_opts:
                q = torch.empty(1, 1024, 32, 512, dtype=td, device="meta")
                k = torch.empty(1, 1024, 8, 512, dtype=td, device="meta")
                v = torch.empty_like(k)
                o = torch.empty_like(q)
                lse = torch.empty(1, 32, 1024, 2, dtype=torch.float32, device="meta")
                launch = build_flash_attn_d512_module(
                    32,
                    512,
                    causal=bool(causal),
                    dtype_str=dtype_str,
                    num_kv_heads=8,
                    block_m=bm,
                    kv_aligned=kv_aligned,
                    gpu_arch={arch!r},
                )
                cf = launch.compile(q, k, v, o, 1, 1024, lse=lse)
                kva_tag = "_kva64" if kv_aligned else ""
                name = f"d512_{arch}_bm{{bm}}_{{dtype_str}}_c{{causal}}{{kva_tag}}"
                blob = hsaco_from_compiled(cf, name)
                desc = describe(blob, name)
                assert desc["signature"] == expected_sig, f"{{name}} signature mismatch"
                assert desc["kernarg_segment_size"] == expected_size, f"{{name}} kernarg size mismatch"
                assert desc["group_segment_fixed_size"] == 65536, f"{{name}} unexpected LDS: {{desc['group_segment_fixed_size']}}"
                hkp = hkp_pack_module()
                doc = hkp._metadata_document(hkp.amdgcn_object(blob, name), name)
                kmeta = next(
                    kk for kk in doc["amdhsa.kernels"] if kk[".symbol"].removesuffix(".kd") == desc["symbol"]
                )
                assert int(kmeta[".max_flat_workgroup_size"]) == bm * 4
                assert int(kmeta.get(".vgpr_spill_count", 0)) == 0
                assert int(kmeta.get(".sgpr_spill_count", 0)) == 0
                llvm_bin = os.environ.get("LLVM_BIN")
                rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
                objdump = next(
                    (p for p in (
                        os.path.join(llvm_bin, "llvm-objdump") if llvm_bin else None,
                        os.path.join(rocm_path, "llvm", "bin", "llvm-objdump"),
                        shutil.which("llvm-objdump"),
                    ) if p and os.path.isfile(p)),
                    "/opt/rocm/llvm/bin/llvm-objdump",
                )
                with tempfile.NamedTemporaryFile(suffix=".hsaco") as f:
                    f.write(blob)
                    f.flush()
                    dis = subprocess.check_output([objdump, "-d", f.name], text=True)
                grid_prologue = dis.split("s_bitcmp1_b32", 1)[0].split("s_barrier", 1)[0]
                assert not re.search(
                    r"0x5f7ffffc|0x4f800000|0xcf800000|\\bs_(?:ff1_i32_b64|lshr_b64)\\b",
                    grid_prologue,
                    re.IGNORECASE,
                ), f"{{name}} unexpected 64-bit grid prologue division"
                saveexec = len(re.findall(r"s_and_saveexec", dis))
                wait_lgkm0 = len(re.findall(r"s_waitcnt\\s+(?:vmcnt\\(\\d+\\)\\s+)?lgkmcnt\\(0\\)", dis))
                s_barrier = len(re.findall(r"s_barrier", dis))
                assert saveexec == 0, f"{{name}} expected 0 s_and_saveexec, got {{saveexec}}"
                assert s_barrier <= 3, f"{{name}} expected <=3 s_barrier, got {{s_barrier}}"
                max_wl0 = (110 if kv_aligned else 60) if {arch!r} == "gfx90a" else 35
                assert wait_lgkm0 <= max_wl0, f"{{name}} expected wait_lgkm0 <= {{max_wl0}}, got {{wait_lgkm0}}"
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_FLYDSL_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        res.returncode == 0
    ), f"Compile check failed for {arch}:\n{res.stderr}\n{res.stdout}"


@pytest.mark.parametrize("arch", ["gfx942", "gfx90a", "gfx950"])
def test_64bit_base_byte_offset_rebasing(arch: str):
    """Regression: Q/O/K/V/LSE buffer rebasing must stay 64-bit for >= 2 GiB / >= 4 GiB tensors.

    ``buffer_ops._byte_buffer_ptr`` coerces non-``IndexType`` ``base_byte_offset``
    values (including ``i64``) to signed ``i32``, which sign-extends at 2 GiB and
    triggers ``HSA_STATUS_ERROR_MEMORY_FAULT`` on shapes such as DeepSeek V4 decode
    (``B=128, H=64x1, Sq=1, Skv=32768, D=512``, 4 GiB K/V).
    """
    pytest.importorskip("flydsl")
    script = f"""
import os, re, shutil, subprocess, tempfile, torch
from flydsl._mlir import ir
from generators import _flydsl_env as env
from generators._extract_hsaco import hsaco_from_compiled
from generators._codeobject import describe, hkp_pack_module

env.prepare({arch!r})
from kernels.common import buffer_ops
from kernels.attention_cdna.flash_attn_d512 import build_flash_attn_d512_module

cases = [
    # > 2 GiB (4 GiB K/V): exact DeepSeek V4 decode shape (b >= 64 crosses 2 GiB)
    (128, 1, 32768, 64, 1, 32),
    # > 4 GiB (8 GiB K/V): b >= 128 crosses 4 GiB unsigned 32-bit boundary
    (256, 1, 32768, 64, 1, 64),
]

orig_create = buffer_ops.create_buffer_resource
for batch, sq, skv, hq, hkv, bm in cases:
    recorded = []
    def _spy(memref_val, stride=0, max_size=True, *, num_records_bytes=None, base_byte_offset=None):
        is_index = isinstance(base_byte_offset, ir.Value) and isinstance(
            base_byte_offset.type, ir.IndexType
        )
        type_str = str(getattr(base_byte_offset, "type", type(base_byte_offset).__name__))
        owner_str = str(getattr(base_byte_offset, "owner", ""))
        res = orig_create(
            memref_val,
            stride,
            max_size,
            num_records_bytes=num_records_bytes,
            base_byte_offset=base_byte_offset,
        )
        # Inspect the immediate ptr-add operand of make_ptr while the MLIR Context is live.
        make_ptr_op = getattr(res, "ir_value", lambda: res)()
        ptr_add_str = ""
        if isinstance(make_ptr_op, ir.Value) and hasattr(make_ptr_op, "owner"):
            op = make_ptr_op.owner
            if hasattr(op, "operands") and len(op.operands) > 0:
                ptr_add_str = str(getattr(op.operands[0], "owner", ""))
        recorded.append((is_index, type_str, owner_str, ptr_add_str, max_size))
        return res
    buffer_ops.create_buffer_resource = _spy
    try:
        q = torch.empty(batch, sq, hq, 512, dtype=torch.bfloat16, device="meta")
        k = torch.empty(batch, skv, hkv, 512, dtype=torch.bfloat16, device="meta")
        v = torch.empty_like(k)
        o = torch.empty_like(q)
        lse = torch.empty(batch, hq, sq, dtype=torch.float32, device="meta")
        launch = build_flash_attn_d512_module(
            hq,
            512,
            causal=False,
            dtype_str="bf16",
            num_kv_heads=hkv,
            block_m=bm,
            gpu_arch={arch!r},
        )
        cf = launch.compile(q, k, v, o, batch, sq, seq_len_kv=skv, lse=lse)
    finally:
        buffer_ops.create_buffer_resource = orig_create

    # All 5 descriptors (Q, O, K, V, LSE) must pass ir.IndexType so _byte_buffer_ptr
    # performs 64-bit pointer addition without truncating to signed i32.
    assert len(recorded) == 5, f"expected 5 buffer resources (Q,O,K,V,LSE), got {{len(recorded)}}"
    for idx, (is_index, type_str, owner_str, ptr_add_str, max_size_val) in enumerate(recorded):
        assert max_size_val is False, (
            f"descriptor {{idx}} must pass max_size=False, got {{max_size_val!r}}"
        )
        assert is_index, (
            f"descriptor {{idx}} base_byte_offset must be ir.IndexType, got {{type_str}}"
        )
        assert "trunci" not in owner_str, (
            f"descriptor {{idx}} base_byte_offset unexpectedly truncated: {{owner_str}}"
        )
        assert "fly.add_offset" in ptr_add_str and "{{i64}}" in ptr_add_str and "i32" not in ptr_add_str, (
            f"descriptor {{idx}} pointer rebase must use 64-bit fly.add_offset, got: {{ptr_add_str}}"
        )

    name = f"d512_64bit_{arch}_b{{batch}}_bm{{bm}}"
    blob = hsaco_from_compiled(cf, name)
    desc = describe(blob, name)
    hkp = hkp_pack_module()
    doc = hkp._metadata_document(hkp.amdgcn_object(blob, name), name)
    kmeta = next(
        kk for kk in doc["amdhsa.kernels"] if kk[".symbol"].removesuffix(".kd") == desc["symbol"]
    )
    assert int(kmeta.get(".vgpr_spill_count", 0)) == 0, f"{{name}} VGPR spill"
    assert int(kmeta.get(".sgpr_spill_count", 0)) == 0, f"{{name}} SGPR spill"

    llvm_bin = os.environ.get("LLVM_BIN")
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    objdump = next(
        (p for p in (
            os.path.join(llvm_bin, "llvm-objdump") if llvm_bin else None,
            os.path.join(rocm_path, "llvm", "bin", "llvm-objdump"),
            shutil.which("llvm-objdump"),
        ) if p and os.path.isfile(p)),
        "/opt/rocm/llvm/bin/llvm-objdump",
    )
    with tempfile.NamedTemporaryFile(suffix=".hsaco") as f:
        f.write(blob)
        f.flush()
        dis = subprocess.check_output([objdump, "-d", f.name], text=True)

    # 3 high-word multiplies each for Q/O/K/V + 2 for LSE = 14 (buggy i32 path emits 0).
    mul_hi_i32 = len(re.findall(r"\\bs_mul_hi_i32\\b", dis))
    assert mul_hi_i32 >= 14, f"{{name}} expected >=14 s_mul_hi_i32 for 64-bit rebasing, got {{mul_hi_i32}}"
    # 4 x 2-byte shifts (Q/O/K/V) and >=1 x 4-byte shift (LSE) in 64-bit.
    lshl64_1 = len(re.findall(r"\\bs_lshl_b64\\b.*,\\s*1\\b", dis))
    lshl64_2 = len(re.findall(r"\\bs_lshl_b64\\b.*,\\s*2\\b", dis))
    assert lshl64_1 >= 4, f"{{name}} expected >=4 64-bit *2 shifts (Q/O/K/V), got {{lshl64_1}}"
    assert lshl64_2 >= 1, f"{{name}} expected >=1 64-bit *4 shift (LSE), got {{lshl64_2}}"
    # Zero SGPR-to-VGPR waterfall loops.
    saveexec = len(re.findall(r"\\bs_and_saveexec\\b", dis))
    assert saveexec == 0, f"{{name}} expected 0 s_and_saveexec, got {{saveexec}}"
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_FLYDSL_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        res.returncode == 0
    ), f"64-bit offset check failed for {arch}:\n{res.stderr}\n{res.stdout}"


def test_5table_varlen_rebasing_contract():
    """Verify 5-table packed varlen rebasing (RowOffQ/K/V/O/Lse + mul_q..mul_lse), empty seqs, and lse_on=0."""
    # 1. Host emulation of 5-table packed varlen with distinct RowOff*, mul != stride / mul == 1,
    # and empty sequences (seqlen_q == 0 and seqlen_kv == 0).
    torch.manual_seed(7)
    hq, hkv, hd = 4, 2, 512
    sm_scale = 1.0 / math.sqrt(hd)
    seq_qs = [19, 0, 17, 11]
    seq_ks = [23, 15, 0, 9]
    row_off_q = [0, 19, 19, 36, 47]
    row_off_k = [0, 23, 38, 38, 47]
    row_off_v = [0, 23, 38, 38, 47]
    row_off_o = [0, 19, 19, 36, 47]
    row_off_lse = [0, 19, 19, 36, 47]

    q_packed = torch.randn((row_off_q[-1], hq, hd), dtype=torch.float32) * 0.25
    k_packed = torch.randn((row_off_k[-1], hkv, hd), dtype=torch.float32) * 0.25
    v_packed = torch.randn((row_off_v[-1], hkv, hd), dtype=torch.float32) * 0.25
    o_packed = torch.zeros_like(q_packed)
    lse_packed = torch.full((hq, row_off_lse[-1]), float("-inf"), dtype=torch.float32)

    for b_idx, (sq, skv) in enumerate(zip(seq_qs, seq_ks)):
        if sq == 0:
            continue
        q_slice = q_packed[row_off_q[b_idx] : row_off_q[b_idx] + sq].unsqueeze(0)
        k_slice = k_packed[row_off_k[b_idx] : row_off_k[b_idx] + skv].unsqueeze(0)
        v_slice = v_packed[row_off_v[b_idx] : row_off_v[b_idx] + skv].unsqueeze(0)
        o_emu, lse_emu = _emulate_flash_attn_d512(
            q_slice,
            k_slice,
            v_slice,
            causal=False,
            diag_offset=0,
            window_lo=_NO_WINDOW,
            sm_scale=sm_scale,
        )
        o_ref, lse_ref = _reference_attention(
            q_slice,
            k_slice,
            v_slice,
            causal=False,
            diag_offset=0,
            window_lo=_NO_WINDOW,
            sm_scale=sm_scale,
        )
        assert (o_emu - o_ref).abs().max().item() < 1e-4
        finite = torch.isfinite(lse_ref)
        assert torch.equal(torch.isfinite(lse_emu), finite)
        if finite.any():
            assert (lse_emu[finite] - lse_ref[finite]).abs().max().item() < 1e-4
        o_packed[row_off_o[b_idx] : row_off_o[b_idx] + sq] = o_emu[0]
        lse_packed[:, row_off_lse[b_idx] : row_off_lse[b_idx] + sq] = lse_emu[0]

    # 2. Verify compiled MLIR emits 5 buffer descriptors with max_size=False, 5 distinct base_byte_offset
    # expressions, and lse_nrec_bytes guarded by lse_on != 0 (0 when lse_on == 0).
    pytest.importorskip("flydsl")
    script = """
import torch
from generators import _flydsl_env as env
env.prepare("gfx942")
from flydsl._mlir import ir
from kernels.common import buffer_ops
from kernels.attention_cdna.flash_attn_d512 import build_flash_attn_d512_module

def _walk_arg_numbers(val):
    seen = set()
    args = set()
    stack = [val]
    while stack:
        x = stack.pop()
        if x is None:
            continue
        if type(x) is not ir.Value:
            x = ir.Value(x)
        if x in seen:
            continue
        seen.add(x)
        try:
            args.add(ir.BlockArgument(x).arg_number)
            continue
        except Exception:
            pass
        owner = getattr(x, "owner", None)
        if owner is None:
            continue
        if getattr(owner, "name", None) == "scf.if":
            res_idx = ir.OpResult(x).result_number
            for reg in owner.regions:
                for blk in reg.blocks:
                    term = blk.operations[len(blk.operations) - 1]
                    if len(term.operands) > res_idx:
                        stack.append(term.operands[res_idx])
        if hasattr(owner, "operands"):
            for op in owner.operands:
                stack.append(op)
    return args

orig_create = buffer_ops.create_buffer_resource
recorded = []
def _spy(memref_val, stride=0, max_size=True, *, num_records_bytes=None, base_byte_offset=None):
    nrec_op = getattr(num_records_bytes, "owner", None)
    while nrec_op is not None and any(k in str(nrec_op) for k in ("readfirstlane", "index_cast")) and len(nrec_op.operands) == 1:
        nrec_op = getattr(nrec_op.operands[0], "owner", None)
    recorded.append((
        max_size,
        str(nrec_op or ""),
        str(getattr(base_byte_offset, "owner", "")),
        _walk_arg_numbers(base_byte_offset),
    ))
    return orig_create(
        memref_val, stride, max_size,
        num_records_bytes=num_records_bytes, base_byte_offset=base_byte_offset,
    )
buffer_ops.create_buffer_resource = _spy
try:
    q = torch.empty(1, 64, 8, 512, dtype=torch.bfloat16, device="meta")
    k = torch.empty(1, 64, 2, 512, dtype=torch.bfloat16, device="meta")
    v = torch.empty_like(k)
    o = torch.empty_like(q)
    lse = torch.empty(1, 8, 64, dtype=torch.float32, device="meta")
    launch = build_flash_attn_d512_module(8, 512, causal=False, dtype_str="bf16", num_kv_heads=2, block_m=64, gpu_arch="gfx942")
    launch.compile(q, k, v, o, 1, 64, lse=lse)
finally:
    buffer_ops.create_buffer_resource = orig_create

assert len(recorded) == 5, f"expected 5 buffer resources, got {len(recorded)}"
assert all(ms is False for ms, _, _, _ in recorded), "all 5 descriptors must use max_size=False"
assert len({base for _, _, base, _ in recorded}) == 5, "all 5 descriptors must have distinct base_byte_offset rebases"
# Descriptors (Q, O, K, V, LSE) must pair with exact (RowOff*, mul_*) args.
expected_pairs = [({45}, {57}), ({55}, {60}), ({46}, {58}), ({54}, {59}), ({56}, {61})]
actual_pairs = [(args & {45, 46, 54, 55, 56}, args & {57, 58, 59, 60, 61}) for _, _, _, args in recorded]
assert actual_pairs == expected_pairs, (
    f"expected per-descriptor (RowOff*, mul_*) pairs {expected_pairs}, got {actual_pairs}"
)
# LSE (5th descriptor) num_records_bytes is selected against 0 when lse_on == 0
assert "arith.select" in recorded[4][1], f"expected lse_nrec_bytes arith.select guard, got {recorded[4][1]}"
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_FLYDSL_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        res.returncode == 0
    ), f"5-table varlen rebasing check failed:\n{res.stderr}\n{res.stdout}"


def test_launch_rejects_unsupported_kwargs():
    """flash_attn_d512._launch() must raise ValueError on unsupported kwargs."""
    pytest.importorskip("flydsl")
    script = """
import torch
from generators import _flydsl_env as env
env.prepare("gfx942")
from kernels.attention_cdna.flash_attn_d512 import build_flash_attn_d512_module

q = torch.empty(1, 64, 8, 512, dtype=torch.bfloat16, device="meta")
k = torch.empty(1, 64, 2, 512, dtype=torch.bfloat16, device="meta")
v = torch.empty_like(k)
o = torch.empty_like(q)
launch = build_flash_attn_d512_module(8, 512, causal=False, dtype_str="bf16", num_kv_heads=2, block_m=64, gpu_arch="gfx942")

bad_cases = [
    {"bias": torch.empty(1, 8, 64, 64, dtype=torch.bfloat16, device="meta")},
    {"bias_stride0": 64},
    {"sink": torch.empty(1, 8, 1, 1, dtype=torch.float32, device="meta")},
    {"block_table": torch.empty(1, 4, dtype=torch.int32, device="meta")},
    {"ws_o": torch.empty(1, 64, 8, 512, dtype=torch.float32, device="meta")},
    {"ws_lse": torch.empty(1, 8, 64, dtype=torch.float32, device="meta")},
    {"num_splits": 2},
]
for kwargs in bad_cases:
    try:
        launch(q, k, v, o, 1, 64, **kwargs)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Expected ValueError for {list(kwargs.keys())}")
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_FLYDSL_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        res.returncode == 0
    ), f"Unsupported kwargs validation failed:\n{res.stderr}\n{res.stdout}"
