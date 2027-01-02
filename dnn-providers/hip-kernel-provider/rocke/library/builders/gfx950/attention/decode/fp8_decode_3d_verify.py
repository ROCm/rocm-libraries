# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build + numeric-verify the gfx950 fp8 KV-dequant split-KV 3D decode attention.

Numpy-only harness (no torch) for a gfx950 box: for each shape in the fp8 decode
cohort it builds the split-KV segment + reduce kernels
(``_tiled_3d_impl("gfx950")``) at the *shipped* config, launches both with an
fp32 partials workspace, and compares the merged output against an independent
numpy paged decode-attention reference (GQA, optional sinks, fp8 e4m3fn KV).

This is the on-GPU numeric gate for the fp8-long-KV-decode 3D path: the cohort
routes to the 3D kernels verified here via the live-CU-count resolver (#10583),
using the current production waves_per_eu policy, so a regression on them cannot
ship green.

Cohort: D64, 64/8 GQA, block_size=16, Sq=1, flash + sink,
kv_len in {2048, 8192}, batch in {1, 64}. e4m3fn is the gfx950-native (OCP) fp8
dialect, so the format-vs-arch guard admits.

Runs the full cohort by default (non-zero exit if any shape fails); pass
``--kv-len`` / ``--num-seqs`` / ``--flash-only`` / ``--sink-only`` to pin one.

    export PATH=/opt/rocm/bin:$PATH
    export PYTHONPATH=<rocke>/platform/python
    python -m builders.gfx950.attention.decode.fp8_decode_3d_verify
    python -m builders.gfx950.attention.decode.fp8_decode_3d_verify --kv-len 8192 --num-seqs 64
"""

from __future__ import annotations

import argparse
import ctypes

import numpy as np

from rocke.helpers import compile_kernel
from kernels.common import attention_unified as au
from rocke.runtime.hip_module import Runtime, get_device_arch
from rocke.runtime.packing import pack_args

# Soft import: bf16/fp8 host encodings need ml_dtypes (numpy has neither). Kept
# soft so the arch self-skip below fires FIRST on non-gfx950 boxes -- the driver
# must exit 0 there, not fail on a missing dep it never uses.
try:
    import ml_dtypes

    _BF16 = ml_dtypes.bfloat16
    _FP8 = ml_dtypes.float8_e4m3fn  # gfx950-native OCP fp8
    _ML_DTYPES_ERR = None
except Exception as e:  # pragma: no cover
    ml_dtypes = None
    _BF16 = _FP8 = None
    _ML_DTYPES_ERR = e

# fp8 decode cohort geometry.
_HD = 64
_NQH = 64
_NKVH = 8
_NQK = _NQH // _NKVH  # 8
_BS = 16
# Reference-scaled relative tolerance: max|out - ref| / max|ref|.
# Cohort references reach max|ref| ~ 1.3e-2..2.7e-2, so scaling to max|ref|
# catches corrupted outputs that an absolute 5e-2 gate would miss.
_DEFAULT_RTOL = 0.1


def _ref_decode(q_f32, kc_f32, vc_f32, *, block_tables, seq_lens, scale, sinks_f32):
    """Independent numpy paged decode-attention reference (GQA, optional sink)."""
    num_seqs = len(seq_lens)
    out = np.zeros((num_seqs, _NQH, _HD), dtype=np.float32)
    for i in range(num_seqs):
        sl = int(seq_lens[i])
        nblk = (sl + _BS - 1) // _BS
        idx = block_tables[i, :nblk]
        k = kc_f32[idx].reshape(-1, _NKVH, _HD)[:sl]
        v = vc_f32[idx].reshape(-1, _NKVH, _HD)[:sl]
        k = np.repeat(k, _NQK, axis=1)  # [sl, NQH, HD]
        v = np.repeat(v, _NQK, axis=1)
        qi = q_f32[i]  # [NQH, HD]
        scores = np.einsum("hd,khd->hk", qi, k) * scale  # [NQH, sl]
        if sinks_f32 is not None:
            scores = np.concatenate([scores, sinks_f32[:, None]], axis=-1)
        scores = scores - scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p = p / p.sum(axis=-1, keepdims=True)
        if sinks_f32 is not None:
            p = p[..., :-1]
        out[i] = np.einsum("hk,khd->hd", p, v)
    return out


def _pack_3d_kernargs(
    *,
    arch: str,
    problem,
    od,
    segm_out_d,
    segm_max_d,
    segm_exp_d,
    qd,
    kd,
    vd,
    sink_d,
    bt_d,
    sl_d,
    alibi_d,
    qq_d,
    cuq_d,
    scale,
    k_scale,
    v_scale,
    num_seqs,
    block_table_stride,
) -> tuple[bytes, bytes]:
    """Pack segment and reduce kernarg blobs from the canonical tiled 3D signatures."""
    seg_sig, red_sig = au.tiled_3d_signatures(arch, "bf16", kv_dtype="fp8e4m3")
    rt_vals = au.runtime_kernarg_values(problem)
    seg_packed = pack_args(
        seg_sig,
        {
            "segm_output_ptr": segm_out_d,
            "segm_max_ptr": segm_max_d,
            "segm_expsum_ptr": segm_exp_d,
            "query_ptr": qd,
            "key_cache_ptr": kd,
            "value_cache_ptr": vd,
            "sink_ptr": sink_d,
            "block_tables_ptr": bt_d,
            "seq_lens_ptr": sl_d,
            "alibi_slopes_ptr": alibi_d,
            "qq_bias_ptr": qq_d,
            "query_start_len_ptr": cuq_d,
            "scale": scale,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "softcap": 0.0,
            "num_seqs": num_seqs,
            "block_table_stride": int(block_table_stride),
            "qq_bias_stride0": 0,
            **rt_vals,
        },
    )
    red_packed = pack_args(
        red_sig,
        {
            "output_ptr": od,
            "segm_output_ptr": segm_out_d,
            "segm_max_ptr": segm_max_d,
            "segm_expsum_ptr": segm_exp_d,
            "seq_lens_ptr": sl_d,
            **rt_vals,
        },
    )
    return seg_packed, red_packed


def _poison_3d_buffers(
    rt,
    *,
    od: int,
    out_nbytes: int,
    segm_out_d: int,
    segm_max_d: int,
    segm_exp_d: int,
    segm_out_n: int,
    segm_ml_n: int,
    fill_byte: int = 0xFF,
) -> None:
    """Poison output and fp32 split-KV workspace buffers with NaN bytes before launch."""
    rt.memset(od, fill_byte, out_nbytes)
    rt.memset(segm_out_d, fill_byte, 4 * segm_out_n)
    rt.memset(segm_max_d, fill_byte, 4 * segm_ml_n)
    rt.memset(segm_exp_d, fill_byte, 4 * segm_ml_n)


def _check_numeric_output(
    out_f: np.ndarray, ref: np.ndarray, rtol: float = _DEFAULT_RTOL
) -> tuple[bool, float, float, bool]:
    """Compare output against reference using a reference-scaled relative error check.

    Rejects non-finite values in ``out_f`` or ``ref``, all-zero outputs when
    ``ref`` is non-zero, and ``max|out_f - ref| / max|ref| > rtol`` (or
    ``max_abs > 0`` when ``max|ref| == 0``).
    """
    out_arr = np.asarray(out_f, dtype=np.float32)
    ref_arr = np.asarray(ref, dtype=np.float32)
    has_nan = bool(np.isnan(out_arr).any())
    has_inf = bool(np.isinf(out_arr).any())
    ref_has_nan = bool(np.isnan(ref_arr).any())
    ref_has_inf = bool(np.isinf(ref_arr).any())
    if has_nan or has_inf or ref_has_nan or ref_has_inf:
        bad_val = float("nan") if (has_nan or ref_has_nan) else float("inf")
        return False, bad_val, bad_val, has_nan
    max_abs = float(np.max(np.abs(out_arr - ref_arr)))
    max_ref = float(np.max(np.abs(ref_arr)))
    if max_ref > 0.0:
        rel_err = max_abs / max_ref
        has_nonzero = bool(np.any(out_arr != 0))
        ok = has_nonzero and (rel_err <= rtol)
    else:
        rel_err = 0.0 if max_abs == 0.0 else float("inf")
        ok = max_abs == 0.0
    return ok, max_abs, rel_err, has_nan


def _verify_one(arch, *, num_seqs, kv_len, use_sinks, rtol, seed):
    """Build + launch the shipped 3D decode kernels for one shape; return
    (status, max_abs, rel_err, has_nan, label, num_segments, note)."""
    total_q = num_seqs  # q_len == 1
    scale = float(_HD**-0.5)
    k_scale = v_scale = 1.0
    wave_size = 64  # gfx950 MFMA

    au._RESOLVED_ATTENTION_ARCH = arch
    # Resolve num_cus the way production does (live device count on gfx950, #10583)
    # so select_path routes this cohort to 3D exactly as it will at runtime -- not
    # the UnifiedAttentionProblem default of 120, which would mis-route large batch.
    from dispatch.attention.common import AttentionRequest, _resolve_num_cus

    num_cus = _resolve_num_cus(
        AttentionRequest(
            batch=num_seqs,
            nhead_q=_NQH,
            nhead_k=_NKVH,
            seqlen_q=1,
            seqlen_k=kv_len,
            hdim_q=_HD,
            hdim_v=_HD,
            arch=arch,
            kv_block_size=_BS,
            dtype="bf16",
            use_sinks=use_sinks,
            use_fp8=True,
            num_cus=0,
        )
    )
    max_blocks = (kv_len + _BS - 1) // _BS
    num_blocks = max_blocks * num_seqs + 4
    problem = au.UnifiedAttentionProblem(
        total_q=total_q,
        num_seqs=num_seqs,
        num_query_heads=_NQH,
        num_kv_heads=_NKVH,
        head_size=_HD,
        block_size=_BS,
        max_seqlen_q=1,
        max_seqlen_k=kv_len,
        dtype="bf16",
        q_dtype="bf16",
        sliding_window=0,
        use_sinks=use_sinks,
        use_fp8=True,
        num_cus=num_cus,
        num_kv_blocks=num_blocks,
    )
    label = f"{'sink' if use_sinks else 'flash'}_b{num_seqs}_kv{kv_len}"
    # On a partitioned part the resolved CU count is floored (e.g. to 120), so the
    # larger batches route 2D, not 3D -- there is no shipped 3D kernel to verify for
    # them there. Skip (do not fail) so the numeric lane stays green on partitioned
    # nodes while still verifying every shape that does route 3D.
    routed = problem.select_path()
    if routed != "3d":
        return (
            "SKIP",
            None,
            None,
            None,
            label,
            None,
            f"routes {routed} at num_cus={num_cus}",
        )
    ok_support, why = au.supports_native_unified_attention_3d_tiled(problem, arch)
    if not ok_support:
        raise SystemExit(f"[{arch}] decode3d UNSUPPORTED: {why}")

    # Use the SHIPPED segmentation the launcher picks -- _num_segments applies the
    # gfx950 pre-bump clamp, so select_3d's raw value would over-split vs production.
    num_segments = au._num_segments(problem, arch)

    Spec3D, ReduceSpec, build_seg, build_red, _ = au._tiled_3d_impl(arch)
    seg_spec = au._tiled_3d_spec_from_problem(problem, arch)
    from dataclasses import replace

    seg_spec = replace(seg_spec, num_segments=num_segments)
    red_spec = ReduceSpec(
        head_size=_HD,
        num_query_heads=_NQH,
        num_kv_heads=_NKVH,
        dtype="bf16",
        num_segments=num_segments,
    )
    seg_art = compile_kernel(build_seg(seg_spec, arch=arch), arch=arch)
    red_art = compile_kernel(build_red(red_spec, arch=arch), arch=arch)

    rng = np.random.default_rng(seed)
    q_f32 = (rng.standard_normal((total_q, _NQH, _HD)) * 0.3).astype(np.float32)
    kc = (rng.standard_normal((num_blocks, _BS, _NKVH, _HD)) * 0.3).astype(_FP8)
    vc = (rng.standard_normal((num_blocks, _BS, _NKVH, _HD)) * 0.3).astype(_FP8)
    kc_f32 = kc.astype(np.float32) * k_scale
    vc_f32 = vc.astype(np.float32) * v_scale

    q_bf16 = q_f32.astype(_BF16)
    out = np.zeros((total_q, _NQH, _HD), dtype=_BF16)
    cu_q = np.arange(num_seqs + 1, dtype=np.int32)  # q_len == 1
    seq_lens_np = np.array([kv_len] * num_seqs, dtype=np.int32)
    block_tables = np.zeros((num_seqs, max_blocks), dtype=np.int32)
    for i in range(num_seqs):
        block_tables[i] = rng.permutation(num_blocks)[:max_blocks]
    sinks_bf16 = (rng.standard_normal(_NQH) * 0.5).astype(_BF16) if use_sinks else None
    sinks_f32 = sinks_bf16.astype(np.float32) if use_sinks else None

    rt = Runtime()
    seg_mod = rt.load_module(seg_art.hsaco)
    seg_fn = seg_mod.get_function(seg_art.kernel_name)
    red_mod = rt.load_module(red_art.hsaco)
    red_fn = red_mod.get_function(red_art.kernel_name)

    def u8(a):
        a = np.ascontiguousarray(a)
        return (ctypes.c_uint8 * int(a.nbytes)).from_buffer_copy(a)

    def alloc_copy(a):
        a = np.ascontiguousarray(a)
        d = rt.alloc(max(1, int(a.nbytes)))
        if a.nbytes:
            rt.memcpy_h2d(d, u8(a), a.nbytes)
        return d

    qd = alloc_copy(q_bf16)
    kd = alloc_copy(kc)
    vd = alloc_copy(vc)
    od = rt.alloc(out.nbytes)
    sink_d = alloc_copy(sinks_bf16) if use_sinks else rt.alloc(2 * _NQH)
    bt_d = alloc_copy(block_tables)
    sl_d = alloc_copy(seq_lens_np)
    alibi_d = rt.alloc(4 * _NQH)
    qq_d = rt.alloc(4)
    cuq_d = alloc_copy(cu_q)

    # fp32 partials workspace (segment output + running max/expsum).
    segm_out_n = total_q * _NQH * num_segments * _HD
    segm_ml_n = total_q * _NQH * num_segments
    segm_out_d = rt.alloc(4 * segm_out_n)
    segm_max_d = rt.alloc(4 * segm_ml_n)
    segm_exp_d = rt.alloc(4 * segm_ml_n)
    _poison_3d_buffers(
        rt,
        od=od,
        out_nbytes=out.nbytes,
        segm_out_d=segm_out_d,
        segm_max_d=segm_max_d,
        segm_exp_d=segm_exp_d,
        segm_out_n=segm_out_n,
        segm_ml_n=segm_ml_n,
    )

    # Grid x follows the shipped spec (all-decode grid -> one CTA per sequence).
    total_num_q_blocks = au._num_q_blocks(
        problem, seg_spec.block_q, decode_grid=seg_spec.use_decode_grid
    )
    seg_grid = (int(total_num_q_blocks), int(_NKVH), int(num_segments))
    seg_waves = int(getattr(seg_spec, "num_waves", 1))
    seg_blk = (wave_size * seg_waves, 1, 1)
    red_blk = (wave_size, 1, 1)
    red_grid = (int(total_q), int(_NQH), 1)

    seg_packed, red_packed = _pack_3d_kernargs(
        arch=arch,
        problem=problem,
        od=od,
        segm_out_d=segm_out_d,
        segm_max_d=segm_max_d,
        segm_exp_d=segm_exp_d,
        qd=qd,
        kd=kd,
        vd=vd,
        sink_d=sink_d,
        bt_d=bt_d,
        sl_d=sl_d,
        alibi_d=alibi_d,
        qq_d=qq_d,
        cuq_d=cuq_d,
        scale=scale,
        k_scale=k_scale,
        v_scale=v_scale,
        num_seqs=num_seqs,
        block_table_stride=block_tables.shape[1],
    )

    rt.launch(seg_fn, seg_grid, seg_blk, seg_packed)
    rt.sync()
    rt.launch(red_fn, red_grid, red_blk, red_packed)
    rt.sync()
    rt.memcpy_d2h(u8_out := (ctypes.c_uint8 * out.nbytes)(), od, out.nbytes)
    out = np.frombuffer(bytes(u8_out), dtype=_BF16).reshape(out.shape).copy()

    for ptr in (
        qd,
        kd,
        vd,
        od,
        sink_d,
        bt_d,
        sl_d,
        alibi_d,
        qq_d,
        cuq_d,
        segm_out_d,
        segm_max_d,
        segm_exp_d,
    ):
        rt.free(ptr)
    seg_mod.unload()
    red_mod.unload()

    ref = _ref_decode(
        q_f32,
        kc_f32,
        vc_f32,
        block_tables=block_tables,
        seq_lens=[kv_len] * num_seqs,
        scale=scale,
        sinks_f32=sinks_f32,
    )
    out_f = out.astype(np.float32)
    ok, max_abs, rel_err, has_nan = _check_numeric_output(out_f, ref, rtol)
    return (
        ("PASS" if ok else "FAIL"),
        max_abs,
        rel_err,
        has_nan,
        label,
        num_segments,
        "",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default=None, help="default: auto-detect the device")
    ap.add_argument("--kv-len", type=int, default=None, help="pin one kv_len")
    ap.add_argument("--num-seqs", type=int, default=None, help="pin one batch")
    ap.add_argument("--flash-only", action="store_true")
    ap.add_argument("--sink-only", action="store_true")
    ap.add_argument(
        "--rtol",
        type=float,
        default=_DEFAULT_RTOL,
        help="max|out - ref| / max|ref| tolerance",
    )
    ap.add_argument("--seed", type=int, default=0x9500)
    args = ap.parse_args()

    arch = args.arch or get_device_arch()
    if arch != "gfx950":
        print(f"[skip] this driver targets gfx950; device is {arch}")
        return 0
    if ml_dtypes is None:
        raise SystemExit(
            "ml_dtypes required on gfx950 for bf16/fp8 host encodings; "
            "pip install ml_dtypes into the venv"
        ) from _ML_DTYPES_ERR

    sinks = (
        (False,) if args.flash_only else (True,) if args.sink_only else (False, True)
    )
    batches = (args.num_seqs,) if args.num_seqs else (1, 64)
    kv_lens = (args.kv_len,) if args.kv_len else (2048, 8192)

    print(
        f"[{arch}] fp8 e4m3fn decode 3D verify  (D{_HD} {_NQH}x{_NKVH} bs{_BS}) "
        f"rtol={args.rtol:.2e}"
    )
    failed = False
    skipped = 0
    for use_sinks in sinks:
        for num_seqs in batches:
            for kv_len in kv_lens:
                status, max_abs, rel_err, has_nan, label, nseg, note = _verify_one(
                    arch,
                    num_seqs=num_seqs,
                    kv_len=kv_len,
                    use_sinks=use_sinks,
                    rtol=args.rtol,
                    seed=args.seed,
                )
                if status == "SKIP":
                    skipped += 1
                    print(f"  {label:<18} SKIP ({note})")
                    continue
                failed = failed or status == "FAIL"
                print(
                    f"  {label:<18} seg={nseg:<3} max_abs={max_abs:.3e} "
                    f"rel={rel_err:.3e} nan={has_nan} -> {status}"
                )
    tail = (
        f"  ({skipped} skipped: not on the 3D path at this num_cus)" if skipped else ""
    )
    print(
        (
            "FAIL — a shape exceeded rtol"
            if failed
            else "PASS — all cohort shapes correct"
        )
        + tail
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
