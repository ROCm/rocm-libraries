# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Every forward attention family against ``keep()``, one mask mode at a time.

The forward families (tiled 2D, split-KV 3D, the gfx942 4-warp GQA bodies, dense
and ``fmha_mfma``) all take their mask from ``rocke.helpers.attention_band``.
This suite launches each of them for every mask mode it serves on the device
it runs on (gfx942 or gfx950) and compares the output with a float64 reference
whose mask is built cell by cell from :func:`rocke.numeric.sdpa_reference.keep`,
the cuDNN band rule. Every shape has ``Sq != Skv`` so the diagonal alignment
matters, and most modes leave some query rows with no visible key: such a row
must be exactly 0 in O and ``-inf`` in the LSE.

The GPU tests are parametrized with the cases each family serves on the
device's arch, by the family's own verdict (``supports``, its spec checks, the
4-warp cohort gate). The cases a family refuses are left out, and
:func:`test_left_out_cases_are_refused` pins each refusal on both arches on the
host: a family that starts serving one fails it, so the case joins the GPU
matrix. ``fmha_mfma`` has only the top-left causal mask and a left-only window
on the top-left diagonal, so its other modes are not cases at all. The suite
needs no torch.

Run standalone:

    HIP_VISIBLE_DEVICES=0 python -m pytest tests/test_attention_fwd_band_keep_numeric.py
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import struct
from typing import Optional

import numpy as np
import pytest

from kernels.common import attention_unified as au
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.numeric.sdpa_reference import hipdnn_left_to_window, keep
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.arch_marks import arch_specific

from ._attention_device_array import DeviceArray

_ARCHES = ("gfx942", "gfx950")
_ARCH = get_device_arch()
# Off a gfx942 / gfx950 device the GPU tests collect gfx942's cases and skip.
_CASE_ARCH = _ARCH if _ARCH in _ARCHES else "gfx942"
_ON_DEVICE = pytest.mark.skipif(
    _ARCH not in _ARCHES, reason=f"needs a gfx942 or gfx950 GPU, found {_ARCH}"
)

# A window multiple of the dense key tile (64), so dense serves it too.
_W, _R = 64, 16


@dataclasses.dataclass(frozen=True)
class Mode:
    """The cuDNN band: ``window`` keys ending at the diagonal (0 = unbounded),
    ``right`` keys past it (-1 = unbounded, 0 = causal)."""

    top_left: bool
    window: int
    right: int


MODES = {
    "none": Mode(True, 0, -1),
    "top_left": Mode(True, 0, 0),
    "bottom_right": Mode(False, 0, 0),
    "left_only": Mode(True, _W, -1),
    "right_only": Mode(True, 0, _R),
    "two_sided": Mode(True, _W, _R),
    "causal_window": Mode(True, _W, 0),
}


@pytest.fixture(scope="module")
def rt():
    from rocke.runtime.hip_module import Runtime

    return Runtime()


# ---------------------------------------------------------------------------
# Host encoding, the keep() reference and the element-wise bound
# ---------------------------------------------------------------------------


def _encode(x, dtype):
    x = np.asarray(x, dtype=np.float32)
    return x.astype(np.float16) if dtype == "fp16" else f32_to_bf16(x)


def _decode(bits, dtype):
    return bits.astype(np.float32) if dtype == "fp16" else bf16_to_f32(bits)


def _rounded(x, dtype):
    """``x`` as ``dtype``: (device bits, the fp32 values they hold)."""
    bits = _encode(x, dtype)
    return bits, _decode(bits, dtype)


def _keep_mask(sq, skv, mode):
    """``[sq, skv]`` of :func:`keep`, the cuDNN window converted once."""
    left = hipdnn_left_to_window(mode.window) if mode.window > 0 else -1
    diag = "top_left" if mode.top_left else "bottom_right"
    return np.array(
        [
            [keep(q, k, sq, skv, diag, left, mode.right) for k in range(skv)]
            for q in range(sq)
        ],
        dtype=bool,
    )


def _attend(q, k, v, mask):
    """One sequence: q ``[sq, Hq, D]``, k / v ``[skv, Hkv, D]``.

    Returns (O ``[sq, Hq, D]``, LSE ``[sq, Hq]``); a keyless row is O = 0, LSE = -inf.
    """
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    hq, hkv = q.shape[1], k.shape[1]
    scale = 1.0 / math.sqrt(q.shape[-1])
    out = np.zeros(q.shape)
    lse = np.full(q.shape[:2], -np.inf)
    live = mask.any(axis=1)
    for h in range(hq):
        kh = h // (hq // hkv)
        s = np.where(mask, (q[:, h] @ k[:, kh].T) * scale, -np.inf)
        mx = np.where(live, s.max(axis=1, initial=-np.inf), 0.0)
        e = np.where(mask, np.exp(s - mx[:, None]), 0.0)
        den = e.sum(axis=1)
        out[live, h] = (e[live] / den[live, None]) @ v[:, kh]
        lse[live, h] = mx[live] + np.log(den[live])
    return out, lse


# The attention output bound of TESTING.md section 3.1 for an fp16 / bf16
# output against the float64 oracle: |out - ref| <= atol + rtol * |ref| +
# row_rms_rtol * rms(ref row), with rtol one epsilon of the output type, room of
# four epsilons of each row's root mean square over the head dimension, and an
# atol of sqrt(2**16) subnormal steps. The LSE bound is 1e-3 + 1e-3 * |ref|.
_EPSILON = {"fp16": 2.0**-10, "bf16": 2.0**-7}
_SUBNORMAL_STEP = {"fp16": 2.0**-24, "bf16": 2.0**-133}


def _out_bound(want, dtype):
    eps = _EPSILON[dtype]
    row_rms = np.sqrt(np.mean(want * want, axis=-1, keepdims=True))
    return _SUBNORMAL_STEP[dtype] * 2.0**8 + eps * np.abs(want) + 4 * eps * row_rms


def _assert_within(got, want, bound, label):
    assert np.isfinite(got).all(), f"{label}: non-finite (unwritten or NaN) element"
    err = np.abs(got - want)
    bad = err > bound
    if bad.any():
        at = np.unravel_index(
            int(np.argmax(np.where(bad, err - bound, -np.inf))), err.shape
        )
        raise AssertionError(
            f"{label}: {int(bad.sum())} element(s) out of bound; worst at {at}: "
            f"got {got[at]:.6f} want {want[at]:.6f} (bound {bound[at]:.3e})"
        )


def _check(got, want, keyless, dtype, label, got_lse=None, want_lse=None):
    """Every output element in its bound, and a keyless row (first axis) exactly 0;
    with an LSE, -inf exactly on the keyless rows and every other in its bound."""
    _assert_within(got, want, _out_bound(want, dtype), label)
    if keyless.any():
        worst = float(np.abs(got[keyless]).max())
        assert (
            worst == 0.0
        ), f"{label}: {int(keyless.sum())} keyless rows not 0: {worst}"
    if got_lse is None:
        return
    neg = np.isneginf(want_lse)
    assert not np.isnan(got_lse).any(), f"{label}: unwritten (NaN) LSE"
    assert np.array_equal(np.isneginf(got_lse), neg), f"{label}: LSE -inf rows differ"
    live = ~neg
    _assert_within(
        got_lse[live],
        want_lse[live],
        1e-3 + 1e-3 * np.abs(want_lse[live]),
        f"{label} LSE",
    )


# ---------------------------------------------------------------------------
# The cases, and each family's verdict on them
# ---------------------------------------------------------------------------

_BS = 16
# One sequence with q < kv (chunked prefill) and one with q > kv, where the
# bottom-right and window modes leave rows without a key.
_SEQS = [(96, 300), (200, 64)]
_DENSE_HQ, _DENSE_HKV, _DENSE_D, _DENSE_BATCH = 4, 1, 128, 2
_DENSE_SHAPES = [(256, 512), (512, 256)]
_FMHA_H, _FMHA_D = 2, 64
_FMHA_SHAPES = [(64, 128), (128, 64)]
_FMHA_MASK_MODE = {"none": "none", "top_left": "causal", "left_only": "sliding_window"}


@dataclasses.dataclass(frozen=True)
class Case:
    """One launch: ``path`` is "2d" / "3d" for the unified families, ``shape``
    (sq, skv) for dense and fmha_mfma."""

    family: str
    mode: str
    path: str = ""
    shape: tuple = ()
    lse: bool = False

    @property
    def id(self) -> str:
        parts = [self.family, self.mode, self.path]
        parts += ["x".join(map(str, self.shape)) if self.shape else ""]
        parts += ["lse" if self.lse else ""]
        return "-".join(p for p in parts if p)


ALL_CASES = (
    [
        Case("tiled", m, path=p, lse=lse)
        for m in MODES
        for p in ("2d", "3d")
        for lse in (False, True)
    ]
    + [Case("four_warp", m) for m in MODES]
    + [
        Case("dense", m, shape=s, lse=lse)
        for m in MODES
        for s in _DENSE_SHAPES
        for lse in (False, True)
    ]
    + [Case("fmha_mfma", m, shape=s) for m in _FMHA_MASK_MODE for s in _FMHA_SHAPES]
)


def _problem(mode, dtype, *, heads, kv_heads, head_size, emit_lse):
    return au.UnifiedAttentionProblem(
        total_q=sum(q for q, _ in _SEQS),
        num_seqs=len(_SEQS),
        num_query_heads=heads,
        num_kv_heads=kv_heads,
        head_size=head_size,
        block_size=_BS,
        max_seqlen_q=max(q for q, _ in _SEQS),
        max_seqlen_k=max(k for _, k in _SEQS),
        dtype=dtype,
        sliding_window=mode.window,
        causal_top_left=mode.top_left,
        right_bound=mode.right,
        emit_lse=emit_lse,
    )


def _unified_problem(case, arch):
    m = MODES[case.mode]
    if case.family == "four_warp":
        # The lean D256 bf16 body without a window, the D128 body with one.
        d, dtype = (128, "fp16") if m.window else (256, "bf16")
        return _problem(m, dtype, heads=8, kv_heads=1, head_size=d, emit_lse=False)
    problem = _problem(m, "fp16", heads=8, kv_heads=2, head_size=128, emit_lse=case.lse)
    if case.path == "2d" and au._gfx942_4warp_route(problem, arch) is not None:
        # D128 + window is the 4-warp cohort; D64 keeps the generic body.
        problem = dataclasses.replace(problem, head_size=64)
    return problem


def _dense_api(arch):
    if arch == "gfx942":
        from kernels.gfx942.attention_dense import (
            Gfx942AttentionDenseSpec as spec_cls,
            run_attention_dense_torch as run,
            supports_attention_dense as supports,
        )
    else:
        from kernels.gfx950.attention_dense import (
            Gfx950AttentionDenseSpec as spec_cls,
            run_attention_dense_torch as run,
            supports_attention_dense as supports,
        )
    return spec_cls, run, supports


def _dense_spec(case, arch):
    """(spec, None) or (None, the spec's refusal)."""
    m = MODES[case.mode]
    sq, skv = case.shape
    spec_cls, _, supports = _dense_api(arch)
    try:
        spec = spec_cls(
            batch=_DENSE_BATCH,
            seqlen_q=sq,
            seqlen_kv=skv,
            num_query_heads=_DENSE_HQ,
            num_kv_heads=_DENSE_HKV,
            head_size=_DENSE_D,
            causal=m.right >= 0,
            right_bound=max(m.right, 0),
            causal_bottom_right=not m.top_left,
            dtype="bf16",
            sliding_window=m.window,
            emit_lse=case.lse,
        )
    except ValueError as e:
        return None, str(e)
    ok, why = supports(spec, arch=arch)
    return (spec, None) if ok else (None, why)


def refusal(case: Case, arch: str) -> Optional[str]:
    """None when the family serves ``case`` on ``arch``, else its refusal."""
    if case.family == "tiled":
        supports = (
            au.supports_native_unified_attention_tiled
            if case.path == "2d"
            else au.supports_native_unified_attention_3d_tiled
        )
        ok, why = supports(_unified_problem(case, arch), arch)
        return None if ok else why
    if case.family == "four_warp":
        if au._gfx942_4warp_route(_unified_problem(case, arch), arch) is None:
            return "outside the 4-warp cohort"
        return None
    if case.family == "dense":
        return _dense_spec(case, arch)[1]
    return None


def _served(family):
    cases = [c for c in ALL_CASES if c.family == family]
    if family == "four_warp" and _CASE_ARCH != "gfx942":
        return [pytest.param(cases[0], id="gfx942-only")]
    return [pytest.param(c, id=c.id) for c in cases if refusal(c, _CASE_ARCH) is None]


# Every case left out of the GPU matrix, per arch, with a fragment of the
# family's refusal. The 4-warp bodies are gfx942-only, so only gfx942 lists them.
EXPECTED_REFUSALS = {
    "gfx942": {
        "four_warp-none": "4-warp cohort",
        "four_warp-left_only": "4-warp cohort",
        "four_warp-right_only": "4-warp cohort",
        "four_warp-two_sided": "4-warp cohort",
        "dense-bottom_right-512x256": "seqlen_q <= seqlen_kv",
        "dense-bottom_right-512x256-lse": "seqlen_q <= seqlen_kv",
    },
    "gfx950": {
        "dense-bottom_right-512x256": "seqlen_q <= seqlen_kv",
        "dense-bottom_right-512x256-lse": "seqlen_q <= seqlen_kv",
    },
}


@pytest.mark.parametrize("arch", _ARCHES)
def test_left_out_cases_are_refused(arch):
    """The GPU matrix leaves out exactly these cases, each for its refusal."""
    got = {
        c.id: why
        for c in ALL_CASES
        if not (c.family == "four_warp" and arch != "gfx942")
        and (why := refusal(c, arch)) is not None
    }
    want = EXPECTED_REFUSALS[arch]
    assert sorted(got) == sorted(want), (
        f"{arch}: served set changed; newly refused {sorted(set(got) - set(want))}, "
        f"newly served {sorted(set(want) - set(got))}"
    )
    for cid, fragment in want.items():
        assert fragment in got[cid], f"{arch} {cid}: {got[cid]!r}"


# ---------------------------------------------------------------------------
# Unified paged attention: tiled 2D, split-KV 3D and the gfx942 4-warp bodies
# ---------------------------------------------------------------------------


def _run_unified(rt, problem, mode, backend):
    rng = np.random.default_rng(0)
    hq, hkv, D, dtype = (
        problem.num_query_heads,
        problem.num_kv_heads,
        problem.head_size,
        problem.dtype,
    )
    q_lens = [q for q, _ in _SEQS]
    kv_lens = [k for _, k in _SEQS]
    needed = [math.ceil(n / _BS) for n in kv_lens]
    num_blocks = sum(needed)
    order = iter(rng.permutation(num_blocks))
    table = np.zeros((len(_SEQS), max(needed)), dtype=np.int32)
    for s, n in enumerate(needed):
        table[s, :n] = [next(order) for _ in range(n)]

    q_bits, q = _rounded(rng.standard_normal((sum(q_lens), hq, D)), dtype)
    k_bits, k = _rounded(rng.standard_normal((num_blocks, _BS, hkv, D)), dtype)
    v_bits, v = _rounded(rng.standard_normal((num_blocks, _BS, hkv, D)), dtype)
    cu = np.array([0, *itertools.accumulate(q_lens)], dtype=np.int32)

    out = DeviceArray(rt, _encode(np.full(q.shape, np.nan), dtype))
    lse = (
        DeviceArray(rt, np.full((q.shape[0], hq, 1), np.nan, dtype=np.float32))
        if problem.emit_lse
        else None
    )
    au.run_unified_attention_torch(
        problem=problem,
        q=DeviceArray(rt, q_bits),
        k=DeviceArray(rt, k_bits),
        v=DeviceArray(rt, v_bits),
        out=out,
        cu_seqlens_q=DeviceArray(rt, cu),
        seqused_k=DeviceArray(rt, np.array(kv_lens, dtype=np.int32)),
        softmax_scale=1.0 / math.sqrt(D),
        block_table=DeviceArray(rt, table),
        softcap=0.0,
        backend=backend,
        lse=lse,
    )
    got = _decode(out.read(), dtype)
    got_lse = lse.read()[..., 0] if lse is not None else None

    wants, lses, keyless = [], [], []
    for s, (ql, kl) in enumerate(_SEQS):
        keys = k[table[s, : needed[s]]].reshape(-1, hkv, D)[:kl]
        vals = v[table[s, : needed[s]]].reshape(-1, hkv, D)[:kl]
        mask = _keep_mask(ql, kl, mode)
        o, l = _attend(q[cu[s] : cu[s + 1]], keys, vals, mask)
        wants.append(o)
        lses.append(l)
        keyless.append(~mask.any(axis=1))
    _check(
        got,
        np.concatenate(wants),
        np.concatenate(keyless),
        dtype,
        f"{backend}/{_ARCH}",
        got_lse,
        np.concatenate(lses),
    )


@_ON_DEVICE
@pytest.mark.gpu
@pytest.mark.parametrize("case", _served("tiled"))
def test_tiled_matches_keep(rt, case):
    problem = _unified_problem(case, _ARCH)
    if case.path == "2d":
        assert au._gfx942_4warp_route(problem, _ARCH) is None
    _run_unified(rt, problem, MODES[case.mode], "tiled" if case.path == "2d" else "3d")


@arch_specific(("gfx942",), reason="the 4-warp GQA bodies exist on gfx942 only")
@pytest.mark.skipif(_ARCH != "gfx942", reason=f"needs a gfx942 GPU, found {_ARCH}")
@pytest.mark.gpu
@pytest.mark.parametrize("case", _served("four_warp"))
def test_four_warp_matches_keep(rt, case):
    problem = _unified_problem(case, _ARCH)
    assert au._gfx942_4warp_route(problem, _ARCH) is not None
    _run_unified(rt, problem, MODES[case.mode], "tiled")


# ---------------------------------------------------------------------------
# Dense attention
# ---------------------------------------------------------------------------


@_ON_DEVICE
@pytest.mark.gpu
@pytest.mark.parametrize("case", _served("dense"))
def test_dense_matches_keep(rt, case):
    spec, why = _dense_spec(case, _ARCH)
    assert spec is not None, why
    _, run, _ = _dense_api(_ARCH)
    m = MODES[case.mode]
    sq, skv = case.shape
    dtype, D, b = "bf16", _DENSE_D, _DENSE_BATCH
    rng = np.random.default_rng(1)
    q_bits, q = _rounded(rng.standard_normal((b, sq, _DENSE_HQ, D)), dtype)
    k_bits, k = _rounded(rng.standard_normal((b, skv, _DENSE_HKV, D)), dtype)
    v_bits, v = _rounded(rng.standard_normal((b, skv, _DENSE_HKV, D)), dtype)
    out = DeviceArray(rt, _encode(np.full(q.shape, np.nan), dtype))
    lse = (
        DeviceArray(rt, np.full((b, _DENSE_HQ, sq, 1), np.nan, dtype=np.float32))
        if case.lse
        else None
    )
    run(
        spec=spec,
        q=DeviceArray(rt, q_bits),
        k=DeviceArray(rt, k_bits),
        v=DeviceArray(rt, v_bits),
        out=out,
        scale=1.0 / math.sqrt(D),
        arch=_ARCH,
        lse=lse,
    )
    got = _decode(out.read(), dtype)
    got_lse = lse.read()[..., 0] if case.lse else None
    mask = _keep_mask(sq, skv, m)
    keyless = ~mask.any(axis=1)
    for i in range(b):
        want, want_lse = _attend(q[i], k[i], v[i], mask)
        _check(
            got[i],
            want,
            keyless,
            dtype,
            f"{spec.kernel_name()} batch {i}",
            got_lse[i].T if case.lse else None,
            want_lse,
        )


# ---------------------------------------------------------------------------
# fmha_mfma
# ---------------------------------------------------------------------------


@_ON_DEVICE
@pytest.mark.gpu
@pytest.mark.parametrize("case", _served("fmha_mfma"))
def test_fmha_mfma_matches_keep(rt, case):
    from rocke.core.arch import ArchTarget
    from rocke.helpers.compile import compile_kernel

    from kernels.common._fmha_common import FmhaCommonSpec, FmhaShape
    from kernels.common.fmha_mfma import (
        FmhaMfmaSpec,
        build_fmha_fwd_mfma,
        fmha_fwd_mfma_grid,
    )

    m = MODES[case.mode]
    sq, skv = case.shape
    H, D = _FMHA_H, _FMHA_D
    spec = FmhaMfmaSpec(
        common=FmhaCommonSpec(
            FmhaShape(D, H, H),
            dtype="f16",
            mask_mode=_FMHA_MASK_MODE[case.mode],
            sliding_window=m.window,
        ),
        seqlen_q=sq,
        seqlen_k=skv,
    )
    art = compile_kernel(build_fmha_fwd_mfma(spec, arch=_ARCH), arch=_ARCH)
    rng = np.random.default_rng(7)
    q_bits, q = _rounded(rng.standard_normal((sq, H, D)), "fp16")
    k_bits, k = _rounded(rng.standard_normal((skv, H, D)), "fp16")
    v_bits, v = _rounded(rng.standard_normal((skv, H, D)), "fp16")
    bufs = [DeviceArray(rt, x) for x in (q_bits, k_bits, v_bits)]
    out = DeviceArray(rt, _encode(np.full(q.shape, np.nan), "fp16"))
    mod = rt.load_module(art.hsaco)
    try:
        fn = mod.get_function(art.kernel_name)
        scale_log2 = float(1.0 / math.sqrt(D) * math.log2(math.e))
        args = struct.pack(
            "<QQQQf" + "i" * 10,
            *(x.data_ptr() for x in (*bufs, out)),
            scale_log2,
            sq,
            skv,
            *([H * D, D] * 4),
        )
        block = (ArchTarget.from_gfx(_ARCH).wave_size, 1, 1)
        rt.launch(fn, fmha_fwd_mfma_grid(spec, batch=1), block, args)
        rt.sync()
        got = _decode(out.read(), "fp16")
    finally:
        mod.unload()
    mask = _keep_mask(sq, skv, m)
    want, _ = _attend(q, k, v, mask)
    _check(got, want, ~mask.any(axis=1), "fp16", spec.kernel_name())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
