# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU checks of the MLA decode route-streamk arithmetic (gfx942 and gfx950).

* The IR segment walk (:func:`emit_stream_segments`) records, for every workgroup, the
  segments it visits; they must equal the Python model :func:`stream_segments` (rows,
  token ranges, slots, direct flags), including empty rows, rows shorter than a tile
  and more workgroups than tiles.
* The streamk merge kernel merges model-built partials (the slots of
  :func:`ref_mla_decode_stream`) into the same ``out`` / ``lse`` as the whole-op
  reference, for the rows that have partials; direct rows stay untouched.
* The route-streamk main kernel of the arch plus the merge kernel, launched through the host
  runner, equals the fp32 whole-op reference at the gate bars and at the tight bars of the
  route-split lane (``test_mla_decode_runner_numeric``): uniform and ragged lengths (0, 1,
  BN-1, BN, BN+1, primes), more rows than CUs, more workgroups than tiles, ``P = 1``; and
  the partial slots the kernel writes equal the model's (:func:`ref_mla_decode_stream`).

Skips without a gfx942 / gfx950 device.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from rocke.tests.gpu import probe_device_arch

_ARCH = probe_device_arch()[0]
requires_gpu = pytest.mark.skipif(
    _ARCH not in ("gfx942", "gfx950"), reason="needs a gfx942 or gfx950 GPU"
)
pytestmark = pytest.mark.gpu


def _assert_bf16_rne_close(got, want):
    """``got`` is the bf16 output of the same fp32 sums as ``want``: never more than one bf16 ulp
    apart, and the share that is a whole ulp off (an fp32 sum that landed across a rounding
    boundary) is tiny. Round to nearest even stays within half an ulp except there; truncation would
    be off for about half of the elements."""
    err = np.abs(got - want)
    assert np.all(err <= 2.0**-7 * np.abs(want) + 2e-6), float(err.max())
    half_ulp = 2.0**-8 * np.abs(want) + 2e-6
    assert np.mean(err > half_ulp) < 1e-3, float(np.mean(err > half_ulp))


def _cases(bn, seed):
    from kernels.mla._mla_decode_common import stream_tiles

    rng = random.Random(seed)
    out = []
    for _ in range(6):
        B = rng.randint(1, 12)
        lens = [
            rng.choice(
                [0, 1, bn - 1, bn, bn + 1, rng.randint(2, 5 * bn), rng.randint(0, 900)]
            )
            for _ in range(B)
        ]
        total = sum(stream_tiles(lens, bn))
        for P in (1, 2, 5, max(1, total // 2), total, total + 7):
            out.append((lens, P))
    return out


def _big_cases(bn, seed):
    """Batches past one scan block (8 rows) and past one wave of rows (64), with a tail."""
    from kernels.mla._mla_decode_common import stream_tiles

    rng = random.Random(seed + 7)
    out = []
    for B in (8, 17, 64, 65, 130, 203):
        lens = [
            rng.choice([0, 1, bn - 1, bn, bn + 1, rng.randint(2, 6 * bn)])
            for _ in range(B)
        ]
        total = sum(stream_tiles(lens, bn))
        for P in (1, 3, max(1, total // 4), total, total + 9):
            out.append((lens, P))
    return out


@requires_gpu
@pytest.mark.parametrize("bn", [16, 32])
def test_emit_stream_segments_matches_model(bn):
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    from builders.mla.mla_decode_runner import DeviceBuffers
    from kernels.mla._mla_decode_common import MlaDecodeSpec, stream_segments
    from test_mla_decode_streamk import stream_probe_kernel

    spec = MlaDecodeSpec(arch=_ARCH, num_heads=64, route="streamk", block_n=bn)
    for lens, P in _cases(bn, bn) + _big_cases(bn, bn):
        B = len(lens)
        indptr = np.zeros(B + 1, dtype=np.int32)
        indptr[1:] = np.cumsum(lens)
        launcher = KernelLauncher.from_artifact(
            compile_kernel(
                stream_probe_kernel(spec, B), arch=_ARCH, capture_ir_text=False
            )
        )
        with DeviceBuffers() as dev:
            buf = {
                n: dev.empty(256)
                for n in ("q", "kv", "kv_indices", "out", "lse", "part_o")
            }
            d_probe = dev.empty(P * B * 8 * 4)
            launcher(
                {
                    **buf,
                    "kv_indptr": dev.upload(indptr),
                    "part_lse": d_probe,
                    "sm_scale": 1.0,
                    "kv_row_stride": 576,
                    "num_batches": B,
                    "num_splits": P,
                },
                config=LaunchConfig(grid=(1, P, 1), block=(spec.threads(), 1, 1)),
            )
            got = dev.download(d_probe, (P, B, 8), np.float32)
        want = stream_segments(lens, P, bn)
        for wg in range(P):
            visited = {s.batch: s for s in want[wg]}
            for b in range(B):
                row = got[wg, b]
                if b not in visited:
                    assert np.isnan(row).all(), (lens, P, wg, b, row)
                    continue
                s = visited[b]
                exp = (s.t0, s.t1, s.len_b, s.slot, float(s.direct), indptr[b], 1.0)
                assert tuple(row[:7]) == exp, (lens, P, wg, b, row, exp)


_BN = 32 if _ARCH == "gfx950" else 16


def _ragged_lens():
    return [0, 1, _BN - 1, _BN, _BN + 1, 97, 4 * _BN + 3, 0, 1024 + 13, 7919, 2]


# (lens, P); P None takes the plan's rule
_E2E_CASES = [
    ([512], None),
    ([512], 1),
    ([512] * 3, None),
    ([512] * 3, 2),
    (_ragged_lens(), None),
    (_ragged_lens(), 1),
    (_ragged_lens(), 3),
    (_ragged_lens(), 64),
    ([40, 7, 0], 64),  # more workgroups than tiles
    ([8192], None),
    ([8192, 3000, 17], 7),
]


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize("lens,P", _E2E_CASES, ids=lambda v: str(v)[:40])
def test_streamk_launch_matches_reference(H, lens, P):
    from test_mla_decode_runner_numeric import _run_and_check

    res = _run_and_check(lens, H, route="streamk", num_splits=P, seed=H + len(lens))
    assert res.plan.route == "streamk"
    assert (
        res.plan.main_grid[1] == res.plan.num_splits
    )  # the grid is (head groups, P, 1)


def _streamk_sweep_specs():
    """Every streamk spec the sweep space of the dispatch candidate lists (shipped spec plus tested knob variants)."""
    from dispatch.mla.decode import decode_sweep_specs

    return [
        pytest.param(arch, H, spec, id=f"{arch}-h{H}-{spec.kernel_name()}")
        for arch in ("gfx942", "gfx950")
        for H in (64, 128)
        for spec in decode_sweep_specs(arch, H, "streamk")
    ]


def _shipped_streamk_specs():
    """Every distinct streamk spec ``mla_decode_plan`` picks over uniform and ragged launches of the benchmark grid."""
    from dispatch.mla.decode import mla_decode_plan

    seen = {}
    for arch in ("gfx942", "gfx950"):
        for H in (64, 128):
            for B in (1, 8, 32, 100, 400, 2048):
                for L in (512, 2048, 8192, 32768):
                    for ratio in (None, 0.6, 0.25):
                        plan = mla_decode_plan(
                            arch,
                            H,
                            B,
                            L,
                            0,
                            mean_len=None if ratio is None else ratio * L,
                        )
                        if plan.route == "streamk":
                            seen.setdefault((arch, H, plan.spec), None)
    return [
        pytest.param(arch, H, spec, id=f"{arch}-h{H}-{spec.kernel_name()}")
        for arch, H, spec in seen
    ]


_STREAMK_LAUNCHES = [
    (None, 11),
    (6, 12),
]


@requires_gpu
@pytest.mark.parametrize(
    "arch,H,spec", _streamk_sweep_specs() + _shipped_streamk_specs()
)
def test_streamk_spec_variants_match_reference(arch, H, spec):
    """Every streamk spec the sweep space lists and every one the plan ships (kv_nt, bf16 partials, the
    AGPR layout, ring depth 2 and 3, each lazy threshold), on ragged launches: the persistent loop
    reuses the LDS ring across segments, so each ring depth and layout runs here, not only the default.
    """
    if arch != _ARCH:
        pytest.skip(f"needs {arch}")
    from test_mla_decode_runner_numeric import _run_and_check

    for P, seed in _STREAMK_LAUNCHES:
        res = _run_and_check(
            _ragged_lens() + [3 * _BN] * 3,
            H,
            route="streamk",
            spec=spec,
            num_splits=P,
            seed=seed + H,
        )
        assert res.plan.spec == spec and res.plan.route == "streamk"


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize("P", [None, 64])
def test_streamk_more_rows_than_compute_units(H, P):
    from test_mla_decode_runner_numeric import _run_and_check

    lens = [(7 * i) % 97 + 1 for i in range(400)]
    _run_and_check(lens, H, route="streamk", num_splits=P, seed=3)


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize("partial_dtype", [None, "f32"])
def test_streamk_partials_equal_the_model(H, partial_dtype):
    """Every partial slot (normalised O and lse) the kernel writes is the model's, slot for slot;
    a slot the model leaves unwritten is NaN on the device (never read, never half written).
    ``None`` takes the plan's storage (bf16 partials), ``"f32"`` pins the f32 spec.
    """
    import dataclasses

    from builders.mla.mla_decode_runner import run_mla_decode
    from dispatch.mla.decode import default_decode_spec
    from builders.mla.ref_mla_decode import make_decode_problem, ref_mla_decode_stream

    lens = _ragged_lens() + [3 * _BN] * 5
    P = 9
    p = make_decode_problem(lens, H, seed=H)
    spec = None
    if partial_dtype is not None:
        spec = dataclasses.replace(
            default_decode_spec(_ARCH, H, "streamk"), partial_dtype=partial_dtype
        )
    res = run_mla_decode(
        _ARCH,
        p["q"],
        p["kv"],
        p["kv_indptr"],
        p["kv_indices"],
        p["sm_scale"],
        route="streamk",
        spec=spec,
        num_splits=P,
        keep_partials=True,
    )
    assert res.plan.spec.partial_dtype == (partial_dtype or "bf16")
    want_o, want_lse, _o, _l = ref_mla_decode_stream(
        p["q"],
        p["kv"],
        p["kv_indptr"],
        p["kv_indices"],
        p["sm_scale"],
        P,
        _BN,
        partial_dtype=res.plan.spec.partial_dtype,
    )
    live = np.isfinite(want_lse).all(axis=1)
    assert live.any()
    assert res.part_o is not None and res.part_lse is not None
    for s in range(2 * P):
        if not live[s]:
            assert np.isnan(res.part_lse[s]).all() or np.isneginf(res.part_lse[s]).all()
            continue
        peak = max(float(np.abs(want_o[s]).max()), 1e-6)
        # f32 partials: summation order and the bf16 rounding of P in the PV product; bf16 partials:
        # one more bf16 step of the peak element. (That the rounding to bf16 is round to nearest even,
        # not truncation, is checked against the kernel's own fp32 partials below: the kernel's O
        # differs from the model's by more than a bf16 ulp in places.)
        tol = 5e-3 if res.plan.spec.partial_dtype == "f32" else 2.0**-7
        assert float(np.abs(res.part_o[s] - want_o[s]).max()) / peak <= tol, s
        assert float(np.abs(res.part_lse[s] - want_lse[s]).max()) <= 1e-4, s


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
def test_streamk_bf16_partials_are_the_rounded_f32_partials(H):
    """The same launch with f32 and with bf16 partials: only the store differs, so every bf16 partial
    is the round-to-nearest-even of the f32 one (truncation would differ for about half of them).
    """
    import dataclasses

    from builders.mla.mla_decode_runner import run_mla_decode
    from builders.mla.ref_mla_decode import bf16_round, make_decode_problem
    from dispatch.mla.decode import default_decode_spec

    lens = _ragged_lens() + [3 * _BN] * 5
    p = make_decode_problem(lens, H, seed=H)
    base = default_decode_spec(_ARCH, H, "streamk")
    parts = {}
    for dtype in ("f32", "bf16"):
        res = run_mla_decode(
            _ARCH,
            p["q"],
            p["kv"],
            p["kv_indptr"],
            p["kv_indices"],
            p["sm_scale"],
            route="streamk",
            spec=dataclasses.replace(base, partial_dtype=dtype),
            num_splits=9,
            keep_partials=True,
        )
        parts[dtype] = res.part_o
    live = np.isfinite(parts["f32"]).all(axis=(1, 2))
    assert live.any()
    want, got = bf16_round(parts["f32"][live]), parts["bf16"][live]
    assert np.mean(got != want) < 1e-4, float(np.mean(got != want))
    # and the check has teeth: truncating instead of rounding would differ for a large share
    trunc = (parts["f32"][live].view(np.uint32) & 0xFFFF0000).view(np.float32)
    assert np.mean(trunc != want) > 0.1


@requires_gpu
@pytest.mark.parametrize("H,P", [(64, None), (128, None), (64, 9), (128, 5)])
def test_streamk_repeated_launches_are_bitwise_identical(H, P):
    """Race / stale-state guard of the persistent loop: the same launch five times into freshly
    poisoned buffers must return identical bits (a workgroup reuses its LDS ring and id ring
    across segments; an un-synchronised segment boundary shows up as a difference)."""
    from builders.mla.mla_decode_runner import run_mla_decode
    from builders.mla.ref_mla_decode import make_decode_problem

    p = make_decode_problem([2049, 33, 700, 1, 513, 0, 5000], H, seed=H)
    outs = [
        run_mla_decode(
            _ARCH,
            p["q"],
            p["kv"],
            p["kv_indptr"],
            p["kv_indices"],
            p["sm_scale"],
            route="streamk",
            num_splits=P,
        )
        for _ in range(5)
    ]
    for r in outs[1:]:
        assert np.array_equal(r.out.view(np.uint32), outs[0].out.view(np.uint32))
        assert np.array_equal(r.lse.view(np.uint32), outs[0].lse.view(np.uint32))


@requires_gpu
def test_streamk_check_catches_a_planted_scale_bug():
    """Negative control: a launch with the wrong reference scale must FAIL the same checks."""
    from test_mla_decode_runner_numeric import _run_and_check

    with pytest.raises(AssertionError):
        _run_and_check(
            [700, 300, 90], 64, route="streamk", num_splits=3, seed=5, ref_scale=1.5
        )
    _run_and_check([700, 300, 90], 64, route="streamk", num_splits=3, seed=5)


@requires_gpu
@pytest.mark.parametrize("H", [64, 128])
@pytest.mark.parametrize("hw", [1, 4])
@pytest.mark.parametrize("bn", [16, 32])
@pytest.mark.parametrize("partial_dtype", ["f32", "bf16"])
def test_stream_merge_matches_reference(H, hw, bn, partial_dtype):
    from builders.mla.mla_decode_runner import run_mla_decode_merge
    from builders.mla.ref_mla_decode import (
        make_decode_problem,
        ref_mla_decode_merge_stream,
        ref_mla_decode_stream,
    )
    from kernels.mla._mla_decode_common import stream_merge_slots

    checked = 0
    for k, (lens, P) in enumerate(_cases(bn, 100 + bn)[:12]):
        p = make_decode_problem(lens, H, seed=k)
        part_o, part_lse, _dir_o, _dir_lse = ref_mla_decode_stream(
            p["q"],
            p["kv"],
            p["kv_indptr"],
            p["kv_indices"],
            p["sm_scale"],
            P,
            bn,
            partial_dtype=partial_dtype,
        )
        out, lse = run_mla_decode_merge(
            _ARCH,
            part_o,
            part_lse,
            len(lens),
            P,
            kv_indptr=p["kv_indptr"],
            route="streamk",
            slot_waves=hw,
            block_n=bn,
            partial_dtype=partial_dtype,
        )
        # the exact reference of THESE partials (the merge widens to fp32 and sums): what is left
        # is the bf16 output rounding and fp32 summation order
        want_o, want_lse = ref_mla_decode_merge_stream(part_o, part_lse, lens, P, bn)
        needs = stream_merge_slots(lens, P, bn)
        for b in range(len(lens)):
            if b in needs:
                _assert_bf16_rne_close(out[b], want_o[b])
                np.testing.assert_allclose(
                    lse[b], want_lse[b], rtol=4e-7, atol=1e-5, err_msg=str((lens, P, b))
                )
                checked += 1
            else:
                # written directly by the main kernel: the merge must not touch it
                assert np.isnan(out[b]).all() and np.isnan(lse[b]).all(), (lens, P, b)
    assert checked, "no case split a row"
