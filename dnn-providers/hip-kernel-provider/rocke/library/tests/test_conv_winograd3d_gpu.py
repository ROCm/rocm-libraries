# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The 3-D Winograd family (kernels/conv/conv_winograd3d.py) on a gfx942 device.

* every distinct Winograd spec of the shipped route tables (``xpf``, the per-axis
  prescale halo, split-K), on a reduced problem of its own padding form, at input scales
  inside and outside the f16 window of the transformed operands (the unscaled and the
  scaled copies of the main loop), against a float64 numpy reference and bitwise across
  repeated calls (determinism);
* the halo-form BWD-data drop-in (``lin`` tiling, relayout halo 2);
* the pad copy at the halos the ``padcopy_halo`` routes use;
* the route executor on two same-volume halo shapes in one process (kernel names);
* the drop-in wrapper's tensor checks.
"""

import json
import re

import numpy as np
import pytest
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import probe_device_arch

from benchmarks.common.conv_route_check import _check as _accuracy
from benchmarks.common.conv_route_check import _ref
from dispatch import conv_routes as cr
from kernels.conv import conv_winograd3d as cw
from kernels.conv import conv_winograd3d_select as sel


def _gfx942():
    arch, _ = probe_device_arch()
    return bool(arch) and arch.startswith("gfx942")


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gfx942(), reason="needs a gfx942 device"),
]

MAX_REL, MEAN_REL = 5e-2, 4e-3  # scale-free max / mean relative error (bf16 output)


def _cmd(F, C, K, D, H, W, pd):
    return (
        f"MIOpenDriver convbfp16 -n 1 -c {C} --in_d {D} -H {H} -W {W} -k {K} --fil_d 3 "
        f"-y 3 -x 3 --pad_d {pd} -p 1 -q 1 --conv_stride_d 1 -u 1 -v 1 --dilation_d 1 "
        "-l 1 -j 1 --spatial_dim 3 --in_layout NDHWC --fil_layout NDHWC --out_layout "
        f"NDHWC -m conv -g 1 -F {F} -t 1 -V 0"
    )


def _shipped_specs():
    """Distinct (direction, pad_d, spec, wtv) of the shipped winograd routes."""
    out = {}
    for path in cr.shipped_conv_route_tables().values():
        data = json.loads(path.read_text())
        for mode in data["modes"].values():
            for case, row in mode["cases"].items():
                if row.get("route") != "winograd":
                    continue
                F = int(re.search(r" -F (\d)", row["cmd"]).group(1))
                pd = int(re.search(r"--pad_d (\d)", row["cmd"]).group(1))
                w = row["winograd"]
                key = (F, pd, json.dumps(w["spec"], sort_keys=True), int(w["wtv"]))
                out.setdefault(key, case)
    return sorted(out.items())


SHIPPED = _shipped_specs()


def _routed(F, pd, spec, wtv, D=32, H=16, W=16, K=128):
    """Route plan of a reduced problem in the spec's padding form (pad (1,1,1): D; pad
    (0,1,1): D + 2), C=256 for split-K (even chunk count per split), else 128."""
    C = 256 if spec.get("ksplit", 1) > 1 else 128
    row = {
        "cmd": _cmd(F, C, K, D + (2 if pd == 0 else 0), H, W, pd),
        "route": "winograd",
        "winograd": {"spec": spec, "wtv": wtv},
    }
    routes = cr.routes_from_mapping({"cases": {"t": row}}, source="gpu-test")
    req = cr.request_for_route(routes.by_case()["t"], "gfx942")
    return cr.dispatch_conv_route(req, routes)


def _data(p, direction, scale, seed=0):
    """``(a, w, a_f32, w_f32)``: the bf16 device operands (X or dY, and the forward
    filter) and the float32 values they hold, for the reference."""
    g = np.random.default_rng(seed)
    xs = (p.N, p.Di, p.Hi, p.Wi, p.C)
    ys = (p.N, p.Do, p.Ho, p.Wo, p.K)
    a = f32_to_bf16(
        g.standard_normal(xs if direction == "fwd" else ys, dtype=np.float32)
        * np.float32(scale)
    )
    w = f32_to_bf16(
        g.standard_normal((p.K, 3, 3, 3, p.C), dtype=np.float32)
        * np.float32((2 / (27 * p.C)) ** 0.5)
    )
    return (
        DeviceArray(a, "bf16"),
        DeviceArray(w, "bf16"),
        bf16_to_f32(a),
        bf16_to_f32(w),
    )


def _poisoned(shape):
    """A bf16 device array of all-ones bytes (NaN): every element must be written."""
    return DeviceArray(np.full(shape, 0xFFFF, dtype=np.uint16), "bf16")


def _check(bits, p, direction, a_f32, w_f32):
    """``bits`` (an output's bf16 bits) against the float64 reference, by the
    scale-free max and mean relative errors."""
    ref = _ref(direction, p, a_f32, w_f32).reshape(bits.shape)
    r = _accuracy(bits, ref)
    assert r["nan"] == 0
    assert r["max_rel_scale_free"] < MAX_REL and r["mean_rel"] < MEAN_REL, r


def _run_twice(call, a, w):
    """Two calls into NaN-poisoned outputs: equal bit for bit (deterministic).
    Returns the first output's bits."""
    outs = []
    for _ in range(2):
        y = _poisoned(call.out)
        call(a, w, y)
        outs.append(y.read())
    assert np.array_equal(outs[0], outs[1])
    return outs[0]


@pytest.mark.parametrize(
    "key", [k for k, _ in SHIPPED], ids=[case for _, case in SHIPPED]
)
def test_shipped_winograd_specs(key):
    """The shipped specs at input scales 1, 2^-30 (below the f16 window: scaled loop) and
    2^13 (above it): accurate and deterministic."""
    from kernels.conv.conv_winograd3d_dropin import Winograd3dDropin

    F, pd, spec_json, wtv = key
    spec = json.loads(spec_json)
    assert spec.get("xpf") == 1  # the unrolled-prefetch main loop
    plan = _routed(F, pd, spec, wtv)
    p, direction = plan.problem, plan.direction
    call = Winograd3dDropin(p, direction, plan.winograd)
    for scale in (1.0, 2.0**-30, 2.0**13):
        a, w, a_f32, w_f32 = _data(p, direction, scale)
        _check(_run_twice(call, a, w), p, direction, a_f32, w_f32)


def test_halo_form_dgrad_lin():
    """Halo-form BWD-data (pad 0): dY relayouted with a zero halo of 2, the lin tiling
    (TX = 2^n + 1), prescale halo 2."""
    from kernels.common._conv_implicit_gemm_common import ConvProblem
    from kernels.conv.conv_winograd3d_dropin import Winograd3dDropin

    p = ConvProblem(
        N=1, Hi=18, Wi=18, C=128, K=128, Y=3, X=3, Di=34, Z=3, sD=1, pD=0, dD=1
    )
    spec = dict(sel.SPEC_B, lin=True, xcd=6, bps=1, bps_halo=2)
    plan = sel.Winograd3dPlan("yx", tuple(sorted(spec.items())), 3, "dropin", "dgrad")
    call = Winograd3dDropin(p, "dgrad", plan)
    assert call.spec.lin and call.src == (p.Do, p.Ho, p.Wo, p.K)
    for scale in (1.0, 2.0**-30):
        a, w, a_f32, w_f32 = _data(p, "dgrad", scale)
        _check(_run_twice(call, a, w), p, "dgrad", a_f32, w_f32)


@pytest.mark.parametrize("halo", [(1, 1, 1), (0, 1, 1)])
@pytest.mark.parametrize("C", [8, 512])
def test_pad_copy(halo, C):
    from rocke.helpers import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    D, H, W = 6, 8, 10
    k = cw.build_pad_copy(cw.PadCopyKernelSpec(D, H, W, C, halo=halo))
    run = KernelLauncher(
        hsaco=compile_kernel(k, arch="gfx942").hsaco,
        kernel_name=k.name,
        signature=SignatureBuilder().ptr("X", "bf16").ptr("Xp", "bf16").build(),
    )
    X_bits = f32_to_bf16(
        np.random.default_rng(0).standard_normal((D, H, W, C), dtype=np.float32)
    )
    X = DeviceArray(X_bits, "bf16")
    hz, hy, hx = halo
    Xp = DeviceArray.zeros((D + 2 * hz, H + 2 * hy, W + 2 * hx, C), "bf16")
    cfg = LaunchConfig(grid=cw.pad_copy_grid(D, H, W, C), block=(256, 1, 1))
    for _ in range(2):  # the halo stays zero call after call
        run({"X": X, "Xp": Xp}, config=cfg)
    ref = np.pad(X_bits, ((hz, hz), (hy, hy), (hx, hx), (0, 0)))
    assert np.array_equal(Xp.read(), ref)


def test_same_volume_routes_in_one_process():
    """(64,64,64) and (256,32,32) pad (1,1,1) routes have one volume: the route executor
    (kernels memoised by name) must still run each shape's own halo relayout."""
    from benchmarks.common.conv_route_exec import RouteBinding
    from rocke.runtime.hip_module import Runtime

    fwd = [json.loads(k[2]) for k, _ in SHIPPED if k[0] == 1 and k[1] == 1]
    spec = next(s for s in fwd if s.get("ksplit", 1) == 1)
    for D, H, W in ((64, 64, 64), (256, 32, 32)):
        plan = _routed(1, 1, spec, 4, D=D, H=H, W=W, K=128)
        p = plan.problem
        a, w, a_f32, w_f32 = _data(p, "fwd", 1.0)
        y = _poisoned((p.Do, p.Ho, p.Wo, p.K))
        rt = Runtime()
        rb = RouteBinding(
            plan,
            None,
            rt,
            "gfx942",
            ptrs=(a.data_ptr(), w.data_ptr(), y.data_ptr()),
            sizes=(a.nbytes, w.nbytes, y.nbytes),
            B=object(),
        )
        rb.run()
        rt.sync()
        _check(y.read(), p, "fwd", a_f32, w_f32)


def test_dropin_refuses_mismatched_tensors():
    """The kernels address the problem's extents, not the tensors': a y or w of another
    shape, dtype or layout is refused instead of written or read out of bounds."""
    from kernels.conv.conv_winograd3d_dropin import Winograd3dDropin

    F, pd, spec_json, wtv = next(k for k, _ in SHIPPED if k[0] == 1)
    plan = _routed(F, pd, json.loads(spec_json), wtv)
    p = plan.problem
    call = Winograd3dDropin(p, "fwd", plan.winograd)
    a, w, a_f32, w_f32 = _data(p, "fwd", 1.0)
    half = DeviceArray.zeros((p.Do, p.Ho, p.Wo, p.K // 2), "bf16")
    f32 = DeviceArray.zeros((p.Do, p.Ho, p.Wo, p.K), "fp32")
    # every other element of a twice-as-wide last axis: right shape, strided
    strided = DeviceArray.zeros((p.Do, p.Ho, p.Wo, 2 * p.K), "bf16").view(
        (p.Do, p.Ho, p.Wo, p.K),
        (p.Ho * p.Wo * 2 * p.K, p.Wo * 2 * p.K, 2 * p.K, 2),
    )
    for y in (half, f32, strided):
        with pytest.raises(ValueError, match="y:"):
            call(a, w, y)
    short_w = DeviceArray.zeros((p.K // 2, 3, 3, 3, p.C), "bf16")
    with pytest.raises(ValueError, match="w:"):
        call(a, short_w, None)
    f32_w = DeviceArray.zeros((p.K, 3, 3, 3, p.C), "fp32")
    with pytest.raises(ValueError, match="w:"):
        call(a, f32_w, None)
    _check(call(a, w).read(), p, "fwd", a_f32, w_f32)
