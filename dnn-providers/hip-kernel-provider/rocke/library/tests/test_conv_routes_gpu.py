# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""dispatch.conv_routes on a gfx942 device: the route kernels bound by
benchmarks.common.conv_route_exec.RouteBinding (no AOT cache needed)."""

import dataclasses

import numpy as np
import pytest
from rocke.runtime.host_buffers import as_u8_buffer
from rocke.tests.gpu import probe_device_arch

from benchmarks.common.conv_route_check import _check, _operands, _poison, _ref
from dispatch import conv_routes as cr


def _gfx942():
    arch, _ = probe_device_arch()
    return bool(arch) and arch.startswith("gfx942")


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gfx942(), reason="needs a gfx942 device"),
]

ZSPEC = {
    "stage": "lds16",
    "op_dtype": "f16",
    "fill_il": True,
    "waves": 8,
    "nsplit": False,
    "z_tile": 4,
    "n_tile": 32,
    "nfast": True,
    "pkrtz": True,
    "epi_vec": True,
    "yf16": True,
    "xcd": 6,
    "bps": 1,
    "bps_halo": 1,
}
BSPEC = dict(ZSPEC, nsplit=True, z_tile=2, n_tile=64)


def _cmd(F, C, K, D, H, W, pd):
    return (
        f"MIOpenDriver convbfp16 -n 1 -c {C} --in_d {D} -H {H} -W {W} -k {K} --fil_d 3 -y 3 -x 3 "
        f"--pad_d {pd} -p 1 -q 1 --conv_stride_d 1 -u 1 -v 1 --dilation_d 1 -l 1 -j 1 --spatial_dim 3 "
        f"--in_layout NDHWC --fil_layout NDHWC --out_layout NDHWC -m conv -g 1 -F {F} -t 1 -V 0"
    )


ROUTES = cr.routes_from_mapping(
    {
        "cases": {
            "fwd_pad1": {
                "cmd": _cmd(1, 128, 128, 32, 16, 16, 1),
                "route": "winograd",
                "winograd": {"spec": ZSPEC, "wtv": 4},
            },
            "fwd_pad1_ks": {
                "cmd": _cmd(1, 256, 128, 32, 16, 16, 1),
                "route": "winograd",
                "winograd": {"spec": dict(ZSPEC, ksplit=4), "wtv": 4},
            },
            "dgrad_pad011": {
                "cmd": _cmd(2, 128, 128, 34, 16, 16, 0),
                "route": "winograd",
                "winograd": {"spec": dict(BSPEC, bps_halo_z=2), "wtv": 3},
            },
        }
    },
    source="gpu-test",
)


def _bind(plan, A, Bt, D):
    from benchmarks.common.conv_route_exec import RouteBinding
    from rocke.runtime.hip_module import Runtime

    return RouteBinding(
        plan,
        None,
        Runtime(),
        "gfx942",
        ptrs=(A.data_ptr(), Bt.data_ptr(), D.data_ptr()),
        sizes=(A.nbytes, Bt.nbytes, D.nbytes),
        B=object(),
    )


def _req(case):
    return cr.request_for_route(ROUTES.by_case()[case], "gfx942")


@pytest.mark.parametrize("case", ["fwd_pad1", "fwd_pad1_ks", "dgrad_pad011"])
def test_winograd_route_matches_dropin_and_reference(case):
    from kernels.conv.conv_winograd3d_dropin import Winograd3dDropin

    plan = cr.dispatch_conv_route(_req(case), ROUTES)
    p = plan.problem
    A, Bt, D, a_f32, b_f32 = _operands(plan.direction, p, 0)
    rb = _bind(plan, A, Bt, D)
    _poison(rb.rt, D)
    rb.run()
    rb.rt.sync()
    got = D.read()
    ref_out = Winograd3dDropin(p, plan.direction, plan.winograd)(A, Bt)
    assert np.array_equal(got.reshape(-1), ref_out.read().reshape(-1))
    r = _check(got, _ref(plan.direction, p, a_f32, b_f32))
    assert r["nan"] == 0
    assert r["rel_err"] < 5e-2
    assert r["mean_rel"] < 4e-3


def test_pad_copy_step():
    # the pinned halo-form step needs an AOT cache; bind the pad copy alone
    base = cr.dispatch_conv_route(_req("fwd_pad1"), ROUTES)
    p = base.problem
    pc = cr.PadCopySpec(D=p.Di, H=p.Hi, W=p.Wi, C=p.C, halo=(0, 1, 1))
    step = cr.RouteStep(
        "pad_copy",
        "kernel",
        (("X", "x"), ("Xp", "Xp")),
        build=pc.build,
        signature=pc.signature(),
        grid=pc.grid(),
        block=pc.block,
    )
    plan = dataclasses.replace(
        base,
        steps=(step,),
        workspaces=(cr.RouteWorkspace("Xp", pc.out_bytes, zero_once=True),),
    )
    from rocke.numeric.bf16 import f32_to_bf16
    from rocke.runtime.device_array import DeviceArray

    X_bits = f32_to_bf16(
        np.random.default_rng(0).standard_normal((p.Di, p.Hi, p.Wi, p.C), np.float32)
    )
    X = DeviceArray(X_bits, "bf16")
    W = DeviceArray.zeros((p.K, 3, 3, 3, p.C), "bf16")
    Y = DeviceArray.zeros((p.Do, p.Ho, p.Wo, p.K), "bf16")
    rb = _bind(plan, X, W, Y)
    for _ in range(2):  # the halo stays zero call after call
        rb.run()
    rb.rt.sync()
    Xp = np.empty((p.Di, p.Hi + 2, p.Wi + 2, p.C), dtype=np.uint16)
    rb.rt.memcpy_d2h(as_u8_buffer(Xp), rb.workspaces["Xp"], Xp.nbytes)
    assert np.array_equal(Xp, np.pad(X_bits, ((0, 0), (1, 1), (1, 1), (0, 0))))
