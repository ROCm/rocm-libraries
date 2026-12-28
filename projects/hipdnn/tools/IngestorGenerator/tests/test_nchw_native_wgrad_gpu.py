# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GPU check of the native-NCHW wgrad plans the engines run (gfx950, gfx942).

``tools/nchw_native_harness.py`` proves the engine's C++ plans
(``ConvNchwNativeWgradGeometry.hpp``) equal to its records step for step. For the
multi-launch packs (two-stage cast, fold, pw / pwf subsample, stem phase split and
gather) those records restate the plan (workspace offsets, the subsample's dW
zeroing, the cast destination, the step order); rocKE's ``plan_for`` only knows the
fold. So this test runs the records themselves: one entry of every shipped pack
(single, fold, ts, pwts, pwfts, stemts) on a problem it accepts, each launch built
by the catalog tool's builder of that launch (``make_conv_nchw_native_kdp.py``'s
``RECIPE_LAUNCHES``, the binaries the catalog packages), its pointers and i32
arguments exactly as the record states them, the workspace and dW poisoned with NaN
except where the plan zero-fills them, as the engine's ``launch()`` does. dW must
match a float64 reference. Where a host C++ compiler exists, the C++ half of the
harness must also give the same record for each case, so the plan checked here is
the engine's.

The device's arch picks the binaries: the labels below are gfx950's, and on a gfx942
device their gfx942 twins (the same knobs; the plans are arch-independent) run, built
for gfx942 as its catalog packages them. Skipped without a gfx950 or gfx942 GPU.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import conv_aot_common  # noqa: E402
import launch_surface  # noqa: E402
import make_conv_nchw_native_kdp as kdp_tool  # noqa: E402
import nchw_native_harness as harness  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_SRC = _REPO / "dnn-providers" / "hip-kernel-provider" / "src"
#: The archs whose wgrad engines ship native-NCHW packs.
_ARCHES = ("gfx950", "gfx942")

conv_aot_common.bind_rocke(_ROCKE)

from rocke.runtime.hip_module import get_device_arch  # noqa: E402

_DEVICE = get_device_arch(0)
_ARCH = _DEVICE if _DEVICE in _ARCHES else "gfx950"
_NO_GPU = f"needs a {' or '.join(_ARCHES)} GPU (found {_DEVICE or 'none'})"
#: The superbuild lanes run this suite strict (hipdnn_strict_skips) on GPU-less hosts.
pytestmark = [
    pytest.mark.skipif(_DEVICE not in _ARCHES, reason=_NO_GPU),
    pytest.mark.allow_skip(reason=f"a GPU check: {_NO_GPU}"),
]

#: One entry of every shipped pack: its harness label ("<instance_id>@split=<the
#: catalog's split>", from tests/fixtures/nchw_native/wgrad_labels.txt; two in
#: bf16, the --mirror twin) and a problem it serves, as the harness's problem tuple
#: (N, C, K, H, W, KH, KW, sH, sW, pH, pW, dH, dW, groups, dtype; pw / pwf / stem
#: entries take the 1x1 or R x R stride-2 graph their recipe serves).
_CASES = {
    "single": (
        (
            "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-tile_c=32-tile_h=8-"
            "tile_m=32-tile_w=16-waves_c=1-waves_m=1-waves_t=3-wave64-gfx950-llvm24@split=1"
        ),
        (2, 64, 64, 16, 16, 3, 3, 2, 2, 1, 1, 1, 1, 1, "fp16"),
    ),
    "fold": (
        (
            "wgrad-direct_nchw_dw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c1k1-planes=4-rows=2-"
            "target_blocks=2048-tile_h=16-tile_w=32-vec=4-wave64-gfx950-llvm24"
        ),
        (4, 32, 32, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 32, "fp16"),
    ),
    "ts": (
        (
            "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-pp=true-tile_c=64-"
            "tile_h=0-tile_m=64-tile_w=32-two_stage=true-waves_c=2-waves_m=2-wave64-"
            "gfx950-llvm24@split=8"
        ),
        (4, 64, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, "fp16"),
    ),
    # An odd C: the fp32 workspace takes it, masked per channel.
    "ts_odd_c": (
        (
            "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-pp=true-tile_c=64-"
            "tile_h=0-tile_m=64-tile_w=32-two_stage=true-waves_c=2-waves_m=2-wave64-"
            "gfx950-llvm24@split=8"
        ),
        (4, 67, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, "fp16"),
    ),
    "ts_grouped_tail": (
        (
            "wgrad-direct_nchw_wgrad-bf16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-c_tail=true-"
            "grouped=true-tile_c=16-tile_h=8-tile_m=16-tile_w=16-two_stage=true-w_tail=true-"
            "waves_c=1-waves_m=1-waves_t=3-wave64-gfx950-llvm24@split=4"
        ),
        (1, 32, 32, 7, 100, 3, 3, 1, 1, 1, 1, 1, 1, 4, "bf16"),
    ),
    "pwts": (
        (
            "pw:wgrad-direct_nchw_wgrad-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-tile_c=32-tile_h=8-"
            "tile_m=64-tile_w=16-two_stage=true-waves_c=1-wave64-gfx950-llvm24@split=16"
        ),
        (2, 64, 64, 64, 64, 1, 1, 2, 2, 0, 0, 1, 1, 1, "fp16"),
    ),
    "pwfts": (
        (
            "pwf:wgrad-direct_nchw_wgrad-bf16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-tile_c=64-"
            "tile_h=1-tile_m=128-tile_w=64-two_stage=true-wave64-gfx950-llvm24@split=64"
        ),
        (8, 64, 128, 56, 56, 1, 1, 2, 2, 0, 0, 1, 1, 1, "bf16"),
    ),
    "stemts": (
        (
            "stem:wgrad-direct_nchw_wgrad-fp16-2d-f2x2-p1x1-s1x1-d1x1-c0k0-c_mask=true-"
            "epilogue=lds-tile_c=16-tile_h=4-tile_m=16-two_stage=true-waves_c=1-waves_m=1-"
            "waves_t=2-wave64-gfx950-llvm24@split=128"
        ),
        (32, 3, 16, 32, 32, 3, 3, 2, 2, 1, 1, 1, 1, 1, "fp16"),
    ),
}
#: The step kinds each pack's records must hold, in order (the plan's shape).
_STEPS = {
    "single": ["nchw_wgrad"],
    "fold": ["direct_wgrad", "fold"],
    "ts": ["nchw_wgrad", "cast"],
    "ts_odd_c": ["nchw_wgrad", "cast"],
    "ts_grouped_tail": ["nchw_wgrad", "cast"],
    "pwts": ["subsample", "nchw_wgrad", "cast"],
    "pwfts": ["subsample", "nchw_wgrad", "cast"],
    "stemts": ["phase_split", "nchw_wgrad", "cast", "gather"],
}


def _rocke():
    from benchmarks.common.direct_kernel_sweep import plan_for
    from kernels.common.conv_direct_grouped import DirectConvProblem
    from kernels.conv.direct_variants import direct_spec_for_problem
    from kernels.conv.kernel_identity import identity_supports_problem

    return (
        DirectConvProblem,
        identity_supports_problem,
        plan_for,
        direct_spec_for_problem,
    )


def _identity(label):
    from kernels.conv.kernel_identity import KernelIdentity

    return KernelIdentity.from_label(harness.wgrad_parts(label)[1])


def _record(label, problem):
    """The harness's record of ``label`` on ``problem`` (an accepted one)."""
    record = harness.wgrad_record(_identity(label), label, problem, _rocke())
    assert record.startswith("A"), f"{label} declines {problem}"
    return record


def _parse(record):
    """(zero dW, workspace bytes, (zero offset, bytes) or None, steps) of a record;
    a step is (kind, launch, grid, block, pointers, args)."""
    fields = record.split("|")
    assert fields[0] == "A", record
    zero = int(fields[1].removeprefix("zero="))
    ws = int(fields[2].removeprefix("ws="))
    rest = fields[3:]
    zws = None
    if rest and rest[0].startswith("zws="):
        off, size = rest.pop(0).removeprefix("zws=").split(":")
        zws = (int(off), int(size))
    steps = []
    for text in rest:
        kind, launch, grid, block, pointers, args = text.split("/")
        steps.append(
            (
                kind,
                "" if launch == "-" else launch,
                tuple(int(v) for v in grid.split(",")),
                int(block),
                pointers.split(","),
                [int(v) for v in args.split(",")] if args else [],
            )
        )
    return zero, ws, zws, steps


def _pack(label):
    """The catalog pack of a harness label (make_conv_nchw_native_kdp.py's routing)."""
    from builders.common.convolution_nchw_native import WGRAD_FOLDED

    recipe = harness.wgrad_parts(label)[0]
    identity = _identity(label)
    if not recipe and identity.algorithm in WGRAD_FOLDED:
        recipe = "fold"
    if kdp_tool.is_two_stage(identity):
        recipe += "ts"
    return recipe


def _artifacts(label):
    """{launch: compiled binary} of every launch of ``label``'s catalog entry, built
    as the catalog packages them ("" is a single-launch entry's kernel)."""
    from builders.common import convolution_nchw_native as native
    from rocke import compile_kernel

    instance_id = label.partition("@split=")[0]
    identity = _identity(label)
    spec = native.Gfx950ConvNchwNativeAotSpec(
        instance_id=instance_id, dtype=identity.dtype_a
    )
    pack = _pack(label)
    launches = kdp_tool.RECIPE_LAUNCHES[pack] if pack else (("", ""),)
    out = {}
    for launch, builder in launches:
        build = getattr(native, builder or kdp_tool.NATIVE_BUILDER)
        out[launch] = compile_kernel(build(spec, arch=_ARCH), arch=_ARCH)
    return out


def _reference(problem, x, dy):
    """float64 dW[K, C / G, KH, KW] of the NCHW x and dY (rocke.numeric's
    channels-last reference on transposed views)."""
    from rocke.numeric import conv

    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, _ = problem
    return conv.conv_wgrad(
        x.transpose(0, 2, 3, 1),
        dy.transpose(0, 2, 3, 1),
        filter_spatial=(kh, kw),
        stride=(sh, sw),
        padding=(ph, pw),
        dilation=(dh, dw),
        groups=g,
    ).transpose(0, 3, 1, 2)


def _run_record(problem, record, artifacts, seed=0):
    """Run ``record``'s plan on random operands; (dW decoded, reference)."""
    from rocke.numeric import storage
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    n, c, k, h, w, kh, kw, sh, sw, ph, pw, dh, dw, g, dt = problem
    ho = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wo = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    rng = np.random.default_rng(seed)
    x = storage.encode(rng.uniform(-1, 1, (n, c, h, w)), dt)
    dy = storage.encode(rng.uniform(-1, 1, (n, k, ho, wo)), dt)
    zero, ws_bytes, zws, steps = _parse(record)
    # The engine's launch(): dW zero-filled only when the plan says so, the fp32
    # accumulator region of the workspace zero-filled; everything else is NaN
    # (0xFF bytes) so an element no step writes fails the comparison.
    dw_host = np.full((k, c // g, kh, kw), 0 if zero else 0xFFFF, dtype=np.uint16)
    ws_host = np.full(max(ws_bytes, 16), 0xFF, dtype=np.uint8)
    if zws is not None:
        ws_host[zws[0] : zws[0] + zws[1]] = 0
    x_dev, dy_dev = DeviceArray(x, dt), DeviceArray(dy, dt)
    dw_dev = DeviceArray(dw_host.view(storage.host_dtype(dt)), dt)
    ws_dev = DeviceArray(ws_host, "u8")
    buffers = {"dy": dy_dev.data_ptr(), "x": x_dev.data_ptr(), "dw": dw_dev.data_ptr()}

    def pointer(name):
        if name.startswith("ws@"):
            return ws_dev.data_ptr() + int(name[3:])
        return buffers[name]

    for kind, launch, grid, block, pointers, args in steps:
        art = artifacts[launch]
        launcher = KernelLauncher.from_artifact(art)
        names = [a["name"] for a in launcher.signature]
        is_ptr = [a["type"].startswith("ptr") for a in launcher.signature]
        assert is_ptr == [True] * len(pointers) + [False] * len(args), (
            f"{kind}: record has {len(pointers)} pointers and {len(args)} i32s, "
            f"kernel takes {names}"
        )
        values = dict(zip(names, [pointer(p) for p in pointers] + args))
        launcher(
            values,
            config=LaunchConfig(grid=grid, block=(block, 1, 1), fence=True),
        )
    got = storage.decode(dw_dev.read(), dt).astype(np.float64)
    ref = _reference(problem, storage.decode(x, dt), storage.decode(dy, dt))
    return got, ref


def _cpp_records(cases):
    """The C++ harness's record of each (label, problem), or None without a host
    compiler."""
    compiler = os.environ.get("CXX") or next(
        (c for c in ("g++", "clang++", "c++") if shutil.which(c)), None
    )
    if compiler is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "harness"
        built = subprocess.run(
            [
                *compiler.split(),
                "-std=c++17",
                "-O1",
                f"-I{_SRC}",
                str(_TOOLS / "nchw_native_harness.cpp"),
                "-o",
                str(binary),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert built.returncode == 0, built.stderr
        lines = "".join(
            f"case{i}\t{' '.join(str(v) for v in problem)}\t{label}\n"
            for i, (label, problem) in enumerate(cases)
        )
        ran = subprocess.run(
            [str(binary)], input=lines, capture_output=True, text=True, check=True
        )
    return [line.split("\t")[2] for line in ran.stdout.splitlines()]


def _on_device_arch(label):
    """``label`` (a gfx950 one) for the device's arch."""
    return label.replace("-gfx950-", f"-{_ARCH}-")


def _refusal(label):
    """Why the catalog tool refuses ``label`` on its arch, or None."""
    from builders.common.convolution_nchw_native import nchw_native_label_reason

    return nchw_native_label_reason(label.partition("@split=")[0], _ARCH)


#: The tail of an LDS-budget refusal (rocKE's validator, through the catalog tool).
_LDS_BUDGET = re.compile(r"LDS \d+ B exceeds \d+ B$")


def _lds_only_on_gfx950(why):
    """Whether refusal ``why`` of a case on the device's arch is its LDS budget
    alone (a gfx950 window past gfx942's 64 KiB), as rocKE's
    ``_lds_only_on_gfx950`` skips: any other refusal is a regression the test
    reports, not a skip."""
    return _ARCH != "gfx950" and bool(_LDS_BUDGET.search(why))


class _Refused(str):
    """A refusal of a case's label that is not its LDS budget: the test fails."""

    def __new__(cls, label, why):
        return super().__new__(cls, f"{label} refused on {_ARCH}: {why}")


@pytest.fixture(scope="module")
def planned():
    """{case: (label, problem, record)} of the cases whose label packages on the
    device's arch (else {case: reason}), the C++ records checked equal when
    possible. A case refused for anything but its LDS budget off gfx950 maps to
    a :class:`_Refused` its test fails on."""
    out, refused = {}, {}
    for case, (label, problem) in _CASES.items():
        label = _on_device_arch(label)
        why = _refusal(label)
        if why:
            refused[case] = why if _lds_only_on_gfx950(why) else _Refused(label, why)
            continue
        out[case] = (label, problem, _record(label, problem))
    cpp = _cpp_records([(label, problem) for label, problem, _ in out.values()])
    if cpp is not None:
        for (case, (_, _, record)), cpp_record in zip(out.items(), cpp):
            assert cpp_record == record, f"{case}: C++ {cpp_record} != {record}"
    return {**out, **refused}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_plan_of_every_pack_computes_dw(case, planned):
    if isinstance(planned[case], _Refused):
        pytest.fail(f"{case}: {planned[case]}")
    if isinstance(planned[case], str):
        pytest.skip(f"{case} does not package on {_ARCH}: {planned[case]}")
    label, problem, record = planned[case]
    zero, _, zws, steps = _parse(record)
    assert [s[0] for s in steps] == _STEPS[case], record
    two_stage = case not in ("single", "fold")
    assert (zws is not None) == two_stage, record
    artifacts = _artifacts(label)
    got, ref = _run_record(problem, record, artifacts)
    assert np.isfinite(got).all(), f"{case}: dW holds elements no step wrote"
    # Peak error relative to max |dW|: one rounding of an fp32 sum to 16 bits
    # (two-stage cast, fold), or 16-bit partials (a single-stage split of 1).
    scale = max(float(np.abs(ref).max()), 1.0)
    peak = float(np.abs(got - ref).max()) / scale
    tol = 5e-2 if case == "single" else 2e-2
    assert peak < tol, f"{case} on {problem}: peak error {peak:.3g} ({record})"
