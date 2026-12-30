# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 wgrad AOT bundle's supplementary packs (``*_c2b_*``, ``*_ig_*``, ``*_fx_*``,
``*_implicit_wsst``) are rebuilt byte for byte from the label files under
``configs/gfx950_conv_wgrad_aot_supplementary/`` (tools/make_conv_wgrad_label_kdp.py,
tools/make_conv_wgrad_supplementary_kdp.py), and the label module's knob predicates the
c2b tool reads.

The reproduction cases need the bundle's DVC output ``artifacts/`` (dvc pull) and skip
without it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import numpy  # noqa: F401  (the rocKE builders need it; a lane without it fails)

_HERE = Path(__file__).resolve().parent
_TOOLS = _HERE.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_conv_wgrad_aot_config as config_tool  # noqa: E402
import make_conv_wgrad_label_kdp as label_tool  # noqa: E402
import make_conv_wgrad_supplementary_kdp as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_BUNDLE = (
    _REPO / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
    "/descriptors/rocKE/gfx950_conv_wgrad_aot"
)
_LABELS = _HERE.parent / "configs" / "gfx950_conv_wgrad_aot_supplementary"
_DTYPES = ("fp16", "bf16")


@pytest.fixture(scope="module", autouse=True)
def _rocke():
    """rocKE bound, at the flavor the catalog is lowered for."""
    before = list(sys.path)
    flavor = os.environ.get("ROCKE_LLVM_FLAVOR")
    config_tool._bind_rocke(_ROCKE)
    from builders.common.convolution_backward_filter import PACKAGED_LLVM_FLAVOR

    os.environ["ROCKE_LLVM_FLAVOR"] = PACKAGED_LLVM_FLAVOR
    try:
        yield
    finally:
        sys.path[:] = before
        if flavor is None:
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
        else:
            os.environ["ROCKE_LLVM_FLAVOR"] = flavor


#: The bundle's DVC output (``artifacts.dvc``, nfiles: 24): the catalog packs
#: (direct and implicit per dtype), every supplementary pack, and the native NCHW
#: packs of make_conv_nchw_native_kdp.py (single and one per recipe).
_EXPECTED_PACKS = frozenset(
    f"{_BUNDLE.name}_{part}.kdp.json"
    for dt in _DTYPES
    for part in (
        f"{dt}_direct",
        f"{dt}_implicit",
        f"{dt}_implicit_wsst",
        f"ig_{dt}",
        f"fx_{dt}",
        f"c2b_{dt}",
        f"nchw_native_{dt}",
        *(
            f"nchw_native_{recipe}_{dt}"
            for recipe in ("fold", "ts", "stemts", "pwts", "pwfts")
        ),
    )
)


def _artifact(name: str) -> Path:
    """A shipped pack. Skips only when ``artifacts/`` was never pulled (no KDP at
    all); a partial pull is a failure, not a skip."""
    directory = _BUNDLE / "artifacts"
    present = {p.name for p in directory.glob("*.kdp.json")}
    if not present:
        pytest.skip(f"shipped KDPs not in this checkout (dvc pull): {directory}")
    assert present == _EXPECTED_PACKS, (
        f"missing {sorted(_EXPECTED_PACKS - present)}, "
        f"unexpected {sorted(present - _EXPECTED_PACKS)}"
    )
    return directory / name


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("pack", tool.PACKS)
def test_every_supplementary_pack_is_rebuilt_from_its_labels(pack, dtype):
    target = _artifact(tool.pack_file(_BUNDLE, pack, dtype))
    labels = _LABELS / f"{pack}_{dtype}.labels"
    assert tool.build_pack(_BUNDLE, pack, dtype, labels) == target.read_text()


def test_the_c2b_packs_are_rebuilt_from_their_labels(tmp_path):
    targets = [_artifact(f"{_BUNDLE.name}_c2b_{dt}.kdp.json") for dt in _DTYPES]
    subprocess.run(
        [
            sys.executable,
            str(_TOOLS / "make_conv_wgrad_label_kdp.py"),
            "--bundle",
            str(_BUNDLE),
            "--rocke",
            str(_ROCKE),
            "--labels",
            str(_LABELS / "c2b.labels"),
            "--out-dir",
            str(tmp_path),
        ],
        check=True,
    )
    for target in targets:
        assert (tmp_path / target.name).read_text() == target.read_text(), target.name


def test_every_shipped_supplementary_kernel_is_listed():
    """No pack ships a kernel its label file does not list (a kernel added by hand)."""
    for pack in tool.PACKS:
        for dt in _DTYPES:
            kdp = json.loads(_artifact(tool.pack_file(_BUNDLE, pack, dt)).read_text())
            entries, _ = tool.read_label_file(_LABELS / f"{pack}_{dt}.labels")
            assert len(entries) == len(kdp["kernelDescriptors"]), (pack, dt)


def test_every_ws_replica_count_has_its_reduce_helper():
    """A ws-store kernel of ``ws_replicas`` N launches the reduce helper of N, which the
    engine looks up across the bundle; without one it refuses N as a knob value."""
    for dt in _DTYPES:
        used, helpers = set(), set()
        for path in sorted(
            _artifact(f"{_BUNDLE.name}_{dt}_implicit.kdp.json").parent.glob(
                "*.kdp.json"
            )
        ):
            for k in json.loads(path.read_text())["kernelDescriptors"]:
                meta = k["metadata"]
                if meta.get("dtype") != dt:
                    continue
                if meta.get("reduce_ws_replicas"):
                    helpers.add(meta["reduce_ws_replicas"])
                elif meta.get("ws_replicas"):
                    used.add(meta["ws_replicas"])
        assert used <= helpers, (dt, sorted(used - helpers))


def test_every_shipped_c2b_kernel_is_listed():
    """The c2b counterpart: every label of c2b.labels is a kernel of its dtype's pack
    (the tool exits non-zero on a dropped one), and the pack carries nothing else
    but the helpers."""
    labels, _, _ = label_tool.read_label_file([_LABELS / "c2b.labels"])
    for dt in _DTYPES:
        kdp = json.loads(_artifact(f"{_BUNDLE.name}_c2b_{dt}.kdp.json").read_text())
        ids = {k["metadata"]["instance_id"] for k in kdp["kernelDescriptors"]}
        want = {label for label in labels if f"-{dt}-" in label}
        assert want and want <= ids, (dt, sorted(want - ids)[:5])
        helpers = [
            k
            for k in kdp["kernelDescriptors"]
            if k["metadata"]["instance_id"] not in want
        ]
        assert all(k["metadata"]["kernel_family"] != 0 for k in helpers), dt


def test_the_c2b_tool_exits_non_zero_on_a_dropped_label(tmp_path):
    _artifact(f"{_BUNDLE.name}_c2b_fp16.kdp.json")
    labels = tmp_path / "bad.labels"
    labels.write_text((_LABELS / "c2b.labels").read_text() + "\nnot-a-label\n")
    run = subprocess.run(
        [
            sys.executable,
            str(_TOOLS / "make_conv_wgrad_label_kdp.py"),
            "--bundle",
            str(_BUNDLE),
            "--rocke",
            str(_ROCKE),
            "--labels",
            str(labels),
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0
    assert "dropped not-a-label" in run.stderr


def test_the_label_file_pins():
    labels, pins, helpers = label_tool.read_label_file([_LABELS / "c2b.labels"])
    assert labels and len(pins) == len(labels)
    assert set(helpers) == set(_DTYPES)
    assert all(ordinal >= 1 for ordinal in pins.values())


_TILED = (
    "wgrad-direct_wgrad_tiled-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-prefetch=2-row_unroll=0"
    "-rows_per_seg=0-target_blocks=512-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2"
    "-waves_k=2-wave64-gfx950-llvm24"
)


def _with(knobs: str) -> str:
    return _TILED.replace("-prefetch=2-", f"-{knobs}-prefetch=2-")


def test_carried_reports_integer_knobs():
    from builders.common import convolution_wgrad_label as lab

    assert lab.carried(_TILED) == {}
    assert lab.carried(_with("nhw_cap=4096")) == {"nhw_cap": 4096}
    assert lab.carried(_with("slab=true-sf_rot=2")) == {"slab": True, "sf_rot": 2}
    # An integer knob at its off value is not carried.
    assert lab.carried(_with("ndyw=0")) == {}


def test_casts_follow_the_engine_predicate():
    """castsFp32Dw: tiled and not dw16 / pk16 / slab -- a kpad label still casts."""
    import dataclasses

    from builders.common import convolution_wgrad_label as lab

    base = lab.base_spec(_TILED)
    kpad = dataclasses.replace(base, instance_id=_with("kpad=true"), threads=1)
    slab = dataclasses.replace(base, instance_id=_with("slab=true"), threads=1)
    assert lab.casts_fp32_dw(base)
    assert lab.casts_fp32_dw(kpad)
    assert not lab.casts_fp32_dw(slab)
    assert not lab.casts_fp32_dw(dataclasses.replace(base, dw16=1, one_split=1))


def test_pk16_labels_are_not_packaged():
    from builders.common import convolution_wgrad_label as lab

    spec = lab.label_spec(_with("pk16=true"), 1)
    ok, why = lab.supports_gfx950_conv_wgrad_aot_c2b(spec)
    assert not ok and "pk16" in why
