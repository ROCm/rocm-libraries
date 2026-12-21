# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/make_conv_nchw_native_kdp.py: the arch of its packs, and the
shipped gfx942 native NCHW packs regenerated from their own labels."""

import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_conv_nchw_native_kdp as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_DESCRIPTORS = (
    _REPO / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
    "/descriptors/rocKE"
)


@pytest.fixture(scope="module", autouse=True)
def _restore_sys_path():
    """The tool binds rocKE onto sys.path; leave none of it behind for the
    modules that assert what a provider root adds (test_make_conv_aot_config.py)."""
    before = list(sys.path)
    yield
    sys.path[:] = before


def _native_builder():
    tool._common.bind_rocke(tool.DEFAULT_ROCKE_ROOT)
    from builders.common import convolution_nchw_native as native

    return native


def test_the_arch_is_the_bundle_prefix():
    bundle = _DESCRIPTORS / "gfx942_conv_fwd_aot"
    assert tool.target_arch(bundle) == "gfx942"
    assert tool.target_arch(bundle, "gfx942") == "gfx942"
    assert tool.target_arch(_DESCRIPTORS / "gfx950_conv_dgrad_aot") == "gfx950"
    with pytest.raises(ValueError, match="does not match"):
        tool.target_arch(bundle, "gfx950")


def test_an_unsupported_bundle_arch_is_refused():
    """The bundle-derived arch must be one native-NCHW instances are packaged
    for; --arch can only assert it, so it cannot make such a bundle pass."""
    native = _native_builder()
    assert tool.target_arch(
        _DESCRIPTORS / "gfx942_conv_fwd_aot", None, native.ARCHES
    ) == ("gfx942")
    bundle = _DESCRIPTORS / "gfx1250_conv_fwd_aot"
    for requested in (None, "gfx1250", "gfx950"):
        with pytest.raises(
            ValueError, match="packaged for gfx950, gfx942, not gfx1250"
        ):
            tool.target_arch(bundle, requested, native.ARCHES)


def test_main_refuses_an_unsupported_bundle_arch(tmp_path):
    bundle = tmp_path / "gfx1250_conv_fwd_aot"
    bundle.mkdir()
    labels = tmp_path / "labels.txt"
    labels.write_text("")
    argv = ["--bundle", str(bundle), "--direction", "fwd", "--labels", str(labels)]
    with pytest.raises(SystemExit) as raised:
        tool.main(argv)
    assert raised.value.code == 2
    assert list(bundle.iterdir()) == []


def test_a_foreign_arch_is_refused_before_anything_is_written(tmp_path):
    bundle = tmp_path / "gfx942_conv_fwd_aot"
    shutil.copytree(_DESCRIPTORS / bundle.name, bundle)
    before = {p.name: p.read_bytes() for p in bundle.iterdir() if p.is_file()}
    labels = tmp_path / "labels.txt"
    labels.write_text("")
    argv = ["--bundle", str(bundle), "--direction", "fwd", "--labels", str(labels)]
    with pytest.raises(SystemExit) as raised:
        tool.main(argv + ["--arch", "gfx950"])
    assert raised.value.code == 2
    assert {p.name: p.read_bytes() for p in bundle.iterdir() if p.is_file()} == before


@pytest.mark.parametrize(
    "slug, direction, split_udd",
    [
        ("gfx942_conv_fwd_aot", "fwd", "gfx942_conv_fwd_aot_split_c.udd.json"),
        (
            "gfx942_conv_dgrad_aot",
            "dgrad",
            "gfx942_conv_dgrad_aot_nchw_split_c.udd.json",
        ),
    ],
)
def test_the_gfx942_packs_regenerate_from_their_labels(
    tmp_path, slug, direction, split_udd
):
    """The committed packs are what the tool writes for their own labels: gfx942
    labels, stamped and probed for gfx942."""
    shipped = _DESCRIPTORS / slug
    packs = sorted(shipped.glob(f"{slug}_nchw_native*.kdp.json"))
    assert packs
    labels = sorted(
        kernel["metadata"]["instance_id"]
        for pack in packs
        for kernel in json.loads(pack.read_text())["kernelDescriptors"]
    )
    assert labels
    bundle = tmp_path / slug
    shutil.copytree(shipped, bundle, ignore=shutil.ignore_patterns("artifacts"))
    for pack in bundle.glob(f"{slug}_nchw_native*.kdp.json"):
        pack.unlink()
    (tmp_path / "labels.txt").write_text("\n".join(labels) + "\n")
    argv = [
        "--bundle",
        str(bundle),
        "--direction",
        direction,
        "--labels",
        str(tmp_path / "labels.txt"),
        "--split-c-udd",
        str(shipped / split_udd),
    ]
    assert tool.main(argv) == 0
    # The tool writes the catalogs into the bundle's DVC folder (artifacts/); the
    # gfx942 ones are still committed beside the bundle's other descriptors.
    written = bundle / "artifacts"
    for pack in packs:
        assert (written / pack.name).read_bytes() == pack.read_bytes(), pack.name
    assert sorted(written.glob(f"{slug}_nchw_native*.kdp.json")) == [
        written / pack.name for pack in packs
    ]


def test_the_builder_packages_a_label_for_its_own_arch_only():
    """A gfx942 native label packages for gfx942; gfx950 refuses it (its label
    names another arch) and an arch without native instances refuses it."""
    native = _native_builder()
    pack = (
        _DESCRIPTORS
        / "gfx942_conv_fwd_aot/gfx942_conv_fwd_aot_nchw_native_fp16.kdp.json"
    )
    label = json.loads(pack.read_text())["kernelDescriptors"][0]["metadata"][
        "instance_id"
    ]
    spec = native.Gfx950ConvNchwNativeAotSpec(instance_id=label)
    assert native.supports_gfx950_conv_nchw_native_aot(spec, arch="gfx942") == (
        True,
        "ok",
    )
    ok, why = native.supports_gfx950_conv_nchw_native_aot(spec, arch="gfx950")
    assert not ok and "is not 'gfx950'" in why
    ok, why = native.supports_gfx950_conv_nchw_native_aot(spec, arch="gfx1250")
    assert not ok and "packaged for" in why
