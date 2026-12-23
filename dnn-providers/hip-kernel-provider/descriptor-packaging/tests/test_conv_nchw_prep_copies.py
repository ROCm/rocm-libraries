# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The merged NCHW prep and tail kernels ship once per gfx950 / gfx942 conv AOT bundle.

`ConvNchwPrep.cpp` runs a convolution's input transposes, a zero fill and a
small record table as one launch whose workgroup ranges run independent tasks,
and holds the 16-byte transpose tiles. Each gfx950 conv bundle carries its own
copy of the source and its launch contract (so do the three gfx942 conv bundles), so that the bundle packs from its
own folder alone; the native packs launch every engine's copy against the
gfx950 dgrad copy of the contract (packs/ConvNchwTranspose.hpp), so a copy that
drifts launches a kernel with an argument block the host does not compute. A
bundle without the pack (gfx1250) keeps its separate transposes.

`ConvNchwTail.cpp` folds the fp32 partial sums of an NHWC output, casts them and
stores them transposed into the graph's NCHW tensor in one launch (a forward
split-C fold, a two-stage wgrad cast, a dgrad split-C fold); the fwd and wgrad
bundles ship it, and so does the gfx950 dgrad bundle.
"""

import json
import re

import pytest

from pack_helpers import PACKAGING

pytestmark = pytest.mark.quick

_ROCKE = (
    PACKAGING.parent
    / "src"
    / "engines"
    / "kernel_ingestor_engine"
    / "descriptors"
    / "rocKE"
)
_BUNDLES = (
    "gfx950_conv_dgrad_aot",
    "gfx942_conv_dgrad_aot",
    "gfx942_conv_fwd_aot",
    "gfx942_conv_wgrad_aot",
    "gfx950_conv_fwd_aot",
    "gfx950_conv_wgrad_aot",
)
#: pipeline -> entry point of each kernel the prep pack ships.
_ENTRIES = {
    "prep": "ConvNchwPrep",
    "tile_u": "ConvNchwTranspose16U8",
    "tile_u_tall": "ConvNchwTranspose16U8Tall",
}


@pytest.mark.parametrize("name", ["ConvNchwPrep.cpp", "ConvNchwPrepContract.hpp"])
def test_every_bundle_carries_the_same_copy(name):
    copies = {bundle: (_ROCKE / bundle / name) for bundle in _BUNDLES}
    missing = [str(path) for path in copies.values() if not path.is_file()]
    assert not missing, f"missing copies: {missing}"
    contents = {bundle: path.read_bytes() for bundle, path in copies.items()}
    reference = contents[_BUNDLES[0]]
    drifted = [bundle for bundle, data in contents.items() if data != reference]
    assert not drifted, f"{name} differs from the {_BUNDLES[0]} copy in {drifted}"


@pytest.mark.parametrize("bundle", _BUNDLES)
def test_every_bundle_ships_the_prep_kernels(bundle):
    folder = _ROCKE / bundle
    kdp = json.loads((folder / f"{bundle}_nchw_prep.kdp.json").read_text())
    ued = json.loads((folder / f"{bundle}.ued.json").read_text())
    kmd = json.loads((folder / f"{bundle}.kmd.json").read_text())
    assert kdp["engine"] == ued["id"]
    (consumer,) = kdp["provenance"]["specialization_contract"]["consumers"]
    assert consumer["kmd_id"] == kmd["id"]
    assert consumer["matcher_only_fields"] == [f["name"] for f in kmd["fields"]]
    kernels = (folder / "ConvNchwPrep.cpp").read_text()
    shipped = {}
    for ukd in kdp["kernelDescriptors"]:
        source = ukd["kernel_source"]
        metadata = ukd["metadata"]
        assert source["kind"] == "hip"
        assert source["source"] == "ConvNchwPrep.cpp"
        # Filed beside the transposes (ConvNchwTranspose.hpp): never a convolution.
        assert metadata["direct_variant"] == "nchw_transpose"
        assert metadata["layout"] == "NCHW"
        assert metadata["wave_size"] == 64
        assert metadata["dtype"] == "fp16"
        assert metadata["vector_size_a"] == 8
        assert re.search(rf"\b{source['entry']}\(", kernels), source["entry"]
        shipped[metadata["pipeline"]] = source["entry"]
    assert shipped == _ENTRIES


def test_the_bundles_without_the_prep_pack_ship_none_of_its_files():
    for folder in _ROCKE.glob("*_conv_*_aot"):
        if folder.name in _BUNDLES:
            continue
        assert not list(folder.glob("ConvNchwPrep*")), folder.name
        assert not list(folder.glob("*_nchw_prep.kdp.json")), folder.name


_TAIL_BUNDLES = (
    "gfx950_conv_fwd_aot",
    "gfx950_conv_dgrad_aot",
    "gfx950_conv_wgrad_aot",
    "gfx942_conv_fwd_aot",
    "gfx942_conv_wgrad_aot",
)


@pytest.mark.parametrize("name", ["ConvNchwTail.cpp", "ConvNchwTailContract.hpp"])
def test_every_tail_bundle_carries_the_same_copy(name):
    copies = {bundle: (_ROCKE / bundle / name) for bundle in _TAIL_BUNDLES}
    missing = [str(path) for path in copies.values() if not path.is_file()]
    assert not missing, f"missing copies: {missing}"
    contents = {bundle: path.read_bytes() for bundle, path in copies.items()}
    reference = contents[_TAIL_BUNDLES[0]]
    drifted = [bundle for bundle, data in contents.items() if data != reference]
    assert not drifted, f"{name} differs from the {_TAIL_BUNDLES[0]} copy in {drifted}"


@pytest.mark.parametrize("bundle", _TAIL_BUNDLES)
def test_every_tail_bundle_ships_the_tail_kernel(bundle):
    folder = _ROCKE / bundle
    kdp = json.loads((folder / f"{bundle}_nchw_tail.kdp.json").read_text())
    ued = json.loads((folder / f"{bundle}.ued.json").read_text())
    kmd = json.loads((folder / f"{bundle}.kmd.json").read_text())
    assert kdp["engine"] == ued["id"]
    (consumer,) = kdp["provenance"]["specialization_contract"]["consumers"]
    assert consumer["kmd_id"] == kmd["id"]
    assert consumer["matcher_only_fields"] == [f["name"] for f in kmd["fields"]]
    (ukd,) = kdp["kernelDescriptors"]
    assert ukd["kernel_source"]["kind"] == "hip"
    assert ukd["kernel_source"]["source"] == "ConvNchwTail.cpp"
    assert ukd["kernel_source"]["entry"] == "ConvNchwTail"
    assert re.search(r"\bConvNchwTail\(", (folder / "ConvNchwTail.cpp").read_text())
    metadata = ukd["metadata"]
    assert metadata["direct_variant"] == "nchw_transpose"
    assert metadata["pipeline"] == "tail"
    assert metadata["layout"] == "NCHW"
    assert metadata["wave_size"] == 64


def test_the_bundles_without_the_tail_pack_ship_none_of_its_files():
    for folder in _ROCKE.glob("*_conv_*_aot"):
        if folder.name in _TAIL_BUNDLES:
            continue
        assert not list(folder.glob("ConvNchwTail*")), folder.name
        assert not list(folder.glob("*_nchw_tail.kdp.json")), folder.name


#: What makes the compiler append hidden kernel arguments after a kernel's own.
_IMPLICIT_ARGUMENTS = re.compile(r"\b(blockDim|gridDim|printf|assert|__ockl_\w+)\b")


def test_the_prep_kernels_read_no_implicit_argument():
    # ConvNchwPrep takes its 4032-byte Args by value; a hidden argument block after it
    # would pass the 4 KiB kernarg segment, so nothing in the file may read one.
    source = (_ROCKE / _BUNDLES[0] / "ConvNchwPrep.cpp").read_text()
    code = re.sub(r"//[^\n]*", "", source)
    assert not _IMPLICIT_ARGUMENTS.findall(code)
