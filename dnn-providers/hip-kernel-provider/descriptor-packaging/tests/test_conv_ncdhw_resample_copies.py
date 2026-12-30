# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The depth-fold resample kernels ship once per gfx950 and gfx942 conv AOT bundle.

A 3-D convolution one axis of whose filter is trivial runs as a 2-D one on a folded
view of its tensors. `ConvNcdhwResample.cpp` copies between the graph's NCDHW tensor
and that view. Each of those bundles carries its own copy of the source and its
launch contract, and the native packs launch every copy against the same contract
(packs/ConvNchwTranspose.hpp), so a drifted copy would read arguments the host does
not compute.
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
_GATHER = {"gather3d": "ConvNcdhwGather16", "planes3d": "ConvNcdhwPlanes16"}
_SCATTER = {"scatter3d": "ConvNcdhwScatter16", "planes3d": "ConvNcdhwPlanes16"}
#: bundle -> pipeline -> entry point: only dgrad writes a strided image.
_BUNDLES = {
    f"{arch}_conv_{direction}_aot": kernels
    for arch in ("gfx950", "gfx942")
    for direction, kernels in (
        ("fwd", _GATHER),
        ("dgrad", _SCATTER),
        ("wgrad", _GATHER),
    )
}


@pytest.mark.parametrize(
    "name", ["ConvNcdhwResample.cpp", "ConvNcdhwResampleContract.hpp"]
)
def test_every_bundle_carries_the_same_copy(name):
    contents = {(_ROCKE / bundle / name).read_bytes() for bundle in _BUNDLES}
    assert len(contents) == 1, f"the copies of {name} differ"


@pytest.mark.parametrize("bundle", _BUNDLES)
def test_every_bundle_ships_the_resample_kernels(bundle):
    folder = _ROCKE / bundle
    kdp = json.loads((folder / f"{bundle}_ncdhw_resample.kdp.json").read_text())
    ued = json.loads((folder / f"{bundle}.ued.json").read_text())
    assert kdp["engine"] == ued["id"]
    kernels = (folder / "ConvNcdhwResample.cpp").read_text()
    shipped = {}
    for ukd in kdp["kernelDescriptors"]:
        source = ukd["kernel_source"]
        metadata = ukd["metadata"]
        assert source["kind"] == "hip"
        assert source["source"] == "ConvNcdhwResample.cpp"
        # Filed beside the transposes (ConvNchwTranspose.hpp): never a convolution.
        assert metadata["direct_variant"] == "nchw_transpose"
        assert re.search(rf"\b{source['entry']}\(", kernels), source["entry"]
        shipped[metadata["pipeline"]] = source["entry"]
    assert shipped == _BUNDLES[bundle]
