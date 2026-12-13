# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The conv NCHW transpose kernels ship once per conv AOT engine bundle.

Each conv AOT bundle carries its own copy of `ConvNchwTranspose.cpp` and its
launch contract, so that the bundle packs from its own folder alone (the UHD
pipeline packs one engine's folder). The native packs launch every engine's
kernels against the gfx950 dgrad copy of the contract
(packs/ConvNchwTranspose.hpp), so a copy that drifts launches a kernel with an
argument block or a tile the host does not compute.

Each bundle's `<bundle>_nchw_transpose.kdp.json` ships one kernel per shape
(the contract's Shape, named as the pipeline) and vector width, each naming its
own entry point.
"""

import json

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
    "gfx950_conv_fwd_aot",
    "gfx942_conv_dgrad_aot",
    "gfx1250_conv_dgrad_aot",
    "gfx950_conv_wgrad_aot",
)
_WIDTHS = (1, 2, 4, 8)
_ENTRIES = {"tile": "", "narrow_cols": "NarrowCols", "narrow_rows": "NarrowRows"}


@pytest.mark.parametrize(
    "name", ["ConvNchwTranspose.cpp", "ConvNchwTransposeContract.hpp"]
)
def test_every_bundle_carries_the_same_copy(name):
    copies = {bundle: (_ROCKE / bundle / name) for bundle in _BUNDLES}
    missing = [str(path) for path in copies.values() if not path.is_file()]
    assert not missing, f"missing copies: {missing}"
    contents = {bundle: path.read_bytes() for bundle, path in copies.items()}
    reference = contents[_BUNDLES[0]]
    drifted = [bundle for bundle, data in contents.items() if data != reference]
    assert not drifted, f"{name} differs from the {_BUNDLES[0]} copy in {drifted}"


@pytest.mark.parametrize("bundle", _BUNDLES)
def test_every_bundle_ships_one_kernel_per_shape_and_width(bundle):
    folder = _ROCKE / bundle
    kdp = json.loads((folder / f"{bundle}_nchw_transpose.kdp.json").read_text())
    ued = json.loads((folder / f"{bundle}.ued.json").read_text())
    kmd = json.loads((folder / f"{bundle}.kmd.json").read_text())
    assert kdp["engine"] == ued["id"]
    (consumer,) = kdp["provenance"]["specialization_contract"]["consumers"]
    assert consumer["kmd_id"] == kmd["id"]
    assert consumer["matcher_only_fields"] == [f["name"] for f in kmd["fields"]]
    variants = []
    for ukd in kdp["kernelDescriptors"]:
        source = ukd["kernel_source"]
        metadata = ukd["metadata"]
        assert source["kind"] == "hip"
        assert source["source"] == "ConvNchwTranspose.cpp"
        assert metadata["direct_variant"] == "nchw_transpose"
        # No engine decodes an NCHW layout as a convolution instance.
        assert metadata["layout"] == "NCHW"
        shape = metadata["pipeline"]
        width = metadata["vector_size_a"]
        assert source["entry"] == f"ConvNchwTranspose16{_ENTRIES[shape]}V{width}"
        variants.append((shape, width))
    assert sorted(variants) == sorted((s, w) for s in _ENTRIES for w in _WIDTHS)
