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
    "gfx950_conv_fwd_aot",
    "gfx942_conv_fwd_aot",
    "gfx942_conv_dgrad_aot",
    "gfx1250_conv_fwd_aot",
    "gfx1250_conv_dgrad_aot",
    "gfx950_conv_wgrad_aot",
    "gfx942_conv_wgrad_aot",
)
_WIDTHS = (1, 2, 4, 8)
_ENTRIES = {"tile": "", "narrow_cols": "NarrowCols", "narrow_rows": "NarrowRows"}
#: The wave size each bundle's engine files its transposes under: a kernel of another
#: wave size is not that engine's (ConvNchwTranspose.hpp, transposeVariantOf), so a wrong
#: one would silently stop the engine serving NCHW graphs.
_WAVE_SIZES = {
    "gfx950_conv_dgrad_aot": 64,
    "gfx950_conv_fwd_aot": 64,
    "gfx942_conv_fwd_aot": 64,
    "gfx942_conv_dgrad_aot": 64,
    "gfx1250_conv_fwd_aot": 32,
    "gfx1250_conv_dgrad_aot": 32,
    "gfx950_conv_wgrad_aot": 64,
    "gfx942_conv_wgrad_aot": 64,
}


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
    kernels = (folder / "ConvNchwTranspose.cpp").read_text()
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
        # The entry is a kernel the shipped source defines.
        assert re.search(rf"\b{source['entry']}\(", kernels), source["entry"]
        assert metadata["wave_size"] == _WAVE_SIZES[bundle]
        # One 16-bit copy serves fp16 and bf16; every transpose is filed under fp16.
        assert metadata["dtype"] == "fp16"
        variants.append((shape, width))
    assert sorted(variants) == sorted((s, w) for s in _ENTRIES for w in _WIDTHS)
