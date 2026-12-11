# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The conv dgrad table-upload kernel ships once per engine bundle.

Each conv dgrad AOT bundle carries its own copy of `ConvDgradTableUpload.cpp` and
its launch contract, so that the bundle packs from its own folder alone (the UHD
pipeline packs one engine's folder). The native pack launches every engine's
kernels against the gfx950 copy of the contract, so a copy that drifts launches
a kernel with an argument block the host does not write.
"""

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
_BUNDLES = ("gfx950_conv_dgrad_aot", "gfx1250_conv_dgrad_aot", "gfx942_conv_dgrad_aot")


@pytest.mark.parametrize(
    "name", ["ConvDgradTableUpload.cpp", "ConvDgradTableUploadContract.hpp"]
)
def test_every_bundle_carries_the_same_copy(name):
    copies = {bundle: (_ROCKE / bundle / name) for bundle in _BUNDLES}
    missing = [str(path) for path in copies.values() if not path.is_file()]
    assert not missing, f"missing copies: {missing}"
    contents = {bundle: path.read_bytes() for bundle, path in copies.items()}
    reference = contents[_BUNDLES[0]]
    drifted = [bundle for bundle, data in contents.items() if data != reference]
    assert not drifted, f"{name} differs from the {_BUNDLES[0]} copy in {drifted}"
