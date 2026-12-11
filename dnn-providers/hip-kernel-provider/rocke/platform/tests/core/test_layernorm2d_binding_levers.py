# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The binding's layernorm2d spec dict reads every spec field, and only those.

A lever (``fast_reduce`` / ``cheap_reduce``) the binding does not read would
build the plain kernel without a word, and a key that names no field (a typo)
would be dropped the same way, so the binding refuses it.
"""

from __future__ import annotations

import pytest
from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
from rocke.instances.common.layernorm2d import LayerNorm2DSpec, build_layernorm2d
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

_BASE = dict(n_per_block=4096, block_size=256, vec=4, dtype="f16")
_LEVERS = (
    dict(fast_reduce=True),
    dict(cheap_reduce=True),
    dict(fast_reduce=True, cheap_reduce=True),
    dict(dynamic=True, cheap_reduce=True),
)


@pytest.mark.parametrize("levers", _LEVERS, ids=lambda levers: "+".join(levers))
def test_a_lever_spec_builds_the_lever_kernel(levers):
    native = import_or_skip_until("rocke_engine", BUILD_VARIANT)
    plain = native.layernorm2d_lower_llvm(_BASE, "gfx950")
    lowered = native.layernorm2d_lower_llvm({**_BASE, **levers}, "gfx950")
    assert lowered != plain
    kernel = build_layernorm2d(LayerNorm2DSpec(**_BASE, **levers))
    assert lowered == _lower_kernel_to_llvm_python(kernel, arch="gfx950")


def test_an_unknown_spec_key_is_refused():
    native = import_or_skip_until("rocke_engine", BUILD_VARIANT)
    with pytest.raises(ValueError, match="unknown key 'fast_reduc'"):
        native.layernorm2d_lower_llvm({**_BASE, "fast_reduc": True}, "gfx950")
