# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CTA count of the baked gqa_pair persistent control, taken from the decode itself.

Tests that need a shape-baked or head-baked dense body build a gqa_pair persistent spec; the
decode's ``check`` demands ``num_persistent`` equal its own count, so tests ask the decode instead
of repeating the formula (it follows ``block_m``).
"""

from dataclasses import replace

from kernels.common.attention_dense_decode import PersistGqaPair


def gqa_pair_num_persistent(spec, **overrides) -> int:
    """``num_persistent`` gqa_pair requires for ``spec``'s shape with ``overrides`` applied.

    The spec is rebuilt non-persistent so a count that does not match yet cannot fail its
    own ``check``.
    """
    return PersistGqaPair().required_num_persistent(
        replace(spec, persistent=False, **overrides)
    )
