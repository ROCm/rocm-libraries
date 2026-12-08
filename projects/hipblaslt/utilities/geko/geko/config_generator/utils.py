# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from fractions import Fraction
from typing import Dict

from geko.config_generator.shared_utils import ForkParameter


def _group_entry_weight(entry: Dict[str, ForkParameter], params: Dict[str, ForkParameter]) -> Fraction:
    """Share of the global value combinations that survive for a group entry.

    A group key replaces the global parameter of the same name, so it counts once instead of
    once per global value.
    """
    weight = Fraction(1)
    for name in entry:
        fp = params.get(name)
        if fp is not None and fp.active and isinstance(fp.values, list) and fp.values:
            weight /= len(fp.values)
    return weight


def count_kernels(params: Dict[str, ForkParameter]) -> int:
    """Compute total kernel count from a merged param dict.

    The count is the product of the number of values for every active
    non-Groups parameter, times the product of the number of entries in
    each group dimension. Group entries that pin a global parameter count
    it once.
    """
    n = Fraction(1)
    for name, fp in params.items():
        if name == "Groups":
            for grp_dim in fp.values:
                if grp_dim:
                    n *= sum(_group_entry_weight(entry, params) for entry in grp_dim)
        elif fp.active and isinstance(fp.values, list):
            n *= len(fp.values)
    return int(n)
