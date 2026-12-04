# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import re
from dataclasses import dataclass, field
from typing import Any, Callable, List


@dataclass(frozen=True)
class ArchTrait:
    name: str
    preprocessor_check: str = field(default=None)
    device_name_check: str = field(default=None)
    tag: str = field(default=None)
    filename_suffix: str = field(default=None)
    # Targets from --targets that map to this arch. Filled by
    # get_factories_for_targets() and read by target_ids_prologue().
    targets: List[str] = field(default_factory=list, compare=False, repr=False)

    def __post_init__(self):
        if self.preprocessor_check is None:
            object.__setattr__(self, "preprocessor_check", f"defined(__{self.name}__)")
        if self.device_name_check is None:
            object.__setattr__(
                self,
                "device_name_check",
                f'device_name.compare(0, {len(self.name)}, "{self.name}") == 0',
            )
        if self.tag is None:
            object.__setattr__(self, "tag", f"ck_tile::{self.name}_t")
        if self.filename_suffix is None:
            object.__setattr__(self, "filename_suffix", f"_{self.name}")


def get_factories_for_targets(
    targets: List[str], get_factory: Callable[[str], Any]
) -> List[Any]:
    factories = dict()
    for target in targets:
        factory = get_factory(target)
        factories[factory.arch.name] = factory
        if target not in factory.arch.targets:
            factory.arch.targets.append(target)
    # Place more specific architectures first
    factories = sorted(
        list(factories.values()), key=lambda f: len(f.arch.name), reverse=True
    )
    return factories


def _target_to_id(target: str):
    """Map a target such as "gfx1201" or "gfx90a:xnack+" to its amdgcn_target_id
    literal ("0x1201", "0x090A"). Return None for names without a numeric id
    (e.g. "gfx11-generic")."""
    match = re.fullmatch(r"gfx([0-9a-f]{3,4})", target.lower().split(":")[0])
    if match is None:
        return None
    return f"0x{int(match.group(1), 16):04X}"


def target_ids_prologue(arch: "ArchTrait") -> str:
    """Return a preprocessor block that narrows CK_CMAKE_GPU_TARGET_IDS to the
    targets `arch` was requested for. It must precede every ck_tile include.

    ck_tile derives the MMA layout of a whole translation unit from the first id in
    CK_CMAKE_GPU_TARGET_IDS. A kernel file generated for one arch is compiled for the
    host and for that arch's devices only, so when --targets mixes families (e.g.
    gfx1100 and gfx1201) the first id may belong to another family and the layout
    then disagrees with the `__gfx11__`/`__gfx12__` branches taken in the device
    pass. Restricting the list to this file's own targets keeps both in agreement.

    Return an empty string when the targets are unknown or have no numeric id, which
    leaves the build-wide definition in place.
    """
    ids = [_target_to_id(t) for t in arch.targets]
    if not ids or None in ids:
        return ""
    return (
        "// Use this file's own targets for ck_tile target selection.\n"
        "#if defined(CK_CMAKE_GPU_TARGET_IDS)\n"
        "#undef CK_CMAKE_GPU_TARGET_IDS\n"
        f"#define CK_CMAKE_GPU_TARGET_IDS {','.join(ids)}\n"
        "#endif\n"
    )
