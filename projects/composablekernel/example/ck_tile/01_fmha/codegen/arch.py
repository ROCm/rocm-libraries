# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import re
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional


@dataclass(frozen=True)
class ArchTrait:
    name: str
    preprocessor_check: str = field(default=None)
    device_name_check: str = field(default=None)
    tag: str = field(default=None)
    filename_suffix: str = field(default=None)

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
    # Place more specific architectures first
    factories = sorted(
        list(factories.values()), key=lambda f: len(f.arch.name), reverse=True
    )
    return factories


# Targets that have their own amdgcn_target_id in ck_tile/core/arch/arch.hpp. Family
# names such as "gfx115" and the "-generic" targets are deliberately not listed.
_KNOWN_TARGET_IDS = frozenset(
    {0x0908, 0x090A, 0x0942, 0x0950}
    | set(range(0x1030, 0x1037))
    | set(range(0x1100, 0x1104))
    | set(range(0x1150, 0x1154))
    | {0x1170, 0x1171, 0x1200, 0x1201, 0x1250, 0x1251}
)


def _target_to_id(target: str) -> Optional[str]:
    """Map a target such as "gfx1201" or "gfx90a:xnack+" to its amdgcn_target_id
    literal ("0x1201", "0x090A"). Return None for anything that is not a single
    known device, e.g. "gfx11-generic" or the family name "gfx115"."""
    match = re.fullmatch(r"gfx([0-9a-f]{3,4})", target.lower().split(":")[0])
    if match is None or int(match.group(1), 16) not in _KNOWN_TARGET_IDS:
        return None
    return f"0x{int(match.group(1), 16):04X}"


def target_ids_prologue(
    arch: ArchTrait, targets: List[str], get_factory: Callable[[str], Any]
) -> str:
    """Return a preprocessor block that narrows CK_CMAKE_GPU_TARGET_IDS to those of
    `targets` that `get_factory` maps to `arch`. It must precede every ck_tile
    include of a kernel file generated for `arch`.

    ck_tile derives the MMA layout of a whole translation unit from the first id in
    CK_CMAKE_GPU_TARGET_IDS. When --targets mixes families (e.g. gfx1100 and gfx1201)
    that id may belong to another family than the kernel file, and the layout then
    disagrees with the `__gfx11__`/`__gfx12__` branches taken in the device pass.

    The build compiles every generated file for all targets. Narrowing the list is
    still correct because of an invariant the kernel templates must keep: the kernel
    body is wrapped in `#if !defined(__HIP_DEVICE_COMPILE__) || (preprocessor_check)`,
    so only the host pass and the device passes of this file's own arch instantiate
    its types. Do not relax that guard without revisiting this function.

    Return an empty string unless every one of the arch's targets has a numeric id,
    which leaves the build-wide definition in place.
    """
    ids = [_target_to_id(t) for t in targets if get_factory(t).arch == arch]
    if not ids or None in ids:
        return ""
    return (
        "// Use this file's own targets for ck_tile target selection.\n"
        "#if defined(CK_CMAKE_GPU_TARGET_IDS)\n"
        "#undef CK_CMAKE_GPU_TARGET_IDS\n"
        f"#define CK_CMAKE_GPU_TARGET_IDS {','.join(ids)}\n"
        "#endif\n"
    )
