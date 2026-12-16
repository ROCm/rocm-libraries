# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The split-KV reduce kernel's segment bound, sourced from the tools, not by hand.

``supports_tiled_reduce_spec`` refuses a ``num_segments`` whose LDS factor cache
(``split_kv_reduce_lds_bytes``) does not fit ``ArchTarget.lds_capacity_bytes``. These cases hold
that formula to what comgr actually allocates (the code object's
``group_segment_fixed_size``): an upper bound at every count, exact from 2 segments. At 1
segment a lowerer may allocate the lone 4-byte factor without the 16-byte pool rounding,
so that case checks the bound only. They also hold the C++ host's mirror,
``GFX950_UNIFIED_3D_MAX_SEGMENTS``, to the same arch bound.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest
from rocke.tests.comgr import compile_kernel_or_skip
from rocke.tests.compiler_tools import require_tools_or_skip
from rocke.tests.lanes import BUILD_VARIANT, skip_until

from . import hkp_pack_headers


def _packs_dir(config) -> Path:
    """The headers' directory. Skips when neither copy exists, unless
    ``--rocke-require-hkp-pack-headers`` is given (the installed CTest entry passes it
    whenever it installed the copy, and so does ``run_all.py``), so a broken header
    install fails instead."""
    found = hkp_pack_headers.find()
    if found is not None:
        return found
    reason = "hip-kernel-provider pack headers are neither installed nor in a checkout"
    if config.getoption("--rocke-require-hkp-pack-headers"):
        pytest.fail(reason)
    pytest.skip(reason)


def test_installed_pack_headers_imply_require_flag(request):
    """An installed tree that carries the header copy must run with
    ``--rocke-require-hkp-pack-headers``: without it, a later broken copy would skip
    these cases instead of failing.
    ``platform/tests/tools/test_sdpa_asset_cmake_contract.py`` checks the CMake
    wiring both ways; this is the in-lane half. A source checkout has no copy, so
    it skips."""
    if not hkp_pack_headers.installed_copy_present():
        pytest.skip("not an installed tree: no hkp_packs/ header copy")
    assert request.config.getoption(
        "--rocke-require-hkp-pack-headers"
    ), f"{hkp_pack_headers.INSTALLED} is installed but --rocke-require-hkp-pack-headers was not given"


def _reduce(num_segments: int):
    from kernels import (
        UnifiedAttentionReduceTiledSpec,
        build_unified_attention_reduce_tiled,
    )

    return build_unified_attention_reduce_tiled(
        UnifiedAttentionReduceTiledSpec(
            head_size=128,
            num_query_heads=16,
            num_kv_heads=2,
            dtype="bf16",
            num_segments=num_segments,
        )
    )


def _compiled_lds_bytes(kernel, arch: str) -> int:
    """``group_segment_fixed_size`` of ``kernel`` compiled for ``arch``; skips when the
    comgr toolchain or the HSACO reader is unavailable."""
    art = compile_kernel_or_skip(kernel, arch=arch)
    from rocke.analysis.isa import analyze_hsaco

    with tempfile.NamedTemporaryFile(suffix=".hsaco") as fh:
        fh.write(bytes(art.hsaco))
        fh.flush()
        try:
            lds = analyze_hsaco(Path(fh.name)).resources.lds_bytes
        except FileNotFoundError as e:  # pragma: no cover - no llvm-objdump
            skip_until(
                BUILD_VARIANT, reason=f"HSACO introspection tool unavailable: {e}"
            )
        except RuntimeError as e:  # pragma: no cover
            pytest.skip(f"HSACO introspection tool unavailable: {e}")
    if lds is None:  # pragma: no cover - metadata shape drift
        require_tools_or_skip("could not parse group_segment_fixed_size from HSACO")
    return lds


@pytest.mark.parametrize("num_segments", [2, 3, 5, 16, 1000])
def test_reduce_lds_formula_is_what_comgr_allocates(num_segments):
    """Counts that are not a multiple of four also hold the pool's 16-byte rounding."""
    from kernels.common.attention_split_kv_reduce import split_kv_reduce_lds_bytes

    assert _compiled_lds_bytes(
        _reduce(num_segments), "gfx950"
    ) == split_kv_reduce_lds_bytes(num_segments)


def test_reduce_lds_formula_bounds_one_segment():
    """At 1 segment the formula is only an upper bound (the lowerer may skip the pool
    rounding): the gate may then refuse early, but never admits a reduce that does not
    fit."""
    from kernels.common.attention_split_kv_reduce import split_kv_reduce_lds_bytes

    assert _compiled_lds_bytes(_reduce(1), "gfx950") <= split_kv_reduce_lds_bytes(1)


def _cpp_int(packs: Path, header: str, name: str) -> int:
    text = (packs / header).read_text()
    match = re.search(rf"inline constexpr int64_t {name} = (\d+);", text)
    assert match, f"{name} not found as a literal in {header}"
    return int(match.group(1))


def test_cpp_segment_bound_mirrors_the_arch_bound(request):
    """The C++ host bound is gfx950's LDS capacity over the reduce's bytes per segment,
    each restated in C++, and equals the Python gate's bound."""
    from rocke.core.arch.target import ArchTarget

    from kernels.common.attention_split_kv_reduce import reduce_max_segments

    packs = _packs_dir(request.config)
    cap = _cpp_int(
        packs, "Gfx950AttentionDenseGeometry.hpp", "GFX950_LDS_CAPACITY_BYTES"
    )
    per_segment = _cpp_int(
        packs,
        "Gfx950AttentionUnified3DGeometry.hpp",
        "GFX950_UNIFIED_3D_REDUCE_LDS_BYTES_PER_SEGMENT",
    )
    assert cap == ArchTarget.from_gfx("gfx950").lds_capacity_bytes
    assert cap // per_segment == reduce_max_segments("gfx950")
    text = (packs / "Gfx950AttentionUnified3DGeometry.hpp").read_text()
    assert (
        "GFX950_UNIFIED_3D_MAX_SEGMENTS\n"
        "    = GFX950_LDS_CAPACITY_BYTES / GFX950_UNIFIED_3D_REDUCE_LDS_BYTES_PER_SEGMENT;"
    ) in text
