# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shape-specialized presets of the gfx950 MXFP6 GEMM (fixed-shape code objects, static K).

Four problem shapes ``C[M, N] (bf16) = A[M, K] * B[N, K]^T`` (M = tokens / activations, N = weights):

* 32768 x 4096 x 6144, 32768 x 4096 x 2048, 4096 x 4096 x 6144, 4096 x 4096 x 2048;

two operand contracts per shape:

* ``v6``: A and B pre-packed (c0c1 images, tile scales) -- the ``best_v6`` structure;
* ``mixed``: A canonical (K-contiguous dense 6-bit rows, per-call tile repack of its scales), B pre-packed -- the
  ``best_mixed`` structure (A in the line2m ring);

each in E2M3 and E3M2 (the element format is the problem contract, not a knob: one spec serves both).

Each entry is a complete ``Mxfp6GemmSpec`` override set (shape excluded) plus the direct-compiler levers it was
measured with; the specs need the rocKE direct (Rust) compiler (``required_compiler="rust"``). The selection
(knob screens, lever screen, final confirmation with twins and must-fail mutants per code object) is recorded in the
shapes lane notes; no performance figures here.

    >>> spec = shape_spec("v6", 4096, 4096, 2048, "e2m3")   # Mxfp6GemmSpec with the levers in ``dlevers``
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

from .gemm import PRESET_LEVERS, PRESETS, Mxfp6GemmSpec, validate_spec

SHAPES: Tuple[Tuple[int, int, int], ...] = ((32768, 4096, 6144), (32768, 4096, 2048), (4096, 4096, 6144),
                                            (4096, 4096, 2048))
VARIANTS = ("v6", "mixed")
#: published names (shapes v2 packages): "v6" (both operands pre-packed) is "full-preshuffled"; both spellings accepted
VARIANT_NAMES = {"v6": "full-preshuffled", "mixed": "mixed"}
_ALIASES = {"full-preshuffled": "v6", "v6": "v6", "mixed": "mixed"}

_V6, _MX = PRESETS["best_v6"], PRESETS["best_mixed"]
_JIT = {"frag_mode": "jit", "acq_slot": -1}
_GROUPED = {"cta_order": "grouped", "xcd_block": "none"}  # 32768 rows: 2048 tiles (the 4x8 XCD blocks need 256)

#: (variant, M, N, K) -> {"spec": overrides on Mxfp6GemmSpec(), "levers": direct-compiler levers}
SHAPE_PRESETS: Dict[Tuple[str, int, int, int], Dict[str, object]] = {
    ("v6", 32768, 4096, 6144): {
        "spec": {**_V6, **_GROUPED, "group_m": 4, "epi_lds": True, "store_nt": True, "kernarg_preload": True,
                 "epi_pack": "perm"},
        "levers": PRESET_LEVERS["best_v6"]},
    ("v6", 32768, 4096, 2048): {
        "spec": {**_V6, **_GROUPED, **_JIT, "group_m": 4, "epi_lds": True, "store_nt": True, "kernarg_preload": True,
                 "peel_first": True, "epi_pack": "perm"},
        "levers": PRESET_LEVERS["best_v6"]},
    ("v6", 4096, 4096, 6144): {
        "spec": {**_V6, "epi_lds": True, "store_nt": True, "kernarg_preload": True, "peel_first": True,
                 "epi_pack": "perm", "epi_db": True},
        "levers": PRESET_LEVERS["best_v6"]},
    ("v6", 4096, 4096, 2048): {
        "spec": {**_V6, **_JIT, "epi_lds": True, "store_nt": True, "kernarg_preload": True, "epi_pack": "perm"},
        "levers": PRESET_LEVERS["best_v6"]},
    ("mixed", 32768, 4096, 6144): {
        "spec": {**_MX, **_GROUPED, "group_m": 8, "stages": 2, "epi_lds": True, "epi_pack": "perm"},
        "levers": PRESET_LEVERS["best_mixed"]},
    ("mixed", 32768, 4096, 2048): {
        "spec": {**_MX, **_GROUPED, "group_m": 4, "epi_lds": True, "epi_pack": "perm"},
        "levers": PRESET_LEVERS["best_mixed"]},
    ("mixed", 4096, 4096, 6144): {
        "spec": {**_MX, "stages": 2, "kernarg_preload": True, "read_delay": 2, "epi_lds": True, "epi_pack": "perm"},
        "levers": PRESET_LEVERS["best_mixed"]},
    ("mixed", 4096, 4096, 2048): {
        "spec": {**_MX, "stages": 2, "kernarg_preload": True, "read_delay": 2, "epi_lds": True},
        "levers": PRESET_LEVERS["best_mixed"]},
}


# ---- version 2 (shapes v2 package): the epilogue rides on the last K tiles' MFMAs (epi_inter + epi_span 2: the last two
# tiles' MFMAs as one row-block-major stream), hipBLASLt's MXFP4 CTA walk (cta_order wgm) where it measured best, and
# the direct compiler's ``zeroagpr`` lever (needs a direct compiler that lists it). S4 full-preshuffled: peel_first.
_I2 = {"epi_inter": True, "epi_db": False, "epi_span": 2}
_PF = {"frag_mode": "prefetch", "acq_slot": 0, "read_every": 3, "read_delay": 4}
_WGM = {"cta_order": "wgm", "xcd_block": "none", "group_m": 16, "wgmxcc": 2}
_V2_OVER: Dict[Tuple[str, int, int, int], Dict[str, object]] = {
    ("v6", 32768, 4096, 6144): {**_I2, **_WGM},
    ("v6", 32768, 4096, 2048): {**_I2, **_PF, **_WGM},
    ("v6", 4096, 4096, 6144): {**_I2, "epi_lag": 0},
    ("v6", 4096, 4096, 2048): {"peel_first": True},
    ("mixed", 32768, 4096, 6144): dict(_I2),
    ("mixed", 32768, 4096, 2048): {**_I2, **_WGM},
    ("mixed", 4096, 4096, 6144): dict(_I2),
    ("mixed", 4096, 4096, 2048): dict(_I2),
}
#: (variant, M, N, K) -> version-2 entry (spec overrides on Mxfp6GemmSpec(), direct-compiler levers)
SHAPE_PRESETS_V2: Dict[Tuple[str, int, int, int], Dict[str, object]] = {
    key: {"spec": {**SHAPE_PRESETS[key]["spec"], **over}, "levers": f"{SHAPE_PRESETS[key]['levers']},zeroagpr"}
    for key, over in _V2_OVER.items()}


def shape_spec(variant: str, m: int, n: int, k: int, elem_fmt: str = "e2m3", with_levers: bool = True,
               version: int = 1) -> Mxfp6GemmSpec:
    """The shape-specialized spec of ``variant`` at ``m x n x k`` in ``elem_fmt`` (``dlevers`` = its measured levers
    unless ``with_levers`` is False: then build with ``ROCKE_DIRECT_LEVERS = shape_levers(...)``). ``version`` 2: the
    shapes v2 presets (``SHAPE_PRESETS_V2``)."""
    key = (_ALIASES.get(variant, variant), int(m), int(n), int(k))
    table = SHAPE_PRESETS_V2 if version == 2 else SHAPE_PRESETS
    if key not in table:
        raise ValueError(f"no shape preset for {key} (have {sorted(table)})")
    e = table[key]
    sp = replace(Mxfp6GemmSpec(), **{**e["spec"], "m": m, "n": n, "k": k, "elem_fmt": elem_fmt})
    if with_levers:
        sp = replace(sp, dlevers=str(e["levers"]))
    ok, why = validate_spec(sp)
    if not ok:  # every entry is validated by the tests; a failure here means the knob space moved under it
        raise ValueError(f"shape preset {key} no longer validates: {why}")
    return sp


def shape_levers(variant: str, m: int, n: int, k: int, version: int = 1) -> str:
    table = SHAPE_PRESETS_V2 if version == 2 else SHAPE_PRESETS
    return str(table[(_ALIASES.get(variant, variant), int(m), int(n), int(k))]["levers"])
