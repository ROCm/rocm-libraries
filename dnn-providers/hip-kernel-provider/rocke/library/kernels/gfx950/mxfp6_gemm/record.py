# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Record presets (record7) of the gfx950 MXFP6 GEMM at the record shape 4096 x 4096 x 65536.

``gemm.PRESETS`` / ``library.py`` are unchanged; these presets add the record7 knobs (all default-off in ``gemm.py``):

* AID-aware CTA maps. MI355X in SPX: the hardware dispatches CTA ``wg`` to XCD ``wg % 8``; XCDs 0-3 sit on one AID (IOD),
  4-7 on the other; in NPS1 memory is homed per 8 KiB granule (bit 13 XOR a per-2-MiB-page flag), so no CTA map makes
  operand traffic AID-local. What the map controls is how the readers of each operand panel split over the two AIDs.
  The mixed kernel (canonical A through the line ring) runs fastest when every A row panel is read by one XCD of each
  AID (``xcd_perm`` "02571346"); the full-preshuffled kernel's default map (both readers of an A panel on one AID) is
  already its best.
* ``cta_queue="xcd"``: the same maps placement-independently (per-XCD work queues by hardware XCC id), for launches
  whose CTA placement may differ from the round-robin dispatch (an extra kernel argument ``q``).
* Accumulation orders that keep every accumulator's K order (USO): ``mma_tserp``, ``mma_order``, ``m_outer``.

``record_spec(name, fmt)`` builds a preset; ``RECORD_LEVERS[name]`` are its direct-compiler levers.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict

from .gemm import PRESET_LEVERS, PRESETS, Mxfp6GemmSpec

#: XCD -> slot permutation of the 4x8 block map: every A row panel's two reader XCDs sit on different AIDs, every B
#: column panel's four readers two per AID (record7 b4 class c48_x22)
XCD_PERM_A_CROSS = "02571346"

RECORD_PRESETS: Dict[str, Dict[str, object]] = {
    # full-preshuffled (A and B pre-shuffled c0c1 images): best_v6
    "full_v6": dict(PRESETS["best_v6"]),
    # mixed (canonical activations, pre-shuffled weights): best_mixed
    "mixed": dict(PRESETS["best_mixed"]),
    # ... with the A-cross-AID map
    "mixed_x22": {**PRESETS["best_mixed"], "xcd_perm": XCD_PERM_A_CROSS},
    # ... + odd K tiles in reversed MFMA order (with the zeroagpr lever)
    "mixed_x22_tz": {**PRESETS["best_mixed"], "xcd_perm": XCD_PERM_A_CROSS, "mma_tserp": True},
    # the placement-independent form of the mixed map (kernel argument q)
    "mixed_x22_queue": {**PRESETS["best_mixed"], "xcd_perm": XCD_PERM_A_CROSS, "cta_queue": "xcd"},
    "full_v6_queue": {**PRESETS["best_v6"], "cta_queue": "xcd"},
}

RECORD_LEVERS: Dict[str, str] = {
    "full_v6": PRESET_LEVERS["best_v6"],
    "mixed": PRESET_LEVERS["best_mixed"],
    "mixed_x22": PRESET_LEVERS["best_mixed"],
    "mixed_x22_tz": PRESET_LEVERS["best_mixed"] + ",zeroagpr",
    "mixed_x22_queue": PRESET_LEVERS["best_mixed"],
    "full_v6_queue": PRESET_LEVERS["best_v6"],
}

#: the v7 packages: variant name -> preset
RECORD_V7: Dict[str, str] = {"full-preshuffled": "full_v6", "mixed": "mixed_x22"}

# record8: the hipBLASLt comboAS3W_natural ports (gemm.py record8 knobs + direct-compiler levers mfmaalign / accearly).
#: their read stream (the in-tile order c0c1p48, 16-byte pieces A / B alternating every 2 MFMAs from slot 3) + the merged
#: end-of-tile wait + the t4 epilogue overlapped with the last tile + sc1 C stores + sc0 operand loads (full-preshuffled)
_V8_FULL = {"swap_ab": True, "epi_t4": True, "epi_inter": True, "store_sc1": True, "acq_slot": -1, "acq_last": True,
            "operand_layout": "c0c1p48", "read_unit": "piece", "read_order": "ab", "read_every": 2, "read_delay": 3,
            "dtl_aux": 1}
#: mixed: the t4 epilogue (A-fragment-outer order) + sc1 + the merged wait + B in the paired-plane order c0c1p, reads
#: from MFMA slot 1 (bubble loop round 2: read_delay 2)
_V8_MIXED = {"swap_ab": True, "epi_t4": True, "epi_inter": True, "m_outer": True, "store_sc1": True, "acq_slot": -1,
             "acq_last": True, "operand_layout": "c0c1p", "read_delay": 2}
RECORD_PRESETS.update({
    "full_v8": {**PRESETS["best_v6"], **_V8_FULL},
    "mixed_v8": {**PRESETS["best_mixed"], "xcd_perm": XCD_PERM_A_CROSS, **_V8_MIXED},
})
RECORD_LEVERS.update({
    "full_v8": PRESET_LEVERS["best_v6"] + ",accearly",
    "mixed_v8": PRESET_LEVERS["best_mixed"] + ",accearly",
})
#: record8 stage 3: the rotating per-stream bases (64-bit base advanced in place, inline-zero soffset, tight records)
#: with comboAS3W's acquire form and the D, R, R, - read motif; levers: loop-invariant descriptor words hoisted, quad
#: SRD pointers, and the MFMA fetch-block padding taken from SALU encodings (mfmapad)
_V8_ROT = {"dtl_soff0": True, "dtl_rot": True, "rot_gap": 1, "dtl_spread": 4, "dtl_delay": 1, "acq_slot": -1,
           "acq_last": True, "sc_read_gap": 2, "tile_lgkm0": False, "read_pattern": "dtl2", "store_nrec": "exact"}
#: the AID-placed form (operands in the 64 GiB contiguous arena: page24 layout, row shift 64 KiB; kernel argument aidc)
_V8_PLACED = {"aid_place": True, "aid_addr": "page24", "aid_rowoff": 1, "unroll": 8}
RECORD_PRESETS.update({
    "full_v8r": {**RECORD_PRESETS["full_v8"], **_V8_ROT},
    "full_v8p": {**RECORD_PRESETS["full_v8"], **_V8_ROT, **_V8_PLACED},
})
RECORD_LEVERS.update({
    "full_v8r": RECORD_LEVERS["full_v8"] + ",licm,rsrcnomask,rsrcphi,mfmapad,redmov",
    "full_v8p": RECORD_LEVERS["full_v8"] + ",licm,rsrcnomask,rsrcphi,mfmapad,redmov",
})
#: the v8 packages: (variant, format) -> preset (a variant / format where no record8 knob set beat v7 ships the v7
#: preset); the full-preshuffled packages ship the placed kernel (full_v8p, run by the start-up policy) and the plain
#: fallback (RECORD_V8_FALLBACK)
RECORD_V8: Dict[tuple, str] = {("full-preshuffled", "e2m3"): "full_v8p", ("full-preshuffled", "e3m2"): "full_v8p",
                               ("mixed", "e2m3"): "mixed_v8", ("mixed", "e3m2"): "mixed_v8"}
RECORD_V8_FALLBACK: Dict[tuple, str] = {("full-preshuffled", "e2m3"): "full_v8r", ("full-preshuffled", "e3m2"): "full_v8r"}


def record_spec(name: str, fmt: str = "e2m3", **over) -> Mxfp6GemmSpec:
    """The record preset ``name`` at 4096 x 4096 x 65536 in element format ``fmt`` (+ overrides)."""
    if name not in RECORD_PRESETS:
        raise ValueError(f"unknown record preset {name!r} (expected one of {tuple(RECORD_PRESETS)})")
    return replace(Mxfp6GemmSpec(), **{**RECORD_PRESETS[name], "elem_fmt": fmt, **over})
