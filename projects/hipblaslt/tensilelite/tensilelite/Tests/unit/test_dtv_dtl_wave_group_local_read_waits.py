# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DirectToVgprA + DirectToLds B with wave groups along N: every MFMA waits for the ds_read of its operands."""

import os
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "characterization",
    "_codegen",
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "dtva_dtlb_wave_group_n.yaml",
)


def _split(expr):
    """``vgprValuB_X1_I0+0+3`` -> (``vgprValuB_X1_I0``, 3); ``24`` -> ("", 24)."""
    terms = [term.strip() for term in expr.split("+")]
    return "+".join(t for t in terms if not t.isdigit()), sum(int(t) for t in terms if t.isdigit())


def _registers(text):
    """VGPRs an operand list names, as (symbol, offset) pairs; plain numbers use the symbol ""."""
    result = set()
    for lo, hi in re.findall(r"\bv\[([^\]:]+):([^\]]+)\]", text):
        (name, first), (_, last) = _split(lo), _split(hi)
        result.update((name, i) for i in range(first, last + 1))
    for single in re.findall(r"\bv\[([^\]:]+)\]", text):
        result.add(_split(single))
    result.update(("", int(n)) for n in re.findall(r"\bv(\d+)\b", text))
    return result


def _mfmas_reading_pending_lds(body):
    """MFMAs that read a VGPR written by a ds_read that no lgkmcnt wait has retired yet.

    Every ds_ instruction takes one lgkmcnt slot in issue order; ``s_waitcnt lgkmcnt(n)``
    retires all but the newest ``n``.
    """
    pending = []
    hazards = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("ds_"):
            operands = line.split(None, 1)
            reads = line.startswith("ds_read") and len(operands) > 1
            pending.append(_registers(operands[1].split(",", 1)[0]) if reads else set())
        elif line.startswith("s_waitcnt"):
            wait = re.search(r"lgkmcnt\((\d+)\)", line)
            if wait:
                count = int(wait[1])
                pending = pending[-count:] if count else []
            elif re.match(r"s_waitcnt\s+0\b", line):
                pending = []
        elif line.startswith("v_mfma") and "," in line:
            sources = _registers(line.split(",", 1)[1].split("//", 1)[0])
            if any(sources & registers for registers in pending):
                hazards.append(line)
    return hazards


def test_dtva_dtlb_wave_group_n_mfmas_wait_for_local_reads():
    """The DirectToVgpr global reads are scheduled ahead of the DirectToLds loads and push the
    1LDSBuffer sync (lgkmcnt(0) + s_barrier) past the first MFMAs of the next sub-iteration, so
    the local read wait of that sub-iteration cannot be skipped. Without it those MFMAs read the
    B registers of the prefetched ds_read before it lands, which gives a few wrong elements per
    run on gfx950."""
    results = emit_kernels_from_config(_CONFIG, limit=1, arch="gfx950")
    assert len(results) == 1, "no kernel for DirectToVgprA + DirectToLds B with MIWaveGroup [1, 4]"
    base, source, error = results[0]
    assert error == 0, base
    loop = source[source.index("label_LoopBeginL:") : source.index("label_LoopEndL:")]
    assert "v_mfma" in loop and "ds_read" in loop, base
    # The loop body repeats, so reads at its end are still in flight at its start.
    hazards = _mfmas_reading_pending_lds(loop + loop)
    assert not hazards, f"{base}: MFMAs read ds_read results with no lgkmcnt wait: {hazards[:3]}"
