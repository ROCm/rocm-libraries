# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DirectToVgpr under ForceUnrollSubIter: every sub-tile iteration reads the loaded K step and waits for it."""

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
    "dtv_force_unroll_subiter.yaml",
)


def _symbols(source):
    """Value of each VGPR symbol from its first ``.set vgpr<Name>, <expr>`` (a sum of numbers and
    earlier symbols, e.g. ``vgprG2LA_BASE+16``)."""
    raw = {}
    for name, expr in re.findall(r"^\.set (vgpr\w+), ([\w+ ]+?)\s*(?://.*)?$", source, re.M):
        raw.setdefault(name, expr)
    symbols = {}
    for _ in range(len(raw)):
        for name, expr in raw.items():
            terms = [term.strip() for term in expr.split("+")]
            if name not in symbols and all(t.isdigit() or t in symbols for t in terms):
                symbols[name] = sum(int(t) if t.isdigit() else symbols[t] for t in terms)
    return symbols


def _resolve(expr, symbols):
    terms = [term.strip() for term in expr.split("+")]
    return sum(symbols[t] if t in symbols else int(t) for t in terms)


def _registers(text, symbols, prefix=""):
    """VGPR numbers of the ``v[...]`` operands in ``text`` whose expression starts with ``prefix``."""
    result = set()
    for lo, hi in re.findall(r"\bv\[([^\]:]+):([^\]]+)\]", text):
        if lo.startswith(prefix):
            result.update(range(_resolve(lo, symbols), _resolve(hi, symbols) + 1))
    for single in re.findall(r"\bv\[([^\]:]+)\]", text):
        if single.startswith(prefix):
            result.add(_resolve(single, symbols))
    return result


def _sources(line):
    return line.split(",", 1)[1].split("//", 1)[0]


def _dtv_reads_without_data(source, loop, symbols):
    """MFMA reads of DirectToVgpr (G2LA) registers that no global load of the kernel writes."""
    loaded = set()
    for line in source.splitlines():
        if line.startswith("buffer_load") and " lds" not in line.split("//", 1)[0]:
            loaded |= _registers(line.split(",", 1)[0], symbols)
    return [line for line in loop.splitlines()
            if line.startswith("v_mfma") and _registers(_sources(line), symbols, "vgprG2LA") - loaded]


def _dtv_reads_in_flight(body, symbols):
    """MFMAs that read a register whose global load no vmcnt wait has retired yet."""
    pending = []
    hazards = []
    for line in body.splitlines():
        code = line.split("//", 1)[0]
        if line.startswith(("buffer_load", "global_load")):
            pending.append(set() if " lds" in code else _registers(code.split(",", 1)[0], symbols))
        elif line.startswith(("buffer_store", "global_store")):
            pending.append(set())
        elif line.startswith("s_waitcnt"):
            wait = re.search(r"vmcnt\((\d+)\)", code)
            if wait:
                count = int(wait[1])
                pending = pending[-count:] if count else []
            elif re.match(r"s_waitcnt\s+0\b", code):
                pending = []
        elif line.startswith("v_mfma") and "," in code:
            if any(_registers(_sources(line), symbols) & registers for registers in pending):
                hazards.append(line)
    return hazards


def test_dtv_force_unroll_subiter_reads_the_loaded_k_step():
    """With DepthU == MatrixInstK the unroll holds one K step, split into four sub-tile iterations
    (ForceUnrollSubIter). All of them must read the DirectToVgpr registers of that K step, and the
    first one already needs the whole set of DirectToVgpr loads, since it consumes half of the
    operand's blocks."""
    results = emit_kernels_from_config(_CONFIG, limit=1, arch="gfx950")
    assert len(results) == 1
    base, source, error = results[0]
    assert error == 0, base
    symbols = _symbols(source)
    assert "vgprG2LA" in symbols, base
    loop = source[source.index("label_LoopBeginL:") : source.index("label_LoopEndL:")]
    empty = _dtv_reads_without_data(source, loop, symbols)
    assert not empty, f"{base}: MFMAs read DirectToVgpr registers that no load fills: {empty[:3]}"
    # The loop body repeats, so loads at its end are still in flight at its start.
    early = _dtv_reads_in_flight(loop + loop, symbols)
    assert not early, f"{base}: MFMAs read DirectToVgpr registers before their load is waited for: {early[:3]}"
