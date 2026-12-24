# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Accumulators of the WMMAs that mfmaIter emits on gfx1250.

Complex kernels issue two WMMAs per real and imaginary accumulator: the first
writes its sum to a second accumulator and the second adds onto it into Cr or
Ci, so no WMMA writes the accumulator of the WMMA right before it.

Single-tile kernels (MIWaveTile [1,1]) whose unrolled loop body holds an even
number of WMMAs pass the running sum between ValuC and a second accumulator in
their unrolled loops, leave every unrolled loop with the sum in ValuC, and
accumulate in ValuC in place in a tail loop.
Kernels with one WMMA per unrolled loop body accumulate in place throughout.

pytestmark = pytest.mark.unit. CPU-only; no GPU.
"""

import os
import re
from typing import List, Tuple

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_HERE = os.path.dirname(__file__)
_DESIGNED = os.path.join(_HERE, "characterization", "_codegen", "data", "test_data", "_designed", "gfx1250")
_CONFIGS = {
    # MX FP8 Stream-K kernel with MIWaveTile [1,1], two WMMAs per unrolled loop body.
    "streamk": os.path.join(_DESIGNED, "streamk.yaml"),
    # Half-precision kernel with MIWaveTile [1,1] and buffer loads.
    "bufferload": os.path.join(_HERE, "..", "common", "gemm", "gfx12", "buffer_load_store.yaml"),
    # FP4 TDM kernels: MIWaveTile [1,1] with one WMMA per unrolled loop body, and [2,2].
    "datamover": os.path.join(_DESIGNED, "datamover.yaml"),
    # Complex single-precision kernels.
    "cgemm": os.path.join(_HERE, "..", "common", "gemm", "gfx12", "cgemm_gfx1250.yaml"),
}
_WMMA = re.compile(r"^\s*(v_wmma_\S+|v_swmmac_\S+)\s+([^/]*?)\s*(?://(.*))?$")
_TAIL_BEGIN = re.compile(r"^label_TailLoopBegin\w*:")
_TAIL_END = re.compile(r"^label_TailLoopEnd\w*:")
# A label or a branch: control may leave or enter the straight-line code here.
_BOUNDARY = re.compile(r"^\s*(label_\w+:|s_branch\b|s_cbranch_\w+)")

# (destination, C operand, comment, in the tail loop) of a WMMA
Wmma = Tuple[str, str, str, bool]


def _operands(text: str) -> List[str]:
    """Top-level comma-separated operands of an instruction."""
    ops, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "["
        depth -= ch == "]"
        if ch == "," and depth == 0:
            ops.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return ops + [cur.strip()] if cur.strip() else ops


def _wmmas(src: str) -> List[Wmma]:
    """Every WMMA of src, in program order."""
    out, inTail = [], False
    for line in src.splitlines():
        if _TAIL_BEGIN.match(line):
            inTail = True
        elif _TAIL_END.match(line):
            inTail = False
        m = _WMMA.match(line)
        if m:
            ops = _operands(m.group(2))
            # The C operand may carry operand modifiers such as matrix_a_reuse.
            out.append((ops[0], ops[3].split()[0] if len(ops) > 3 else "", m.group(3) or "", inTail))
    return out


def _isValuC(operand: str) -> bool:
    return operand.startswith("v[vgprValuC")


def _unrolledLoopExits(src: str) -> List[Wmma]:
    """The last WMMA before each label or branch, outside the tail loop.

    Control leaves an unrolled loop body only at a label or a branch, so these
    are the WMMAs whose result is the running sum when an unrolled loop is left.
    """
    out, pending, inTail = [], None, False
    for line in src.splitlines():
        if _TAIL_BEGIN.match(line):
            inTail = True
        elif _TAIL_END.match(line):
            inTail = False
        m = _WMMA.match(line)
        if m:
            ops = _operands(m.group(2))
            cOperand = ops[3].split()[0] if len(ops) > 3 else ""
            pending = None if inTail else (ops[0], cOperand, m.group(3) or "", False)
        elif pending is not None and _BOUNDARY.match(line):
            out.append(pending)
            pending = None
    return out + ([pending] if pending is not None else [])


def _sameAccumulatorPairs(wmmas: List[Wmma]) -> List[int]:
    """Indices of WMMAs that write the accumulator of the WMMA before them."""
    return [i for i in range(1, len(wmmas)) if wmmas[i][0] == wmmas[i - 1][0]]


@pytest.fixture(scope="module", params=sorted(_CONFIGS))
def kernels(request):
    return request.param, emit_kernels_from_config(_CONFIGS[request.param], limit=4, arch="gfx1250",
                                                   canonical=False)


@pytest.mark.parametrize("kernels", ["cgemm"], indirect=True)
def test_consecutive_complex_wmmas_write_different_accumulators(kernels):
    config, emitted = kernels
    assert emitted, config
    for name, src, err in emitted:
        assert err == 0, name
        wmmas = _wmmas(src)
        assert wmmas, name
        same = _sameAccumulatorPairs(wmmas)
        assert not same, f"{config}/{name}: {len(same)} WMMAs write the accumulator of the WMMA before them"


@pytest.mark.parametrize("kernels", ["cgemm"], indirect=True)
def test_complex_pairs_add_onto_the_second_accumulator(kernels):
    _, emitted = kernels
    assert emitted
    for name, src, _ in emitted:
        wmmas = _wmmas(src)
        firsts = [i for i, w in enumerate(wmmas) if "into the second accumulator" in w[2]]
        assert len(firsts) * 2 == len(wmmas), name
        for i in firsts:
            assert i + 1 < len(wmmas), name
            dst, c, _, _ = wmmas[i]
            nextDst, nextC, nextComment, _ = wmmas[i + 1]
            assert "from the second accumulator" in nextComment, f"{name}: WMMA {i + 1}"
            assert nextC == dst and nextDst == c, f"{name}: WMMA {i + 1} does not add onto WMMA {i}"


@pytest.mark.parametrize("kernels", ["streamk", "bufferload"], indirect=True)
def test_unrolled_loops_alternate_accumulators(kernels):
    config, emitted = kernels
    assert emitted, config
    for name, src, err in emitted:
        assert err == 0, name
        wmmas = _wmmas(src)
        unrolled = [w for w in wmmas if not w[3]]
        tail = [w for w in wmmas if w[3]]
        assert unrolled, name
        same = _sameAccumulatorPairs(unrolled)
        assert not same, f"{config}/{name}: {len(same)} WMMAs write the accumulator of the WMMA before them"
        accumulators = {w[0] for w in unrolled}
        assert len(accumulators) == 2 and any(_isValuC(a) for a in accumulators), \
            f"{config}/{name}: {sorted(accumulators)}"
        exits = _unrolledLoopExits(src)
        assert exits, name
        assert all(_isValuC(w[0]) for w in exits), \
            f"{config}/{name}: an unrolled loop is left with the sum outside ValuC"
        assert all(w[0] == w[1] and _isValuC(w[0]) for w in tail), \
            f"{config}/{name}: the tail loop does not accumulate in ValuC in place"
        assert not any("filler" in w[2] for w in wmmas), name


@pytest.mark.parametrize("kernels", ["datamover"], indirect=True)
def test_one_wmma_per_iteration_accumulates_in_place(kernels):
    config, emitted = kernels
    assert emitted, config
    for name, src, err in emitted:
        assert err == 0, name
        wmmas = _wmmas(src)
        assert wmmas, name
        # A zero C operand starts the sum (first loop iteration).
        notInPlace = [i for i, w in enumerate(wmmas) if w[1] not in (w[0], "0")]
        assert not notInPlace, f"{config}/{name}: {len(notInPlace)} WMMAs do not accumulate in place"
        assert not any("filler" in w[2] for w in wmmas), name
