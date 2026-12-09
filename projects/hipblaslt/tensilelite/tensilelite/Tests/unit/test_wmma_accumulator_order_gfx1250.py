# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Accumulators of the WMMAs that mfmaIter emits on gfx1250.

Complex kernels issue two WMMAs per real and imaginary accumulator: the first
writes its sum to a second accumulator and the second adds onto it into Cr or
Ci, so no WMMA writes the accumulator of the WMMA right before it.

Single-tile kernels (MIWaveTile [1,1]) whose unrolled loop body holds an even
number of WMMAs pass the running sum between ValuC and a second accumulator in
their unrolled loops, leave every unrolled loop with the sum in ValuC, and
accumulate in ValuC in place in a tail loop. FP32 kernels of that kind with
eight or more WMMAs per body issue one filler WMMA in front of the tail loop; it
multiplies two registers zeroed right before it, starts from C = 0 and writes the
second accumulator.
Kernels with one WMMA per unrolled loop body accumulate in place throughout.
gfx1251 accumulates in place in every kernel.

pytestmark = pytest.mark.unit. CPU-only; no GPU.
"""

import os
import re
from typing import Dict, List, Optional, Tuple

import pytest
import yaml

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


# A short-K FP32 kernel: MIWaveTile [1,1], MatrixInstK 4 and DepthU 32 give eight WMMAs per
# unrolled loop body, the shape with the tail-entry filler, and buffer loads keep the tail loop
# (TDM kernels fold the K tail into the unrolled loop). K = 20 is below DepthU, so a tile runs
# no unrolled loop iteration and its first WMMAs are the filler and the tail loop.
def _tailEntryConfig() -> dict:
    fork = [
        {"MatrixInstruction": [[16, 16, 4, 1, 1, 1, 1, 1, 1]]},
        {"DepthU": [32]},
        {"TransposeLDS": [-1]},
        {"LdsPadA": [-1]},
        {"LdsPadB": [-1]},
        {"StaggerU": [0]},
        {"ScheduleIterAlg": [4]},
        {"TDMInst": [0]},
        {"PrefetchLocalRead": [1]},
        {"PrefetchGlobalRead": [2]},
        {"GlobalSplitU": [1]},
        {"1LDSBuffer": [0]},
        {"WavefrontSize": [32]},
    ]
    problem = {
        "OperationType": "GEMM", "DataType": "s", "DestDataType": "s", "ComputeDataType": "s",
        "HighPrecisionAccumulate": False, "TransposeA": True, "TransposeB": False,
        "UseBeta": True, "Batched": True,
    }
    return {
        "GlobalParameters": {"PrintLevel": 0},
        "BenchmarkProblems": [[problem, {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": fork,
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [128, 128, 1, 20]}]}],
        }]],
    }


_SET = re.compile(r"^\s*\.set\s+(vgpr\w+)\s*,\s*(\S+)\s*$")
_INSTRUCTION = re.compile(r"^\s*([a-z][a-z0-9_]*)\s+([^/]*?)\s*(?://.*)?$")
# Instructions whose first operand is not a VGPR they write.
_NO_VGPR_DST = re.compile(r"^(s_|v_cmp|v_readfirstlane|v_readlane|\S*_store|ds_write|tensor_|buffer_wbl2|global_wb)")
_LABEL = re.compile(r"^label_\w+:")


def _value(expr: str, sets: Dict[str, str]) -> int:
    """Value of a register expression such as vgprValuA_X0_I0+0+1, with the .set names resolved."""
    terms = expr.replace("-", "+-").split("+")
    total = 0
    for term in (t for t in terms if t):
        sign = -1 if term.startswith("-") else 1
        term = term.lstrip("-")
        total += sign * (_value(sets[term], sets) if term in sets else int(term))
    return total


def _vgprs(operand: str, sets: Dict[str, str]) -> Optional[range]:
    """Registers of a VGPR operand (v7, v[3:4], v[vgprValuC+0:vgprValuC+0+7]); None if not a VGPR."""
    m = re.fullmatch(r"v(\d+)", operand) or re.fullmatch(r"v\[([^\]:]+)(?::([^\]]+))?\]", operand)
    if not m:
        return None
    first = _value(m.group(1), sets)
    last = _value(m.group(2), sets) if m.lastindex == 2 and m.group(2) else first
    return range(first, last + 1)


def test_tail_entry_filler_reads_only_zeroed_registers(tmp_path):
    path = tmp_path / "f32_single_tile_short_k.yaml"
    path.write_text(yaml.safe_dump(_tailEntryConfig()))
    results = emit_kernels_from_config(path, limit=1, arch="gfx1250", canonical=False,
                                       expected_fork_count=1)
    assert len(results) == 1
    name, src, err = results[0]
    assert err == 0, name
    lines = src.splitlines()
    # The last .set of a name before a line is the one the assembler uses there; the filler
    # registers are not .set names, so any definition of a name resolves the other operands.
    sets: Dict[str, str] = {}
    for m in map(_SET.match, lines):
        if m and m.group(2) != "UNDEF":
            sets[m.group(1)] = m.group(2)
    assert "s_set_vgpr_msb 0" in src and not re.search(r"s_set_vgpr_msb [^0]", src), \
        f"{name}: register numbers above 255 are not decoded here"

    fillers = [i for i, line in enumerate(lines) if _WMMA.match(line) and "filler" in line]
    assert len(fillers) == 1, f"{name}: {len(fillers)} filler WMMAs"
    fillerAt = fillers[0]
    # The filler sits in front of the tail loop, after the last WMMA of the unrolled loops.
    tailBegin = next(i for i, line in enumerate(lines) if _TAIL_BEGIN.match(line))
    assert fillerAt < tailBegin, name
    assert not any(_WMMA.match(line) or _LABEL.match(line) for line in lines[fillerAt + 1:tailBegin]), name
    dst, a, b, c = _operands(_WMMA.match(lines[fillerAt]).group(2))[:4]
    assert not _isValuC(dst), f"{name}: the filler writes ValuC"
    assert c.split()[0] == "0", f"{name}: the filler reads C from {c}"
    assert a == b, f"{name}: {a} {b}"
    zeros = set(_vgprs(a, sets))
    # The straight-line code in front of the filler zeroes its A and B registers: control can
    # only enter that code at its label, so the filler reads zeros on every path, also when a
    # tile runs no unrolled loop iteration (K = 20 < DepthU).
    blockStart = max(i for i in range(fillerAt) if _LABEL.match(lines[i]))
    zeroed, writers = set(), []
    for i, line in enumerate(lines):
        m = _INSTRUCTION.match(line)
        if not m or _NO_VGPR_DST.match(m.group(1)):
            continue
        ops = _operands(m.group(2))
        for operand in (ops[:4] if _WMMA.match(line) else ops[:1]):
            regs = _vgprs(operand.split()[0], sets)
            if regs and set(regs) & zeros and i != fillerAt:
                writers.append(i)
                assert m.group(1) == "v_mov_b32" and ops[1] == "0" and blockStart < i < fillerAt, \
                    f"{name}: line {i} uses a filler operand register: {line.strip()}"
                zeroed |= set(regs)
    assert zeroed == zeros and len(writers) == len(zeros), f"{name}: {sorted(zeroed)} of {sorted(zeros)}"


@pytest.mark.parametrize("config", ["bufferload", "cgemm"])
def test_gfx1251_accumulates_in_place(config):
    from toolchain_test_helpers import shared_isa_info_map_or_skip

    shared_isa_info_map_or_skip("gfx1251")
    emitted = emit_kernels_from_config(_CONFIGS[config], limit=4, arch="gfx1251", canonical=False)
    assert emitted, config
    for name, src, err in emitted:
        assert err == 0, name
        wmmas = _wmmas(src)
        assert wmmas, name
        notInPlace = [w for w in wmmas if w[1] not in (w[0], "0")]
        assert not notInPlace, f"{config}/{name}: {len(notInPlace)} WMMAs do not accumulate in place"
        assert not any("filler" in w[2] or "second accumulator" in w[2] for w in wmmas), name
