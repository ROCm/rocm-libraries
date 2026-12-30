# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for PrefetchGL2Write (Components/GL2WritePrefetch.py): the reject reasons, the auto rule, the resolution
of the input -1 and the names; and the touches of whole launches, run on the emitted code of each work-group from the
kernel's entry to the end of its unroll and no-load loops and compared with the rule. CPU only."""

import random
import re
import struct
from math import ceil

import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Components import GL2WritePrefetch

from emit_test_helpers import emit_asm
from toolchain_test_helpers import copy_isa_info_map

pytestmark = pytest.mark.unit

LINE = 256
M32, M64 = (1 << 32) - 1, (1 << 64) - 1


def _rejectState(isa=(12, 5, 0), **overrides):
    pt = {"IndexAssignmentsA": [3, 0, 2], "IndexAssignmentsB": [3, 1, 2], "DestDataType": DataType("b"),
          "DataTypeA": DataType("b"), "DataTypeB": DataType("b"), "GroupedGemm": False, "SupportUserArgs": True,
          "Sparse": 0, "FusedA2A": "Disabled"}
    state = {"enableTDMA": True, "enableTDMB": True, "PrefetchGlobalRead": 2, "TileProcessingStrategy": "None",
             "GlobalSplitU": 1, "UseSubtileImpl": False, "UseLoopModel": False, "AdaptiveGemmNTAB": 0,
             "MacroTile0": 128, "ClusterDim": [2, 1], "HalfPLR": 0, "_HalfPLR": 0, "ClusterBarrier": True,
             "InitCIterWmma": 1, "ProblemType": pt}
    for key, value in overrides.items():
        (pt if key in pt else state)[key] = value
    return isa, state


@pytest.mark.parametrize("isa, overrides, reason", [
    ((12, 5, 0), {}, None),
    ((12, 5, 1), {}, "requires gfx1250"),
    ((12, 5, 0), {"TileProcessingStrategy": "DataParallel"}, None),
    ((12, 5, 0), {"TileProcessingStrategy": "StreamK"}, None),
    ((12, 5, 0), {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"}, "static"),
    ((12, 5, 0), {"TileProcessingStrategy": "StreamK", "WorkAssignment": "Hybrid"}, "static"),
    ((12, 5, 0), {"TileProcessingStrategy": "StreamK", "StreamKAtomic": 1}, "StreamKAtomic"),
    ((12, 5, 0), {"TileProcessingStrategy": "StreamK", "ReuseAcrossPersistent": 1}, "ReuseAcrossPersistent"),
    ((12, 5, 0), {"GlobalSplitU": 2}, "compile-time GlobalSplitU > 1"),
    ((12, 5, 0), {"enableTDMB": False}, "tensor loads of A and B"),
    ((12, 5, 0), {"PrefetchGlobalRead": 0}, "ahead of the unroll loop"),
    ((12, 5, 0), {"IndexAssignmentsA": [0, 3, 2], "IndexAssignmentsB": [1, 3, 2]}, None),   # NT
    ((12, 5, 0), {"DestDataType": DataType("z")}, None),
    ((12, 5, 0), {"GroupedGemm": True}, "GroupedGemm"),
    ((12, 5, 0), {"SupportUserArgs": False}, "SupportUserArgs"),
    ((12, 5, 0), {"Sparse": 1}, None),
    ((12, 5, 0), {"FusedA2A": "A2AGemm"}, "FusedA2A"),
    ((12, 5, 0), {"UseSubtileImpl": True}, "default unroll loop"),
    ((12, 5, 0), {"UseLoopModel": True}, "default unroll loop"),
    ((12, 5, 0), {"AdaptiveGemmNTAB": 1}, "one unroll loop"),
    ((12, 5, 0), {"_HalfPLR": 3}, None),
    ((12, 5, 0), {"_HalfPLR": 1, "InitCIterWmma": 0}, "split by wave"),
    # the work-groups that share a 256 B line of D must be in one cluster; without clusters none may
    ((12, 5, 0), {"ClusterDim": [1, 1]}, None),
    ((12, 5, 0), {"MacroTile0": 64, "ClusterDim": [1, 1]}, "in one cluster"),
    ((12, 5, 0), {"MacroTile0": 64}, None),
    ((12, 5, 0), {"MacroTile0": 64, "ClusterDim": [1, 4]}, "in one cluster"),
    ((12, 5, 0), {"MacroTile0": 192, "ClusterDim": [1, 2]}, "in one cluster"),
    ((12, 5, 0), {"MacroTile0": 192, "ClusterDim": [4, 1]}, None),
    ((12, 5, 0), {"MacroTile0": 128, "DestDataType": DataType("f8"), "ClusterDim": [1, 2]}, "in one cluster"),
    ((12, 5, 0), {"MacroTile0": 32, "DestDataType": DataType("s"), "ClusterDim": [2, 1]}, None),
    ((12, 5, 0), {"TemporalHintD": 1}, "non-temporal in GL2"),
    ((12, 5, 0), {"TemporalHintD": 3}, None),
    ((12, 5, 0), {"NonTemporalD": 3}, None),   # a scope
])
def test_reject_reason(isa, overrides, reason):
    isa, state = _rejectState(isa, **overrides)
    got = GL2WritePrefetch.rejectReason(state, isa)
    assert got is None if reason is None else reason in got


@pytest.mark.parametrize("value, overrides, mtypeNC, expected, rejected", [
    (-1, {}, False, 1, False), (0, {}, False, 0, False), (1, {}, False, 1, False),
    # where unsupported: auto off, 1 rejected
    (-1, {"TemporalHintD": 1}, False, 0, False), (1, {"TemporalHintD": 1}, False, 1, True),
    # without clusters; other data types; NN, TT and NT
    (-1, {"ClusterDim": [1, 1]}, False, 1, False),
    (-1, {"DataTypeA": DataType("h"), "DataTypeB": DataType("h"), "DestDataType": DataType("h")}, False, 1, False),
    (-1, {"DataTypeA": DataType("f8"), "DataTypeB": DataType("f8"), "DestDataType": DataType("s")}, False, 1, False),
    (-1, {"IndexAssignmentsA": [0, 3, 2]}, False, 1, False), (-1, {"IndexAssignmentsB": [1, 3, 2]}, False, 1, False),
    (-1, {"IndexAssignmentsA": [0, 3, 2], "IndexAssignmentsB": [1, 3, 2]}, False, 1, False),
    (-1, {"HalfPLR": 3}, False, 1, False),
    # supported, but not taken by auto: gfx1250-strict
    (-1, {}, True, 0, False), (1, {}, True, 1, False),
])
def test_resolve(value, overrides, mtypeNC, expected, rejected):
    """-1 is an input only: resolve() turns it into 1 where the auto rule takes the kernel, else into 0; 1 stays, with
    the reason it cannot be generated."""
    isa, state = _rejectState(**dict(overrides, PrefetchGL2Write=value))
    reason = GL2WritePrefetch.resolve(state, isa, mtypeNC)
    assert state["PrefetchGL2Write"] == expected and (reason is not None) == rejected


# --- emitted kernels -------------------------------------------------------------------------------------------


def _params(gfx1250_iim, mi=None, **overrides):
    """A TN BF16 gfx1250 kernel with tensor loads of A and B, tiles of 128 x 128, DepthU 64, PrefetchGlobalRead 2, 4
    waves and clusters of 2 x 1 whose work-group ids are final at entry."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa = gfxToIsa("gfx1250")
    mi = mi or [16, 16, 32, 1, 1, 4, 4, 2, 2]
    problemType = {
        "OperationType": "GEMM", "DataType": "B", "MacDataTypeA": "B", "MacDataTypeB": "B",
        "DestDataType": "B", "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True, "Batched": True,
        "MXBlockA": 0, "MXBlockB": 0,
    }
    problemType.update(overrides.pop("ProblemType", {}))
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 8, 1], "WavefrontSize": 32, "DepthU": 64,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
        "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1,
        "LocalReadVectorWidth": -1, "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3, "LDSTrInst": False,
        "StreamK": 0, "StreamKForceDPOnly": 0, "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": False, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
        "TDMFuse": 0, "TDMSplit": False, "InitCIterWmma": -1, "PrefetchGL2Entry": -1, "PrefetchGL2Write": -1,
        "ClusterDim": [2, 1], "ClusterAIDMapping": -1, "SuppressNoLoadLoop": False,
    }
    params.update(overrides)
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], gfx1250_iim))
    return params


def _emit(gfx1250_iim, assembler, **overrides):
    """(solution, assembly text) of the _params kernel."""
    sol, asm = emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, **overrides))
    assert asm, "rejected: %s" % sol.get("RejectReason", "?")
    return sol, asm


def _name(asm):
    return re.search(r"^\.amdhsa_kernel (\S+)", asm, re.M).group(1)


def _touches(asm):
    return re.findall(r"^\s*global_atomic_add_u32 ", asm, re.M)


# No block at entry: with a cluster remap, as the work-group ids are not final there, and without clusters.
_REMAP = {"ClusterAIDMapping": -2}
_NO_CLUSTERS = {"ClusterDim": [1, 1]}
_NN = {"ProblemType": {"TransposeA": False}, "LDSTrInst": True}


def test_auto_is_on_where_supported_and_off_elsewhere(gfx1250_iim, assembler, capsys):
    """-1 gives the kernel of 1 where auto takes it, named PGLW1; where work-groups that are not in one cluster share a
    line of D, the kernel of 0, which has neither the touches nor the name; there 1 is rejected."""
    for overrides in ({}, _REMAP, _NN, _NO_CLUSTERS, _SHAPES["d_4_bytes"], _SHAPES["mx"]):
        on = _emit(gfx1250_iim, assembler, PrefetchGL2Write=1, **overrides)[1]
        assert _touches(on) and "_PGLW1_" in _name(on) and _emit(gfx1250_iim, assembler, **overrides)[1] == on
    for overrides, reason in ((dict(_mi(2, 4), **_NO_CLUSTERS), "in one cluster"),
                              (dict(_mi(2, 4), ClusterDim=[1, 2]), "in one cluster")):
        off = _emit(gfx1250_iim, assembler, PrefetchGL2Write=0, **overrides)[1]
        assert not _touches(off) and "PGLW" not in off and _emit(gfx1250_iim, assembler, **overrides)[1] == off
        capsys.readouterr()
        sol, asm = emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, PrefetchGL2Write=1, **overrides))
        assert not asm and not sol.get("Valid") and reason in capsys.readouterr().out


def test_auto_off_on_gfx1250_strict(gfx1250_iim, assembler):
    """gfx1250-strict shares gfx1250's ISA and may map memory non-coherent (its MTypeNC capability): auto resolves
    PrefetchGL2Write into 0 there, 1 stays on."""
    from tensilelite.Common.Capabilities import applyArchCapOverrides
    from tensilelite.SolutionStructs.Solution import Solution
    strict = copy_isa_info_map(gfx1250_iim)
    applyArchCapOverrides(strict, ["gfx1250-strict"])
    for iim, auto in ((gfx1250_iim, 1), (strict, 0)):
        for value, expected in ((-1, auto), (1, 1), (0, 0)):
            sol = Solution(_params(iim, PrefetchGL2Write=value), False, True, False, assembler, iim)
            assert sol["Valid"] and sol["PrefetchGL2Write"] == expected, (value, auto)


@pytest.mark.parametrize("value, overrides, expected", [
    (-1, {}, 1), (-1, {"DepthU": -1}, 1), (-1, {"TemporalHintD": 1}, 0), (1, _REMAP, 1),
])
def test_pre_derived_solution_resolves_the_input(gfx1250_iim, assembler, value, overrides, expected):
    """A solution loaded with AssignedDerivedParameters=True (--solution-pool) skips the derivation; its
    PrefetchGL2Write is resolved there as well: the value and the kernel of the derived solution."""
    from tensilelite.SolutionStructs.Solution import Solution
    derived = Solution(_params(gfx1250_iim, PrefetchGL2Write=value, **overrides), False, True, False, assembler,
                       gfx1250_iim)
    assert derived["Valid"] and derived["DepthU"] > 0 and derived["PrefetchGL2Write"] == expected
    state = dict(derived._state, PrefetchGL2Write=value, AssignedDerivedParameters=True)
    assert Solution(state, False, True, False, assembler, gfx1250_iim)["PrefetchGL2Write"] == expected
    assert bool(_touches(emit_asm(gfx1250_iim, assembler, state)[1])) == bool(expected)


def test_gfx1250_names_carry_pglw1_when_on(gfx1250_iim, assembler):
    """A gfx1250 name carries PGLW1 when the touches are in and nothing when they are not. A logic file's solution that
    holds the input -1 or lacks the key, with the raw ProblemType merge_library and geko name it with, is named as the
    library build resolves it. Other architectures leave the key out."""
    from copy import deepcopy
    from tensilelite.SolutionStructs.Naming import getKernelNameMin, getSolutionNameMin
    from tensilelite.SolutionStructs.Problem import problemTypeToEnum
    from tensilelite.SolutionStructs.Solution import Solution
    for overrides, resolved in (({}, 1), ({"TemporalHintD": 1}, 0)):
        sol = Solution(_params(gfx1250_iim, **overrides), False, True, False, assembler, gfx1250_iim)
        assert sol["Valid"] and sol["PrefetchGL2Write"] == resolved
        names = (getSolutionNameMin(sol._state, False), getKernelNameMin(sol._state, False))
        assert all(("_PGLW1_" in name) == bool(resolved) and "PGLW0" not in name for name in names), names
        pt = deepcopy(sol["ProblemType"].state)
        problemTypeToEnum(pt)
        raw = dict(sol._state, ProblemType=pt, ISA=list(sol["ISA"]))
        for loaded in (dict(raw, PrefetchGL2Write=-1), {k: v for k, v in raw.items() if k != "PrefetchGL2Write"}):
            assert (getSolutionNameMin(loaded, False), getKernelNameMin(loaded, False)) == names
        assert "PGLW" not in getSolutionNameMin(dict(sol._state, ISA=(9, 5, 0)), False)


# --- whole launches, run on the emitted code -------------------------------------------------------------------


def _signed(x):
    return x - (1 << 32) if x & 0x80000000 else x


class _Code:
    """A kernel's instructions as (mnemonic, operands, line). An operand is a number, a register ("s" or "v", first,
    count) or a name ("ttmp6", 0, 1), resolved with the .set symbols of its place."""

    def __init__(self, asm):
        self.code, self.labels, self.sgprs, symbols, target = [], {}, {}, {}, None
        self.comments = []
        for line in asm.splitlines():
            text, _, comment = map(str.strip, line.partition("//"))
            symbol = re.match(r"^\.set (\w+), (.+)$", text)
            if symbol:
                name, value = symbol.group(1), self._number(symbol.group(2), symbols)
                symbols[name] = value
                self.sgprs.setdefault(name, value)
            elif re.match(r"^label_\w+:$", text):
                self.labels[text[:-1]] = len(self.code)
            elif re.match(r"^(s|v|ds|global|buffer|tensor|flat)_\w+", text):
                mnemonic, _, rest = text.partition(" ")
                operands = [self._operand(o.split()[0], symbols) for o in rest.split(",")] if rest else []
                target = next((o for o in operands if not isinstance(o, int) and o[0].startswith("label_")), target)
                # A long branch: s_getpc_b64, the distance to the label added, s_setpc_b64.
                self.code.append((mnemonic, [target] if mnemonic == "s_setpc_b64" else operands, text))
                self.comments.append(comment)
        self.preload = int(re.search(r"kernarg_preload_length (\d+)", asm).group(1))
        self.args = [(name, int(size) // 4, int(offset) // 4) for name, size, offset in
                     re.findall(r"- \.name:\s+(\S.*?)\s*\n\s+\.size:\s+(\d+)\n\s+\.offset:\s+(\d+)", asm)]

    @staticmethod
    def _number(text, symbols):
        """The value of a sum of numbers and symbols, or None."""
        terms = [(sign, int(term, 0) if term[0].isdigit() else symbols.get(term))
                 for sign, term in re.findall(r"([+-]?)\s*(\w+)", text)]
        return None if not terms or any(x is None for _, x in terms) else sum(-x if s == "-" else x for s, x in terms)

    def _operand(self, text, symbols):
        register = re.match(r"^([sv])(?:(\d+)|\[(.+?)(?::(.+))?\])$", text)
        if register:
            kind, number, first, last = register.groups()
            # v[300-256]: s_set_vgpr_msb holds the other part.
            first, last = (x and self._number(re.sub(r"-(256|512|768)$", "", x), symbols)
                           for x in (number or first, last))
            return ("undefined", 0, 1) if first is None else (kind, first, (last or first) - first + 1)
        value = 0 if text == "0.0" else self._number(text, symbols)
        return (text, 0, 1) if value is None else value


# Of the scalar instructions the run knows: the result from SCC and the sources, and what becomes of SCC (KEEP: nothing;
# NONZERO: result != 0; CARRY: out of 32 bits; UNKNOWN: not modelled).
KEEP, NONZERO, CARRY, UNKNOWN = "keep", "nonzero", "carry", "unknown"
_SALU = {
    "mov": (lambda scc, a: a, KEEP), "cselect": (lambda scc, a, b: a if scc else b, KEEP),
    "cmov": (lambda scc, a, old: a if scc else old, KEEP), "sext_i32_i16": (lambda scc, a: (a ^ 0x8000) - 0x8000, KEEP),
    "mul_i32": (lambda scc, a, b: a * b, KEEP), "mul_hi_u32": (lambda scc, a, b: a * b >> 32, KEEP),
    "bfm": (lambda scc, a, b: (1 << (a & 31)) - 1 << (b & 31), KEEP),
    "add_u32": (lambda scc, a, b: a + b, CARRY), "addc_u32": (lambda scc, a, b: a + b + scc, CARRY),
    "sub_u32": (lambda scc, a, b: a - b, CARRY), "subb_u32": (lambda scc, a, b: a - b - scc, CARRY),
    "add_u64": (lambda scc, a, b: a + b, KEEP), "sub_u64": (lambda scc, a, b: a - b, KEEP),
    "and": (lambda scc, a, b: a & b, NONZERO), "or": (lambda scc, a, b: a | b, NONZERO),
    "xor": (lambda scc, a, b: a ^ b, NONZERO),
    "lshl": (lambda scc, a, b: a << (b & 63), NONZERO), "lshr": (lambda scc, a, b: a >> (b & 63), NONZERO),
    "bfe_u32": (lambda scc, a, b: a >> (b & 31) & (1 << (b >> 16 & 0x7f)) - 1, NONZERO),
    "abs_i32": (lambda scc, a: abs(_signed(a)), NONZERO), "ff1_i32": (lambda scc, a: (a & -a).bit_length() - 1, KEEP),
    "sub_i32": (lambda scc, a, b: a - b, UNKNOWN), "add_i32": (lambda scc, a, b: a + b, UNKNOWN),
    "min_u32": (lambda scc, a, b: min(a, b), UNKNOWN), "max_u32": (lambda scc, a, b: max(a, b), UNKNOWN),
    "min_i32": (lambda scc, a, b: min(a, b, key=_signed), UNKNOWN),
    "max_i32": (lambda scc, a, b: max(a, b, key=_signed), UNKNOWN),
}
_SALU.update({"lshl%u_add_u32" % n: (lambda scc, a, b, n=n: (a << n) + b, CARRY) for n in (1, 2, 3, 4)})
_COMPARE = {"eq": lambda a, b: a == b, "lg": lambda a, b: a != b, "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
            "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b}
# The f32 and f64 ones are the integer divisions of the cluster remap and of a runtime GSU: a VGPR (the first of a pair)
# holds the number.
_VALU = {
    "v_mov_b32": lambda a: a, "v_mul_lo_u32": lambda a, b: a * b, "v_mul_hi_u32": lambda a, b: a * b >> 32,
    "v_and_b32": lambda a, b: a & b, "v_add_nc_u32": lambda a, b: a + b, "v_sub_nc_u32": lambda a, b: a - b,
    "v_mad_u32_u24": lambda a, b, c: (a & 0xffffff) * (b & 0xffffff) + c,
    "v_lshrrev_b32": lambda a, b: b >> (a & 31), "v_cvt_f32_u32": float, "v_cvt_f64_u32": float,
    "v_rcp_iflag_f32": lambda a: 1 / a if a else float("inf"), "v_rcp_f64": lambda a: 1 / a if a else float("inf"),
    "v_mul_f32": lambda a, b: struct.unpack("<f", struct.pack("<I", a))[0] * b, "v_mul_f64": lambda a, b: a * b,
    "v_cvt_u32_f32": lambda a: int(a) if a <= M32 else M32, "v_cvt_u32_f64": lambda a: int(a) if a <= M32 else M32,
}
_OTHER = re.compile(r"^(ds|global|buffer|tensor|flat)_|^s_(wait|delay|nop|barrier|prefetch|setreg|set_vgpr_msb|clause)")


class _Wave:
    """Runs one wave of 32 lanes from the kernel's entry. A value it does not know (None: a register never written, or
    the result of an instruction it does not model) must not reach a branch, EXEC or a touch."""

    def __init__(self, code, args, wave, ttmp, clusterId):
        self.code, self.args, self.ttmp, self.clusterId = code, args, ttmp, clusterId
        self.s = {0: 0, 1: 0}                                # the pointer to the arguments
        self.s.update({2 + i: args.get(i, 0) for i in range(code.preload)})
        self.v = {0: [wave * 32 + lane for lane in range(32)]}
        self.scc, self.vcc, self.exec, self.touches, self.events = None, None, M32, [], []
        self.loading = set()                                 # SGPRs of an s_load that no s_wait_kmcnt 0 followed yet

    def get(self, operand, wide=False):
        if isinstance(operand, int):
            return operand & (M64 if wide else M32)
        kind, first, _ = operand
        if kind == "s":
            assert not self.loading & {first, first + wide}, "s%u is read before the wait for its s_load" % first
            low, high = self.s.get(first), self.s.get(first + 1) if wide else 0
            return None if None in (low, high) else low | high << 32
        return {"exec_lo": self.exec, "vcc_lo": self.vcc}.get(kind, self.ttmp.get(kind))

    def put(self, operand, value, wide=False):
        kind, first, _ = operand
        if kind == "exec_lo":
            assert value is not None, "EXEC from an unknown value"
            self.exec = value & M32
        elif kind == "vcc_lo":
            self.vcc = value
        elif kind == "s":
            for i in range(1 + wide):
                self.s[first + i] = None if value is None else value >> 32 * i & M32

    def lanes(self, operand):
        if not isinstance(operand, int) and operand[0] == "v":
            return self.v.get(operand[1]) or [None] * 32
        return [self.get(operand)] * 32

    def forget(self, operands):
        """The destination of an instruction that the run does not model."""
        for kind, first, count in (o for o in operands[:1] if not isinstance(o, int)):
            registers = {"s": self.s, "v": self.v}.get(kind, {})
            registers.update(dict.fromkeys(range(first, first + count)))

    def run(self, stops, start="label_Preload_Offset_Start"):
        """From start to one of the labels stops, or to the end of the kernel: whether it got to a label."""
        at, ends = self.code.labels[start], {self.code.labels.get(label) for label in stops}
        while at not in ends:
            mnemonic, operands, line = self.code.code[at]
            at += 1
            if mnemonic == "s_endpgm":
                return False
            if mnemonic.startswith(("s_branch", "s_cbranch", "s_setpc")):
                condition = {"scc": self.scc, "vcc": self.vcc}.get(mnemonic[10:13], True)
                assert condition is not None, "a branch on an unknown value: " + line
                if bool(condition) != mnemonic.endswith(("scc0", "vccz")):
                    at = self.code.labels[operands[0][0]]
            elif mnemonic == "global_atomic_add_u32":
                self._touch(operands, line)
            elif _OTHER.match(mnemonic):
                self.loading -= self.loading if line.startswith("s_wait_kmcnt 0") else set()
                self.events += ["load"] if mnemonic.startswith("tensor_load") else []
                if not mnemonic.startswith("s_"):
                    self.forget(operands)
            elif mnemonic.startswith("v_"):
                self._vector(mnemonic, operands)
            else:
                self._scalar(mnemonic, operands)
        return True

    def _touch(self, operands, line):
        lanes = [lane for lane in range(32) if self.exec >> lane & 1]
        base, (offsets, data) = self.get(operands[2], wide=True), map(self.lanes, operands[:2])
        assert not lanes or None not in [base] + [x[lane] for x in (offsets, data) for lane in lanes], \
            "a touch from unknown values: " + line
        assert all(data[lane] == 0 for lane in lanes) and "scope:SCOPE_SE" in line, line
        # SADDR + the VGPR offset as a signed 32-bit value
        self.touches += [base + _signed(offsets[lane]) & M64 for lane in lanes]
        self.events += ["touch"] if lanes else []
        self.counter = self.s.get(self.code.sgprs["sgprLoopCounterL"])

    def _vector(self, mnemonic, operands):
        sources = list(zip(*(self.lanes(o) for o in operands[1:])))
        if mnemonic == "v_readfirstlane_b32":
            self.put(operands[0], sources[0][0])
        elif mnemonic in ("v_cmp_eq_f32", "v_cmp_ge_u32", "v_cmp_lt_i32"):   # alpha == 0, the divisions, a touch
            form = _signed if mnemonic.endswith("i32") else lambda x: x
            self.put(operands[0], None if any(None in x for x in sources) else self.exec & sum(
                _COMPARE[mnemonic[6:8]](*map(form, x)) << lane for lane, x in enumerate(sources)))
        elif mnemonic in _VALU:
            old, new = self.lanes(operands[0]), [None if None in x else _VALU[mnemonic](*x) for x in sources]
            self.v[operands[0][1]] = [x & M32 if isinstance(x, int) else x for x in
                                      (new[lane] if self.exec >> lane & 1 else old[lane] for lane in range(32))]
        else:
            self.forget(operands)

    def _scalar(self, mnemonic, operands):
        op, wide = mnemonic[2:], mnemonic.endswith("64")
        if op.startswith(("cmp_", "bitcmp1_")):
            a, b = (self.get(o, wide) for o in operands)
            if None in (a, b):
                self.scc = None
            elif op.startswith("bitcmp1_"):
                self.scc = a >> b & 1
            else:
                self.scc = _COMPARE[op.split("_")[1]](*map(_signed, (a, b)) if op.endswith("i32") else (a, b))
        elif op.startswith("load_"):                         # the arguments are at address 0
            address = self.get(operands[1], wide=True), self.get(operands[2])
            for i in range(operands[0][2]):
                self.s[operands[0][1] + i] = None if None in address else self.args.get(sum(address) // 4 + i)
                self.loading.add(operands[0][1] + i)
        elif op == "getreg_b32":
            isClusterId = re.match(r"^hwreg\((28|HW_REG_IB_STS2)$", operands[1][0])
            self.put(operands[0], self.clusterId if isClusterId else None)
        else:
            base = re.sub(r"_b(32|64)$", "", op)
            function, flag = _SALU.get(base, (None, UNKNOWN))
            sources = [self.get(o, wide and not (i and base in ("lshl", "lshr"))) for i, o in enumerate(operands[1:])]
            sources += [self.get(operands[0])] if base == "cmov" else []
            unknown = not function or None in sources or (
                self.scc is None and base in ("addc_u32", "subb_u32", "cselect", "cmov"))
            value = None if unknown else function(self.scc, *sources)
            self.put(operands[0], value, wide)
            if flag != KEEP:
                self.scc = None if unknown or flag == UNKNOWN else not 0 <= value <= M32 if flag == CARRY else \
                    value & (M64 if wide else M32) != 0


def _arguments(code, M, N, K, ldd, D, batches, strideD2, **more):
    """The kernel's arguments of a launch, by dword."""
    values = {"Gemm info": 1, "kernel info0": 1, "kernel info1": 1, "SizesFree0": M, "SizesFree1": N,
              "SizesFree2": batches, "SizesSum0": K, "D": D, "C": D, "A": 1 << 41, "B": 1 << 42, "alpha": 0x3f800000,
              "beta": 0x3f800000, "strideD0": ldd, "strideD1": strideD2, "strideA0": K, "strideA1": K * M,
              "strideB0": K, "strideB1": K * N, **more}
    return {at + i: values.get(name, 0) >> 32 * i & M32 for name, size, at in code.args for i in range(size)}


def _launch(code, sol, M, N, K, ldd, D=1 << 40, batches=1, strideD2=None, cluster=None, gsu=1, argType=0, groups=None):
    """Runs the work-groups `groups` (along M, N and the batches; default the launch's) of a launch in clusters of
    cluster[0] x cluster[1] work-groups (default ClusterDim; (1, 1): no clusters). Returns [((WorkGroup0, 1, 2),
    touches)]; the ids are the kernel's, None for a work-group without work (it pads a cluster)."""
    cx, cy = cluster = tuple(cluster or sol["ClusterDim"])
    args = _arguments(code, M, N, K, ldd, D, batches, ldd * N if strideD2 is None else strideD2,
                      **{"Gemm info": argType << 30 | 1, "kernel info0": gsu})
    size = ceil(M / sol["MacroTile0"]), ceil(N / sol["MacroTile1"])
    tiles = ceil(K / sol["DepthU"]) if sol["NoTailLoop"] else K // sol["DepthU"]
    stops = ["label_LoopEndL"] if sol["SuppressNoLoadLoop"] else \
        ["label_PrefetchGlobalLastIterEnd", "label_toPGR1end_OrdNLL"]
    out = []
    for x, y, z in groups or [(x, y, z) for z in range(batches) for y in range(size[1]) for x in range(size[0])]:
        ttmp = {"ttmp9": x // cx, "ttmp7": y // cy | z << 16,
                "ttmp6": x % cx | (y % cy) << 4 | (cx - 1) << 12 | (cy - 1) << 16 if cluster != (1, 1) else 0}
        waves = [_Wave(code, args, wave, ttmp, int(cluster != (1, 1))) for wave in range(sol["NumThreads"] // 32)]
        ids = {tuple(wave.s[code.sgprs["sgprWorkGroup%u" % i]] for i in range(3)) if wave.run(stops) else None
               for wave in waves}
        assert len(ids) == 1
        for wave in waves:
            assert wave.exec == M32, "EXEC not restored after the touch"
            if wave.touches and "load" in wave.events[:wave.events.index("touch")]:
                # Not at entry: behind the last tensor load. Without a no-load loop the loop's later ones load nothing.
                assert wave.counter == min(tiles - 1, sol["PrefetchGlobalRead"]) if sol["SuppressNoLoadLoop"] \
                    else "load" not in wave.events[wave.events.index("touch"):], wave.events
        out.append((ids.pop(), sorted(address for wave in waves for address in wave.touches)))
    return out


# Instructions whose first operand is not a destination.
_NO_RESULT = re.compile(r"^s_(cmp|bitcmp|c?branch|wait|barrier|nop|prefetch|setreg|set|delay|clause)|^tensor_|"
                        r"^(ds|global|buffer)_(store|atomic|prefetch)")


def _persistentLaunch(code, sol, M, N, K, ldd, D, batches, grid, parts):
    """Runs a launch of a persistent kernel on `grid` workers (clusters of ClusterDim), or, for parts > 0, as a parallel
    reduction of `parts` per tile. Returns the tiles of each work-group, [(WorkGroup0-2, first K-tile, K-tiles, whether
    it only pads the cluster, touches)]. The stores between two tiles are not run: what they write becomes unknown."""
    (cx, cy), iters = sol["ClusterDim"], ceil(K / sol["DepthU"])
    blocks = ceil(ceil(M / sol["MacroTile0"]) / cx) * ceil(ceil(N / sol["MacroTile1"]) / cy) * batches
    grid = blocks * parts or grid
    split = parts or (grid if blocks % grid == 0 else blocks % grid if blocks > grid else blocks)
    args = _arguments(code, M, N, K, ldd, D, batches, ldd * N, numWG=grid * cx * cy, PersistentGrid=grid * cx * cy,
                      ItersPerTile=iters, skGrid=grid, skTiles=split, AddressFlags=0 if parts else 1 << 43,
                      SKItersPerWG=iters // parts if parts else split * iters // grid,
                      # x / iters = (x * number >> 32) + (x with bit 31 of the shift)
                      MagicNumberItersPerTile=-(-(1 << 32) // iters) & M32, MagicShiftItersPerTile=(iters == 1) << 31)
    written = [operands[0] for mnemonic, operands, _ in
               code.code[code.labels["label_LoopEndL"]:code.labels["label_PersistentLoopClose"]]
               if operands and isinstance(operands[0], tuple) and not _NO_RESULT.match(mnemonic)]
    stops = ["label_LoopEndL"] if sol["SuppressNoLoadLoop"] else \
        ["label_PrefetchGlobalLastIterEnd", "label_toPGR1end_OrdNLL"]
    value = lambda wave, name, default=0: wave.s[code.sgprs["sgpr" + name]] if "sgpr" + name in code.sgprs else default
    out = []
    for worker in range(grid):
        for peer in range(cx * cy):
            ttmp = {"ttmp9": worker, "ttmp7": 0,
                    "ttmp6": peer % cx | peer // cx << 4 | (cx - 1) << 12 | (cy - 1) << 16 if cx * cy > 1 else 0}
            waves = []
            for i in range(sol["NumThreads"] // 32):
                wave, tiles, start = _Wave(code, args, i, ttmp, int(cx * cy > 1)), [], "label_Preload_Offset_Start"
                while wave.run(stops, start):
                    assert wave.exec == M32, "EXEC not restored after the touch"
                    first = value(wave, "StreamKLocalStart")
                    tiles.append(((tuple(value(wave, "WorkGroup%u" % j) for j in range(3)), first,
                                   value(wave, "StreamKLocalEnd", iters) - first,
                                   bool(value(wave, "PersistentPhantomTile"))), wave.touches))
                    wave.touches, start = [], "label_PersistentLoopClose"
                    for operand in written:
                        wave.forget([operand])
                    if "sgprPersistentPrefetchState" in code.sgprs:
                        # PrefetchAcrossPersistent: the first loads of the next tile not issued, issued into either bank
                        wave.s[code.sgprs["sgprPersistentPrefetchState"]] = (0, 1, 3)[len(tiles) % 3]
                waves.append(tiles)
            assert len({tuple(tile for tile, _ in tiles) for tiles in waves}) == 1
            out.append([(*sames[0][0], sorted(address for _, touches in sames for address in touches))
                        for sames in zip(*waves)])
    return out


def _rule(sol, M, N, ldd, D, group, strideD2=0):
    """The dwords work-group `group` has to touch: per column, T = E & ~255 when T >= A and (E & 255) >= 4."""
    bpe, (mt0, mt1) = int(sol["ProblemType"]["DestDataType"].numBytes()), (sol["MacroTile0"], sol["MacroTile1"])
    a, e = group[0] * mt0 * bpe, min(M, (group[0] + 1) * mt0) * bpe
    t = e & ~(LINE - 1)
    if D % LINE or ldd * bpe % LINE or a >= e or t < a or e - t < 4:
        return []
    columns = range(group[1] * mt1, min(N, (group[1] + 1) * mt1))
    return [D + (group[2] * strideD2 + column * ldd) * bpe + t for column in columns]


def _mi(blocks0, blocks1, waves0=2, waves1=2):
    """MatrixInstruction: a tile of 16 * blocks0 * waves0 x 16 * blocks1 * waves1."""
    return {"mi": [16, 16, 32, 1, 1, blocks0, blocks1, waves0, waves1]}


_HALF_PLR = {"HalfPLR": 1}                                   # SuppressNoLoadLoop, three copies of the unroll loop
_TAIL = {"DepthU": 96, "LdsPadA": 0, "LdsPadB": 0, "LdsBlockSizePerPadA": 0, "LdsBlockSizePerPadB": 0}   # a tail loop
_MT0_192 = dict(_mi(6, 4), ClusterDim=[4, 1])
_F8 = {"DataType": "F8", "MacDataTypeA": "F8", "MacDataTypeB": "F8"}
_MX = {"ProblemType": dict(_F8, DestDataType="S", MXBlockA=32, MXBlockB=32, DataTypeMXSA="e8", DataTypeMXSB="e8"),
       "mi": [16, 16, 128, 1, 1, 4, 4, 2, 2], "DepthU": 256}
_SHAPES = {
    "entry": {}, "remap": _REMAP, "without_pgl2_entry": {"PrefetchGL2Entry": 0}, "clusters_2x2": {"ClusterDim": [2, 2]},
    "no_clusters": _NO_CLUSTERS, "no_clusters_half_plr": dict(_NO_CLUSTERS, **_HALF_PLR),
    "pgr1": {"PrefetchGlobalRead": 1}, "pgr1_remap": dict(_REMAP, PrefetchGlobalRead=1),
    "half_plr": _HALF_PLR, "half_plr_remap": dict(_REMAP, HalfPLR=2),
    "half_plr_pgr1_remap": dict(_REMAP, HalfPLR=1, PrefetchGlobalRead=1),
    "tail": _TAIL, "tail_remap": dict(_REMAP, **_TAIL), "tail_pgr1": dict(_TAIL, PrefetchGlobalRead=1),
    "tail_half_plr": dict(_TAIL, **_HALF_PLR),
    "mt0_64": dict(_mi(2, 4), ClusterDim=[4, 1]), "mt0_64_remap": dict(_REMAP, **_mi(2, 4)),
    "mt0_192": _MT0_192, "mt0_192_remap": dict(_REMAP, **_MT0_192),
    "mt1_64": _mi(4, 2), "mt1_64_remap": dict(_REMAP, **_mi(4, 2)), "mt1_64_half_plr": dict(_mi(4, 2), **_HALF_PLR),
    "mt1_256": _mi(4, 8), "mt1_256_remap": dict(_REMAP, **_mi(4, 8)), "mt1_256_half_plr": dict(_mi(4, 8), **_HALF_PLR),
    "one_wave": dict(_mi(4, 4, 1, 1), WorkGroup=[16, 2, 1]),
    "nn": _NN,
    "nt": {"ProblemType": {"TransposeA": False, "TransposeB": True}, "LDSTrInst": True},
    "tt_remap": dict(_REMAP, ProblemType={"TransposeB": True}, LDSTrInst=True),
    # D elements of 4 and 1 bytes
    "d_4_bytes": {"ProblemType": dict(_F8, DestDataType="S"), "mi": [16, 16, 64, 1, 1, 4, 4, 2, 2]},
    "d_1_byte": {"ProblemType": dict(_F8, DestDataType="F8"), "mi": [16, 16, 64, 1, 1, 4, 4, 2, 2]},
    # MX scales: the strides of D are not among the preloaded arguments, so no block at entry
    "mx": _MX, "mx_no_shadow_init": dict(_MX, ForceDisableShadowInit=True),
    # without shadow init SrdD is not set ahead of the touch
    "no_shadow_init_remap": dict(_REMAP, ForceDisableShadowInit=True),
    "no_shadow_init_half_plr": dict(_mi(4, 8), ForceDisableShadowInit=True, **_HALF_PLR),
    # no VGPRs of the buffer offsets of A and B to take
    "sgpr_gro_off": {"UseSgprForGRO": 0}, "sgpr_gro_off_half_plr": dict(_mi(4, 2), UseSgprForGRO=0, **_HALF_PLR),
}


def _kernel(gfx1250_iim, assembler, **overrides):
    sol, asm = _emit(gfx1250_iim, assembler, PrefetchGL2Write=1, **overrides)
    return sol, _Code(asm)


@pytest.mark.parametrize("shape", _SHAPES)
def test_touches_the_lines_of_the_rule(gfx1250_iim, assembler, shape):
    """A work-group touches the 4 bytes of the rule in each of its columns, once, with 0, and has all lanes on again
    afterwards; one that pads a cluster touches nothing. K <= DepthU: at entry when the work-group ids are final there
    and the launch has clusters of ClusterDim; else behind the last tensor load, which takes two K-tiles without a
    no-load loop."""
    sol, code = _kernel(gfx1250_iim, assembler, **_SHAPES[shape])
    mt0, mt1, du, (cx, cy) = sol["MacroTile0"], sol["MacroTile1"], sol["DepthU"], sol["ClusterDim"]
    line, atEntry = LINE // int(sol["ProblemType"]["DestDataType"].numBytes()), "label_PGLW_Entry" in code.labels
    assert atEntry == (sol["ClusterAIDMapping"] == -1 and (cx, cy) != (1, 1)
                       and not shape.startswith(("mx", "no_shadow_init")))
    rng, touched = random.Random(shape), 0
    for K in (1, du, du + 1, 2 * du - 1, 2 * du, 3 * du + 5, 5 * du) * 2:
        M = rng.choice([line - 1, line + 1, line + 2, mt0, mt0 + 1, mt0 + 4] + [rng.randint(1, 4 * mt0)] * 2)
        N, batches = rng.choice([1, 33, mt1, rng.randint(1, 2 * mt1)]), rng.choice([1, 3])
        ldd = (M + line - 1) // line * line + rng.choice([0, 3 * line])
        D = rng.choice([rng.randrange(1 << 32) << 8, (1 << 40) - LINE])
        ldd, D = rng.choice([(ldd, D)] * 5 + [(ldd + 1, D), (ldd, D + 64)])
        cluster = rng.choice([(cx, cy)] * 4 + [(1, 1), (8, 1)]) if (cx, cy) != (1, 1) else (1, 1)
        strideD2 = rng.choice([ldd * N, ldd * N + line, (1 << 24) * line - line])   # the last: 4 GiB less a line
        # The work-groups along M, the last one along N, and those past M and N, which pad a cluster.
        last = (M - 1) // mt0, (N - 1) // mt1
        groups = {(x, 0, 0) for x in range(last[0] + 2)} | {(*last, batches - 1), (last[0], last[1] + 1, 0)}
        tiles = ceil(K / du) if sol["NoTailLoop"] else K // du
        runs = cluster == (cx, cy) if atEntry and K <= du else tiles >= (2 if sol["SuppressNoLoadLoop"] else 1)
        for group, got in _launch(code, sol, M, N, K, ldd, D, batches, strideD2, cluster, groups=sorted(groups)):
            expected = _rule(sol, M, N, ldd, D, group, strideD2) if runs and group else []
            assert got == expected, (shape, M, N, K, ldd, hex(D), cluster, group)
            touched += len(expected)
    assert touched


_STREAMK = {"StreamK": 3, "GlobalSplitU": 0}
_DATA_PARALLEL = dict(_STREAMK, StreamKForceDPOnly=1)
_PAP = dict(_NO_CLUSTERS, PrefetchAcrossPersistent=1)        # the next tile's first loads ahead of this one's stores
# Scales of A and B, bias, scale of alpha and activation leave hardly any SGPR; tiles of 128 x 384 take three passes.
_STREAMK_FEW_SGPRS = dict(
    _STREAMK, ProblemType=dict(_MX["ProblemType"], UseBias=1, BiasDataTypeList=["s"], UseScaleAB="Tensor",
                               UseScaleAlphaVec=1, Activation=True, ActivationType="hipblaslt_all"),
    mi=[16, 16, 128, 1, 1, 4, 12, 2, 2], DepthU=256, ClusterDim=[2, 2], ForceDisableShadowInit=True, PrefetchGL2=2,
    PrefetchGL2SAddr=True, SuppressNoLoadLoop=True)


@pytest.mark.parametrize("overrides", [
    _STREAMK, dict(_STREAMK, **_NO_CLUSTERS), dict(_STREAMK, **_HALF_PLR),
    dict(_mi(2, 4), ClusterDim=[2, 2], **_STREAMK), dict(_STREAMK, PrefetchGlobalRead=1),
    _STREAMK_FEW_SGPRS, _DATA_PARALLEL, dict(_DATA_PARALLEL, **_NO_CLUSTERS), dict(_STREAMK, **_PAP),
    dict(_STREAMK, PrefetchGlobalRead=1, **_PAP), dict(_DATA_PARALLEL, HalfPLR=1, **_PAP),
    dict(_DATA_PARALLEL, HalfPLR=2, PrefetchGlobalRead=1, **_PAP)],
    ids=["streamk", "streamk_no_clusters", "streamk_half_plr", "streamk_mt0_64", "streamk_pgr1", "streamk_few_sgprs",
         "data_parallel", "data_parallel_no_clusters", "streamk_pap", "streamk_pgr1_pap", "data_parallel_half_plr_pap",
         "data_parallel_half_plr_pgr1_pap"])
def test_persistent_kernels_touch_in_the_last_tile(gfx1250_iim, assembler, overrides):
    """A work-group of a persistent kernel touches in its last tile only, the lines of the rule, and only when it stores
    that tile: not when another work-group started the tile, in a parallel reduction or when it pads the cluster."""
    sol, code = _kernel(gfx1250_iim, assembler, **overrides)
    mt0, mt1, du, (cx, cy) = sol["MacroTile0"], sol["MacroTile1"], sol["DepthU"], sol["ClusterDim"]
    M, N, batches, ldd, D = 2 * mt0 + 10, mt1 + 9, 2, 4 * mt0, 1 << 40
    splits = "StreamKForceDPOnly" not in overrides           # a tile may be split among work-groups
    blocks, kinds = ceil(3 / cx) * ceil(2 / cy) * batches, set()
    # many tiles per work-group, one tile each, and for StreamK K split among work-groups and a parallel reduction
    for grid, parts, n in [(1, 0, 4), (3, 0, 3), (blocks, 0, 2)] + [(3 * blocks, 0, 5), (0, 2, 4)] * splits:
        for tiles in _persistentLaunch(code, sol, M, N, n * du, ldd, D, batches, grid, parts):
            for left, (group, first, count, pads, got) in zip(range(len(tiles))[::-1], tiles):
                stores = not (left or first or pads or parts) and count >= (2 if sol["SuppressNoLoadLoop"] else 1)
                assert got == (_rule(sol, M, N, ldd, D, group, ldd * N) if stores else []), (grid, parts, n, group)
                kinds |= {"touches"} if got else {k for k, x in (("tiles follow", left), ("started by another", first),
                                                                ("pads", pads), ("parallel", parts)) if x}
    assert kinds == {"touches", "tiles follow"} | ({"pads"} if cx * cy > 1 else set()) \
        | ({"started by another", "parallel"} if splits else set())


@pytest.mark.parametrize("M, touches", [(129, False), (130, True)])
def test_a_line_that_holds_less_than_4_bytes_is_not_touched(gfx1250_iim, assembler, M, touches):
    """MacroTile0 192 of BF16: work-group 0 of a launch with M = 129 starts a line that holds 2 bytes of it, so the
    touched dword would reach past D; with M = 130 it holds just the 4 bytes."""
    for overrides in (_MT0_192, dict(_REMAP, **_MT0_192)):
        sol, code = _kernel(gfx1250_iim, assembler, **overrides)
        assert sol["MacroTile0"] == 192
        for K in (64, 128):
            expected = [(1 << 40) + column * 512 + 256 for column in range(128)] if touches else []
            assert _launch(code, sol, M, 128, K, 256) == [((0, 0, 0), expected)]


@pytest.mark.parametrize("M, N, ldd, touches", [
    (1000, 2100, 8388480, True), (1000, 2100, 8388608, False), (1000, 2100, 16777088, False),   # 128 columns of LDD
    ((1 << 30) - 28, 1, 1024, True), ((1 << 30) + 100, 1, 1024, False),   # M; one column may have an LDD < M
])
def test_offsets_past_2gib_skip(gfx1250_iim, assembler, M, N, ldd, touches):
    """A launch whose offsets could reach 2^31 bytes touches nothing, at entry and in the loop: the SADDR form adds the
    VGPR offset, column * LDD * bpe, as a signed 32-bit value, and the end of the tile's rows is computed in 32 bits."""
    sol, code = _kernel(gfx1250_iim, assembler)
    group = ((M - 1) // 128, (N - 1) // 128, 0)
    for K in (64, 128):
        assert _launch(code, sol, M, N, K, ldd, groups=[group]) == \
            [(group, _rule(sol, M, N, ldd, 1 << 40, group) if touches else [])]


@pytest.mark.parametrize("N, batches, touches", [(65536, 1, True), (65537, 1, False), (21846, 3, False)])
def test_many_columns_are_not_touched_without_clusters(gfx1250_iim, assembler, N, batches, touches):
    """A kernel without clusters touches nothing in a launch of more than 65536 columns of D (N * batches), unless it is
    persistent."""
    for overrides in ({}, _NO_CLUSTERS):
        sol, code = _kernel(gfx1250_iim, assembler, **overrides)
        expected = _rule(sol, 100, N, 128, 1 << 40, (0, 0, 0)) if touches or not overrides else []
        for K in (64, 128):
            assert _launch(code, sol, 100, N, K, 128, batches=batches, groups=[(0, 0, 0)]) == [((0, 0, 0), expected)]


def test_persistent_kernels_touch_in_launches_of_many_columns(gfx1250_iim, assembler):
    """The limit of columns is for work-groups of one tile: one of a persistent kernel touches in its last tile, so many
    columns do not mean many touches."""
    sol, code = _kernel(gfx1250_iim, assembler, **_STREAMK, **_NO_CLUSTERS)
    for tiles in _persistentLaunch(code, sol, 100, 128, 128, 128, 1 << 40, 520, 8, 0):
        assert [len(touches) for *_, touches in tiles] == [0] * 64 + [128]


@pytest.mark.parametrize("overrides", [{}, _REMAP, _HALF_PLR, {"AssertSummationElementMultiple": 128},
                                       dict(_REMAP, AssertSummationElementMultiple=128)],
                         ids=["entry", "remap", "half_plr", "asem", "asem_remap"])
def test_partial_sums_and_pointer_arrays_are_not_touched(gfx1250_iim, assembler, overrides):
    """With a runtime GSU > 1 the work-groups store partial sums, not D, and with ArgType 3 D is an array of pointers:
    no touch. GSU 2 leaves one K-tile of K = 2 * DepthU, which openLoop does not test for when K is a multiple of 2 *
    DepthU by assertion."""
    sol, code = _kernel(gfx1250_iim, assembler, **overrides)
    for K in (128, 256, 512):
        run = lambda **launch: _launch(code, sol, 1000, 100, K, 1024, groups=[(7, 0, 0)], **launch)[0][1]
        assert run() and not run(gsu=2) and not run(argType=3)


@pytest.mark.parametrize("shape", ["entry", "remap", "clusters_2x2", "no_clusters", "pgr1_remap", "half_plr_remap",
                                   "tail_remap", "mt1_64_remap", "mt1_256_half_plr", "nn", "d_4_bytes", "mx",
                                   "no_shadow_init_half_plr"])
def test_touches_take_the_vgprs_that_tdm_leaves_unused(gfx1250_iim, assembler, shape):
    """Behind the prologue's decide a touch works in the two VGPRs that _UseSgprForGRO reserves for the buffer offsets
    of A and B, which tensor loads do not have: up to the end of the unroll loop no other instruction names them, with
    the touches or without, so nothing is lost in them and the kernel takes no more VGPRs. (Behind the loop they are
    temporaries of the pool, written before they are read.)"""
    vgprs = []
    for value in (0, 1):
        sol, asm = _emit(gfx1250_iim, assembler, PrefetchGL2Write=value, **_SHAPES[shape])
        code = _Code(asm)
        pair = {code.sgprs["vgprGlobalReadOffset" + tc] for tc in "AB"}
        assert sol["_UseSgprForGRO"] and len(pair) == 2
        users = [i for i, (_, operands, _) in enumerate(code.code) if any(
            o[0] == "v" and pair & set(range(o[1], o[1] + o[2])) for o in operands if isinstance(o, tuple))]
        atomics = [i for i in users if code.code[i][0] == "global_atomic_add_u32"]
        assert bool(atomics) == bool(value)
        # a touch: the straight line of instructions that ends with its last atomic
        starts = [max([0] + [i + 1 for i in range(at) if code.code[i][0].startswith(("s_cbranch", "s_branch"))])
                  for at in atomics]
        ownUse = {i for start, at in zip(starts, atomics) for i in range(start, at + 1)}
        end = max([code.labels["label_LoopEndL"]] + atomics)
        assert not [code.code[i][2] for i in users if i <= end and i not in ownUse]
        vgprs.append(int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", asm).group(1)))
    assert vgprs[0] == vgprs[1]


@pytest.mark.parametrize("overrides", [
    _HALF_PLR, dict(_REMAP, HalfPLR=2), dict(_STREAMK, **_HALF_PLR), dict(_DATA_PARALLEL, HalfPLR=1, **_PAP),
    dict(_DATA_PARALLEL, HalfPLR=2, PrefetchGlobalRead=1, **_PAP)],
    ids=["half_plr", "half_plr_remap", "streamk_half_plr", "data_parallel_half_plr_pap",
         "data_parallel_half_plr_pgr1_pap"])
def test_only_the_decision_writes_the_trigger(gfx1250_iim, assembler, overrides):
    """From every hook in the unroll loop back along all paths, also through the code that the loop enters out of line
    and comes back from (HalfPLR with PrefetchAcrossPersistent), each write of the trigger is the decision's own."""
    code = _kernel(gfx1250_iim, assembler, **overrides)[1]
    before = [[i - 1] if i and not code.code[i - 1][0].startswith(("s_branch", "s_setpc", "s_endpgm")) else []
              for i in range(len(code.code))]
    hooks = []
    for i, (mnemonic, operands, _) in enumerate(code.code):
        if mnemonic.startswith(("s_branch", "s_cbranch", "s_setpc")):
            before[code.labels[operands[0][0]]].append(i)
            if re.match(r"^label_PGLW_Touch(_\d+)?$", operands[0][0]):
                hooks.append(next(j for j in range(i, 0, -1) if code.code[j][0] == "s_cmp_eq_u32"))
    assert hooks
    for hook in hooks:
        trigger = code.code[hook][1][1]
        todo, seen, writes = [hook], set(), set()
        while todo:
            for i in set(before[todo.pop()]) - seen:
                seen.add(i)
                mnemonic, operands, _ = code.code[i]
                if operands and not isinstance(operands[0], int) and not _NO_RESULT.match(mnemonic) and \
                        operands[0][0] == "s" and operands[0][1] <= trigger[1] < operands[0][1] + operands[0][2]:
                    writes.add(code.comments[i])
                else:
                    todo.append(i)
        assert writes and all(x.startswith(("PrefetchGL2Write: no touch", "trigger: ")) for x in writes), writes


def test_touches_fit_in_a_kernel_near_the_sgpr_limit(gfx1250_iim, assembler):
    """Persistent kernels with scales come close to the 106 SGPRs of the hardware, and a library must not lose a kernel
    to the touches: here they take none beyond those the kernel has without them."""
    sgprs = [int(re.search(r"\.amdhsa_next_free_sgpr (\d+)", _emit(
        gfx1250_iim, assembler, PrefetchGL2Write=value, **_STREAMK_FEW_SGPRS)[1]).group(1)) for value in (0, 1)]
    assert 104 <= sgprs[0] == sgprs[1], sgprs


def _memorySkeleton(asm):
    """The waits (but s_wait_alu), barriers and memory instructions in order, register numbers masked, without
    PrefetchGL2Write's atomics."""
    out = []
    for line in asm.splitlines():
        line = line.split("//")[0].strip()
        if re.match(r"^(s_wait_|s_barrier|ds_|tensor_|buffer_|global_|s_load|s_buffer_load)", line) \
                and not line.startswith(("s_wait_alu", "global_atomic_add_u32 ")):
            out.append(re.sub(r"\b([sv])(\d+|\[\d+:\d+\]|\[\d+-256\])", r"\1R", line))
    return out


@pytest.mark.parametrize("overrides", [{}, _REMAP, _HALF_PLR, {"PrefetchGlobalRead": 1},
                                       dict(_REMAP, PrefetchGlobalRead=1), _mi(4, 2)],
                         ids=["entry", "remap", "half_plr", "pgr1", "pgr1_remap", "mt1_64"])
def test_waits_and_memory_instructions_keep_their_order(gfx1250_iim, assembler, overrides):
    """The touches add their atomics and keep the waits, barriers and memory instructions of the kernel, in their order:
    the branches of the decide must not merge the joins the waits for the prologue's loads are placed at."""
    off, on = (_emit(gfx1250_iim, assembler, PrefetchGL2Write=value, **overrides)[1] for value in (0, 1))
    assert _touches(on) and not _touches(off) and _memorySkeleton(on) == _memorySkeleton(off)
