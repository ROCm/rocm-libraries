# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Run the text of a short emitted SALU/VALU sequence on one lane, with exact semantics.

Registers hold u32 bit patterns, keyed by operand text with named registers shortened
(``s[sgprQ]`` -> ``sQ``, ``v[vgprX]`` -> ``vX``); a pair ``s[4:5]`` is s4 (low) and s5; SCC is
the key ``scc``. Reading an unset
register or SCC, or an opcode that is not modelled here, raises, so nothing passes by
being skipped. SCC follows the ISA: carry or borrow for add/sub, result != 0 for shifts,
logic and s_abs_i32, S0 < S1 for s_min_u32, the compare for s_cmp; multiplies, moves and
s_sext_i32_i16 keep it. s_branch and s_cbranch_scc0/1 jump to a label of the same text;
any other target raises, and so does a run that has not ended after 100000 instructions.
s_nop 0 and s_set_vgpr_msb 0 do nothing here.
"""

import math
import re
import struct

M32 = 0xFFFFFFFF
KEEP = None  # SCC unchanged


def f32(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def bits(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return bits(math.copysign(math.inf, x))


def _cvt_u32(b):
    x = f32(b)
    return 0 if x != x or x <= 0 else min(int(x), M32)


def _nz(v):
    return v, v != 0


def _i32(a):
    return a - (1 << 32) if a & 0x80000000 else a


def rcp_rounded(x):
    """v_rcp_iflag_f32 as a correctly rounded reciprocal."""
    return math.inf if x == 0 else 1.0 / x


# opcode: (sources, writes a register, reads SCC, fn(*sources[, scc]) -> (value, SCC or KEEP))
_OPS = {
    "s_mov_b32": (1, True, False, lambda a: (a, KEEP)),
    "s_add_u32": (2, True, False, lambda a, b: ((a + b) & M32, a + b > M32)),
    "s_addc_u32": (2, True, True, lambda a, b, c: ((a + b + c) & M32, a + b + c > M32)),
    "s_sub_u32": (2, True, False, lambda a, b: ((a - b) & M32, b > a)),
    "s_subb_u32": (2, True, True, lambda a, b, c: ((a - b - c) & M32, b + c > a)),
    "s_mul_i32": (2, True, False, lambda a, b: ((a * b) & M32, KEEP)),
    "s_mul_hi_u32": (2, True, False, lambda a, b: ((a * b) >> 32, KEEP)),
    "s_lshl_b32": (2, True, False, lambda a, b: _nz((a << (b & 31)) & M32)),
    "s_lshr_b32": (2, True, False, lambda a, b: _nz(a >> (b & 31))),
    "s_and_b32": (2, True, False, lambda a, b: _nz(a & b)),
    "s_or_b32": (2, True, False, lambda a, b: _nz(a | b)),
    "s_xor_b32": (2, True, False, lambda a, b: _nz(a ^ b)),
    "s_abs_i32": (1, True, False, lambda a: _nz(abs(_i32(a)) & M32)),
    "s_sext_i32_i16": (1, True, False, lambda a: ((a & 0xFFFF) - ((a & 0x8000) << 1) & M32, KEEP)),
    "s_min_u32": (2, True, False, lambda a, b: (min(a, b), a < b)),
    "s_lshr_b64": (2, True, False, lambda a, b: (a >> (b & 63), a >> (b & 63) != 0)),
    "s_cselect_b32": (2, True, True, lambda a, b, c: (a if c else b, KEEP)),
    "s_cmov_b32": (1, True, True, None),  # dst = SCC ? src : dst
    "s_cmpk_gt_u32": (2, False, False, lambda a, b: (None, a > b)),
    "s_cmp_eq_u32": (2, False, False, lambda a, b: (None, a == b)),
    "s_cmp_lg_u32": (2, False, False, lambda a, b: (None, a != b)),
    "s_cmp_lt_u32": (2, False, False, lambda a, b: (None, a < b)),
    "s_cmp_le_u32": (2, False, False, lambda a, b: (None, a <= b)),
    "s_cmp_gt_u32": (2, False, False, lambda a, b: (None, a > b)),
    "s_cmp_ge_u32": (2, False, False, lambda a, b: (None, a >= b)),
    "s_cmp_lt_i32": (2, False, False, lambda a, b: (None, _i32(a) < _i32(b))),
    "s_cmp_gt_i32": (2, False, False, lambda a, b: (None, _i32(a) > _i32(b))),
    "s_cmp_ge_i32": (2, False, False, lambda a, b: (None, _i32(a) >= _i32(b))),
    "v_mov_b32": (1, True, False, lambda a: (a, KEEP)),
    "v_readfirstlane_b32": (1, True, False, lambda a: (a, KEEP)),
    "v_and_b32": (2, True, False, lambda a, b: (a & b, KEEP)),
    "v_lshrrev_b32": (2, True, False, lambda a, b: (b >> (a & 31), KEEP)),
    "v_mul_lo_u32": (2, True, False, lambda a, b: ((a * b) & M32, KEEP)),
    "v_cvt_f32_u32": (1, True, False, lambda a: (bits(float(a)), KEEP)),
    "v_cvt_u32_f32": (1, True, False, lambda a: (_cvt_u32(a), KEEP)),
    "v_mul_f32": (2, True, False, lambda a, b: (bits(f32(a) * f32(b)), KEEP)),
    "v_rcp_iflag_f32": (1, True, False, None),  # run() applies its rcp argument
}

# opcode: the SCC value that takes the branch, None for always
_BRANCHES = {"s_branch": None, "s_cbranch_scc0": 0, "s_cbranch_scc1": 1}
# no effect on what is modelled: VGPR bank 0 (gfx1250 prints it in front of VALU code), a nop
_NO_OPS = {"s_set_vgpr_msb 0", "s_nop 0"}
# a run that has not ended after this many instructions raises
_MAX_STEPS = 100000

_NAMED = re.compile(r"([sv])\[(?:sgpr|vgpr)(\w+)\]")
_PAIR = re.compile(r"s\[(\d+):(\d+)\]")


def _operand(text):
    """(True, u32) for a literal, (False, key) for a register, (False, (lo, hi)) for a pair."""
    named, pair = _NAMED.fullmatch(text), _PAIR.fullmatch(text)
    if named:
        return False, named[1] + named[2]
    if pair:
        lo, hi = int(pair[1]), int(pair[2])
        if hi != lo + 1:
            raise ValueError("not a register pair: " + text)
        return False, ("s%d" % lo, "s%d" % hi)
    try:
        return True, int(text, 0) & M32
    except ValueError:
        return False, text


def _read(regs, key):
    return regs[key[0]] | regs[key[1]] << 32 if isinstance(key, tuple) else regs[key]


def _write(regs, key, value):
    if isinstance(key, tuple):
        regs[key[0]], regs[key[1]] = value & M32, value >> 32 & M32
    else:
        regs[key] = value


class Program:
    """The instructions of a rocisa Module (or its text), decoded once, run many times."""

    def __init__(self, module):
        self.insts = []
        self.labels = {}
        for line in str(module).splitlines():
            line = line.split("//", 1)[0].strip()
            if not line or line in _NO_OPS or line.startswith("/*") and line.endswith("*/"):
                continue
            if line.endswith(":"):
                self.labels[line[:-1]] = len(self.insts)
                continue
            op, _, rest = line.partition(" ")
            if op in _BRANCHES:
                self.insts.append((op, rest.strip(), None, None, None))  # the target in dst
                continue
            if op not in _OPS:
                raise NotImplementedError("not modelled: " + line)
            nsrc, writes, reads_scc, fn = _OPS[op]
            operands = [_operand(x.strip()) for x in rest.split(",")]
            if len(operands) != nsrc + writes or (writes and operands[0][0]):
                raise ValueError("operands: " + line)
            dst = operands.pop(0)[1] if writes else None
            self.insts.append((op, dst, operands, reads_scc, fn))
        for op, target, *_ in self.insts:
            if op in _BRANCHES and target not in self.labels:
                raise ValueError("branch out of the text: %s %s" % (op, target))

    def __len__(self):
        """The instructions, branches included, no-ops not."""
        return len(self.insts)

    def opcodes(self):
        return [inst[0] for inst in self.insts]

    def run(self, regs, rcp=rcp_rounded):
        """A copy of ``regs`` after the run; ``rcp`` maps an f32 to its v_rcp_iflag_f32 value."""
        regs = dict(regs)
        pc = 0
        for _ in range(_MAX_STEPS):
            if pc == len(self.insts):
                return regs
            op, dst, operands, reads_scc, fn = self.insts[pc]
            pc += 1
            if op in _BRANCHES:
                taken = _BRANCHES[op]
                if taken is None or int(regs["scc"]) == taken:
                    pc = self.labels[dst]
                continue
            srcs = [v if imm else _read(regs, v) for imm, v in operands]
            if reads_scc:
                srcs.append(int(regs["scc"]))
            if fn:
                value, scc = fn(*srcs)
            elif op == "s_cmov_b32":
                value, scc = (srcs[0] if srcs[1] else regs[dst]), KEEP
            else:
                value, scc = bits(rcp(f32(srcs[0]))), KEEP
            if dst is not None:
                _write(regs, dst, value)
            if scc is not KEEP:
                regs["scc"] = int(scc)
        raise RuntimeError("no exit after %d instructions" % _MAX_STEPS)
