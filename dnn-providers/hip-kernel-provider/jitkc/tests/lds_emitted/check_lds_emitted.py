#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The LDS accesses std.lds prices against the LDS instructions jitkc emits, CPU only (no GPU, no emulator).

  python3 tests/lds_emitted/check_lds_emitted.py <build-dir>                       # the gate (ctest, nogpu)
  python3 tests/lds_emitted/check_lds_emitted.py <build-dir> --report DESC --target gfx942 [--knob k=v]...
          [--arg NAME=VALUE]... [--wg X,Y,Z]                                         # any kernel: every ds_* op

How. Each kernel is compiled (`jitkc compile --emit isa`: the disassembly of the shipped code object). A small
evaluator runs the kernel's integer address arithmetic (VALU / SALU / 64-bit adds, SCC, lane masks in VCC / SGPRs
and exec, the f32 steps of the integer-division idiom, SDWA and 16-bit halves: the subset LDS addressing uses)
over every lane of every wave of one workgroup on the kernel's control-flow graph: basic blocks in reverse
post-order; a branch whose condition the state decides (SCC, VCC, exec) takes that direction, any other both; at a
join a register (a lane of it) keeps its value only when every incoming path has that value (a register defined on
another path only, or differently, is unknown). A VALU write changes the lanes in exec only; LDS accesses of lanes
outside exec are inactive (with an unknown exec every lane is priced: an upper bound, flagged). A loop runs
--iterations times per entry (default 4; the gate: once), each iteration from the state the last one left on its
back edges, so ring-buffer stage offsets past the first are priced; it stops early when an iteration's LDS accesses
repeat the first's (every stage seen), and the report names each loop whose later iterations may hold stages it
did not see. After a loop every register a further iteration could change is unknown. Values it cannot know
(kernel arguments and workgroup ids unless --arg / --wg bind them, loaded data, any instruction outside the subset)
are unknown; an LDS address that depends on one is reported "unresolved", never guessed. Each resolved ds_*
instruction gives per-lane byte addresses (two sets for read2 / write2), which kb/tools/jitkc_lds.py prices with
the target's model (std/target.lua, LDS block). --report also checks every address against the kernel's LDS
allocation (.group_segment_fixed_size): an address outside it is an evaluator error, never priced (with an unknown
exec, such a lane is taken as one the kernel masks off and left out).
Unit tests of the evaluator on hand-written ISA: tests/lds_emitted/test_evaluator.py.

The gate compiles tests/lds_emitted/lds_emitted.jitkc (std.lds layouts "auto" and "pad8", two tile shapes; "pad4",
whose 16-byte stores are split into ds_write2_b64, where the model has that class) for every target with both an
LDS model row and a matrix atom. Its note "lds_emitted" lists every access std.lds
priced (std.lds.layout_prices: class, cycles, per-lane addresses at buffer 0, the partner of a pair). Checks:
  (a) form: an emitted ds instruction (or one offset of a read2 / write2) has exactly those per-lane addresses and
      the class std.lds priced, and the two offsets of every emitted ds_read2_b64 / ds_read2st64_b64 /
      ds_write2_b64 are the two accesses std.lds paired;
  (b) price: the model's cycles for the emitted addresses equal the priced cycles, per access and per pair;
and every emitted ds_* instruction of the kernel is matched by a priced access (no LDS access the model missed).
"""
import argparse
from collections import defaultdict
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "kb", "tools"))
import jitkc_lds as LDS  # noqa: E402

sys.path.insert(0, os.path.join(B, "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(HERE, "lds_emitted.jitkcd.json")
# targets with an LDS model row and an f16 std.mma atom (generic targets share their family's code paths)
TARGETS = [
    "gfx908",
    "gfx90a",
    "gfx942",
    "gfx950",
    "gfx1100",
    "gfx1101",
    "gfx1150",
    "gfx1151",
    "gfx1200",
    "gfx1201",
]
CONFIGS = [
    {"layout": "auto", "rows": 32, "cols": 64},
    {"layout": "pad8", "rows": 32, "cols": 64},
    {"layout": "auto", "rows": 64, "cols": 32},
    {"layout": "pad8", "rows": 64, "cols": 32},
    # 8-byte padding: every 16-byte store is one ds_write2_b64 (targets whose model has write2_b64: CDNA)
    {"layout": "pad4", "rows": 32, "cols": 64, "needs": "write2_b64"},
    {"layout": "pad4", "rows": 64, "cols": 32, "needs": "write2_b64"},
]
M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1

# ------------------------------------------------------------------------------------------- ISA text


def kernel_lines(asm):
    """[(text, label or None)] of the kernel body: the function the listing's .amdhsa_kernel names (the first function
    when there is none), from its label to its .Lfunc_end. Device functions placed before it are skipped.
    """
    m = re.search(r"^\s*\.amdhsa_kernel\s+(\S+)", asm, re.M)
    want = m.group(1) if m else None
    out = []
    inside = False
    for raw in asm.splitlines():
        line = raw.split(";", 1)[0].rstrip()
        s = line.strip()
        if not s:
            continue
        if not inside:
            if (
                s.endswith(":")
                and not s.startswith(".")
                and (want is None or s[:-1] == want)
            ):
                inside = True
            continue
        if s.startswith(".Lfunc_end"):
            break
        if s.endswith(":"):
            out.append((None, s[:-1]))
            continue
        if s.startswith("."):
            continue
        out.append((s, None))
    return out


def split_ops(rest):
    """Operands and trailing modifiers ("offset:16", "offset0:2", "sc0", "glc") of one instruction."""
    ops, mods = [], {}
    toks, depth, cur = [], 0, ""
    for ch in rest or "":
        depth += ch in "[(" and 1 or 0
        depth -= ch in "])" and 1 or 0
        if ch == "," and depth == 0:
            toks.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        toks.append(cur)
    for tok in [t.strip() for t in toks]:
        parts = tok.split()
        if not parts:
            continue
        ops.append(parts[0])
        for m in parts[1:]:
            if ":" in m:
                k, v = m.split(":", 1)
                mods[k] = v
            else:
                mods[m] = True
    return ops, mods


def parse_labels(asm):
    """[(index, mnemonic, ops, mods)] and {label: index of the label's first instruction}."""
    insts, labels = [], {}
    for text, label in kernel_lines(asm):
        if label is not None:
            labels[label] = len(insts)
            continue
        for part in text.split("::"):  # VOPD: two instructions on one line
            part = part.strip()
            mn, _, rest = part.partition(" ")
            ops, mods = split_ops(rest.strip())
            insts.append((len(insts), mn, ops, mods))
    return insts, labels


def parse(asm):
    """[(index, mnemonic, ops, mods)] and loops [(first index, last index)]: the natural loops of the control-flow
    graph (Cfg), each as the index range from its header's first instruction to its last instruction.
    """
    insts, labels = parse_labels(asm)
    cfg = Cfg(insts, labels)
    return insts, cfg.loop_ranges()


# ------------------------------------------------------------------------------------------- control flow

TERMINATORS = ("s_endpgm", "s_endpgm_saved", "s_setpc_b64", "s_trap")


class Cfg:
    """Basic blocks of one kernel, their edges, dominators and natural loops.

    A block starts at the kernel entry, at a label and after a branch; it ends at a branch, a terminator or the
    next block. s_branch has one successor (its label), s_cbranch_* two (label and fall-through), s_endpgm none.
    A back edge is an edge to a block that dominates its source; its target heads a natural loop (the blocks that
    reach the source without passing the header). An edge to a block that does not dominate its source is a
    forward edge whatever the block order (LLVM places blocks out of order). A retreating edge that is not a back
    edge (an irreducible loop) is refused (CfgError)."""

    def __init__(self, insts, labels):
        n = len(insts)
        starts = {0} if n else set()
        for lab, i in labels.items():
            if i < n:
                starts.add(i)
        for i, mn, ops, _ in insts:
            if mn == "s_branch" or mn.startswith("s_cbranch") or mn in TERMINATORS:
                if i + 1 < n:
                    starts.add(i + 1)
        self.starts = sorted(starts)
        self.block_of = {}
        self.blocks = []  # [(first, last)]
        for k, a in enumerate(self.starts):
            b = (self.starts[k + 1] if k + 1 < len(self.starts) else n) - 1
            self.blocks.append((a, b))
            for i in range(a, b + 1):
                self.block_of[i] = k
        nb = len(self.blocks)
        self.succ = [[] for _ in range(nb)]
        self.cond = [
            None
        ] * nb  # (mnemonic, taken block, fall-through block) of a conditional branch
        for k, (a, b) in enumerate(self.blocks):
            _, mn, ops, _ = insts[b]
            fall = k + 1 if k + 1 < nb else None
            tgt = None
            if mn == "s_branch" or mn.startswith("s_cbranch"):
                lab = ops[0] if ops else ""
                if lab not in labels:
                    raise CfgError("branch to unknown label %r (inst %d)" % (lab, b))
                tgt = self.block_of.get(labels[lab])
                if tgt is None:
                    raise CfgError("branch past the kernel's end (inst %d)" % b)
            if mn == "s_branch":
                self.succ[k] = [tgt]
            elif mn.startswith("s_cbranch"):
                self.succ[k] = [tgt] + (
                    [fall] if fall is not None and fall != tgt else []
                )
                self.cond[k] = (mn, tgt, fall)
            elif mn in TERMINATORS:
                if mn == "s_setpc_b64":
                    raise CfgError("indirect branch (s_setpc_b64, inst %d)" % b)
                self.succ[k] = []
            else:
                self.succ[k] = [fall] if fall is not None else []
        self.pred = [[] for _ in range(nb)]
        for k in range(nb):
            for t in self.succ[k]:
                self.pred[t].append(k)
        # reverse post-order from the entry (blocks no path reaches are left out)
        seen, post = set(), []
        if nb:
            stack = [(0, iter(self.succ[0]))]
            seen.add(0)
            while stack:
                k, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    post.append(k)
                    stack.pop()
                elif nxt not in seen:
                    seen.add(nxt)
                    stack.append((nxt, iter(self.succ[nxt])))
        self.rpo = post[::-1]
        self.order = {k: i for i, k in enumerate(self.rpo)}
        self.idom = self._dominators()
        # back edges and natural loops (one loop per header: the union of its back edges' bodies)
        self.back = set()
        body = {}
        for k in self.rpo:
            for t in self.succ[k]:
                if self.order[t] <= self.order[k]:
                    if not self.dominates(t, k):
                        raise CfgError(
                            "irreducible control flow (block %d -> %d)" % (k, t)
                        )
                    self.back.add((k, t))
                    blocks = body.setdefault(t, {t})
                    work = [k]
                    while work:
                        x = work.pop()
                        if x not in blocks:
                            blocks.add(x)
                            work += [p for p in self.pred[x] if p in self.order]
        self.loops = [
            Loop(i, h, frozenset(bs)) for i, (h, bs) in enumerate(sorted(body.items()))
        ]
        for L in self.loops:
            inner = [M for M in self.loops if M is not L and L.blocks <= M.blocks]
            L.parent = min(inner, key=lambda M: len(M.blocks)) if inner else None
        self.loop_of = {}  # block -> its innermost loop
        for k in self.rpo:
            ls = [L for L in self.loops if k in L.blocks]
            self.loop_of[k] = min(ls, key=lambda L: len(L.blocks)) if ls else None

    def _dominators(self):
        """Immediate dominators (Cooper, Harvey, Kennedy)."""
        idom = {self.rpo[0]: self.rpo[0]} if self.rpo else {}
        changed = True
        while changed:
            changed = False
            for k in self.rpo[1:]:
                ps = [p for p in self.pred[k] if p in idom]
                if not ps:
                    continue
                new = ps[0]
                for p in ps[1:]:
                    a, b = p, new
                    while a != b:
                        while self.order[a] > self.order[b]:
                            a = idom[a]
                        while self.order[b] > self.order[a]:
                            b = idom[b]
                    new = a
                if idom.get(k) != new:
                    idom[k] = new
                    changed = True
        return idom

    def dominates(self, a, b):
        while True:
            if a == b:
                return True
            if b == self.idom[b]:
                return False
            b = self.idom[b]

    def child_loop(self, k, loop):
        """The loop directly inside `loop` (None: the kernel) that holds block k, or None when k is in no such
        loop."""
        L = self.loop_of.get(k)
        while L is not None and L.parent is not loop:
            L = L.parent
        return L

    def loop_ranges(self):
        out = []
        for L in self.loops:
            idx = [
                i
                for k in L.blocks
                for i in range(self.blocks[k][0], self.blocks[k][1] + 1)
            ]
            out.append((min(idx), max(idx)))
        return out

    def in_loop(self, i):
        return self.loop_of.get(self.block_of.get(i)) is not None


class Loop:
    def __init__(self, ident, header, blocks):
        self.id, self.header, self.blocks, self.parent = ident, header, blocks, None


class CfgError(ValueError):
    pass


# ------------------------------------------------------------------------------------------- evaluator

REG = re.compile(r"^([vs])(?:(\d+)|\[(\d+):(\d+)\])(\.[lh])?$")
# named scalar registers: (keys of Wave.s)
NAMED = {
    "vcc": ["vcc_lo", "vcc_hi"],
    "vcc_lo": ["vcc_lo"],
    "vcc_hi": ["vcc_hi"],
    "exec": ["exec_lo", "exec_hi"],
    "exec_lo": ["exec_lo"],
    "exec_hi": ["exec_hi"],
    "m0": ["m0"],
}


def regs_of(op):
    """('v' | 's', [indices or names]) or None. A 16-bit half (v1.l, v1.h) names its 32-bit register."""
    if op in NAMED:
        return "s", NAMED[op]
    m = REG.match(op)
    if not m:
        return None
    if m.group(2) is not None:
        return m.group(1), [int(m.group(2))]
    return m.group(1), list(range(int(m.group(3)), int(m.group(4)) + 1))


def half_of(op):
    """'.l' / '.h' of a 16-bit register operand (true16 syntax), else None."""
    return op[-2:] if op[-2:] in (".l", ".h") and REG.match(op) else None


def literal(op):
    try:
        return int(op, 0) & M32
    except ValueError:
        return None


def literal64(op):
    try:
        return int(op, 0) & M64
    except ValueError:
        return None


class Wave:
    """Per-lane integer values of one wave: v[r] a list (None = unknown; an element None = unknown in that lane),
    s[r] an int or None (r an index, or a name: vcc_lo / vcc_hi / exec_lo / exec_hi / m0 / scc). exec masks the
    lanes a VALU write changes; LDS accesses of lanes outside exec are inactive."""

    def __init__(self, wave, tid0, active=None):
        self.n = wave
        self.v = {0: [(tid0 + lane) & M32 for lane in range(wave)]}
        self.s = {}
        self.kernarg = (
            None  # {byte offset: byte} of the bound kernel arguments (load_scalar)
        )
        act = wave if active is None else max(0, min(wave, active))
        mask = (1 << act) - 1
        self.s["exec_lo"] = mask & M32
        if wave == 64:
            self.s["exec_hi"] = mask >> 32

    def copy(self):
        w = Wave.__new__(Wave)
        w.n, w.v, w.s, w.kernarg = self.n, dict(self.v), dict(self.s), self.kernarg
        return w

    def same(self, other):
        return self.v == other.v and self.s == other.s

    # ---- masks (exec, vcc, a v_cmp result): wave-wide bit masks
    def mask(self, op):
        """The wave-wide bit mask held by a scalar operand (vcc, exec, s[2:3], s4 on wave32), or None."""
        if self.n == 32:
            x = self.sget(op)
            return None if x is None else x & M32
        return self.sget64(op)

    def exec_mask(self):
        return self.mask("exec" if self.n == 64 else "exec_lo")

    def put_mask(self, op, m):
        if self.n == 32 or regs_of(op) is None or len(regs_of(op)[1]) == 1:
            self.sput(op, m)
        else:
            self.sput64(op, m)

    # ---- scalar operands
    def sget(self, op):
        r = regs_of(op)
        if r:
            kind, idx = r
            if kind == "v":
                return None
            return self.s.get(idx[0])
        return literal(op)

    def sget64(self, op):
        r = regs_of(op)
        if r:
            kind, idx = r
            if kind == "v" or len(idx) < 2:
                return None if kind == "v" else self.s.get(idx[0])
            a, b = self.s.get(idx[0]), self.s.get(idx[1])
            return None if a is None or b is None else a | (b << 32)
        return literal64(op)

    def sput(self, op, x):
        r = regs_of(op)
        if r and r[0] == "s":
            self.s[r[1][0]] = None if x is None else x & M32

    def sput64(self, op, x):
        r = regs_of(op)
        if r and r[0] == "s":
            for k, reg in enumerate(r[1][:2]):
                self.s[reg] = None if x is None else (x >> (32 * k)) & M32

    # ---- vector operands
    def get(self, op, lane_vec=True):
        """32-bit operand as a per-lane list (or None for unknown)."""
        if (
            op.startswith("-")
            and literal(op) is None
            or op.startswith("|")
            or op.startswith("neg(")
            or op.startswith("abs(")
        ):
            return None
        if op.startswith("sext("):
            return None
        r = regs_of(op)
        if r:
            kind, idx = r
            if kind == "v":
                x = self.v.get(idx[0])
            else:
                y = self.s.get(idx[0])
                x = None if y is None else [y] * self.n
            h = half_of(op)
            if x is not None and h:
                x = [
                    None if e is None else (e >> 16 if h == ".h" else e & 0xFFFF)
                    for e in x
                ]
            return x
        x = literal(op)
        return None if x is None else [x] * self.n

    def get64(self, op):
        r = regs_of(op)
        if r and len(r[1]) == 2:
            kind, (lo, hi) = r
            if kind == "v":
                a, b = self.v.get(lo), self.v.get(hi)
                if a is None or b is None:
                    return None
                return [
                    None if x is None or y is None else x | (y << 32)
                    for x, y in zip(a, b)
                ]
            x = self.sget64(op)
            return None if x is None else [x] * self.n
        if r is None:
            x = literal64(op)
            return None if x is None else [x] * self.n
        return self.get(op)  # a 32-bit register, zero-extended

    def put(self, op, vals, width=32):
        """Writes a per-lane result (VALU: only the lanes in exec change; an unknown exec keeps a lane's value only
        when old and new agree). A scalar destination takes lane 0's value."""
        r = regs_of(op)
        if not r:
            return
        kind, idx = r
        h = half_of(op)
        for k, reg in enumerate(idx):
            if vals is None:
                w = None
            elif width == 64:
                w = (
                    [None if x is None else (x >> (32 * k)) & M32 for x in vals]
                    if k < 2
                    else None
                )
            else:
                w = [None if x is None else x & M32 for x in vals] if k == 0 else None
            if kind == "s":
                self.s[reg] = None if w is None else w[0]
                continue
            old = self.v.get(reg)
            if h and w is not None:
                # a 16-bit half: the other half keeps its bits
                w = [
                    (
                        None
                        if x is None or o is None
                        else (
                            (o & 0xFFFF) | ((x & 0xFFFF) << 16)
                            if h == ".h"
                            else (o & 0xFFFF0000) | (x & 0xFFFF)
                        )
                    )
                    for x, o in zip(w, old or [None] * self.n)
                ]
            elif h:
                w = None
            self.v[reg] = self.under_exec(old, w)

    def under_exec(self, old, new):
        ex = self.exec_mask()
        full = (1 << self.n) - 1
        if ex == full:
            return new
        old = old or [None] * self.n
        new = new or [None] * self.n
        out = []
        for lane in range(self.n):
            if ex is None:
                out.append(new[lane] if new[lane] == old[lane] else None)
            else:
                out.append(new[lane] if ex >> lane & 1 else old[lane])
        return None if all(x is None for x in out) else out

    def put_lane(self, op, lane, x):
        """v_writelane: one lane, whatever exec."""
        r = regs_of(op)
        if r and r[0] == "v":
            old = list(self.v.get(r[1][0]) or [None] * self.n)
            old[lane] = None if x is None else x & M32
            self.v[r[1][0]] = None if all(e is None for e in old) else old


def meet(states):
    """The state at a join: a register (a lane of a vector register) keeps its value only when every incoming path
    has that value; a register one path did not define (or defined differently) is unknown.
    """
    if len(states) == 1:
        return states[0].copy()
    w = states[0].copy()
    for r in set(w.s).union(*(x.s.keys() for x in states[1:])):
        vals = [x.s.get(r) for x in states]
        w.s[r] = vals[0] if all(x == vals[0] for x in vals[1:]) else None
    for r in set(w.v).union(*(x.v.keys() for x in states[1:])):
        vals = [x.v.get(r) for x in states]
        if all(x == vals[0] for x in vals[1:]):
            w.v[r] = vals[0]
        elif any(x is None for x in vals):
            w.v[r] = None
        else:
            lanes = [
                c[0] if all(e == c[0] for e in c[1:]) else None for c in zip(*vals)
            ]
            w.v[r] = None if all(e is None for e in lanes) else lanes
    return w


def s32(x):
    return x - (1 << 32) if x & 0x80000000 else x


def sx(x, bits):
    x &= (1 << bits) - 1
    return x - (1 << bits) if x >> (bits - 1) & 1 else x


def i24(x):
    return sx(x, 24)


def lanewise(fn, *cols):
    if any(c is None for c in cols):
        return None
    out = [None if None in xs else fn(*xs) & M32 for xs in zip(*cols)]
    return None if all(x is None for x in out) else out


# ---- f32 (the integer-division idiom: v_cvt_f32_u32, v_rcp_iflag_f32, v_mul_f32, v_cvt_u32_f32)
def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & M32))[0]


def bits32(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000


def rcp32(b):
    x = f32(b)
    if x == 0:
        return bits32(math.copysign(math.inf, x))
    return bits32(1.0 / x)


def cvt_u32_f32(b):
    x = f32(b)
    if x != x or x <= 0:
        return 0
    return M32 if x >= 4294967296.0 else int(x)


def cvt_i32_f32(b):
    x = f32(b)
    if x != x:
        return 0
    if x >= 2147483648.0:
        return 0x7FFFFFFF
    if x <= -2147483648.0:
        return 0x80000000
    return int(x) & M32


BIN = {
    "add_u32": lambda a, b: a + b,
    "add_nc_u32": lambda a, b: a + b,
    "add_i32": lambda a, b: a + b,
    "add_co_u32": lambda a, b: a + b,
    "add_co_i32": lambda a, b: a + b,
    "sub_u32": lambda a, b: a - b,
    "sub_nc_u32": lambda a, b: a - b,
    "sub_i32": lambda a, b: a - b,
    "sub_co_u32": lambda a, b: a - b,
    "sub_co_i32": lambda a, b: a - b,
    "subrev_u32": lambda a, b: b - a,
    "subrev_nc_u32": lambda a, b: b - a,
    "subrev_co_u32": lambda a, b: b - a,
    "lshlrev_b32": lambda a, b: b << (a & 31),
    "lshrrev_b32": lambda a, b: b >> (a & 31),
    "ashrrev_i32": lambda a, b: s32(b) >> (a & 31),
    "lshl_b32": lambda a, b: a << (b & 31),
    "lshr_b32": lambda a, b: a >> (b & 31),
    "ashr_i32": lambda a, b: s32(a) >> (b & 31),
    "and_b32": lambda a, b: a & b,
    "or_b32": lambda a, b: a | b,
    "xor_b32": lambda a, b: a ^ b,
    "andn2_b32": lambda a, b: a & ~b,
    "and_not1_b32": lambda a, b: a & ~b,
    "orn2_b32": lambda a, b: a | ~b,
    "or_not1_b32": lambda a, b: a | ~b,
    "nand_b32": lambda a, b: ~(a & b),
    "nor_b32": lambda a, b: ~(a | b),
    "xnor_b32": lambda a, b: ~(a ^ b),
    "mul_lo_u32": lambda a, b: a * b,
    "mul_i32": lambda a, b: a * b,
    "mul_hi_u32": lambda a, b: (a * b) >> 32,
    "mul_hi_i32": lambda a, b: (s32(a) * s32(b)) >> 32,
    "mul_u32_u24": lambda a, b: (a & 0xFFFFFF) * (b & 0xFFFFFF),
    "mul_hi_u32_u24": lambda a, b: ((a & 0xFFFFFF) * (b & 0xFFFFFF)) >> 32,
    "mul_i32_i24": lambda a, b: i24(a) * i24(b),
    "mul_hi_i32_i24": lambda a, b: (i24(a) * i24(b)) >> 32,
    "mul_lo_u16": lambda a, b: ((a & 0xFFFF) * (b & 0xFFFF)) & 0xFFFF,
    "add_u16": lambda a, b: (a + b) & 0xFFFF,
    "sub_u16": lambda a, b: (a - b) & 0xFFFF,
    "lshlrev_b16": lambda a, b: ((b & 0xFFFF) << (a & 15)) & 0xFFFF,
    "lshrrev_b16": lambda a, b: (b & 0xFFFF) >> (a & 15),
    "max_u32": max,
    "min_u32": min,
    "max_i32": lambda a, b: max(s32(a), s32(b)),
    "min_i32": lambda a, b: min(s32(a), s32(b)),
    "lshl1_add_u32": lambda a, b: (a << 1) + b,
    "lshl2_add_u32": lambda a, b: (a << 2) + b,
    "lshl3_add_u32": lambda a, b: (a << 3) + b,
    "lshl4_add_u32": lambda a, b: (a << 4) + b,
    "bfe_u32": lambda a, b: (a >> (b & 31)) & ((1 << ((b >> 16) & 0x7F)) - 1),
    "bfe_i32": lambda a, b: (
        sx((a >> (b & 31)), (b >> 16) & 0x7F) if (b >> 16) & 0x7F else 0
    ),
    "bfm_b32": lambda a, b: ((1 << (a & 31)) - 1) << (b & 31),
    "pack_ll_b32_b16": lambda a, b: (a & 0xFFFF) | (b << 16),
    "pack_lh_b32_b16": lambda a, b: (a & 0xFFFF) | (b & 0xFFFF0000),
    "pack_hl_b32_b16": lambda a, b: (a >> 16) | (b << 16),
    "pack_hh_b32_b16": lambda a, b: (a >> 16) | (b & 0xFFFF0000),
    "mul_f32": lambda a, b: bits32(f32(a) * f32(b)),
    "add_f32": lambda a, b: bits32(f32(a) + f32(b)),
    "sub_f32": lambda a, b: bits32(f32(a) - f32(b)),
    "subrev_f32": lambda a, b: bits32(f32(b) - f32(a)),
}
UN = {
    "not_b32": lambda a: ~a,
    "abs_i32": lambda a: abs(s32(a)),
    "brev_b32": lambda a: int("{:032b}".format(a)[::-1], 2),
    "bcnt1_i32_b32": lambda a: bin(a).count("1"),
    "ff1_i32_b32": lambda a: (a & -a).bit_length() - 1 if a else M32,
    "sext_i32_i8": lambda a: sx(a, 8),
    "sext_i32_i16": lambda a: sx(a, 16),
    "cvt_u32_u16": lambda a: a & 0xFFFF,
    "cvt_i32_i16": lambda a: sx(a, 16),
    "cvt_f32_u32": lambda a: bits32(float(a)),
    "cvt_f32_i32": lambda a: bits32(float(s32(a))),
    "cvt_f32_ubyte0": lambda a: bits32(float(a & 0xFF)),
    "cvt_f32_ubyte1": lambda a: bits32(float((a >> 8) & 0xFF)),
    "cvt_f32_ubyte2": lambda a: bits32(float((a >> 16) & 0xFF)),
    "cvt_f32_ubyte3": lambda a: bits32(float(a >> 24)),
    "cvt_u32_f32": cvt_u32_f32,
    "cvt_i32_f32": cvt_i32_f32,
    "rcp_f32": rcp32,
    "rcp_iflag_f32": rcp32,
    "trunc_f32": lambda a: (
        bits32(float(math.trunc(f32(a)))) if math.isfinite(f32(a)) else a
    ),
}
TER = {
    "lshl_add_u32": lambda a, b, c: (a << (b & 31)) + c,
    "add_lshl_u32": lambda a, b, c: ((a + b) & M32) << (c & 31),
    "lshl_or_b32": lambda a, b, c: (a << (b & 31)) | c,
    "and_or_b32": lambda a, b, c: (a & b) | c,
    "or3_b32": lambda a, b, c: a | b | c,
    "xor3_b32": lambda a, b, c: a ^ b ^ c,
    "add3_u32": lambda a, b, c: a + b + c,
    "xad_u32": lambda a, b, c: (a ^ b) + c,
    "mad_u32_u24": lambda a, b, c: (a & 0xFFFFFF) * (b & 0xFFFFFF) + c,
    "mad_i32_i24": lambda a, b, c: i24(a) * i24(b) + c,
    "mad_u32_u16": lambda a, b, c: (a & 0xFFFF) * (b & 0xFFFF) + c,
    "mad_u16": lambda a, b, c: ((a & 0xFFFF) * (b & 0xFFFF) + c) & 0xFFFF,
    "bfe_u32": lambda a, b, c: (a >> (b & 31)) & ((1 << (c & 31)) - 1),
    "bfe_i32": lambda a, b, c: sx(a >> (b & 31), c & 31) if c & 31 else 0,
    "bfi_b32": lambda a, b, c: (a & b) | (~a & c),
    "alignbit_b32": lambda a, b, c: ((a << 32) | b) >> (c & 31),
    "alignbyte_b32": lambda a, b, c: ((a << 32) | b) >> (8 * (c & 3)),
    "med3_u32": lambda a, b, c: sorted((a, b, c))[1],
    "med3_i32": lambda a, b, c: sorted((s32(a), s32(b), s32(c)))[1],
    "max3_u32": lambda a, b, c: max(a, b, c),
    "min3_u32": lambda a, b, c: min(a, b, c),
    "max3_i32": lambda a, b, c: max(s32(a), s32(b), s32(c)),
    "min3_i32": lambda a, b, c: min(s32(a), s32(b), s32(c)),
}
# 64-bit scalar logic (masks): s_and_b64 ...
BIN64 = {
    "and_b64": lambda a, b: a & b,
    "or_b64": lambda a, b: a | b,
    "xor_b64": lambda a, b: a ^ b,
    "andn2_b64": lambda a, b: a & ~b,
    "and_not1_b64": lambda a, b: a & ~b,
    "orn2_b64": lambda a, b: a | ~b,
    "or_not1_b64": lambda a, b: a | ~b,
    "nand_b64": lambda a, b: ~(a & b),
    "nor_b64": lambda a, b: ~(a | b),
    "xnor_b64": lambda a, b: ~(a ^ b),
    "lshl_b64": lambda a, b: a << (b & 63),
    "lshr_b64": lambda a, b: a >> (b & 63),
}
# exec <- f(source, exec) of s_*_saveexec_b32 / _b64 (the destination gets the old exec)
SAVEEXEC = {
    "and": lambda s, e: s & e,
    "or": lambda s, e: s | e,
    "xor": lambda s, e: s ^ e,
    "andn2": lambda s, e: s & ~e,
    "and_not0": lambda s, e: ~s & e,
    "andn1": lambda s, e: ~s & e,
    "and_not1": lambda s, e: s & ~e,
    "orn2": lambda s, e: s | ~e,
    "or_not1": lambda s, e: s | ~e,
    "orn1": lambda s, e: ~s | e,
    "or_not0": lambda s, e: ~s | e,
    "nand": lambda s, e: ~(s & e),
    "nor": lambda s, e: ~(s | e),
    "xnor": lambda s, e: ~(s ^ e),
}
CMP = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lg": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "t": lambda a, b: True,
    "f": lambda a, b: False,
}
CMP_TYPES = {
    "u32": lambda x: x & M32,
    "i32": lambda x: s32(x & M32),
    "u16": lambda x: x & 0xFFFF,
    "i16": lambda x: sx(x, 16),
    "u64": lambda x: x & M64,
    "i64": lambda x: sx(x, 64),
}
CMP_RE = re.compile(
    r"^(v_cmpx?|s_cmpk?)_(eq|ne|lg|lt|le|gt|ge|t|f)_(u32|i32|u16|i16|u64|i64)$"
)
SDWA_SEL = {
    "BYTE_0": (0, 8),
    "BYTE_1": (8, 8),
    "BYTE_2": (16, 8),
    "BYTE_3": (24, 8),
    "WORD_0": (0, 16),
    "WORD_1": (16, 16),
    "DWORD": (0, 32),
}
SALU_SCC = {
    # SCC each SALU op leaves (a, b: unsigned 32-bit sources, r: the 32-bit result), the ISA's definitions
    "add_u32": lambda a, b, r: int(a + b > M32),
    "add_co_u32": lambda a, b, r: int(a + b > M32),
    "sub_u32": lambda a, b, r: int(b > a),
    "sub_co_u32": lambda a, b, r: int(b > a),
    "add_i32": lambda a, b, r: int(not -(1 << 31) <= s32(a) + s32(b) < (1 << 31)),
    "add_co_i32": lambda a, b, r: int(not -(1 << 31) <= s32(a) + s32(b) < (1 << 31)),
    "sub_i32": lambda a, b, r: int(not -(1 << 31) <= s32(a) - s32(b) < (1 << 31)),
    "sub_co_i32": lambda a, b, r: int(not -(1 << 31) <= s32(a) - s32(b) < (1 << 31)),
    "min_u32": lambda a, b, r: int(a < b),
    "max_u32": lambda a, b, r: int(a > b),
    "min_i32": lambda a, b, r: int(s32(a) < s32(b)),
    "max_i32": lambda a, b, r: int(s32(a) > s32(b)),
}
# SALU ops whose SCC is "result != 0"
SCC_NONZERO = {
    "and_b32",
    "or_b32",
    "xor_b32",
    "andn2_b32",
    "and_not1_b32",
    "orn2_b32",
    "or_not1_b32",
    "nand_b32",
    "nor_b32",
    "xnor_b32",
    "not_b32",
    "lshl_b32",
    "lshr_b32",
    "ashr_i32",
    "bfe_u32",
    "bfe_i32",
    "abs_i32",
    "bcnt1_i32_b32",
}
# SALU ops that leave SCC as it was
SALU_KEEPS_SCC = (
    "s_mov_",
    "s_movk_",
    "s_cmov",
    "s_cselect_",
    "s_mul_i32",
    "s_mulk_i32",
    "s_mul_hi_",
    "s_load",
    "s_buffer_load",
    "s_store",
    "s_waitcnt",
    "s_wait_",
    "s_nop",
    "s_barrier",
    "s_sleep",
    "s_delay",
    "s_setprio",
    "s_sched",
    "s_set_",
    "s_clause",
    "s_dcache",
    "s_icache",
    "s_sendmsg",
    "s_getpc",
    "s_pack_",
    "s_sext_",
    "s_brev_",
    "s_ff",
    "s_flbit",
    "s_bitset",
    "s_version",
    "s_trap",
    "s_endpgm",
    "s_branch",
    "s_cbranch",
    "s_inst_prefetch",
    "s_ttrace",
)


def base_mnemonic(mn):
    for suf in ("_e32", "_e64", "_e64_dpp", "_dpp", "_sdwa", "_e32_dpp", "_e64_sdwa"):
        if mn.endswith(suf):
            return mn[: -len(suf)], suf
    return mn, ""


def sdwa_src(x, sel, signed):
    if x is None:
        return None
    off, bits = SDWA_SEL.get(sel or "DWORD", (0, 32))
    return [
        (
            None
            if e is None
            else (
                (sx(e >> off, bits) & M32)
                if signed and bits < 32
                else (e >> off) & ((1 << bits) - 1)
            )
        )
        for e in x
    ]


def sdwa_dst(old, r, sel, unused):
    off, bits = SDWA_SEL.get(sel or "DWORD", (0, 32))
    if bits == 32 or r is None:
        return r
    m = ((1 << bits) - 1) << off
    out = []
    old = old or [None] * len(r)
    for x, o in zip(r, old):
        if x is None:
            out.append(None)
            continue
        v = (x << off) & m
        if unused == "UNUSED_PRESERVE":
            out.append(None if o is None else (o & ~m & M32) | v)
        elif unused == "UNUSED_SEXT":
            out.append((sx(x, bits) << off) & M32)
        else:
            out.append(v)
    return out


def sources(w, srcs, mods, suf):
    """Per-lane source values (32-bit), SDWA selects applied."""
    if suf.endswith("sdwa"):
        out = []
        for k, op in enumerate(srcs):
            signed = op.startswith("sext(")
            if signed:
                op = op[5:-1]
            out.append(sdwa_src(w.get(op), mods.get("src%d_sel" % k), signed))
        return out
    return [w.get(op) for op in srcs]


def sdwa_out(w, dst, r, mods, suf):
    """An SDWA result placed by dst_sel / dst_unused (other forms: r unchanged)."""
    if not suf.endswith("sdwa"):
        return r
    reg = regs_of(dst)
    old = w.v.get(reg[1][0]) if reg and reg[0] == "v" else None
    return sdwa_dst(
        old, r, mods.get("dst_sel"), mods.get("dst_unused", "UNUSED_PRESERVE")
    )


def set_scc(w, x):
    w.s["scc"] = x
    w.scc_set = True


def step(w, mn, ops, mods):
    """Executes one non-LDS instruction on wave w (unknown results for anything outside the subset). A SALU
    instruction that may write SCC and is not modelled leaves SCC unknown."""
    base, _ = base_mnemonic(mn)
    w.scc_set = False
    run(w, mn, ops, mods)
    if base.startswith("s_") and not base.startswith(SALU_KEEPS_SCC) and not w.scc_set:
        w.s["scc"] = None


def run(w, mn, ops, mods):
    base, suf = base_mnemonic(mn)
    if base in ("s_swappc_b64", "s_call_b64"):
        # a call to a device function: its effect on registers is not evaluated, so every register is unknown after
        # it (exec is restored by the callee); its own LDS accesses are not priced
        ex = {k: w.s.get(k) for k in ("exec_lo", "exec_hi")}
        w.v = {r: None for r in w.v}
        w.s = {r: None for r in w.s}
        w.s.update(ex)
        return
    if mn.startswith("v_dual_"):
        base = "v_" + mn[len("v_dual_") :]
    salu = base.startswith("s_")
    if not ops:
        return
    dst = ops[0]
    if base.startswith(("s_load", "s_buffer_load")):
        return load_scalar(w, base, ops, mods)
    if base.startswith(("global_", "buffer_", "flat_", "scratch_", "image_", "ds_")):
        if (
            base.startswith(("global_load", "buffer_load", "flat_load", "scratch_load"))
            or "_rtn" in base
        ):
            w.put(dst, None)
        elif "atomic" in base and mods.get("glc", mods.get("sc0")):
            w.put(dst, None)
        return
    m = CMP_RE.match(base)
    if m:
        return compare(w, m.group(1), m.group(2), m.group(3), ops, suf)
    if base.startswith(("s_bitcmp0_b32", "s_bitcmp1_b32")):
        a, b = w.sget(ops[0]), w.sget(ops[1])
        set_scc(
            w,
            (
                None
                if a is None or b is None
                else int((a >> (b & 31) & 1) == (base == "s_bitcmp1_b32"))
            ),
        )
        return
    if base.startswith("v_cmp"):
        # a compare outside the subset (floats, class): its mask is unknown
        if base.startswith("v_cmpx"):
            w.put_mask("exec" if w.n == 64 else "exec_lo", None)
        if len(ops) >= 3:
            w.put_mask(ops[0], None)
        return
    if base.startswith(
        (
            "s_waitcnt",
            "s_wait_",
            "s_barrier",
            "s_nop",
            "s_cbranch",
            "s_branch",
            "s_setprio",
            "s_endpgm",
            "s_sched",
            "s_set_",
            "s_sleep",
            "s_delay",
            "s_cmp",
            "v_cmp",
            "s_bitcmp",
            "s_clause",
        )
    ):
        return
    if (
        suf in ("_dpp", "_e64_dpp", "_e32_dpp")
        or "op_sel" in mods
        and base != "v_pk_mov_b32"
    ):
        w.put(dst, None)
        return
    if any(k in mods for k in ("clamp", "mul", "div", "row_mask", "quad_perm")):
        w.put(dst, None)
        return
    op = base[2:] if base.startswith(("v_", "s_")) else base
    srcs = ops[1:]
    # carry-out forms (v_add_co_u32 vD, vcc | s[..] | null, a, b; v_mad_u64_u32 v[D:D+1], s[..] | null, a, b, c):
    # drop the carry destination
    if (
        not salu
        and op
        in ("add_co_u32", "sub_co_u32", "subrev_co_u32", "mad_u64_u32", "mad_i64_i32")
        and len(srcs) >= 3
        and (srcs[0] in ("vcc", "vcc_lo", "null") or srcs[0].startswith("s"))
    ):
        if srcs[0] != "null":
            w.put_mask(srcs[0], None)  # the carry-out mask is not modelled
        srcs = srcs[1:]
    elif (
        not salu
        and ("_co_" in op or op.startswith(("addc", "subb")))
        and len(srcs) >= 3
    ):
        if srcs[0] in ("vcc", "vcc_lo") or srcs[0].startswith("s"):
            w.put_mask(srcs[0], None)
    if salu:
        if salu_op(w, op, dst, srcs, mods):
            return
    if op in ("mov_b32", "mov_b64"):
        if op == "mov_b64":
            w.put(dst, w.get64(srcs[0]), 64)
        else:
            r = sources(w, srcs[:1], mods, suf)[0]
            w.put(dst, sdwa_out(w, dst, r, mods, suf))
        return
    if op == "pk_mov_b32" and len(srcs) >= 2:
        sel = [int(x) for x in mods.get("op_sel", "[0,0]").strip("[]").split(",")]
        a, b = w.get64(srcs[0]), w.get64(srcs[1])
        lo = (
            None
            if a is None
            else [None if x is None else (x >> (32 * sel[0])) & M32 for x in a]
        )
        hi = (
            None
            if b is None
            else [None if x is None else (x >> (32 * sel[1])) & M32 for x in b]
        )
        r = regs_of(dst)
        if r and r[0] == "v" and len(r[1]) == 2:
            w.put("v%d" % r[1][0], lo)
            w.put("v%d" % r[1][1], hi)
        return
    if op == "readfirstlane_b32":
        x = w.get(srcs[0])
        ex = w.exec_mask()
        lane = (ex & -ex).bit_length() - 1 if ex else 0
        w.sput(dst, None if x is None or ex is None else x[lane])
        return
    if op == "readlane_b32":
        x, ln = w.get(srcs[0]), w.sget(srcs[1])
        w.sput(dst, None if x is None or ln is None else x[ln % w.n])
        return
    if op == "writelane_b32":
        x, ln = w.sget(srcs[0]), w.sget(srcs[1])
        if ln is None:
            w.put(dst, None)
        else:
            w.put_lane(dst, ln % w.n, x)
        return
    if op == "cndmask_b32" and len(srcs) >= 3:
        a, b = sources(w, srcs[:2], mods, suf)
        msk = w.mask(srcs[2])
        if a is None or b is None:
            w.put(dst, None)
            return
        if msk is None:
            r = [x if x == y else None for x, y in zip(a, b)]
        else:
            r = [y if msk >> lane & 1 else x for lane, (x, y) in enumerate(zip(a, b))]
        w.put(dst, None if all(x is None for x in r) else r)
        return
    if op in ("mbcnt_lo_u32_b32", "mbcnt_hi_u32_b32"):
        a, b = w.get(srcs[0]), w.get(srcs[1])
        if a is None or b is None or a[0] != M32:
            w.put(dst, None)
            return
        hi = op.startswith("mbcnt_hi")
        w.put(
            dst,
            [
                (
                    None
                    if b[lane] is None
                    else ((max(0, lane - 32) if hi else min(lane, 32)) + b[lane]) & M32
                )
                for lane in range(w.n)
            ],
        )
        return
    if op in ("lshl_add_u64",):
        a, b, c = w.get64(srcs[0]), w.get(srcs[1]), w.get64(srcs[2])
        w.put(dst, lanewise64(lambda x, y, z: (x << (y & 63)) + z, a, b, c), 64)
        return
    if op in ("lshlrev_b64", "lshrrev_b64", "ashrrev_i64"):
        a, b = w.get(srcs[0]), w.get64(srcs[1])
        f = {
            "lshlrev_b64": lambda x, y: y << (x & 63),
            "lshrrev_b64": lambda x, y: y >> (x & 63),
            "ashrrev_i64": lambda x, y: sx(y, 64) >> (x & 63),
        }[op]
        w.put(dst, lanewise64(f, a, b), 64)
        return
    if op in ("mad_u64_u32", "mad_i64_i32") and len(srcs) == 3:
        a, b, c = w.get(srcs[0]), w.get(srcs[1]), w.get64(srcs[2])
        if op == "mad_u64_u32":
            f = lambda x, y, z: x * y + z  # noqa: E731
        else:
            f = lambda x, y, z: s32(x) * s32(y) + z  # noqa: E731
        w.put(dst, lanewise64(f, a, b, c), 64)
        return
    if op in ("add_u64", "add_nc_u64", "add_co_u64"):
        a, b = w.get64(srcs[0]), w.get64(srcs[1])
        w.put(dst, lanewise64(lambda x, y: x + y, a, b), 64)
        return
    if op in ("bitop3_b32", "bitop3_b16") and len(srcs) >= 3 and "bitop3" in mods:
        t = int(mods["bitop3"], 0)

        def bitop3(a, b, c):
            r = 0
            for m in range(
                8
            ):  # minterm m = (a bit, b bit, c bit) as a << 2 | b << 1 | c
                if t >> m & 1:
                    r |= (
                        (a if m & 4 else ~a)
                        & (b if m & 2 else ~b)
                        & (c if m & 1 else ~c)
                    )
            return r

        w.put(dst, lanewise(bitop3, w.get(srcs[0]), w.get(srcs[1]), w.get(srcs[2])))
        return
    if op in UN and len(srcs) >= 1:
        r = lanewise(UN[op], *sources(w, srcs[:1], mods, suf))
        w.put(dst, sdwa_out(w, dst, r, mods, suf))
        return
    if op in TER and len(srcs) >= 3:
        w.put(dst, lanewise(TER[op], w.get(srcs[0]), w.get(srcs[1]), w.get(srcs[2])))
        return
    if op in BIN and len(srcs) >= 2:
        r = lanewise(BIN[op], *sources(w, srcs[:2], mods, suf))
        w.put(dst, sdwa_out(w, dst, r, mods, suf))
        return
    if op in TER and len(srcs) >= 3:
        w.put(dst, lanewise(TER[op], w.get(srcs[0]), w.get(srcs[1]), w.get(srcs[2])))
        return
    if op in ("fma_f32", "fmac_f32", "mad_f32", "mac_f32"):
        w.put(dst, None)
        return
    if salu:
        r = regs_of(dst)
        if r and r[0] == "s":
            for reg in r[1]:
                w.s[reg] = None
        return
    w.put(dst, None)


def lanewise64(fn, *cols):
    if any(c is None for c in cols):
        return None
    out = [None if None in xs else fn(*xs) & M64 for xs in zip(*cols)]
    return None if all(x is None for x in out) else out


def salu_op(w, op, dst, srcs, mods):
    """Scalar forms that need SCC, 64-bit masks or an immediate destination. True when handled."""
    if op in ("cselect_b32", "cselect_b64"):
        scc = w.s.get("scc")
        if op == "cselect_b32":
            a, b = w.sget(srcs[0]), w.sget(srcs[1])
            w.sput(dst, (a if a == b else None) if scc is None else (a if scc else b))
        else:
            a, b = w.sget64(srcs[0]), w.sget64(srcs[1])
            w.sput64(dst, (a if a == b else None) if scc is None else (a if scc else b))
        return True
    if op in ("cmov_b32", "cmovk_i32"):
        scc = w.s.get("scc")
        x = w.sget(srcs[0])
        if op == "cmovk_i32" and x is not None:
            x = sx(x, 16) & M32
        if scc is None:
            if w.sget(dst) != x:
                w.sput(dst, None)
        elif scc:
            w.sput(dst, x)
        return True
    if op == "movk_i32":
        x = w.sget(srcs[0])
        w.sput(dst, None if x is None else sx(x, 16) & M32)
        return True
    if op in ("mulk_i32", "addk_i32", "addk_co_i32"):
        a, k = w.sget(dst), w.sget(srcs[0])
        if a is None or k is None:
            w.sput(dst, None)
            return True
        k = sx(k, 16)
        if op == "mulk_i32":
            w.sput(dst, (s32(a) * k) & M32)
        else:
            r = s32(a) + k
            w.sput(dst, r & M32)
            set_scc(w, int(not -(1 << 31) <= r < (1 << 31)))
        return True
    if op in ("mov_b64",):
        w.sput64(dst, w.sget64(srcs[0]))
        return True
    if op in ("not_b64",):
        a = w.sget64(srcs[0])
        r = None if a is None else ~a & M64
        w.sput64(dst, r)
        set_scc(w, None if r is None else int(r != 0))
        return True
    if op in BIN64:
        a, b = w.sget64(srcs[0]), w.sget64(srcs[1])
        r = None if a is None or b is None else BIN64[op](a, b) & M64
        r = absorbed(op, a, b, M64) if r is None else r
        w.sput64(dst, r)
        set_scc(w, None if r is None else int(r != 0))
        return True
    m = re.match(r"^(\w+?)_saveexec_b(32|64)$", op)
    if m and m.group(1) in SAVEEXEC:
        ex = "exec_lo" if m.group(2) == "32" else "exec"
        old = w.mask(ex)
        src = w.sget(srcs[0]) if m.group(2) == "32" else w.sget64(srcs[0])
        full = M32 if m.group(2) == "32" else M64
        new = (
            None
            if old is None or src is None
            else SAVEEXEC[m.group(1)](src, old) & full
        )
        if m.group(2) == "32":
            w.sput(dst, old)
            w.sput(ex, new)
        else:
            w.sput64(dst, old)
            w.sput64(ex, new)
        set_scc(w, None if new is None else int(new != 0))
        return True
    if op in ("addc_u32", "add_co_ci_u32", "subb_u32", "sub_co_ci_u32"):
        a, b, c = w.sget(srcs[0]), w.sget(srcs[1]), w.s.get("scc")
        if None in (a, b, c):
            w.sput(dst, None)
            return True
        if op.startswith("add"):
            r = a + b + c
            set_scc(w, int(r > M32))
        else:
            r = a - b - c
            set_scc(w, int(r < 0))
        w.sput(dst, r & M32)
        return True
    if op in BIN or op in UN:
        fn = BIN.get(op) or UN.get(op)
        args = [w.sget(s) for s in (srcs[:2] if op in BIN else srcs[:1])]
        if any(a is None for a in args):
            r = absorbed(op, args[0], args[1], M32) if op in BIN else None
            w.sput(dst, r)
            if r is not None and op in SCC_NONZERO:
                set_scc(w, int(r != 0))
            return True
        r = fn(*args) & M32
        w.sput(dst, r)
        if op in SALU_SCC:
            set_scc(w, SALU_SCC[op](args[0], args[1], r))
        elif op in SCC_NONZERO:
            set_scc(w, int(r != 0))
        return True
    return False


def absorbed(op, a, b, full):
    """The result of a bitwise and / or with one unknown operand when the known one decides it (x | ~0 = ~0,
    x & 0 = 0): restoring a saved full exec mask after a branch on unknown lanes keeps it known.
    """
    k = a if a is not None else b
    if k is None:
        return None
    if op in ("or_b32", "or_b64") and k == full:
        return full
    if op in ("and_b32", "and_b64") and k == 0:
        return 0
    return None


def compare(w, kind, cond, typ, ops, suf):
    """s_cmp_* (SCC) and v_cmp_* / v_cmpx_* (a lane mask: vcc, an SGPR pair or, for v_cmpx, exec)."""
    f, t = CMP[cond], CMP_TYPES[typ]
    wide = typ.endswith("64")
    if kind.startswith("s_cmp"):
        get = w.sget64 if wide else w.sget
        a, b = get(ops[0]), get(ops[1])
        if kind == "s_cmpk" and b is not None:
            b = sx(b, 16) & M32 if typ == "i32" else b & 0xFFFF
        set_scc(w, None if a is None or b is None else int(f(t(a), t(b))))
        return
    # v_cmp: dst srcA srcB; v_cmpx on gfx10+: srcA srcB (exec only)
    if kind == "v_cmpx" and len(ops) == 2:
        dst, srcs = None, ops
    else:
        dst, srcs = ops[0], ops[1:3]
    if suf.endswith("sdwa"):
        a = b = None
    else:
        get = w.get64 if wide else w.get
        a, b = get(srcs[0]), get(srcs[1])
    ex = w.exec_mask()
    mask = None
    if a is not None and b is not None and ex is not None:
        mask = 0
        for lane in range(w.n):
            if ex >> lane & 1:
                if a[lane] is None or b[lane] is None:
                    mask = None
                    break
                if f(t(a[lane]), t(b[lane])):
                    mask |= 1 << lane
    if dst is not None:
        w.put_mask(dst, mask)
    if kind == "v_cmpx":
        w.put_mask("exec" if w.n == 64 else "exec_lo", mask)


def load_scalar(w, base, ops, mods):
    """s_load_*: dwords of the kernel-argument segment when the address is the kernarg pointer plus an offset and
    the dwords are bound (Wave.kernarg: {byte offset: byte}); anything else is unknown.
    """
    dst = ops[0]
    r = regs_of(dst)
    if not r:
        return
    n = len(r[1])
    vals = [None] * n
    kb = getattr(w, "kernarg", None)
    ptr = w.sget64(ops[1]) if len(ops) > 1 else None
    off = w.sget(ops[2]) if len(ops) > 2 else 0
    if "offset" in mods:
        off = None if off is None else off + int(mods["offset"], 0)
    if (
        kb is not None
        and ptr is not None
        and off is not None
        and "_u" not in base
        and "_i" not in base
    ):
        start = ptr + off - KERNARG_BASE
        for k in range(n):
            bs = [kb.get(start + 4 * k + j) for j in range(4)]
            if None not in bs:
                vals[k] = bs[0] | bs[1] << 8 | bs[2] << 16 | bs[3] << 24
    for k, reg in enumerate(r[1]):
        w.s[reg] = vals[k]


# a pointer value for the kernel-argument segment (never dereferenced: s_load reads Wave.kernarg)
KERNARG_BASE = 0x7F0000000000


# ------------------------------------------------------------------------------------------- LDS ops

DS = re.compile(
    r"^ds_(read|write|load|store)(2st64|2|_2addr_stride64|_2addr)?_(b32|b64|b96|b128|u8|i8|u16|i16|b8|b16)"
    r"(_d16_hi|_d16|_tr_b16|_tr_b8|_tr_b6|_tr_b4)?$"
)


def ds_form(mn):
    """(op 'read'|'write', pair kind None|'2'|'2st64', width bits or name, suffix) of an LDS memory op, or None. The
    suffix is a transposing read's (_tr_b16 ...) or a 16-bit-half access's (_d16, _d16_hi: a sub-dword access into
    or from one half of a VGPR, not a transposing read)."""
    m = DS.match(mn)
    if not m:
        return None
    op = "read" if m.group(1) in ("read", "load") else "write"
    pair = m.group(2)
    pk = None
    if pair in ("2", "_2addr"):
        pk = "2"
    elif pair in ("2st64", "_2addr_stride64"):
        pk = "2st64"
    return op, pk, m.group(3), m.group(4) or ""


SUB_DWORD = {
    "u8": "b8",
    "i8": "b8",
    "b8": "b8",
    "u16": "b16",
    "i16": "b16",
    "b16": "b16",
}


def ds_addresses(w, mn, ops, mods):
    """[(class, [addr per lane or None])] of one ds_* op: one entry, or two for read2 / write2 (one per offset)."""
    f = ds_form(mn)
    if f is None:
        return None
    op, pk, width, tr = f
    a = ops[1] if op == "read" else ops[0]
    ex = w.exec_mask()
    if ex == 0:
        return []  # no lane runs it
    base = w.get(a)
    if base is None:
        return [("unresolved", None)]
    # lanes outside exec are inactive (None); an active lane with an unknown address leaves the access unresolved
    base = [x if ex is None or ex >> lane & 1 else None for lane, x in enumerate(base)]
    if any(x is None and (ex is None or ex >> lane & 1) for lane, x in enumerate(base)):
        return [("unresolved", None)]

    def at(k):
        return [None if x is None else (x + k) & M32 for x in base]

    if pk is None:
        off = int(mods.get("offset", "0"), 0)
        if tr.startswith("_tr_b"):
            cls = "read_tr%s_%s" % (
                tr[len("_tr_b") :],
                width,
            )  # ds_read_b64_tr_b16 -> read_tr16_b64
        elif width in ("b32", "b64", "b96", "b128"):
            cls = "%s_%s" % (op, width)
        else:
            # sub-dword (u8 / i8 / b8, u16 / i16 / b16, with or without _d16 / _d16_hi): classed by width
            cls = "%s_%s" % (op, SUB_DWORD[width])
        return [(cls, at(off))]
    size = 4 if width == "b32" else 8
    scale = size * (64 if pk == "2st64" else 1)
    o0, o1 = int(mods.get("offset0", "0"), 0), int(mods.get("offset1", "0"), 0)
    if width == "b32" and pk == "2" and o1 == o0 + 1:
        # adjacent dwords: the model's read2_b32 / write2_b32 (its two passes are the two offsets)
        return [("%s2_b32" % op, at(o0 * 4))]
    # any other pair: two halves, each priced as its single-address class (the model has no class for the pair)
    tag = "%s2%s_%s" % (op, "st64" if pk == "2st64" else "", width)
    return [
        (tag + "#0", at(o0 * scale)),
        (tag + "#1", at(o1 * scale)),
    ]


class Evaluator:
    """Runs one wave over the control-flow graph (Cfg). Blocks run in reverse post-order; the state entering a block
    is the meet of the states its predecessors leave on their edges (a value known on one path only is unknown).
    A loop runs `iterations` times (iteration k starts from the state its back edges leave in iteration k - 1);
    the code after it sees the meet of every iteration's exits and of a widened run that stands for the iterations
    not evaluated (every register a further iteration could change is unknown there). LDS instructions are
    recorded in the evaluated iterations only, each with its context (loop id, iteration) per enclosing loop.
    """

    def __init__(self, insts, cfg, iterations=1):
        self.insts, self.cfg, self.iterations = insts, cfg, max(1, iterations)

    def run(self, w):
        self.found = []
        self.loopstat = {}
        if self.cfg.rpo:
            self.region(None, w, (), True)
        return self.found

    def region(self, loop, entry, ctx, record):
        """Evaluates the blocks of `loop` (None: the kernel) from its header. Returns (states on the back edges to
        the header, [(block outside the region, state)])."""
        cfg = self.cfg
        incoming = defaultdict(list)
        incoming[loop.header if loop else cfg.rpo[0]].append(entry)
        back, exits = [], []

        def route(dst, st):
            if loop is not None and dst == loop.header:
                back.append(st)
            elif loop is None or dst in loop.blocks:
                incoming[dst].append(st)
            else:
                exits.append((dst, st))

        for k in cfg.rpo:
            if loop is not None and k not in loop.blocks:
                continue
            if not incoming[k]:
                continue  # no path reaches the block (in this iteration)
            inner = (
                cfg.child_loop(k, loop) if (loop is None or k != loop.header) else None
            )
            if inner is not None:
                if k != inner.header:
                    continue  # evaluated with its loop
                for dst, st in self.loop(inner, meet(incoming[k]), ctx, record):
                    route(dst, st)
                continue
            for dst, st in self.block(k, meet(incoming[k]), ctx, record):
                route(dst, st)
        return back, exits

    def loop(self, L, st, ctx, record):
        exits, entries, sigs = [], [st], []
        cur = st
        stat = self.loopstat.setdefault(L.id, {"evaluated": 0, "complete": True})
        # a pass that records nothing only needs sound exits: one iteration, then the widened run
        for it in range(self.iterations if record else 1):
            n0 = len(self.found)
            back, ex = self.region(L, cur, ctx + ((L.id, it),), record)
            exits += ex
            if record:
                stat["evaluated"] = max(stat["evaluated"], it + 1)
            if not back:
                return exits  # no iteration follows: every iteration was evaluated
            cur = meet(back)
            entries.append(cur)
            if record:
                # the LDS accesses of this iteration (nested loops included); when they repeat the first
                # iteration's, every stage of a ring buffer has been seen: the next iterations repeat them
                sigs.append(
                    tuple((f["index"], repr(f["parts"])) for f in self.found[n0:])
                )
                if it > 0 and sigs[-1] == sigs[0]:
                    break
        else:
            if record and self.iterations > 0:
                # the iterations not evaluated may access addresses no evaluated iteration did
                stat["complete"] = False
        # the iterations not evaluated: widen until the header state is stable
        wd = meet(entries)
        while True:
            back, ex = self.region(L, wd, ctx + ((L.id, "w"),), False)
            nw = meet([wd] + back) if back else wd
            if nw.same(wd):
                return exits + ex
            wd = nw

    def block(self, k, w, ctx, record):
        """Runs block k on state w; [(successor, state)]."""
        a, b = self.cfg.blocks[k]
        for i in range(a, b + 1):
            _, mn, ops, mods = self.insts[i]
            if mn.startswith("ds_"):
                self.ds(w, i, mn, ops, mods, ctx, record)
                continue
            step(w, mn, ops, mods)
        succ = self.cfg.succ[k]
        cond = self.cfg.cond[k]
        if cond is not None:
            taken = branch_taken(w, cond[0])
            if taken is True:
                succ = [cond[1]]
            elif taken is False:
                succ = [cond[2]] if cond[2] is not None else []
        if len(succ) <= 1:
            return [(t, w) for t in succ]
        return [(t, w.copy()) for t in succ]

    def ds(self, w, i, mn, ops, mods, ctx, record):
        parts = ds_addresses(w, mn, ops, mods)
        if parts is None and not (
            mn.startswith("ds_bpermute")
            or mn.startswith("ds_permute")
            or mn.startswith("ds_swizzle")
        ):
            parts = [("unmodelled", None)]
        if parts and record:
            self.found.append(
                {
                    "index": i,
                    "mnemonic": mn,
                    "in_loop": self.cfg.in_loop(i),
                    "parts": parts,
                    "ctx": ctx,
                    "exec_known": w.exec_mask() is not None,
                }
            )
        f = ds_form(mn)
        returns = (f[0] == "read") if f else ("_rtn" in mn or mn.startswith(DS_RETURNS))
        if returns and ops:
            w.put(ops[0], None)  # loaded data: unknown


# ds_* instructions outside ds_form whose first operand is a destination
DS_RETURNS = (
    "ds_bpermute",
    "ds_permute",
    "ds_swizzle",
    "ds_append",
    "ds_consume",
    "ds_read",
    "ds_load",
)


def branch_taken(w, mn):
    """True / False when the state decides an s_cbranch_*, else None."""
    if mn in ("s_cbranch_scc0", "s_cbranch_scc1"):
        scc = w.s.get("scc")
        return None if scc is None else bool(scc) == (mn == "s_cbranch_scc1")
    if mn in ("s_cbranch_vccz", "s_cbranch_vccnz"):
        m = w.mask("vcc")
        return None if m is None else (m == 0) == (mn == "s_cbranch_vccz")
    if mn in ("s_cbranch_execz", "s_cbranch_execnz"):
        m = w.exec_mask()
        return None if m is None else (m == 0) == (mn == "s_cbranch_execz")
    return None


def directives(asm):
    """{name: int} of the .amdhsa_* directives in the listing."""
    out = {}
    for m in re.finditer(r"^\s*\.amdhsa_(\w+)\s+(-?\w+)\s*$", asm, re.M):
        try:
            out[m.group(1)] = int(m.group(2), 0)
        except ValueError:
            pass
    return out


def initial_sgprs(asm, kernarg=None, wg=None):
    """{sgpr: value} at kernel entry: the kernarg segment pointer (KERNARG_BASE), preloaded kernel arguments from
    `kernarg` ({byte offset: byte}), and the workgroup ids `wg` (x, y, z) when given. The user SGPRs come in the
    order of the AMDHSA ABI (private segment buffer 4, dispatch ptr 2, queue ptr 2, kernarg segment ptr 2,
    dispatch id 2, flat scratch init 2, private segment size 1, preloaded kernel arguments), the workgroup ids after
    them (.amdhsa_user_sgpr_count)."""
    d = directives(asm)
    out = {}
    k = 0
    for name, n in (
        ("private_segment_buffer", 4),
        ("dispatch_ptr", 2),
        ("queue_ptr", 2),
        ("kernarg_segment_ptr", 2),
        ("dispatch_id", 2),
        ("flat_scratch_init", 2),
        ("private_segment_size", 1),
    ):
        if d.get("user_sgpr_" + name):
            if name == "kernarg_segment_ptr":
                out[k], out[k + 1] = KERNARG_BASE & M32, KERNARG_BASE >> 32
            k += n
    pre = d.get("user_sgpr_kernarg_preload_length", 0)
    po = d.get("user_sgpr_kernarg_preload_offset", 0)
    for j in range(pre):
        bs = [
            None if kernarg is None else kernarg.get(4 * (po + j) + b) for b in range(4)
        ]
        out[k + j] = (
            None if None in bs else bs[0] | bs[1] << 8 | bs[2] << 16 | bs[3] << 24
        )
    k = d.get("user_sgpr_count", k + pre)
    for axis, dim in enumerate("xyz"):
        if d.get("system_sgpr_workgroup_id_" + dim):
            out[k] = None if wg is None else wg[axis] & M32
            k += 1
    return out


def kernarg_image(meta, values):
    """{byte offset: byte} of the kernel arguments named in `values` ({name: int}), from the code object's argument
    list (.args: explicit arguments by name, hidden ones by their value kind, e.g. hidden_group_size_x). An unknown
    name is an error."""
    args = meta["amdhsa"].get(".args", [])
    names = {a.get(".name") or a.get(".value_kind"): a for a in args}
    img = {}
    for name, v in values.items():
        a = names.get(name)
        if a is None:
            raise ValueError(
                "no kernel argument %r (arguments: %s)"
                % (name, ", ".join(sorted(names)))
            )
        for b in range(int(a[".size"])):
            img[int(a[".offset"]) + b] = (int(v) >> (8 * b)) & 0xFF
    return img


def evaluate(asm, wave, workgroup, iterations=1, kernarg=None, wg=None, loops=None):
    """[{index, mnemonic, in_loop, parts: [(class, addrs)], ctx, exec_known}] per wave (a list per wave). ctx: ((loop
    id, iteration), ...) of the loops around the instruction, outermost first (() outside loops). kernarg: bound
    kernel-argument bytes (kernarg_image); wg: the workgroup's ids (x, y, z); unbound values are unknown.
    iterations: loop iterations evaluated per loop entry (a loop stops early when an iteration's LDS accesses repeat
    the first iteration's). loops: a dict filled with {first instruction index: {"last", "evaluated", "complete"}}
    per loop with an LDS access (complete False: some entry evaluated `iterations` iterations without the accesses
    repeating, so later ring-buffer stages may be unseen).
    """
    insts, labels = parse_labels(asm)
    ev = Evaluator(insts, Cfg(insts, labels), iterations)
    sg = initial_sgprs(asm, kernarg, wg)
    out = []
    for wv in range(max(1, (workgroup + wave - 1) // wave)):
        w = Wave(wave, wv * wave, workgroup - wv * wave)
        w.s.update(sg)
        w.kernarg = kernarg
        out.append(ev.run(w))
        if loops is not None:
            cfg = ev.cfg
            ranges = cfg.loop_ranges()
            for L in cfg.loops:
                st = ev.loopstat.get(L.id)
                lo, hi = ranges[L.id]
                has_ds = any(
                    insts[i][1].startswith("ds_")
                    for k in L.blocks
                    for i in range(*span(cfg, k))
                )
                if st is None or not has_ds:
                    continue
                e = loops.setdefault(lo, {"last": hi, "evaluated": 0, "complete": True})
                e["evaluated"] = max(e["evaluated"], st["evaluated"])
                e["complete"] = e["complete"] and st["complete"]
    return out


def span(cfg, k):
    a, b = cfg.blocks[k]
    return a, b + 1


# ------------------------------------------------------------------------------------------- pricing


def price(models, arch, cls, addrs):
    """(cycles, conflict-free cycles, class priced) under the target's model, or None when it has no such class. One
    offset of a read2 / write2 pair (class "read2_b64#0" ...) is priced as one pass of the pair class's rule (the
    pair's floor is not in it: pair_price)."""
    m = models.get(arch.split(":")[0], {})
    if addrs is None:
        return None
    if "#" in cls:
        c = cls.split("#")[0]
        row = m.get(c)
        if row is None:
            return None
        one = dict(row, passes=1, floor=0)
        half = "read_b64" if c.endswith("_b64") else "read_b32"
        return (
            LDS.cost(one, half, addrs)[0],
            LDS.cost(one, half, LDS.contig(len(addrs), half))[0],
            c,
        )
    row = m.get(cls)
    if row is None:
        return None
    return (
        LDS.cost(row, cls, addrs)[0],
        LDS.cost(row, cls, LDS.contig(len(addrs), cls))[0],
        cls,
    )


def pair_price(models, arch, cls, a0, a1):
    """Cycles of a whole read2 / write2 instruction (both offsets, at least the class's floor), or None."""
    c = cls.split("#")[0]
    row = models.get(arch.split(":")[0], {}).get(c)
    if row is None:
        return None
    return LDS.cost_pair(row, 8 if c.endswith("_b64") else 4, a0, a1)


# ------------------------------------------------------------------------------------------- compile


def compile_(jitkc, desc, target, knobs, outdir):
    out = os.path.join(
        outdir,
        "k_%s_%s" % (target, "_".join("%s%s" % kv for kv in sorted(knobs.items()))),
    )
    cmd = [jitkc, "compile", desc, "--target", target, "-o", out, "--emit", "isa"]
    for k, v in sorted(knobs.items()):
        cmd += ["--knob", "%s=%s" % (k, v)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        res = json.loads(r.stdout)
    except ValueError:
        res = {"ok": False, "diagnostic": r.stdout + r.stderr}
    if not res.get("ok"):
        return res, None, None
    meta = json.load(open(out + ".json", encoding="utf-8"))
    asm = open(out + ".s", encoding="utf-8").read()
    return res, meta, asm


def wg_size(meta):
    return int(meta.get("amdhsa", {}).get(".max_flat_workgroup_size", 64))


# ------------------------------------------------------------------------------------------- the gate


def check_one(models, jitkc, target, knobs, outdir, log):
    res, meta, asm = compile_(jitkc, DESC, target, knobs, outdir)
    tag = "%s %s" % (target, " ".join("%s=%s" % kv for kv in sorted(knobs.items())))
    if meta is None:
        return ["%s: compile failed: %s" % (tag, res.get("diagnostic", "")[:400])], []
    note = meta.get("notes", {}).get("lds_emitted")
    if note is None:
        return ["%s: no lds_emitted note" % tag], []
    wave = note["wave"]
    found = evaluate(asm, wave, wg_size(meta))[0]
    errors, gaps = [], []
    # every emitted half, keyed by its per-lane addresses
    halves = []
    for f in found:
        for k, (cls, addrs) in enumerate(f["parts"]):
            if addrs is None:
                errors.append(
                    "%s: %s (inst %d) %s" % (tag, f["mnemonic"], f["index"], cls)
                )
                continue
            halves.append({"f": f, "k": k, "cls": cls, "addrs": addrs, "used": False})
    if not note["accesses"]:
        # a config whose note prices nothing checks nothing (and its ISA may hold no ds_* op either)
        errors.append("%s: the lds_emitted note lists no priced access" % tag)
    for acc in note["accesses"]:
        want = [None if a < 0 else a for a in acc["addrs"]]
        hit = None
        for h in halves:
            if not h["used"] and all(
                x is None or x == y for x, y in zip(want, h["addrs"])
            ):
                hit = h
                break
        if hit is None:
            errors.append(
                "%s: priced %s %s (%s) has no emitted instruction with its addresses"
                % (tag, acc["tag"], acc["cls"], acc["cycles"])
            )
            continue
        hit["used"] = True
        hit["acc"] = acc
        ecls = hit["cls"].split("#")[0]
        mn = hit["f"]["mnemonic"]
        if ecls != acc["cls"]:
            errors.append(
                "%s: %s priced %s, emitted %s (inst %d)"
                % (tag, acc["tag"], acc["cls"], mn, hit["f"]["index"])
            )
            continue
        p = price(models, target, hit["cls"], hit["addrs"])
        cyc = p[0] if p else None
        if acc.get("cycles") is not None and cyc != acc["cycles"]:
            errors.append(
                "%s: %s %s: priced %s cycles, emitted %s prices %s"
                % (tag, acc["tag"], ecls, acc["cycles"], mn, cyc)
            )
        log.append(
            "%-34s %-16s %-14s priced %3s  emitted %3s  %s"
            % (tag, acc["tag"], ecls, acc["cycles"], cyc, mn)
        )
    # pairs: the two offsets of one emitted read2 / write2 are the two accesses std.lds paired, and the pair prices
    # the same
    byinst = defaultdict(dict)
    for h in halves:
        if "#" in h["cls"]:
            byinst[h["f"]["index"]][h["k"]] = h
    for i, hs in sorted(byinst.items()):
        if len(hs) != 2 or not all("acc" in h for h in hs.values()):
            continue
        a0, a1 = hs[0]["acc"], hs[1]["acc"]
        if a0.get("pair") != a1["tag"] or a1.get("pair") != a0["tag"]:
            errors.append(
                "%s: %s (inst %d) joins %s and %s, which std.lds did not pair (%s, %s)"
                % (
                    tag,
                    hs[0]["f"]["mnemonic"],
                    i,
                    a0["tag"],
                    a1["tag"],
                    a0.get("pair"),
                    a1.get("pair"),
                )
            )
            continue
        pc = pair_price(models, target, hs[0]["cls"], hs[0]["addrs"], hs[1]["addrs"])
        if pc != a0.get("pair_cycles"):
            errors.append(
                "%s: %s (inst %d): pair priced %s cycles, emitted prices %s"
                % (tag, hs[0]["f"]["mnemonic"], i, a0.get("pair_cycles"), pc)
            )
        else:
            gaps.append(
                "%s: %s+%s %s pair %d"
                % (tag, a0["tag"], a1["tag"], hs[0]["cls"].split("#")[0], pc)
            )
    for h in halves:
        if not h["used"]:
            errors.append(
                "%s: emitted %s (inst %d) has addresses no priced access has"
                % (tag, h["f"]["mnemonic"], h["f"]["index"])
            )
    return errors, gaps


def gate(jitkc):
    models = LDS.load_models()
    errors, gaps, log = [], [], []
    with tempfile.TemporaryDirectory(prefix="jitkc-lds-emitted-") as td:
        for t in TARGETS:
            for k in CONFIGS:
                need = k.get("needs") and models.get(t, {}).get(k["needs"])
                if k.get("needs") and (not need or need.get("pending")):
                    continue  # the class is not measured on this target
                k = {x: v for x, v in k.items() if x != "needs"}
                e, g = check_one(models, jitkc, t, k, td, log)
                errors += e
                gaps += g
    for line in log:
        print("  " + line)
    for g in gaps:
        print("  PAIR " + g)
    if not log:
        errors.append("no priced access matched in any config: nothing was checked")
    for e in errors:
        print("FAIL " + e)
    print(
        "check_lds_emitted: %d priced accesses matched, %d read2 / write2 pairs matched, %d failures"
        % (len(log), len(gaps), len(errors))
    )
    return 1 if errors else 0


# ------------------------------------------------------------------------------------------- report


MMA = re.compile(r"^v_(?:mfma|wmma|smfmac)\w*?_(\d+)x(\d+)x(\d+)")


LDS_FOOTPRINT = {
    "b32": 4,
    "b64": 8,
    "b96": 12,
    "b128": 16,
    "u8": 1,
    "i8": 1,
    "b8": 1,
    "u16": 2,
    "i16": 2,
    "b16": 2,
}


def footprint_of(mn, cls):
    """Bytes one lane touches at one address of the instruction (one half of a read2 / write2)."""
    f = ds_form(mn)
    if f is None:
        return 4
    return LDS_FOOTPRINT.get(f[2], 4)


# loop iterations --report evaluates per loop entry (a ring buffer of up to this many stages is seen whole)
ITERATIONS = 4


def price_rows(waves, models, target, lds_bytes):
    """Rows of analyze() from evaluate()'s per-wave lists: per ds_* instruction (and half of a read2 / write2) the
    worst cycles over waves and evaluated iterations, or the reason it is not priced; exec_known False when some
    evaluation had an unknown exec (every lane priced: an upper bound); label: the evidence label of the model entry
    that priced it (an UNVERIFIED entry, e.g. one not probed yet, is printed with the row).
    """
    rows = {}
    for found in waves:
        for f in found:
            for k, (cls, addrs) in enumerate(f["parts"]):
                r = rows.setdefault(
                    (f["index"], k),
                    {
                        "index": f["index"],
                        "mnemonic": f["mnemonic"],
                        "cls": cls,
                        "loop": f["in_loop"],
                        "cycles": None,
                        "floor": None,
                        "state": "ok",
                        "exec_known": True,
                    },
                )
                if r["state"] != "ok":
                    continue
                r["exec_known"] = r["exec_known"] and f.get("exec_known", True)
                if addrs is None:
                    r["state"] = cls
                    r["cycles"] = r["floor"] = None
                    continue
                nb = footprint_of(f["mnemonic"], cls)
                if not f.get("exec_known", True):
                    # exec unknown: a lane outside the allocation is one the kernel masks off (its exec bit is
                    # what the evaluator does not know); the others are priced, an upper bound as for every lane
                    addrs = [
                        None if a is not None and a + nb > lds_bytes else a
                        for a in addrs
                    ]
                bad = [a for a in addrs if a is not None and a + nb > lds_bytes]
                if bad:
                    r["state"] = (
                        "evaluator error: address %d + %d bytes outside the %d-byte LDS allocation"
                        % (bad[0], nb, lds_bytes)
                    )
                    r["cycles"] = r["floor"] = None
                    continue
                p = price(models, target, cls, addrs)
                if p is None:
                    r["state"] = "no model class"
                    r["cycles"] = r["floor"] = None
                else:
                    r["cycles"] = max(r["cycles"] or 0, p[0])
                    r["floor"] = p[1]
                    e = models.get(target.split(":")[0], {}).get(p[2], {})
                    r["label"] = e.get("label", "")
    return [rows[k] for k in sorted(rows)]


def analyze(jitkc, desc, target, knobs, args=None, wg=None, iterations=ITERATIONS):
    """Every ds_* instruction of a kernel priced under the target's model (worst wave of one workgroup), plus what a
    whole-dispatch estimate needs: {target, waves, wave, lds_bytes, rows: [{index, mnemonic, cls, loop, cycles,
    floor, state}], loop_mma, other_mma, mma_mnk}. A row's state is "ok" (priced), "unresolved" (an address the
    evaluator cannot know), "no model class", "unmodelled", or "evaluator error: ..." (an address outside the
    kernel's LDS allocation, .group_segment_fixed_size: a value the evaluator got wrong, never priced). None (and
    the diagnostic) when the compile fails. args: {kernel argument name: value} bound for the evaluation (e.g.
    representative N / C / H / W, so runtime-shape addressing resolves); wg: the workgroup's ids (x, y, z).
    Unbound arguments and ids are unknown. iterations: loop iterations evaluated (evaluate()); "loops" lists each
    loop with an LDS access: {first, last, evaluated, complete} (complete False: ring-buffer stages beyond the
    evaluated iterations may be unseen)."""
    models = LDS.load_models()
    with tempfile.TemporaryDirectory(prefix="jitkc-lds-report-") as td:
        res, meta, asm = compile_(jitkc, desc, target, knobs, td)
        if meta is None:
            return None, res.get("diagnostic", "")
    wave = int(meta["amdhsa"][".wavefront_size"])
    lds_bytes = int(meta["amdhsa"].get(".group_segment_fixed_size", 0))
    kernarg = kernarg_image(meta, args) if args else None
    loops = {}
    waves = evaluate(
        asm, wave, wg_size(meta), iterations, kernarg=kernarg, wg=wg, loops=loops
    )
    insts, labels = parse_labels(asm)
    cfg = Cfg(insts, labels)
    rows = price_rows(waves, models, target, lds_bytes)
    lm = om = 0
    mnk = None
    for i, mn, _, _ in insts:
        m = MMA.match(mn)
        if m:
            mnk = [int(x) for x in m.groups()]
            if cfg.in_loop(i):
                lm += 1
            else:
                om += 1
    return {
        "target": target,
        "knobs": knobs,
        "waves": len(waves),
        "wave": wave,
        "lds_bytes": lds_bytes,
        "rows": rows,
        "loops": [dict(first=k, **loops[k]) for k in sorted(loops)],
        "loop_mma": lm,
        "other_mma": om,
        "mma_mnk": mnk,
    }, None


def report(
    jitkc,
    desc,
    target,
    knobs,
    loop_only,
    as_json,
    args=None,
    wg=None,
    iterations=ITERATIONS,
):
    r, diag = analyze(jitkc, desc, target, knobs, args, wg, iterations)
    if r is None:
        print("compile failed: %s" % diag[:800])
        return 1
    if as_json:
        print(json.dumps(r, indent=1, sort_keys=True))
        return 0
    print(
        "%s %s  (%d waves; cycles: worst wave; floor: lane-contiguous cost of the class; L = in a loop)"
        % (target, desc, r["waves"])
    )
    tot = flo = 0
    for x in r["rows"]:
        if loop_only and not x["loop"]:
            continue
        head = "  inst %4d%s %-22s %-14s" % (
            x["index"],
            "L" if x["loop"] else " ",
            x["mnemonic"],
            x["cls"],
        )
        if x["state"] != "ok":
            print(head + " " + x["state"])
            continue
        tot += x["cycles"]
        flo += x["floor"]
        flag = (
            ""
            if x["cycles"] <= x["floor"]
            else "  CONFLICT x%.2g" % (x["cycles"] / x["floor"])
        )
        if not x.get("exec_known", True):
            flag += "  (exec unknown: every lane priced, an upper bound)"
        if x.get("label", "").startswith("UNVERIFIED"):
            flag += "  [%s]" % x["label"]
        print(head + " cycles %3d floor %3d%s" % (x["cycles"], x["floor"], flag))
    print("  total %d cycles, floor %d" % (tot, flo))
    for lp in r["loops"]:
        print(
            "  loop insts %d-%d: %d iteration(s) evaluated, %s"
            % (
                lp["first"],
                lp["last"],
                lp["evaluated"],
                (
                    "every LDS address pattern seen"
                    if lp["complete"]
                    else "LDS addresses of later iterations (ring-buffer stages) unseen"
                ),
            )
        )
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("--report")
    ap.add_argument("--target", default="gfx942")
    ap.add_argument("--knob", action="append", default=[])
    ap.add_argument("--loop-only", action="store_true")
    ap.add_argument(
        "--arg",
        action="append",
        default=[],
        help="--report: bind a kernel argument (NAME=VALUE, repeatable; hidden arguments by value kind, e.g. "
        "hidden_group_size_x) for the evaluation",
    )
    ap.add_argument(
        "--wg", help="--report: the workgroup's ids X,Y,Z (default: unknown)"
    )
    ap.add_argument(
        "--iterations",
        type=int,
        default=ITERATIONS,
        help="--report: loop iterations evaluated per loop entry (default %d; fewer when the LDS accesses repeat)"
        % ITERATIONS,
    )
    ap.add_argument(
        "--json", action="store_true", help="--report: the analysis as JSON"
    )
    a = ap.parse_args()
    jitkc = jitkc_ctypes.jitkc_path(a.build)
    if a.report:
        knobs = dict(kv.split("=", 1) for kv in a.knob)
        args = {k: int(v, 0) for k, v in (kv.split("=", 1) for kv in a.arg)}
        wg = tuple(int(x, 0) for x in a.wg.split(",")) if a.wg else None
        if wg is not None and len(wg) != 3:
            ap.error("--wg takes X,Y,Z")
        return report(
            jitkc,
            a.report,
            a.target,
            knobs,
            a.loop_only,
            a.json,
            args,
            wg,
            a.iterations,
        )
    return gate(jitkc)


if __name__ == "__main__":
    sys.exit(main())
