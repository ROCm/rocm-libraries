# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Name the phases of a conv kernel from its disassembly.

A conv kernel does four things, and a change usually moves one of them:
``load`` (global / buffer loads, and the async loads that go straight from
memory to LDS), ``local memory`` (LDS writes and reads, and the barriers and
waits that fence them), ``compute`` (MFMA / WMMA and the floating-point VALU
work around them in the main loop) and ``store`` (the epilogue: accumulator
read-out, conversion, the C-shuffle through LDS, global stores, atomics and
the split-K / cross-wave reduction). Everything else is ``other``: the
prologue's kernel-argument loads and index set-up, address arithmetic and
loop control. :func:`classify` assigns every instruction of one kernel to one
of the five; the static health report counts them per phase and the trace
folds measured cycles and stalls by them.

How a phase is decided, in three steps, each a table below so a kernel
author can read and correct it:

1. **Kind** (:data:`KINDS`): what the instruction is, from its mnemonic.
   First matching row wins.
2. **Region**: where it sits relative to the compute. The *anchors* are the
   matrix instructions, or, in a kernel with none, its fused multiply-adds
   (``v_fma*``, ``v_pk_fma*``, ``v_dot*``...). A *compute loop* is a loop
   (a back-edge) whose own body, excluding nested loops, holds an anchor.
   ``prologue`` is everything before the first compute loop (before the
   first anchor when there is no loop); ``epilogue`` is everything after the
   last anchor that is not inside a compute loop; the rest is ``main``. An
   instruction's region therefore depends on the loops: an LDS write inside
   the main loop is the operand hand-off, the same LDS write after the last
   MFMA is the C-shuffle of the epilogue.
3. **Phase** (:data:`PHASES_BY_KIND`): kind x region. A wait
   (``s_waitcnt``) takes the phase of the memory operation it waits for:
   the counter's N-th most recent outstanding operation, found by walking
   back in program order (around the back-edge of the loop it sits in). An
   ``s_nop`` belongs to the instruction it pads.

Rules derived from the catalog kernels (gfx950 disassembly of every
algorithm in the fwd, dgrad and wgrad catalogs):

* **Implicit GEMM, all directions** (``conv_implicit_gemm*``): one hot loop
  per K step holding the im2col address arithmetic, ``buffer_load`` of the A
  and B tiles, ``ds_write`` of the staged tiles, barriers, ``ds_read`` of the
  MMA operands and the MFMAs; ``compv3`` / ``compv4`` software-pipeline it,
  so the first tile's loads and LDS writes sit before the loop (prologue:
  still ``load`` / ``local memory``) and the last iteration's ``ds_read``
  and MFMAs may sit after it (still ``main``, because the epilogue starts at
  the last MFMA). The epilogue reads the accumulators out of AGPRs, packs
  them (``v_cvt_pk_*``), C-shuffles them through LDS and stores them: all
  ``store``. Dgrad's tap / k-outer loops nest around the MFMA loop; the
  outer loop's own body is ``main`` (address re-computation is ``other``).
  Wgrad split-K stores with ``global_atomic_add`` (``store``); the
  two-stage variant writes an fp32 workspace and a separate reduce kernel
  folds it (that kernel is classified on its own).
* **Direct MFMA families** (``direct_nongrouped``, ``direct_grouped_halo``,
  ``direct_dgrad_mfma*``, ``direct_grouped_dgrad_*``, ``direct_wgrad_*_mfma``,
  ``direct_wgrad_gather``, ``direct_wgrad_tiled``, ``direct_depthwise_win``):
  a halo tile or row strip is loaded once per output tile, written to LDS,
  and the loop runs over filter taps and channel chunks with ``ds_read`` +
  MFMA. Same rules as implicit GEMM. Wgrad direct kernels end with a
  cross-wave or cross-lane reduction (``ds_read`` + ``v_add_f32``, DPP
  moves) and a global store or atomic: ``store``. Their async row loads
  (``buffer_load ... lds``) are ``load``.
* **Direct scalar families** (``direct_depthwise_col`` / ``_tiled`` /
  ``_spatial``, ``direct_depthwise_dgrad*``, ``direct_wgrad_dw``,
  ``direct_wgrad_dw_cols``): no matrix instructions; the anchors are the
  packed FMAs. Several are fully unrolled over the filter, with no loop at
  all: then ``prologue`` ends at the first FMA and the loads interleaved
  with the FMAs are ``load``, the ``v_cndmask`` padding masks ``other``.

Where the rules are unsure (``Instruction.sure`` is ``False``; reported per
kernel by :func:`classify` as ``unsure``): a wait on both counters at once
(``vmcnt`` and ``lgkmcnt``) whose operations are both still outstanding,
which is charged to ``load`` when one of them is an async load (memory
straight to LDS: the wait is for the memory), to ``local memory`` when a
barrier follows (it fences the LDS hand-off) and to ``load`` otherwise; a wait
whose operation could not be found; and a global load after the last anchor
(a split-K partial or a residual read, charged to ``store``).

Only the mnemonic and the control flow are read, so the classifier works on
``llvm-objdump -d`` text and on the instruction listing of a decoded trace
alike, on any host, without a GPU or a compiler.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

LOAD = "load"
LOCAL = "local memory"
COMPUTE = "compute"
STORE = "store"
OTHER = "other"

#: Every phase, in report order.
PHASES = (LOAD, LOCAL, COMPUTE, STORE, OTHER)

PROLOGUE, MAIN, EPILOGUE = "prologue", "main", "epilogue"

# --------------------------------------------------------------------------- kinds

#: ``(kind, mnemonic prefixes, marker or None)``: the first row whose prefix
#: starts the mnemonic (and whose marker, when given, appears in the mnemonic
#: or the operands) names the instruction's kind.
KINDS: tuple[tuple[str, tuple[str, ...], str | None], ...] = (
    ("async load", ("buffer_load", "global_load"), " lds"),
    ("async load", ("global_load_lds", "buffer_load_lds"), None),
    ("global load", ("buffer_load", "global_load", "flat_load"), None),
    ("global store", ("buffer_store", "global_store", "flat_store"), None),
    ("atomic", ("buffer_atomic", "global_atomic", "flat_atomic"), None),
    ("lane exchange", ("ds_bpermute", "ds_permute", "ds_swizzle"), None),
    ("lds read", ("ds_read", "ds_load"), None),
    ("lds write", ("ds_write", "ds_store"), None),
    ("lds other", ("ds_",), None),
    ("barrier", ("s_barrier",), None),
    ("wait", ("s_waitcnt",), None),
    # gfx12 split counters (gfx1250): one wait instruction per counter.
    (
        "wait",
        ("s_wait_loadcnt", "s_wait_storecnt", "s_wait_dscnt", "s_wait_kmcnt"),
        None,
    ),
    ("scalar load", ("s_load", "s_buffer_load"), None),
    ("nop", ("s_nop",), None),
    ("branch", ("s_branch", "s_cbranch", "s_setpc", "s_endpgm"), None),
    ("matrix", ("v_mfma", "v_smfmac", "v_wmma", "v_swmmac"), None),
    ("fma", ("v_fma", "v_pk_fma", "v_fmac", "v_dot", "v_mac", "v_mad_mix"), None),
    ("accumulator move", ("v_accvgpr",), None),
    # The unsigned 32-bit division expansion of index arithmetic: u32 <-> f32
    # conversions and the multiply by its 2^32 scale constant.
    ("vector integer", ("v_cvt_f32_u32", "v_cvt_u32_f32", "v_rcp_iflag_f32"), None),
    ("vector integer", ("v_mul_f32",), "0x4f7ffffe"),
    (
        "float math",
        (
            "v_add_f",
            "v_sub_f",
            "v_subrev_f",
            "v_mul_f",
            "v_pk_add_f",
            "v_pk_mul_f",
            "v_max_f",
            "v_min_f",
            "v_pk_max_f",
            "v_pk_min_f",
            "v_mul_legacy",
            "v_exp",
            "v_rcp_f",
            "v_ldexp",
        ),
        None,
    ),
    ("pack", ("v_cvt_", "v_perm_b32", "v_pack_", "v_pk_mov"), None),
    ("lane exchange", ("v_permlane",), None),
    ("lane exchange", ("v_",), "_dpp"),
    ("lane exchange", ("v_",), "quad_perm"),
    ("lane exchange", ("v_",), "row_"),
    ("move", ("v_mov", "s_mov", "v_readfirstlane", "v_readlane", "v_writelane"), None),
    ("vector integer", ("v_",), None),
    ("scalar", ("s_",), None),
)

#: Kinds that are a compute anchor in a kernel with matrix instructions, and
#: in one without.
ANCHOR_MATRIX = frozenset({"matrix"})
ANCHOR_SCALAR = frozenset({"fma"})

#: Phase of each kind in each region. ``None`` (waits, nops) is resolved from
#: the instruction they serve.
PHASES_BY_KIND: dict[str, dict[str, str | None]] = {
    "async load": {PROLOGUE: LOAD, MAIN: LOAD, EPILOGUE: LOAD},
    "global load": {PROLOGUE: LOAD, MAIN: LOAD, EPILOGUE: STORE},
    "global store": {PROLOGUE: STORE, MAIN: STORE, EPILOGUE: STORE},
    "atomic": {PROLOGUE: STORE, MAIN: STORE, EPILOGUE: STORE},
    "lds read": {PROLOGUE: LOCAL, MAIN: LOCAL, EPILOGUE: STORE},
    "lds write": {PROLOGUE: LOCAL, MAIN: LOCAL, EPILOGUE: STORE},
    "lds other": {PROLOGUE: LOCAL, MAIN: LOCAL, EPILOGUE: STORE},
    "lane exchange": {PROLOGUE: OTHER, MAIN: COMPUTE, EPILOGUE: STORE},
    "barrier": {PROLOGUE: LOCAL, MAIN: LOCAL, EPILOGUE: STORE},
    "matrix": {PROLOGUE: COMPUTE, MAIN: COMPUTE, EPILOGUE: COMPUTE},
    "fma": {PROLOGUE: COMPUTE, MAIN: COMPUTE, EPILOGUE: STORE},
    "accumulator move": {PROLOGUE: OTHER, MAIN: COMPUTE, EPILOGUE: STORE},
    "float math": {PROLOGUE: OTHER, MAIN: COMPUTE, EPILOGUE: STORE},
    "pack": {PROLOGUE: OTHER, MAIN: COMPUTE, EPILOGUE: STORE},
    "scalar load": {PROLOGUE: OTHER, MAIN: OTHER, EPILOGUE: OTHER},
    "move": {PROLOGUE: OTHER, MAIN: OTHER, EPILOGUE: OTHER},
    "vector integer": {PROLOGUE: OTHER, MAIN: OTHER, EPILOGUE: OTHER},
    "scalar": {PROLOGUE: OTHER, MAIN: OTHER, EPILOGUE: OTHER},
    "branch": {PROLOGUE: OTHER, MAIN: OTHER, EPILOGUE: OTHER},
    "wait": {PROLOGUE: None, MAIN: None, EPILOGUE: None},
    "nop": {PROLOGUE: None, MAIN: None, EPILOGUE: None},
}

#: Kinds a ``vmcnt`` / ``lgkmcnt`` wait counts (gfx9: stores count on vmcnt).
_VM_KINDS = frozenset({"async load", "global load", "global store", "atomic"})
_LGKM_KINDS = frozenset(
    {"lds read", "lds write", "lds other", "lane exchange", "scalar load"}
)


def kind_of(mnemonic: str, operands: str = "") -> str:
    """The :data:`KINDS` row ``mnemonic`` (with ``operands``) falls in."""
    for kind, prefixes, marker in KINDS:
        if mnemonic.startswith(prefixes) and (
            marker is None or marker in f"{mnemonic} {operands}"
        ):
            return kind
    return "scalar" if mnemonic.startswith("s_") else "vector integer"


# --------------------------------------------------------------------------- parsing


@dataclass(frozen=True)
class Instr:
    """One instruction: its address, mnemonic, operands and, for a branch,
    the address it jumps to."""

    addr: int
    mnemonic: str
    operands: str = ""
    target: int | None = None


_OBJDUMP_LINE = re.compile(
    r"^\s+(?P<mn>[a-z_][a-z0-9_]*)(?P<ops>[^/]*)//\s*(?P<addr>[0-9A-Fa-f]+):"
)
#: An inline ``/* ... */`` comment llvm-objdump prints inside operands (e.g.
#: ``v173/*Invalid register, operand has 'VS_32' register class*/``).
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/")
_FUNC = re.compile(r"^(?P<addr>[0-9a-fA-F]+)\s+<(?P<name>[^>]+)>:")
_LABEL_TARGET = re.compile(r"<[^>+]*\+0x(?P<off>[0-9a-fA-F]+)>")


def _branch_target(mnemonic: str, operands: str, addr: int) -> int | None:
    if mnemonic != "s_branch" and not mnemonic.startswith("s_cbranch"):
        return None
    first = operands.split(",")[0].strip().split()[0] if operands.strip() else ""
    try:
        imm = int(first, 0)
    except ValueError:
        return None
    if imm > 0x7FFF:
        imm -= 0x10000
    return addr + 4 + 4 * imm


def parse_disassembly(text: str, kernel: str | None = None) -> list[Instr]:
    """Instructions of ``llvm-objdump -d`` text in address order.

    With several functions in the text, ``kernel`` picks one (by symbol);
    without it the first is taken. The padding after ``s_endpgm`` is
    dropped.
    """
    out: list[Instr] = []
    current: str | None = None
    func_addr = 0
    taken: str | None = None
    for line in text.splitlines():
        fm = _FUNC.match(line)
        if fm:
            current, func_addr = fm.group("name"), int(fm.group("addr"), 16)
            continue
        m = _OBJDUMP_LINE.match(_BLOCK_COMMENT.sub("", line))
        if not m:
            continue
        if taken is None:
            if kernel is not None and current != kernel:
                continue
            taken = current
        elif current != taken:
            continue
        mn, ops = m.group("mn"), " ".join(m.group("ops").split())
        addr = int(m.group("addr"), 16)
        target = None
        if mn == "s_branch" or mn.startswith("s_cbranch"):
            tm = _LABEL_TARGET.search(line)
            target = (
                func_addr + int(tm.group("off"), 16)
                if tm
                else _branch_target(mn, ops, addr)
            )
        out.append(Instr(addr, mn, ops, target))
    return _drop_padding(out)


def parse_listing(rows: Iterable[tuple[int, str]]) -> list[Instr]:
    """Instructions of ``(address, "mnemonic operands")`` rows: a decoded
    trace's instruction listing (``code.json``). Comment rows (``;``) are
    skipped."""
    out = []
    for addr, text in rows:
        text = text.strip()
        if not text or text.startswith(";"):
            continue
        mn, _, ops = text.partition(" ")
        ops = ops.strip()
        out.append(Instr(int(addr), mn, ops, _branch_target(mn, ops, int(addr))))
    out.sort(key=lambda i: i.addr)
    return _drop_padding(out)


def _drop_padding(instrs: list[Instr]) -> list[Instr]:
    last = max(
        (i for i, ins in enumerate(instrs) if ins.mnemonic == "s_endpgm"), default=None
    )
    if last is None:
        return instrs
    return instrs[: last + 1]


# --------------------------------------------------------------------------- loops


@dataclass(frozen=True)
class Loop:
    """A natural loop: the instructions (indices) that run again when its
    back-edge is taken, ``header`` the first of them. ``depth`` is 1 for an
    outermost loop."""

    header: int
    body: frozenset[int]
    depth: int = 1

    def contains(self, i: int) -> bool:
        return i in self.body


def _blocks(instrs: Sequence[Instr]) -> tuple[list[tuple[int, int]], list[set[int]]]:
    """Basic blocks ``(first, last)`` (instruction indices) and the
    successors of each block."""
    index = {ins.addr: i for i, ins in enumerate(instrs)}
    leaders = {0}
    for i, ins in enumerate(instrs):
        if ins.mnemonic == "s_endpgm" or ins.target is not None:
            if i + 1 < len(instrs):
                leaders.add(i + 1)
            if ins.target in index:
                leaders.add(index[ins.target])
    starts = sorted(leaders)
    blocks = [
        (s, (starts[k + 1] - 1) if k + 1 < len(starts) else len(instrs) - 1)
        for k, s in enumerate(starts)
    ]
    block_of = {s: b for b, (s, _) in enumerate(blocks)}
    succ: list[set[int]] = []
    for b, (_, last) in enumerate(blocks):
        ins = instrs[last]
        out = set()
        if ins.target in index:
            out.add(block_of[index[ins.target]])
        if ins.mnemonic not in ("s_branch", "s_endpgm", "s_setpc_b64") and b + 1 < len(
            blocks
        ):
            out.add(b + 1)
        succ.append(out)
    return blocks, succ


def find_loops(instrs: Sequence[Instr]) -> list[Loop]:
    """The natural loops of the kernel's control flow, outermost first.

    A back-edge is a branch to a block that dominates it (a backward jump to
    a shared tail block is not a loop); its loop is the header plus every
    block that reaches the back-edge without passing the header. Back-edges
    to one header form one loop.
    """
    if not instrs:
        return []
    blocks, succ = _blocks(instrs)
    n = len(blocks)
    pred: list[set[int]] = [set() for _ in range(n)]
    for b, out in enumerate(succ):
        for t in out:
            pred[t].add(b)
    everything = frozenset(range(n))
    dom: list[frozenset[int]] = [everything] * n
    dom[0] = frozenset({0})
    changed = True
    while changed:
        changed = False
        for b in range(1, n):
            ps = [dom[p] for p in pred[b]]
            new = frozenset.intersection(*ps) | {b} if ps else frozenset({b})
            if new != dom[b]:
                dom[b], changed = new, True
    bodies: dict[int, set[int]] = {}
    for b in range(n):
        for h in succ[b]:
            if h in dom[b]:
                body = bodies.setdefault(h, {h})
                stack = [b]
                while stack:
                    x = stack.pop()
                    if x not in body:
                        body.add(x)
                        stack.extend(pred[x])
    loops = []
    for h, body in bodies.items():
        idx = frozenset(
            i for blk in body for i in range(blocks[blk][0], blocks[blk][1] + 1)
        )
        loops.append((blocks[h][0], idx))
    loops.sort(key=lambda hb: (-len(hb[1]), hb[0]))
    out: list[Loop] = []
    for h, idx in loops:
        depth = 1 + sum(1 for o in out if idx <= o.body)
        out.append(Loop(h, idx, depth))
    return out


def _innermost(loops: Sequence[Loop], i: int) -> Loop | None:
    best = None
    for lp in loops:
        if lp.contains(i) and (best is None or lp.depth > best.depth):
            best = lp
    return best


# --------------------------------------------------------------------------- classify


@dataclass(frozen=True)
class Classified:
    """One instruction with its kind, region, loop depth, phase, the rule
    that decided it and whether the rule is sure."""

    instr: Instr
    kind: str
    region: str
    loop_depth: int
    phase: str
    rule: str
    sure: bool = True


@dataclass(frozen=True)
class Span:
    """A run of consecutive instructions of one phase: addresses
    ``start..end`` inclusive, ``count`` instructions."""

    phase: str
    start: int
    end: int
    count: int


@dataclass(eq=False)
class PhaseMap(Mapping):
    """:func:`classify`'s result for one kernel. As a mapping it is the static
    instruction count of each phase (``dict(phase_map)``), every phase of
    :data:`PHASES` present."""

    instructions: list[Classified]
    loops: list[Loop]
    anchor: str  # "matrix", "fma" or "none"
    counts: dict[str, int] = field(default_factory=dict)
    spans: list[Span] = field(default_factory=list)

    def __getitem__(self, phase: str) -> int:
        return self.counts[phase]

    def __iter__(self) -> Iterator[str]:
        return iter(self.counts)

    def __len__(self) -> int:
        return len(self.counts)

    @property
    def unsure(self) -> list[Classified]:
        return [c for c in self.instructions if not c.sure]

    def phase_at(self) -> dict[int, str]:
        """Address -> phase."""
        return {c.instr.addr: c.phase for c in self.instructions}

    def by_address(self) -> dict[int, Classified]:
        return {c.instr.addr: c for c in self.instructions}

    def summary(self) -> dict:
        """Per-phase static counts and shares, the counts of the ``main``
        region alone (the compute loops: what runs per iteration, where an
        extra LDS round-trip or a lost MFMA shows), unsure count, loops: what
        the static health report stores."""
        total = len(self.instructions) or 1
        main = Counter(c.phase for c in self.instructions if c.region == MAIN)
        return {
            "counts": dict(self.counts),
            "main_counts": {p: main.get(p, 0) for p in PHASES},
            "shares": {p: self.counts.get(p, 0) / total for p in PHASES},
            "instructions": len(self.instructions),
            "unsure": len(self.unsure),
            "loops": len(self.loops),
            "anchor": self.anchor,
        }


def _wait_counts(operands: str, mnemonic: str = "s_waitcnt") -> dict[str, int]:
    """``{"vmcnt": n, "lgkmcnt": n}`` of the counters a wait names; for a
    gfx12 split-counter wait (``s_wait_loadcnt 0x2``,
    ``s_wait_loadcnt_dscnt 0x0``) its ``loadcnt`` / ``storecnt`` /
    ``dscnt`` / ``kmcnt``."""
    if mnemonic.startswith("s_wait_"):
        try:
            imm = int(operands.split(",")[0].strip() or "0", 0)
        except ValueError:
            return {}
        names = mnemonic[len("s_wait_") :].split("_")
        if len(names) == 2:
            # Combined form: the first counter in bits [13:8], dscnt in [5:0].
            return {names[0]: (imm >> 8) & 0x3F, names[1]: imm & 0x3F}
        return {names[0]: imm}
    out = {}
    for name in ("vmcnt", "lgkmcnt"):
        m = re.search(name + r"\((\d+)\)", operands)
        if m:
            out[name] = int(m.group(1))
    if not out and operands.strip() in ("0", "0x0"):
        out = {"vmcnt": 0, "lgkmcnt": 0}
    return out


def _backward_path(i: int, loops: Sequence[Loop]) -> list[int]:
    """Instructions before ``i`` in the order they last ran: back to the
    header of the innermost loop ``i`` is in, around its back-edge (the
    previous iteration, in program order from its last instruction), then
    everything before the loop."""
    lp = _innermost(loops, i)
    if lp is None:
        return list(range(i - 1, -1, -1))
    body = sorted(lp.body)
    this = [j for j in reversed(body) if lp.header <= j < i]
    previous = [j for j in reversed(body) if j >= i]
    before = list(range(lp.header - 1, -1, -1))
    return this + previous + [j for j in before if j not in lp.body]


def _waited_op(
    path: Sequence[int], counter_kinds: frozenset, n: int, kinds
) -> int | None:
    """The (n+1)-th most recent operation of ``counter_kinds`` on ``path``."""
    seen = 0
    for j in path:
        if kinds[j] in counter_kinds:
            if seen == n:
                return j
            seen += 1
    return None


_COUNTERS = (
    ("vmcnt", _VM_KINDS),
    ("lgkmcnt", _LGKM_KINDS),
    # gfx12: loads, stores, LDS and scalar loads each have their own counter.
    ("loadcnt", frozenset({"async load", "global load"})),
    ("storecnt", frozenset({"global store", "atomic"})),
    ("dscnt", _LGKM_KINDS - {"scalar load"}),
    ("kmcnt", frozenset({"scalar load"})),
)


def _resolve_waits(instrs, kinds, loops, phases, rules, sure) -> list[int]:
    """Give every wait the phase of the operation it waits for (in place).

    A counter whose operation an earlier wait on the same path already
    waited for is complete and imposes nothing; a wait left with operations
    of two phases is decided by :func:`_mixed_wait` and marked unsure.
    Returns the indices of the waits.
    """
    waits = [i for i, k in enumerate(kinds) if k == "wait"]
    paths = {i: _backward_path(i, loops) for i in waits}
    counts = {i: _wait_counts(instrs[i].operands, instrs[i].mnemonic) for i in waits}
    waited = {
        (i, name): _waited_op(paths[i], ck, counts[i][name], kinds)
        for i in waits
        for name, ck in _COUNTERS
        if name in counts[i]
    }

    def already_complete(i: int, name: str, j: int) -> bool:
        path = paths[i]
        pos_j = path.index(j)
        for k in path[:pos_j]:
            jk = waited.get((k, name))
            if kinds[k] != "wait" or jk is None:
                continue
            older = paths[k]
            if j in older and jk in older and older.index(j) >= older.index(jk):
                return True
        return False

    for i in waits:
        live = {
            name: waited[(i, name)]
            for name, _ in _COUNTERS
            if (i, name) in waited
            and waited[(i, name)] is not None
            and not already_complete(i, name, waited[(i, name)])
        }
        if not counts[i]:
            phases[i], rules[i] = OTHER, "wait on no memory counter"
            continue
        if not any(waited.get((i, n)) is not None for n, _ in _COUNTERS):
            phases[i], rules[i], sure[i] = (
                None,
                "wait whose operation was not found",
                False,
            )
            phases[i] = LOCAL
            continue
        if not live:
            # Every operation it names is already complete: a no-op wait;
            # charge it to the operation it names (the first counter).
            name = next(n for n, _ in _COUNTERS if waited.get((i, n)) is not None)
            j = waited[(i, name)]
            phases[i], rules[i] = phases[j], f"wait for {kinds[j]} (already complete)"
            continue
        got = {name: phases[j] for name, j in live.items()}
        if len(set(got.values())) == 1:
            phases[i] = next(iter(got.values()))
            rules[i] = "wait for " + "/".join(kinds[j] for j in live.values())
            continue
        phases[i] = _mixed_wait(
            i, kinds, set(got.values()), {kinds[j] for j in live.values()}
        )
        rules[i] = "wait on several counters (" + ", ".join(sorted(got.values())) + ")"
        sure[i] = False
    return waits


def _mixed_wait(
    i: int, kinds: Sequence[str], resolved: set[str], waited_kinds: set[str]
) -> str:
    """Phase of a wait on operations of several phases: a store's wait is the
    store; a wait for an async load (memory straight to LDS) is the load,
    since no LDS write follows it; a fence before a barrier is the LDS
    hand-off; otherwise the load."""
    if STORE in resolved:
        return STORE
    if "async load" in waited_kinds:
        return LOAD
    nxt = next((kinds[j] for j in range(i + 1, len(kinds)) if kinds[j] != "nop"), None)
    if nxt == "barrier" and LOCAL in resolved:
        return LOCAL
    return LOAD if LOAD in resolved else min(resolved)


def classify_instructions(instrs: Sequence[Instr]) -> PhaseMap:
    """Classify a parsed kernel (see :func:`classify`)."""
    kinds = [kind_of(ins.mnemonic, ins.operands) for ins in instrs]
    loops = find_loops(instrs)
    anchor_kinds = ANCHOR_MATRIX if "matrix" in kinds else ANCHOR_SCALAR
    anchors = [i for i, k in enumerate(kinds) if k in anchor_kinds]
    anchor = (
        "none"
        if not anchors
        else ("matrix" if anchor_kinds is ANCHOR_MATRIX else "fma")
    )

    # Compute loops: loops whose own body (not a nested loop's) holds an anchor.
    compute_loops = [
        lp for lp in loops if any(_innermost(loops, a) is lp for a in anchors)
    ]
    in_compute_loop = set().union(*(lp.body for lp in compute_loops))
    if anchors:
        first = min([min(lp.body) for lp in compute_loops] + [anchors[0]])
        last = anchors[-1]
    else:
        first = last = len(instrs)

    def region(i: int) -> str:
        if i < first:
            return PROLOGUE
        if i > last and i not in in_compute_loop:
            return EPILOGUE
        return MAIN

    regions = [region(i) for i in range(len(instrs))]
    phases: list[str | None] = [PHASES_BY_KIND[k][r] for k, r in zip(kinds, regions)]
    rules = [f"{k} in {r}" for k, r in zip(kinds, regions)]
    sure = [not (k == "global load" and r == EPILOGUE) for k, r in zip(kinds, regions)]
    for i in _resolve_waits(instrs, kinds, loops, phases, rules, sure):
        if regions[i] == PROLOGUE and phases[i] is None:
            phases[i] = OTHER

    for i, k in enumerate(kinds):
        if k == "nop":
            prev = next(
                (phases[j] for j in range(i - 1, -1, -1) if kinds[j] != "nop"), OTHER
            )
            phases[i], rules[i] = prev, "nop pads the instruction before it"

    classified = [
        Classified(
            instr=ins,
            kind=k,
            region=r,
            loop_depth=sum(1 for lp in loops if lp.contains(i)),
            phase=p or OTHER,
            rule=rule,
            sure=s,
        )
        for i, (ins, k, r, p, rule, s) in enumerate(
            zip(instrs, kinds, regions, phases, rules, sure)
        )
    ]
    counts = Counter(c.phase for c in classified)
    spans: list[Span] = []
    for c in classified:
        if spans and spans[-1].phase == c.phase:
            last_span = spans[-1]
            spans[-1] = Span(
                c.phase, last_span.start, c.instr.addr, last_span.count + 1
            )
        else:
            spans.append(Span(c.phase, c.instr.addr, c.instr.addr, 1))
    return PhaseMap(
        instructions=classified,
        loops=loops,
        anchor=anchor,
        counts={p: counts.get(p, 0) for p in PHASES},
        spans=spans,
    )


def classify(
    disassembly: str, *, kernel: str | None = None, arch: str | None = None
) -> PhaseMap:
    """Phases of one kernel's ``llvm-objdump -d`` text.

    Returns a :class:`PhaseMap`: per instruction its phase and the rule that
    decided it, the runs of consecutive instructions of one phase
    (``spans``), and the static instruction count of each phase (``counts``,
    and the map itself as a mapping; every phase of :data:`PHASES` present).
    ``arch`` is accepted for callers that pass it: the rules read mnemonics
    and control flow, which name the same things on every CDNA / RDNA target
    the conv catalogs build for.
    """
    return classify_instructions(parse_disassembly(disassembly, kernel))
