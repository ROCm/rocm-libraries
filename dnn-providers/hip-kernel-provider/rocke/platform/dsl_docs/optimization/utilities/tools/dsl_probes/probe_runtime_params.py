# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Runtime-parameter residency audit for a compiled AMDGPU kernel.

Host-only: reads a compiled HSACO or code object. No GPU, no launch. For each
kernel it reports how the kernel arguments (runtime parameters) are loaded,
where they live in the register files, and what they cost in the instruction
stream, in three tiers:

1. STATIC: instruction count per class in the machine code.
2. IMPACTED: instructions weighted by how often they run. Depth-0 code runs
   once per wave; a loop body runs once per iteration of that loop. Pass trip
   counts with ``--trips LOOP=N`` for a concrete total. Without them the result
   is symbolic: per wave, and per iteration of each loop.
3. EXPOSED (HEURISTIC, not a schedule model): instructions that no in-flight
   memory access or MFMA block covers, plus control points (branches, waits,
   barriers) and branches inside an MFMA span ("scheduling boundaries"). These
   are candidates to confirm with hardware counters or ISA timing. They are not
   cycle counts.

Alongside the tiers it reports residency per argument (load sites and loop
depth, uses by kind, gate predicates), spills (SGPR lanes, VGPR scratch, AGPR
moves) and a register budget (unified VGPR+AGPR file, SGPR limit, occupancy
step headroom).

Model limits:
- Kernarg taint is a may-analysis over registers. It does not follow memory: a
  pointer loaded through a kernarg is not tracked into what it points to.
- Loop nesting is approximate on irreducible control flow; reported as a warning.
- Occupancy reuses ``probe_occupancy.estimate_occupancy`` on the unified count
  (``.vgpr_count`` already includes AGPRs). It is coarse, for ranking.

CLI::

    python probe_runtime_params.py analyze HSACO [--kernel NAME] [--trips LOOP=N ...] [--json]
    python probe_runtime_params.py diff A.hsaco B.hsaco [--kernel-a NAME] [--kernel-b NAME]
                                       [--trips LOOP=N ...] [--json]

LOOP is the label the tool prints (``L0x1e28``) or a hex header address. A trip
key applies to every kernel that has a loop with that label.

Tools: ``llvm-readelf`` and ``llvm-objdump``, found through ``LLVM_READELF`` /
``LLVM_OBJDUMP``, PATH, ``ROCM_PATH``, then ``/opt/rocm/llvm/bin``.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

_PROBES_DIR = str(Path(__file__).resolve().parent)
if _PROBES_DIR not in sys.path:
    sys.path.insert(0, _PROBES_DIR)

from probe_occupancy import ARCH_BY_NAME, estimate_occupancy

# Per-SIMD SGPR file (CDNA, gfx9) and the addressable SGPR limit. The metadata
# ``.sgpr_count`` adds VCC / flat / xnack specials on top of the 102.
SGPR_FILE_PER_SIMD = 800
SGPR_GRANULE = 16
SGPR_ARCH_MAX = 102
ARCH_VGPR_MAX = 256
MAX_TAINT_ROUNDS = 500

# Taint markers. KPTR: register holds the exact kernarg segment pointer.
# KPTRQ: kernarg-derived pointer after arithmetic, offset unknown.
KPTR = "KPTR"
KPTRQ = "KPTR?"
_POINTER_MARKS = frozenset({KPTR, KPTRQ})
SCC = ("SCC", 0)
VCC = ("VCC", 0)
EXEC = ("EXEC", 0)
M0 = ("M0", 0)

# User SGPR order in the AMDHSA kernel descriptor: (name, enable bit, count).
_USER_SGPRS = (
    ("private_segment_buffer", 0, 4),
    ("dispatch_ptr", 1, 2),
    ("queue_ptr", 2, 2),
    ("kernarg_segment_ptr", 3, 2),
    ("dispatch_id", 4, 2),
    ("flat_scratch_init", 5, 2),
    ("private_segment_size", 6, 1),
)


# ---- tools and ELF -----------------------------------------------------


def find_llvm_tool(name: str) -> str:
    """Locate an LLVM tool: ``LLVM_<TOOL>`` env override, PATH, ROCm roots."""
    env_var = "LLVM_" + name.removeprefix("llvm-").upper().replace("-", "_")
    candidates = [os.environ.get(env_var), shutil.which(name)]
    for root in (os.environ.get("ROCM_PATH"), "/opt/rocm"):
        if root:
            candidates.append(os.path.join(root, "llvm", "bin", name))
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError(
        f"{name} not found; set {env_var}, put it on PATH, or set ROCM_PATH"
    )


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


@dataclass
class Elf:
    data: bytes
    sections: dict[str, tuple[int, int, int]]  # name -> (vaddr, file offset, size)
    symbols: list[tuple[str, int, int, int]]  # name, value, size, st_type

    def vaddr_to_offset(self, addr: int) -> int:
        for vaddr, offset, size in self.sections.values():
            if vaddr and vaddr <= addr < vaddr + size:
                return offset + addr - vaddr
        raise ValueError(f"address {addr:#x} is not in any loaded section")


def _cstr(data: bytes, base: int, off: int) -> str:
    end = data.index(b"\0", base + off)
    return data[base + off : end].decode()


def read_elf(path: str | Path) -> Elf:
    """Read section and symbol tables of an ELF64 file (no external tool)."""
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2:
        raise ValueError(f"{path}: not an ELF64 file")
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
        for i in range(shnum)
    ]
    shstrtab = shdrs[shstrndx][4]
    sections = {_cstr(data, shstrtab, sh[0]): (sh[3], sh[4], sh[5]) for sh in shdrs}
    symbols = []
    for sh in shdrs:
        if sh[1] != 2:  # SHT_SYMTAB
            continue
        strtab = shdrs[sh[6]][4]
        for k in range(sh[5] // 24):
            name, info, _other, _shndx, value, size = struct.unpack_from(
                "<IBBHQQ", data, sh[4] + k * 24
            )
            symbols.append((_cstr(data, strtab, name), value, size, info & 0xF))
    return Elf(data, sections, symbols)


# ---- kernel descriptor and metadata ------------------------------------


def user_sgpr_layout(
    kernel_code_properties: int,
) -> tuple[list[tuple[str, int, int]], int]:
    """User SGPRs the dispatcher preloads: ``(name, first SGPR, count)`` and total."""
    base, layout = 0, []
    for name, bit, count in _USER_SGPRS:
        if (kernel_code_properties >> bit) & 1:
            layout.append((name, base, count))
            base += count
    return layout, base


@dataclass
class KernelDescriptor:
    name: str
    func_addr: int
    func_size: int
    group_segment: int  # LDS bytes
    private_segment: int  # scratch bytes per lane
    kernarg_size: int
    accum_offset: int  # VGPR index where AGPRs start in the unified file
    user_sgpr_layout: list[tuple[str, int, int]]
    kernarg_sgpr_base: int | None  # first SGPR of the kernarg segment pointer
    warnings: list[str] = field(default_factory=list)


def read_descriptor(elf: Elf, kernel: str) -> KernelDescriptor:
    """Kernel descriptor (``<kernel>.kd``): segment sizes, register split, SGPR layout."""
    kd_addr = next(v for n, v, _s, _t in elf.symbols if n == kernel + ".kd")
    off = elf.vaddr_to_offset(kd_addr)
    kd = elf.data[off : off + 64]
    group, private, kernarg_size = struct.unpack_from("<III", kd, 0)
    (entry,) = struct.unpack_from("<q", kd, 16)
    rsrc3, _rsrc1, rsrc2 = struct.unpack_from("<III", kd, 44)
    (kcp,) = struct.unpack_from("<H", kd, 56)
    (kpreload,) = struct.unpack_from("<H", kd, 58)
    layout, total = user_sgpr_layout(kcp)
    kernarg_base = next((b for n, b, _c in layout if n == "kernarg_segment_ptr"), None)
    func = next((s for s in elf.symbols if s[0] == kernel), None)
    warnings = []
    if func is None:
        func_addr, func_size = kd_addr + entry, 0
        warnings.append(f"no function symbol for {kernel}")
    else:
        func_addr, func_size = func[1], func[2]
        if kd_addr + entry != func_addr:
            warnings.append(f"kd entry {kd_addr + entry:#x} != symbol {func_addr:#x}")
    user_count = (rsrc2 >> 1) & 0x1F
    if user_count != total:
        warnings.append(f"user_sgpr_count {user_count} != enabled user SGPRs {total}")
    if kpreload & 0x7F:
        warnings.append(
            "kernarg preload enabled: preloaded arguments are not s_load'ed here"
        )
    return KernelDescriptor(
        name=kernel,
        func_addr=func_addr,
        func_size=func_size,
        group_segment=group,
        private_segment=private,
        kernarg_size=kernarg_size,
        accum_offset=((rsrc3 & 0x3F) + 1) * 4,
        user_sgpr_layout=layout,
        kernarg_sgpr_base=kernarg_base,
        warnings=warnings,
    )


@dataclass(frozen=True)
class KernArg:
    name: str
    offset: int
    size: int
    kind: str = ""


@dataclass
class KernelMeta:
    name: str
    fields: dict[str, str]
    args: list[KernArg]


_KERNEL_RE = re.compile(r"^  - (\.[\w.]+):\s*(.*)$")
_FIELD_RE = re.compile(r"^    (\.[\w.]+):\s*(.*)$")
_ARG_FIRST_RE = re.compile(r"^      - (\.[\w.]+):\s*(.*)$")
_ARG_REST_RE = re.compile(r"^        (\.[\w.]+):\s*(.*)$")


def parse_metadata(text: str) -> tuple[str, list[KernelMeta]]:
    """Parse the AMDHSA metadata YAML printed by ``llvm-readelf --notes``."""
    arch = ""
    raw: list[tuple[dict, list[dict]]] = []
    cur: dict | None = None
    args: list[dict] = []
    arg: dict | None = None
    in_args = False
    for line in text.splitlines():
        if line.startswith("amdhsa.target:"):
            arch = line.rsplit("-", 1)[-1].strip()
            continue
        m = _KERNEL_RE.match(line)
        if m:
            cur = {m.group(1): m.group(2).strip()}
            args, arg, in_args = [], None, False
            raw.append((cur, args))
            continue
        if cur is None:
            continue
        m = _FIELD_RE.match(line)
        if m:
            in_args = m.group(1) == ".args"
            arg = None
            if not in_args:
                cur[m.group(1)] = m.group(2).strip()
            continue
        if not in_args:
            continue
        m = _ARG_FIRST_RE.match(line)
        if m:
            arg = {m.group(1): m.group(2).strip()}
            args.append(arg)
            continue
        m = _ARG_REST_RE.match(line)
        if m and arg is not None:
            arg[m.group(1)] = m.group(2).strip()
    kernels = [
        KernelMeta(
            name=fields.get(".name", ""),
            fields=fields,
            args=[
                KernArg(
                    name=a.get(".name", ""),
                    offset=int(a.get(".offset", "0")),
                    size=int(a.get(".size", "0")),
                    kind=a.get(".value_kind", ""),
                )
                for a in arg_dicts
            ],
        )
        for fields, arg_dicts in raw
    ]
    return arch, kernels


# ---- instructions ------------------------------------------------------


@dataclass
class Insn:
    idx: int
    addr: int
    mnem: str
    ops: list[str]
    cls: str = "MISC"
    target: int | None = None
    block: int = -1
    depth: int = 0
    loop: str | None = None  # innermost loop label
    dst: list = field(default_factory=list)
    src: list = field(default_factory=list)
    isrc: list = field(default_factory=list)  # implicit reads (SCC, VCC, EXEC)
    idst: list = field(default_factory=list)  # implicit writes
    imm: int | None = None
    width: int = 0  # dwords loaded by s_load
    exposure: str = ""
    span_boundary: bool = False


_RANGE_RE = re.compile(r"\b(s|v|a|ttmp)\[(\d+):(\d+)\]")
_SINGLE_RE = re.compile(r"(?<![\w\[])(s|v|a)(\d+)(?![\w\[])")
_SPECIAL_RE = re.compile(r"(?<!\w)(vcc|exec|scc|m0)(?:_lo|_hi)?(?!\w)")
_SPECIAL_MAP = {"vcc": VCC, "exec": EXEC, "scc": SCC, "m0": M0}
_SCC_WRITE_RE = re.compile(
    r"^s_(cmp|bitcmp|and|or|xor|add|sub|addc|subb|lshl|lshr|ashr|bfe|abs|min|max"
    r"|absdiff|not|nand|nor|xnor|andn2|orn2|bitset|bfm|bcnt|ff|quadmask)"
)
_COMMENT_ADDR_RE = re.compile(r"\s*([0-9A-Fa-f]+):")


def regs_in(text: str) -> list[tuple[str, int]]:
    """Registers named in one operand: ranges, single registers, specials."""
    out = []
    for m in _RANGE_RE.finditer(text):
        kind = "t" if m.group(1) == "ttmp" else m.group(1)
        lo, hi = int(m.group(2)), int(m.group(3))
        out.extend((kind, i) for i in range(lo, hi + 1))
    rest = _RANGE_RE.sub(" ", text)
    out.extend((m.group(1), int(m.group(2))) for m in _SINGLE_RE.finditer(rest))
    out.extend(_SPECIAL_MAP[m.group(1)] for m in _SPECIAL_RE.finditer(text))
    return out


def split_operands(rest: str) -> list[str]:
    """Split an operand list on top-level commas (not inside brackets)."""
    ops, depth, cur = [], 0, []
    for ch in rest:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            ops.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        ops.append(tail)
    return ops


def classify(mnem: str) -> str:
    """Instruction class: MFMA, BRANCH, WAITCNT, SYNC, SMEM, SALU, LDS, VMEM, VALU, MISC."""
    if mnem.startswith(("v_mfma", "v_smfmac")):
        return "MFMA"
    if mnem.startswith("s_cbranch") or mnem == "s_branch":
        return "BRANCH"
    if mnem.startswith("s_wait"):
        return "WAITCNT"
    if mnem.startswith("s_barrier"):
        return "SYNC"
    if mnem.startswith(
        ("s_load", "s_buffer_load", "s_store", "s_buffer_store", "s_dcache", "s_atc")
    ):
        return "SMEM"
    if mnem.startswith("s_"):
        if mnem.startswith(
            (
                "s_nop",
                "s_endpgm",
                "s_setprio",
                "s_sleep",
                "s_setreg",
                "s_getreg",
                "s_sendmsg",
                "s_icache",
                "s_clause",
                "s_delay_alu",
                "s_getpc",
                "s_setpc",
            )
        ):
            return "MISC"
        return "SALU"
    if mnem.startswith("ds_"):
        return "LDS"
    if mnem.startswith(("buffer_", "global_", "flat_", "scratch_", "image_")):
        return "VMEM"
    if mnem.startswith("v_"):
        return "VALU"
    return "MISC"


def is_store(mnem: str) -> bool:
    return "store" in mnem or (mnem.startswith("ds_") and "write" in mnem)


def _is_mem_issue(ins: Insn) -> bool:
    return ins.cls in ("VMEM", "LDS") or (ins.cls == "SMEM" and "load" in ins.mnem)


def _assign_roles(ins: Insn) -> None:
    """Fill dst / src / isrc / idst from the mnemonic and operand text."""
    m, ops = ins.mnem, ins.ops
    regs = [regs_in(o) for o in ops]
    allsrc = [r for rs in regs for r in rs]
    if ins.cls == "BRANCH":
        if m.startswith("s_cbranch_scc"):
            ins.isrc = [SCC]
        elif "vcc" in m:
            ins.isrc = [VCC]
        elif "exec" in m:
            ins.isrc = [EXEC]
        return
    if ins.cls in ("MISC", "SYNC", "WAITCNT"):
        ins.src = allsrc
        return
    if is_store(m):
        ins.src = allsrc
    elif m.startswith(("s_cmp", "s_bitcmp")):
        ins.src = allsrc
        ins.idst = [SCC]
    elif m.startswith("v_writelane"):
        ins.dst = regs[0] if regs else []
        ins.src = [r for rs in regs[1:] for r in rs]
    elif m.startswith("v_cmpx"):
        ins.src = [r for rs in regs[1:] for r in rs]
        ins.idst = [EXEC]
    else:
        ins.dst = regs[0] if regs else []
        ins.src = [r for rs in regs[1:] for r in rs]
    if _SCC_WRITE_RE.match(m) and SCC not in ins.idst:
        ins.idst.append(SCC)
    if m.startswith(("s_cselect", "s_addc", "s_subb")):
        ins.isrc = ins.isrc + [SCC]
    if "saveexec" in m and EXEC not in ins.idst:
        ins.idst.append(EXEC)
    if m.startswith(("s_load", "s_buffer_load")):
        ins.src = [r for rs in regs[1:2] for r in rs]
        width = re.search(r"_dwordx(\d+)", m)
        ins.width = int(width.group(1)) if width else (1 if "_dword" in m else 0)
        if len(ops) >= 3:
            tok = ops[2].split()[0] if ops[2].split() else ""
            try:
                ins.imm = int(tok, 0)
            except ValueError:
                ins.imm = None


def parse_listing(text: str, lo: int = 0, hi: int | None = None) -> list[Insn]:
    """Instructions of ``llvm-objdump -d`` output with addresses in [lo, hi)."""
    insns: list[Insn] = []
    for line in text.splitlines():
        if "//" not in line or not line[:1].isspace():
            continue
        body, _, comment = line.partition("//")
        mc = _COMMENT_ADDR_RE.match(comment)
        if not mc:
            continue
        addr = int(mc.group(1), 16)
        if addr < lo or (hi is not None and addr >= hi):
            continue
        body = body.strip()
        if not body:
            continue
        mnem, _, rest = body.partition(" ")
        ins = Insn(idx=len(insns), addr=addr, mnem=mnem, ops=split_operands(rest))
        ins.cls = classify(mnem)
        if ins.cls == "BRANCH":
            simm = int(ins.ops[0], 0) if ins.ops else 0
            if 0x8000 <= simm <= 0xFFFF:
                simm -= 0x10000
            ins.target = addr + 4 + simm * 4
        _assign_roles(ins)
        insns.append(ins)
    return insns


# ---- CFG and loops ----------------------------------------------------


@dataclass
class Block:
    id: int
    start: int  # index into the instruction list
    end: int
    succs: list[int] = field(default_factory=list)
    preds: list[int] = field(default_factory=list)
    loops: list[str] = field(default_factory=list)  # containing loops, innermost first


@dataclass
class Loop:
    label: str
    header: int
    body: set[int]
    latches: list[int]
    depth: int
    parent: str | None


@dataclass
class Cfg:
    blocks: list[Block]
    loops: list[Loop]
    rpo: list[int]
    back_edges: list[tuple[int, int]]
    irreducible_edges: int
    unresolved_targets: int
    warnings: list[str]


def build_cfg(insns: list[Insn]) -> Cfg:
    """Basic blocks, dominators and natural loops. Annotates insns with block/loop/depth."""
    n = len(insns)
    addr2idx = {ins.addr: i for i, ins in enumerate(insns)}
    leaders = {0}
    warnings: list[str] = []
    unresolved = 0
    for i, ins in enumerate(insns):
        if ins.cls == "BRANCH":
            if ins.target in addr2idx:
                leaders.add(addr2idx[ins.target])
            else:
                unresolved += 1
            if i + 1 < n:
                leaders.add(i + 1)
        elif ins.mnem == "s_endpgm" and i + 1 < n:
            leaders.add(i + 1)
        elif ins.mnem.startswith(("s_setpc", "s_swappc")):
            warnings.append(f"indirect control at {ins.addr:#x}: CFG incomplete")
    starts = sorted(leaders)
    blocks: list[Block] = []
    for bi, s in enumerate(starts):
        e = starts[bi + 1] - 1 if bi + 1 < len(starts) else n - 1
        blocks.append(Block(id=bi, start=s, end=e))
        for k in range(s, e + 1):
            insns[k].block = bi
    for b in blocks:
        last = insns[b.end]
        fall = [b.id + 1] if b.id + 1 < len(blocks) else []
        if last.cls == "BRANCH":
            tgt = (
                [insns[addr2idx[last.target]].block] if last.target in addr2idx else []
            )
            b.succs = tgt if last.mnem == "s_branch" else tgt + fall
        elif last.mnem == "s_endpgm":
            b.succs = []
        else:
            b.succs = fall
        b.succs = sorted(set(b.succs))
    for b in blocks:
        for s in b.succs:
            blocks[s].preds.append(b.id)

    # Depth-first search from the entry: postorder, and retreating edges.
    post: list[int] = []
    state = {0: 1}
    retreat: set[tuple[int, int]] = set()
    stack = [(0, iter(blocks[0].succs))]
    while stack:
        node, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            state[node] = 2
            post.append(node)
            stack.pop()
        elif state.get(nxt) == 1:
            retreat.add((node, nxt))
        elif nxt not in state:
            state[nxt] = 1
            stack.append((nxt, iter(blocks[nxt].succs)))
    rpo = post[::-1]
    reach = set(post)

    dom: dict[int, set[int]] = {x: set(reach) for x in reach}
    dom[0] = {0}
    changed = True
    while changed:
        changed = False
        for x in rpo[1:]:
            ps = [p for p in blocks[x].preds if p in reach]
            new = {x} | (set.intersection(*(dom[p] for p in ps)) if ps else set())
            if new != dom[x]:
                dom[x] = new
                changed = True
    back = sorted((u, v) for u in reach for v in blocks[u].succs if v in dom[u])
    irreducible = len(retreat - set(back))

    raw: dict[int, dict] = {}
    for u, h in back:
        rec = raw.setdefault(h, {"latches": [], "body": {h}})
        rec["latches"].append(u)
        if u != h:
            body, work = rec["body"], [u]
            body.add(u)
            while work:
                x = work.pop()
                for p in blocks[x].preds:
                    if p in reach and p not in body:
                        body.add(p)
                        work.append(p)
    loops: list[Loop] = []
    for h, rec in sorted(raw.items(), key=lambda kv: insns[blocks[kv[0]].start].addr):
        label = f"L{insns[blocks[h].start].addr:#x}"
        loops.append(
            Loop(
                label=label,
                header=h,
                body=rec["body"],
                latches=sorted(rec["latches"]),
                depth=0,
                parent=None,
            )
        )
    for lp in loops:
        lp.depth = sum(1 for o in loops if lp.header in o.body)
        enclosing = [
            o for o in loops if o is not lp and lp.body <= o.body and o.body != lp.body
        ]
        if enclosing:
            lp.parent = min(enclosing, key=lambda o: len(o.body)).label
    for b in blocks:
        inside = sorted(
            (lp for lp in loops if b.id in lp.body), key=lambda lp: len(lp.body)
        )
        b.loops = [lp.label for lp in inside]
    for ins in insns:
        b = blocks[ins.block]
        ins.depth = len(b.loops)
        ins.loop = b.loops[0] if b.loops else None
    return Cfg(
        blocks=blocks,
        loops=loops,
        rpo=rpo,
        back_edges=back,
        irreducible_edges=irreducible,
        unresolved_targets=unresolved,
        warnings=warnings,
    )


def annotate_exposure(insns: list[Insn], cfg: Cfg) -> None:
    """HEURISTIC exposure class per instruction (see the module docstring).

    shadow / hidden_mem: executes while a memory issue (VMEM, LDS, SMEM load)
        has no s_waitcnt after it, in address order.
    hidden_mfma: SALU/VALU in a block that contains an MFMA.
    issue: the VMEM/LDS/MFMA issue slot itself.
    ctl: branch, s_waitcnt, barrier: control or stall points.
    misc: s_nop, s_setprio and similar.
    exposed: anything else.
    span_boundary: a branch inside a loop's first..last MFMA span.
    """
    inflight = False
    mfma_blocks = {ins.block for ins in insns if ins.cls == "MFMA"}
    for ins in insns:
        shadow = inflight and ins.cls not in ("BRANCH", "WAITCNT")
        if ins.cls == "WAITCNT":
            inflight = False
        elif _is_mem_issue(ins):
            inflight = True
        if ins.cls in ("BRANCH", "WAITCNT", "SYNC"):
            ins.exposure = "ctl"
        elif ins.cls == "MISC":
            ins.exposure = "misc"
        elif ins.cls in ("VMEM", "LDS", "MFMA"):
            ins.exposure = "issue"
        elif shadow:
            ins.exposure = "hidden_mem"
        elif ins.block in mfma_blocks and ins.cls in ("SALU", "VALU"):
            ins.exposure = "hidden_mfma"
        else:
            ins.exposure = "exposed"
    for lp in cfg.loops:
        idxs = [
            i
            for i, ins in enumerate(insns)
            if ins.cls == "MFMA" and ins.block in lp.body
        ]
        if len(idxs) < 2:
            continue
        for i in range(idxs[0], idxs[-1]):
            if insns[i].cls == "BRANCH" and insns[i].block in lp.body:
                insns[i].span_boundary = True


# ---- kernarg taint -----------------------------------------------------


@dataclass
class Event:
    kind: str
    idx: int
    depth: int
    mnem: str
    args: tuple[str, ...]
    extra: dict = field(default_factory=dict)


@dataclass
class TaintResult:
    events: list[Event]
    sgpr_tainted_regs: list[int]
    sgpr_tainted_max_live: int
    converged: bool


def _set(state: dict, reg, taint: frozenset) -> None:
    if taint:
        state[reg] = taint
    else:
        state.pop(reg, None)


def _taint_of(state: dict, regs: list) -> frozenset:
    acc: frozenset = frozenset()
    for r in regs:
        t = state.get(r)
        if t:
            acc = acc | t
    return acc


def _ptr_adjust(t: frozenset, mnem: str) -> frozenset:
    if KPTR in t and not mnem.startswith("s_mov"):
        return (t - {KPTR}) | {KPTRQ}
    return t


def _smem_load(
    state: dict, ins: Insn, kargs: list[KernArg], events: list[Event] | None
) -> None:
    base_t = _taint_of(state, ins.src)
    if KPTR in base_t and ins.imm is not None:
        for k, r in enumerate(ins.dst):
            off = ins.imm + 4 * k
            names = [a.name for a in kargs if a.offset <= off < a.offset + a.size]
            _set(state, r, frozenset(names))
        if events is not None:
            covered = sorted(
                {
                    a.name
                    for a in kargs
                    if any(
                        a.offset <= ins.imm + 4 * k < a.offset + a.size
                        for k in range(max(ins.width, 1))
                    )
                }
            )
            events.append(
                Event(
                    "kload",
                    ins.idx,
                    ins.depth,
                    ins.mnem,
                    tuple(covered),
                    {"offset": ins.imm, "width": ins.width},
                )
            )
        return
    for r in ins.dst:
        state.pop(r, None)
    if events is not None and KPTRQ in base_t and KPTR not in base_t:
        events.append(Event("kload_unresolved", ins.idx, ins.depth, ins.mnem, ()))


def _emit(state: dict, ins: Insn, data_t: frozenset, events: list[Event]) -> None:
    """Record uses of tainted values. ``state`` is the pre-instruction state."""

    def names(t: frozenset) -> tuple[str, ...]:
        return tuple(sorted(x for x in t if x not in _POINTER_MARKS))

    kinds: list[tuple[str, tuple[str, ...]]] = []
    if ins.cls == "BRANCH":
        for reg, kind in ((SCC, "gate_scc"), (VCC, "gate_vcc"), (EXEC, "gate_exec")):
            if reg in ins.isrc and state.get(reg):
                kinds.append((kind, names(state[reg])))
    else:
        a = names(data_t)
        if a:
            tainted = [r for r in ins.src if state.get(r)]
            s_src = any(r[0] == "s" for r in tainted)
            v_src = any(r[0] == "v" for r in tainted)
            if ins.cls in ("VMEM", "LDS"):
                kinds.append(
                    ("mem_store_data" if is_store(ins.mnem) else "mem_operand", a)
                )
            elif ins.cls == "SMEM":
                kinds.append(("smem_operand", a))
            elif ins.cls == "MFMA":
                kinds.append(("mfma_operand", a))
            elif ins.mnem.startswith("v_writelane"):
                kinds.append(("sgpr_lane_write", a))
            elif ins.mnem.startswith(("v_readlane", "v_readfirstlane")):
                kinds.append(("vgpr_to_sgpr", a))
            elif ins.cls == "VALU":
                if VCC in ins.dst or VCC in ins.idst:
                    kinds.append(("vcc_compare", a))
                elif any(r[0] == "v" for r in ins.dst):
                    if ins.mnem.startswith("v_mov") and s_src:
                        kinds.append(("vgpr_copy", a))
                    elif v_src:
                        kinds.append(("vgpr_resident_use", a))
                    else:
                        kinds.append(("valu_sgpr_operand", a))
                elif any(r[0] == "a" for r in ins.dst):
                    kinds.append(("agpr_write", a))
            elif ins.cls == "SALU":
                kinds.append(("salu_cmp" if SCC in ins.idst else "sgpr_resident", a))
    for kind, a in kinds:
        events.append(Event(kind, ins.idx, ins.depth, ins.mnem, a))


def _step(
    state: dict, ins: Insn, kargs: list[KernArg], events: list[Event] | None
) -> None:
    data_t = _taint_of(state, ins.src)
    if events is not None:
        _emit(state, ins, data_t, events)
    if ins.cls == "SMEM" and "load" in ins.mnem:
        _smem_load(state, ins, kargs, events)
        return
    if ins.cls in ("VMEM", "LDS") and not is_store(ins.mnem):
        for r in ins.dst:
            state.pop(r, None)
        return
    if is_store(ins.mnem):
        return
    newt = _ptr_adjust(data_t, ins.mnem)
    for r in ins.dst:
        if ins.mnem.startswith("v_writelane"):
            _set(state, r, state.get(r, frozenset()) | newt)
        else:
            _set(state, r, newt)
    for r in ins.idst:
        _set(state, r, newt)


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out[k] | v if k in out else v
    return out


def run_taint(
    insns: list[Insn], cfg: Cfg, kernarg_base: int | None, kargs: list[KernArg]
) -> TaintResult:
    """Forward may-taint over the CFG, seeded from the kernarg segment pointer.

    The seed is the SGPR pair the dispatcher loaded the kernarg pointer into
    (from the user-SGPR layout). Without it nothing is tainted.
    """
    blocks = cfg.blocks
    seed: dict = {}
    if kernarg_base is not None:
        pair = frozenset([KPTR])
        seed = {("s", kernarg_base): pair, ("s", kernarg_base + 1): pair}
    out_state: dict[int, dict | None] = {b.id: None for b in blocks}
    in_state: dict[int, dict] = {}

    def run_block(bid: int, state: dict) -> dict:
        st = dict(state)
        for ins in insns[blocks[bid].start : blocks[bid].end + 1]:
            _step(st, ins, kargs, None)
        return st

    converged = False
    for _ in range(MAX_TAINT_ROUNDS):
        changed = False
        for bid in cfg.rpo:
            inn = dict(seed) if bid == 0 else {}
            for p in blocks[bid].preds:
                if out_state[p] is not None:
                    inn = _merge(inn, out_state[p])
            in_state[bid] = inn
            out = run_block(bid, inn)
            if out_state[bid] != out:
                out_state[bid] = out
                changed = True
        if not changed:
            converged = True
            break

    events: list[Event] = []
    live_max = 0
    live_all: set[int] = set()
    for bid in cfg.rpo:
        st = dict(in_state[bid])
        for ins in insns[blocks[bid].start : blocks[bid].end + 1]:
            live = {r[1] for r, t in st.items() if r[0] == "s" and (t - _POINTER_MARKS)}
            live_max = max(live_max, len(live))
            live_all |= live
            _step(st, ins, kargs, events)
    events.sort(key=lambda e: e.idx)
    return TaintResult(
        events=events,
        sgpr_tainted_regs=sorted(live_all),
        sgpr_tainted_max_live=live_max,
        converged=converged,
    )


# ---- audit ------------------------------------------------------------


@dataclass
class KernelAudit:
    name: str
    arch: str
    file: str
    insns: list[Insn]
    cfg: Cfg
    args: list[KernArg]
    meta: dict[str, str]
    taint: TaintResult
    desc: KernelDescriptor | None
    warnings: list[str]


def audit_listing(
    name: str,
    listing: str,
    *,
    args: list[KernArg],
    meta: dict[str, str],
    kernarg_sgpr_base: int | None,
    arch: str = "",
    desc: KernelDescriptor | None = None,
    file: str = "",
    lo: int = 0,
    hi: int | None = None,
) -> KernelAudit:
    """Analyse one kernel from objdump text and its metadata (no subprocess)."""
    insns = parse_listing(listing, lo, hi)
    if not insns:
        raise ValueError(f"{name}: no instructions in the listing")
    cfg = build_cfg(insns)
    annotate_exposure(insns, cfg)
    taint = run_taint(insns, cfg, kernarg_sgpr_base, args)
    warnings = list(cfg.warnings)
    if cfg.irreducible_edges:
        warnings.append(
            f"{cfg.irreducible_edges} irreducible retreating edge(s): loop nesting is approximate"
        )
    if cfg.unresolved_targets:
        warnings.append(f"{cfg.unresolved_targets} branch target(s) outside the kernel")
    if not taint.converged:
        warnings.append("kernarg taint did not converge: residency counts are partial")
    if desc is not None:
        warnings.extend(desc.warnings)
    return KernelAudit(
        name=name,
        arch=arch,
        file=file,
        insns=insns,
        cfg=cfg,
        args=args,
        meta=meta,
        taint=taint,
        desc=desc,
        warnings=warnings,
    )


def list_kernels(path: str | Path) -> list[str]:
    return [s[0][:-3] for s in read_elf(path).symbols if s[0].endswith(".kd")]


def audit_kernel(path: str | Path, kernel: str | None = None) -> KernelAudit:
    """Analyse one kernel of an HSACO / code object (runs llvm-readelf and llvm-objdump)."""
    elf = read_elf(path)
    names = list_kernels(path)
    if not names:
        raise ValueError(f"{path}: no kernel descriptors (.kd symbols)")
    if kernel is None:
        if len(names) > 1:
            raise ValueError(f"{path}: several kernels {names}; pass --kernel")
        kernel = names[0]
    if kernel not in names:
        raise ValueError(f"{path}: kernel {kernel!r} not in {names}")
    desc = read_descriptor(elf, kernel)
    arch, metas = parse_metadata(
        _run([find_llvm_tool("llvm-readelf"), "--notes", str(path)])
    )
    meta = next((m for m in metas if m.name == kernel), None)
    if meta is None or not arch:
        raise ValueError(f"{path}: no AMDHSA metadata for {kernel}")
    listing = _run([find_llvm_tool("llvm-objdump"), "-d", f"--mcpu={arch}", str(path)])
    return audit_listing(
        kernel,
        listing,
        args=meta.args,
        meta=meta.fields,
        kernarg_sgpr_base=desc.kernarg_sgpr_base,
        arch=arch,
        desc=desc,
        file=str(path),
        lo=desc.func_addr,
        hi=desc.func_addr + desc.func_size,
    )


# ---- reports ----------------------------------------------------------


def kernarg_residency(ka: KernelAudit) -> dict[str, dict]:
    """Per argument: load sites (and loop depth), uses by kind, residency tags."""
    per = {
        a.name: {
            "offset": a.offset,
            "size": a.size,
            "loads": 0,
            "loads_in_loop": 0,
            "load_sites": [],
            "uses": Counter(),
            "uses_in_loop": Counter(),
        }
        for a in ka.args
    }
    for e in ka.taint.events:
        if e.kind == "kload":
            for nm in e.args:
                if nm not in per:
                    continue
                per[nm]["loads"] += 1
                if e.depth > 0:
                    per[nm]["loads_in_loop"] += 1
                addr = ka.insns[e.idx].addr
                per[nm]["load_sites"].append(
                    f"{addr:#x}(d{e.depth},w{e.extra['width']})"
                )
        elif e.kind != "kload_unresolved":
            for nm in e.args:
                if nm not in per:
                    continue
                per[nm]["uses"][e.kind] += 1
                if e.depth > 0:
                    per[nm]["uses_in_loop"][e.kind] += 1
    out = {}
    for nm, d in per.items():
        u = d["uses"]
        tags = []
        if u.get("vgpr_copy"):
            tags.append("VGPR-copy")
        if u.get("vgpr_resident_use"):
            tags.append("VGPR-downstream")
        if any(
            u.get(k)
            for k in (
                "sgpr_resident",
                "valu_sgpr_operand",
                "gate_scc",
                "salu_cmp",
                "mem_operand",
                "smem_operand",
            )
        ):
            tags.append("SGPR")
        if u.get("gate_vcc") or u.get("gate_exec") or u.get("vcc_compare"):
            tags.append("divergent-gate")
        if u.get("mfma_operand"):
            tags.append("MFMA-operand")
        if not d["loads"] and not u:
            tags.append("unused-or-preloaded")
        out[nm] = {
            **d,
            "uses": dict(u),
            "uses_in_loop": dict(d["uses_in_loop"]),
            "residency": tags,
        }
    return out


def _by_depth(xs: Iterable[Insn]) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(i.depth for i in xs).items())}


def register_budget(ka: KernelAudit) -> dict:
    """Unified VGPR+AGPR file, SGPR limit, and occupancy step headroom.

    Occupancy is ``probe_occupancy.estimate_occupancy`` on the unified count,
    so it is coarse. ``headroom`` is registers still free at the current
    occupancy step. ``reduction_to_next`` is registers to shed to reach the
    next step. Both are None when the arch has no model.
    """
    insns = ka.insns
    mfma = [i for i in insns if i.cls == "MFMA"]
    acc_mfma = {r[1] for i in mfma for r in (i.dst + i.src) if r[0] == "a"}
    max_v = max(
        (r[1] for i in insns for r in (i.dst + i.src + i.isrc + i.idst) if r[0] == "v"),
        default=-1,
    )
    max_a = max(
        (r[1] for i in insns for r in (i.dst + i.src) if r[0] == "a"), default=-1
    )
    acc_moves = {
        r[1]
        for i in insns
        if i.mnem.startswith(("v_accvgpr_write", "v_accvgpr_read"))
        for r in (i.dst + i.src)
        if r[0] == "a"
    }
    mfma_dst_a = sum(1 for i in mfma if i.dst and i.dst[0][0] == "a")
    mfma_dst_v = sum(1 for i in mfma if i.dst and i.dst[0][0] == "v")
    vgpr_total = int(ka.meta.get(".vgpr_count", "0") or 0)
    agpr = int(ka.meta.get(".agpr_count", "0") or 0)
    sgpr_total = int(ka.meta.get(".sgpr_count", "0") or 0)
    out: dict = {
        "vgpr_unified": vgpr_total,
        "agpr": agpr,
        "arch_vgpr_max_observed": max_v + 1,
        "agpr_max_observed": max_a + 1,
        "accum_offset": ka.desc.accum_offset if ka.desc else None,
        "arch_vgpr_limit": ARCH_VGPR_MAX,
        "sgpr_total": sgpr_total,
        "sgpr_arch_max": SGPR_ARCH_MAX,
        "mfma_form": (
            "agpr"
            if mfma_dst_a and not mfma_dst_v
            else (
                "vgpr"
                if mfma_dst_v and not mfma_dst_a
                else "mixed" if mfma_dst_a else "none"
            )
        ),
        "agpr_role": (
            "mfma_accumulator"
            if acc_mfma
            else ("spill_space" if acc_moves else "unused")
        ),
        "occupancy_waves_per_simd": None,
        "headroom_at_occupancy": None,
        "reduction_to_next": None,
    }
    caps = ARCH_BY_NAME.get(ka.arch)
    if caps is None:
        out["occupancy_model"] = f"no occupancy model for {ka.arch or 'unknown arch'}"
        return out
    est = estimate_occupancy(
        notes={"vgpr_count": vgpr_total, "agpr_count": 0},
        waves_per_wg=1,
        arch=caps,
    )
    granule = caps.vgpr_alloc_granularity
    file_per_simd = caps.vgpr_per_cu // caps.simds_per_cu
    alloc_v = est["vgpr_alloc"]
    alloc_s = math.ceil(sgpr_total / SGPR_GRANULE) * SGPR_GRANULE if sgpr_total else 0
    waves_s = (
        min(caps.waves_per_simd, SGPR_FILE_PER_SIMD // alloc_s)
        if alloc_s
        else caps.waves_per_simd
    )
    occ = min(est["waves_per_simd_from_vgpr"], waves_s)

    def vgpr_budget(waves: int) -> int:
        if not waves:
            return file_per_simd
        return (file_per_simd // waves) // granule * granule

    def sgpr_budget(waves: int) -> int:
        if not waves:
            return SGPR_FILE_PER_SIMD
        return (SGPR_FILE_PER_SIMD // waves) // SGPR_GRANULE * SGPR_GRANULE

    out.update(
        {
            "occupancy_model": "probe_occupancy.estimate_occupancy (unified file)",
            "vgpr_alloc": alloc_v,
            "waves_per_simd_by_vgpr": est["waves_per_simd_from_vgpr"],
            "waves_per_simd_by_sgpr": waves_s,
            "occupancy_waves_per_simd": occ,
            "vgpr_budget_at_occupancy": vgpr_budget(occ),
            "headroom_at_occupancy": vgpr_budget(occ) - alloc_v,
            "reduction_to_next": (
                max(0, alloc_v - vgpr_budget(occ + 1))
                if occ < caps.waves_per_simd
                else None
            ),
            "sgpr_alloc": alloc_s,
            "sgpr_headroom_at_occupancy": sgpr_budget(occ) - alloc_s,
        }
    )
    return out


def spill_report(ka: KernelAudit, regs: dict) -> dict:
    """Spill classes with loop depth: SGPR lanes, VGPR scratch, VGPR<->AGPR moves."""
    insns = ka.insns
    lane_w = [i for i in insns if i.mnem.startswith("v_writelane")]
    lane_r = [i for i in insns if i.mnem.startswith("v_readlane")]
    scratch_st = [
        i for i in insns if i.mnem.startswith("scratch_") and is_store(i.mnem)
    ]
    scratch_ld = [
        i for i in insns if i.mnem.startswith("scratch_") and not is_store(i.mnem)
    ]
    acc_mfma = {
        r[1] for i in insns if i.cls == "MFMA" for r in (i.dst + i.src) if r[0] == "a"
    }
    acc_w = [
        i
        for i in insns
        if i.mnem.startswith("v_accvgpr_write")
        and i.dst
        and i.dst[0][1] not in acc_mfma
    ]
    acc_r = [
        i
        for i in insns
        if i.mnem.startswith("v_accvgpr_read") and i.src and i.src[0][1] not in acc_mfma
    ]
    lane_vgprs = sorted(
        {r[1] for i in lane_w + lane_r for r in (i.dst + i.src) if r[0] == "v"}
    )
    has_scratch = bool(scratch_st or scratch_ld)
    return {
        "sgpr_lane_writes": len(lane_w),
        "sgpr_lane_reads": len(lane_r),
        "sgpr_lane_vgprs": lane_vgprs,
        "sgpr_lane_write_depth": _by_depth(lane_w),
        "sgpr_lane_read_depth": _by_depth(lane_r),
        "vgpr_scratch_stores": len(scratch_st),
        "vgpr_scratch_loads": len(scratch_ld),
        "vgpr_scratch_depth": _by_depth(scratch_st + scratch_ld),
        "vgpr_to_agpr_writes": len(acc_w),
        "agpr_to_vgpr_reads": len(acc_r),
        "agpr_move_depth": _by_depth(acc_w + acc_r),
        "scratch_with_idle_agpr_budget": bool(
            has_scratch
            and regs.get("agpr") == 0
            and (regs.get("headroom_at_occupancy") or 0) > 0
        ),
    }


def tiers(ka: KernelAudit, trips: dict[str, int] | None = None) -> dict:
    """Static, impacted (per wave, per iteration, trip-weighted) and exposure tiers."""
    insns, blocks = ka.insns, ka.cfg.blocks
    own: dict[str, list[Insn]] = defaultdict(list)
    for i in insns:
        if i.loop:
            own[i.loop].append(i)
    per_iter = {
        lp.label: {
            "depth": lp.depth,
            "parent": lp.parent,
            "latches": len(lp.latches),
            "blocks": len(lp.body),
            "insns_innermost": len(own[lp.label]),
            "static_by_class": dict(Counter(i.cls for i in own[lp.label])),
        }
        for lp in ka.cfg.loops
    }
    weighted = None
    unresolved: list[str] = []
    if trips is not None:
        counts: Counter = Counter()
        for i in insns:
            w = 1
            for lab in blocks[i.block].loops:
                if lab in trips:
                    w *= trips[lab]
                elif lab not in unresolved:
                    unresolved.append(lab)
            counts[i.cls] += w
        weighted = dict(counts)
    exposure_per_iter = {
        lp.label: {
            **dict(Counter(i.exposure for i in own[lp.label])),
            "scheduling_boundaries": sum(1 for i in own[lp.label] if i.span_boundary),
        }
        for lp in ka.cfg.loops
    }
    return {
        "static": {
            "total": len(insns),
            "by_class": dict(Counter(i.cls for i in insns)),
        },
        "impacted": {
            "per_wave_by_class": dict(Counter(i.cls for i in insns if i.depth == 0)),
            "per_iteration": per_iter,
            "weighted_by_class": weighted,
            "weighted_loops_without_trip": unresolved if trips is not None else None,
        },
        "exposure_heuristic": {
            "static": dict(Counter(i.exposure for i in insns)),
            "per_wave": dict(Counter(i.exposure for i in insns if i.depth == 0)),
            "per_iteration": exposure_per_iter,
            "exposed_candidates": sum(
                1 for i in insns if i.exposure in ("exposed", "ctl")
            ),
            "scheduling_boundaries": sum(1 for i in insns if i.span_boundary),
        },
    }


def summarize(ka: KernelAudit, trips: dict[str, int] | None = None) -> dict:
    """Everything the analyze command reports, as JSON-ready data."""
    regs = register_budget(ka)
    desc = ka.desc
    return {
        "kernel": ka.name,
        "file": ka.file,
        "arch": ka.arch,
        "descriptor": (
            {
                "kernarg_size": desc.kernarg_size,
                "kernarg_sgpr_base": desc.kernarg_sgpr_base,
                "user_sgpr_layout": desc.user_sgpr_layout,
                "accum_offset": desc.accum_offset,
                "group_segment": desc.group_segment,
                "private_segment": desc.private_segment,
            }
            if desc
            else {}
        ),
        "cfg": {
            "blocks": len(ka.cfg.blocks),
            "back_edges": len(ka.cfg.back_edges),
            "loops": [
                {
                    "label": lp.label,
                    "depth": lp.depth,
                    "parent": lp.parent,
                    "latches": lp.latches,
                    "blocks": len(lp.body),
                }
                for lp in ka.cfg.loops
            ],
        },
        "tiers": tiers(ka, trips),
        "kernargs": kernarg_residency(ka),
        "kernarg_sgpr_tracking": {
            "distinct": len(ka.taint.sgpr_tainted_regs),
            "max_live": ka.taint.sgpr_tainted_max_live,
            "regs": ka.taint.sgpr_tainted_regs,
        },
        "registers": regs,
        "spills": spill_report(ka, regs),
        "warnings": ka.warnings,
    }


def analyze_hsaco(
    path: str | Path, kernel: str | None = None, trips: dict[str, int] | None = None
) -> list[dict]:
    """Summaries for one kernel, or every kernel in the file when ``kernel`` is None."""
    names = [kernel] if kernel else list_kernels(path)
    return [summarize(audit_kernel(path, k), trips) for k in names]


# ---- diff -------------------------------------------------------------


def _delta(x: dict, y: dict) -> dict:
    return {k: y.get(k, 0) - x.get(k, 0) for k in sorted(set(x) | set(y))}


def _aggregate(xs: list[Insn]) -> dict:
    return {
        "static": dict(Counter(i.cls for i in xs)),
        "per_wave": dict(Counter(i.cls for i in xs if i.depth == 0)),
        "in_loops": dict(Counter(i.cls for i in xs if i.depth > 0)),
        "exposure": dict(Counter(i.exposure for i in xs)),
        "exposed_candidates": sum(1 for i in xs if i.exposure in ("exposed", "ctl")),
        "scheduling_boundaries": sum(1 for i in xs if i.span_boundary),
        "branches": sum(1 for i in xs if i.cls == "BRANCH"),
    }


def diff_audits(
    a: KernelAudit, b: KernelAudit, trips: dict[str, int] | None = None
) -> dict:
    """B minus A on each tier, plus the instructions B adds to A (by mnemonic)."""
    ta, tb = tiers(a, trips), tiers(b, trips)
    seq = difflib.SequenceMatcher(
        None, [i.mnem for i in a.insns], [i.mnem for i in b.insns], autojunk=False
    )
    added: list[int] = []
    removed: list[int] = []
    for tag, i1, i2, j1, j2 in seq.get_opcodes():
        if tag in ("replace", "delete"):
            removed.extend(range(i1, i2))
        if tag in ("replace", "insert"):
            added.extend(range(j1, j2))
    weighted_a = ta["impacted"]["weighted_by_class"]
    weighted_b = tb["impacted"]["weighted_by_class"]
    ea, eb = ta["exposure_heuristic"], tb["exposure_heuristic"]
    return {
        "a": {"kernel": a.name, "file": a.file, "arch": a.arch},
        "b": {"kernel": b.name, "file": b.file, "arch": b.arch},
        "static_delta": _delta(ta["static"]["by_class"], tb["static"]["by_class"]),
        "per_wave_delta": _delta(
            ta["impacted"]["per_wave_by_class"], tb["impacted"]["per_wave_by_class"]
        ),
        "weighted_delta": (
            _delta(weighted_a, weighted_b)
            if weighted_a is not None and weighted_b is not None
            else None
        ),
        "exposure_heuristic_delta": {
            "exposed_candidates": eb["exposed_candidates"] - ea["exposed_candidates"],
            "scheduling_boundaries": eb["scheduling_boundaries"]
            - ea["scheduling_boundaries"],
        },
        "added_in_b": _aggregate([b.insns[j] for j in added]),
        "removed_from_a": _aggregate([a.insns[i] for i in removed]),
        "tiers": {"a": ta, "b": tb},
    }


def diff_hsaco(
    a: str | Path,
    b: str | Path,
    *,
    kernel_a: str | None = None,
    kernel_b: str | None = None,
    trips: dict[str, int] | None = None,
) -> dict:
    """Three-tier diff of two kernels (B minus A)."""
    return diff_audits(audit_kernel(a, kernel_a), audit_kernel(b, kernel_b), trips)


# ---- rendering and CLI ------------------------------------------------


def parse_trips(items: Iterable[str]) -> dict[str, int]:
    """``LOOP=N`` items to a dict keyed by loop label (``L0x...``)."""
    trips: dict[str, int] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--trips expects LOOP=N, got {item!r}")
        label = key if key.startswith("L") else f"L{int(key, 0):#x}"
        count = int(value, 0)
        if count < 0:
            raise ValueError(f"trip count for {label} must be >= 0")
        trips[label] = count
    return trips


def _fmt(d: dict | None) -> str:
    return ", ".join(f"{k}={v}" for k, v in d.items()) if d else "-"


def render_analysis(s: dict) -> str:
    lines = [f"== {s['kernel']} ({s['arch']}) {s['file']}"]
    d = s["descriptor"]
    if d:
        base = d["kernarg_sgpr_base"]
        lines.append(
            f"descriptor: kernarg {d['kernarg_size']} B at s[{base}:{base + 1}]"
            if base is not None
            else f"descriptor: kernarg {d['kernarg_size']} B (no kernarg pointer SGPR)"
        )
        lines.append(
            f"  user SGPRs {_fmt({n: f'{b}..{b + c - 1}' for n, b, c in d['user_sgpr_layout']})}; "
            f"AGPR starts at VGPR {d['accum_offset']}; LDS {d['group_segment']} B; "
            f"scratch {d['private_segment']} B/lane"
        )
    loops = s["cfg"]["loops"]
    lines.append(
        f"cfg: {s['cfg']['blocks']} blocks, {len(loops)} loop(s): "
        + (", ".join(f"{lp['label']} d{lp['depth']}" for lp in loops) or "-")
    )
    r = s["registers"]
    lines.append("registers:")
    if r["occupancy_waves_per_simd"] is None:
        lines.append(f"  unified VGPR+AGPR {r['vgpr_unified']}; {r['occupancy_model']}")
    else:
        lines.append(
            f"  unified VGPR+AGPR {r['vgpr_unified']} (AGPR {r['agpr']}; arch VGPR max "
            f"{r['arch_vgpr_max_observed']}/{ARCH_VGPR_MAX}); occupancy "
            f"{r['occupancy_waves_per_simd']} waves/SIMD (VGPR {r['waves_per_simd_by_vgpr']}, "
            f"SGPR {r['waves_per_simd_by_sgpr']})"
        )
        lines.append(
            f"  VGPR headroom at this occupancy {r['headroom_at_occupancy']}; "
            f"reduction to next step {r['reduction_to_next']}"
        )
    lines.append(
        f"  SGPR {r['sgpr_total']} (arch max {r['sgpr_arch_max']} + specials); "
        f"MFMA form {r['mfma_form']}; AGPR role {r['agpr_role']}"
    )
    k = s["kernarg_sgpr_tracking"]
    lines.append(
        f"  kernarg-derived SGPRs: {k['distinct']} distinct, {k['max_live']} max live "
        "(over-approximate)"
    )
    sp = s["spills"]
    lines.append("spills:")
    lines.append(
        f"  SGPR lanes: write {sp['sgpr_lane_writes']} (depth {_fmt(sp['sgpr_lane_write_depth'])}), "
        f"read {sp['sgpr_lane_reads']} (depth {_fmt(sp['sgpr_lane_read_depth'])})"
    )
    lines.append(
        f"  VGPR scratch: store {sp['vgpr_scratch_stores']}, load {sp['vgpr_scratch_loads']} "
        f"(depth {_fmt(sp['vgpr_scratch_depth'])})"
    )
    lines.append(
        f"  VGPR<->AGPR moves: write {sp['vgpr_to_agpr_writes']}, read {sp['agpr_to_vgpr_reads']}; "
        f"scratch with idle AGPR budget: {sp['scratch_with_idle_agpr_budget']}"
    )
    t = s["tiers"]
    lines.append("tiers:")
    lines.append(
        f"  static: {t['static']['total']} insns: {_fmt(t['static']['by_class'])}"
    )
    lines.append(
        f"  impacted per wave (depth 0): {_fmt(t['impacted']['per_wave_by_class'])}"
    )
    for lab, v in t["impacted"]["per_iteration"].items():
        lines.append(
            f"  per iteration of {lab} (depth {v['depth']}): {_fmt(v['static_by_class'])}"
        )
    if t["impacted"]["weighted_by_class"] is not None:
        lines.append(
            f"  trip-weighted: {_fmt(t['impacted']['weighted_by_class'])}; "
            f"loops without a trip count (counted once): "
            f"{t['impacted']['weighted_loops_without_trip'] or '-'}"
        )
    ex = t["exposure_heuristic"]
    lines.append(
        f"  exposure (HEURISTIC): candidates {ex['exposed_candidates']}, "
        f"scheduling boundaries {ex['scheduling_boundaries']}; per wave {_fmt(ex['per_wave'])}"
    )
    lines.append("kernargs:")
    lines.append(f"  {'arg':<24}{'off':>5}{'size':>5}  loads(in loop)  uses  residency")
    for nm, v in s["kernargs"].items():
        uses = _fmt(v["uses"])
        lines.append(
            f"  {nm:<24}{v['offset']:>5}{v['size']:>5}  "
            f"{v['loads']}({v['loads_in_loop']})  {uses}  {', '.join(v['residency']) or '-'}"
        )
    for w in s["warnings"]:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def render_diff(dd: dict) -> str:
    lines = [f"== diff {dd['b']['kernel']} - {dd['a']['kernel']}"]
    lines.append(f"static delta (B-A): {_fmt(dd['static_delta'])}")
    lines.append(f"per-wave delta (B-A): {_fmt(dd['per_wave_delta'])}")
    if dd["weighted_delta"] is not None:
        lines.append(f"trip-weighted delta (B-A): {_fmt(dd['weighted_delta'])}")
    ab = dd["added_in_b"]
    lines.append(
        f"added in B: {sum(ab['static'].values())} insns "
        f"({_fmt(ab['static'])}); in loops {_fmt(ab['in_loops'])}"
    )
    lines.append(
        f"  exposure of added (HEURISTIC): {_fmt(ab['exposure'])}; candidates "
        f"{ab['exposed_candidates']}; scheduling boundaries {ab['scheduling_boundaries']}"
    )
    lines.append(
        f"exposure heuristic delta (B-A): candidates "
        f"{dd['exposure_heuristic_delta']['exposed_candidates']:+d}, scheduling "
        f"boundaries {dd['exposure_heuristic_delta']['scheduling_boundaries']:+d}"
    )
    rb = dd["removed_from_a"]
    lines.append(f"removed from A: {_fmt(rb['static'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="per-kernel tiers, residency, registers, spills")
    a.add_argument("hsaco")
    a.add_argument("--kernel", help="kernel name (default: every kernel in the file)")
    a.add_argument("--trips", nargs="+", action="extend", metavar="LOOP=N")
    a.add_argument("--json", action="store_true", help="print JSON instead of text")
    d = sub.add_parser("diff", help="three-tier diff of two kernels (B minus A)")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--kernel-a")
    d.add_argument("--kernel-b")
    d.add_argument("--trips", nargs="+", action="extend", metavar="LOOP=N")
    d.add_argument("--json", action="store_true", help="print JSON instead of text")
    ns = ap.parse_args(argv)
    try:
        trips = parse_trips(ns.trips) if ns.trips else None
        if ns.command == "analyze":
            results = analyze_hsaco(ns.hsaco, ns.kernel, trips)
            if ns.json:
                print(json.dumps(results, indent=2))
            else:
                print("\n\n".join(render_analysis(s) for s in results))
        else:
            dd = diff_hsaco(
                ns.a, ns.b, kernel_a=ns.kernel_a, kernel_b=ns.kernel_b, trips=trips
            )
            if ns.json:
                print(json.dumps(dd, indent=2))
            else:
                print(render_diff(dd))
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
